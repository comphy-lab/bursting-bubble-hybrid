"""Passive-gas continuation of a Basilisk dump.

    python run_handover.py DUMP --out DIR --pocket full|cup|none [--h-scale 1] [--dt-scale 1] [...]
"""
import argparse, json, math, sys, time
from dataclasses import replace
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import bursting_fem  # noqa: F401  (puts the two libraries on the path)
from bursting_fem.driver import BurstingDriver, DECLARED_STOPS
from gravity_collapse.driver import axis_crossings
from bursting_fem.parameters import Physics
from bursting_fem.resolution import element_lengths, size_field
from passive import HybridProblem
from twophase import TwoPhaseProblem
from state import BasiliskState
import femstate
from velocity import budget_mesh, budget_cells, window
import run_bursting as base


def column(r_j, z_j, soft=2.0e-4):
    t = np.tanh
    return lambda r, z: (0.125 * (1 - t((r - r_j) / soft)) * (1 + t((z - z_j) / soft))
                         * (1 - t((z - z_j - 5 * r_j) / soft)))


def cup_only(points, r_thread=1.6e-3):
    """The pocket without its thread: cut where the wall narrows to ``r_thread``, closed by a
    spherical-like cap, then scaled in radius to the same volume."""
    from interface import revolved
    r, z = points.T
    k = int(np.argmax(r)); j = k + int(np.argmax(r[k:] < r_thread))
    a = np.linspace(0, np.pi / 2, 12)[1:]
    cap = np.c_[r[j] * np.cos(a), z[j] + r[j] * np.sin(a)]; cap[-1, 0] = 0
    out = np.r_[points[:j + 1], cap]
    out[:, 0] *= math.sqrt(revolved(*points.T) / revolved(*out.T))
    return out


def surface_error(chain, points, idx):
    """Normal distance of the source's facet midpoints from the quadratic edges of the final mesh, in
    LOCAL source cells, over the whole surface: rms, largest and its radius."""
    from scipy.spatial import cKDTree
    X = np.c_[chain.r, chain.z]; E = np.stack([X[:-2:2], X[1:-1:2], X[2::2]], 1)
    N = lambda q: np.stack([(1-q)*(1-2*q), 4*q*(1-q), q*(2*q-1)], -1)
    D = lambda q: np.stack([4*q-3, 4-8*q, 4*q-1], -1)
    P = np.c_[points["r"], points["z"]][idx]; h = points["h"][idx]
    q = np.linspace(0, 1, 33); Y = np.einsum("qi,eid->eqd", N(q), E)
    _, kk = cKDTree(Y.reshape(-1, 2)).query(P, k=3); w = np.full(len(P), np.inf)
    for k in kk.T:                                       # a shared end belongs to two edges
        e, t = k // 33, q[k % 33]
        for _ in range(8):
            y, d = np.einsum("ni,nid->nd", N(t), E[e]), np.einsum("ni,nid->nd", D(t), E[e])
            t = np.clip(t + ((P - y) * d).sum(1) / (d ** 2).sum(1), 0.0, 1.0)
        w = np.minimum(w, np.hypot(*(P - np.einsum("ni,nid->nd", N(t), E[e])).T) / h)
    j = int(np.argmax(w))
    return {"rms": float(np.sqrt((w ** 2).mean())), "max": float(w[j]), "r": float(P[j, 0]), "z": float(P[j, 1]),
            "above_0.1": int((w > 0.1).sum()), "facets": len(w)}


def gas_neck(r, wider=1.1):
    """Index of the narrowest interior minimum of a gas body with a part ``wider`` times as wide on
    both sides of it, or None: a ripple on a round cap is not a neck."""
    r = np.asarray(r)
    left, right = np.maximum.accumulate(r), np.maximum.accumulate(r[::-1])[::-1]
    i = [k for k in range(3, len(r) - 3) if r[k] <= r[k-1] and r[k] < r[k+1]
         and min(left[k], right[k]) > wider * r[k]]
    return min(i, key=lambda k: r[k]) if i else None


def needle(x, r_min):
    """The closed end of a gas body (chain ``x``, z increasing, both ends on the axis) that has become a
    needle: the stretch at its top thinner than r_min / 2 is longer than r_min (a round end of radius r_min
    has 0.13 r_min of it). Returns the first node below it that is 2 r_min wide, or None."""
    r, z = np.asarray(x, float).T
    k = len(r) - 1
    while k > 0 and r[k] < 0.5 * r_min:
        k -= 1
    if z[-1] - z[k] <= r_min:
        return None
    while k > 0 and r[k] < 2 * r_min:
        k -= 1
    return k if k > 3 else None


class HandoverDriver(BurstingDriver):
    save_at = ()      # radii at which the whole state is stored once
    state_wall_s = math.inf   # a restart state at least this often, wall clock, and after each landed radius
    _state_wall, _state_landed = None, False

    def _state_due(self):
        now = time.time()
        if self._state_wall is None:
            self._state_wall = now
        if self._state_landed or now - self._state_wall >= self.state_wall_s:
            self._state_wall, self._state_landed = now, False
            return True
        return False

    def measure(self):
        m = super().measure()
        if self.pb.pocket_points is not None:
            self._measure_pocket(m)
        return m

    def _measure_pocket(self, m):
        """The pocket's neck, and its share in the refinement and step limits of the run."""
        pb, s = self.pb, self.s
        c = pb.pocket_chain()
        if axis_crossings([c], s.axis_tolerance, post=False)[1]:
            raise RuntimeError("the pocket's surface has crossed the axis")
        k = gas_neck(c.r)
        m["pocket"] = {"top": float(c.z[-1]), "neck_r": float(c.r[k]) if k else None,
                       "neck_z": float(c.z[k]) if k else None,
                       "neck_ur": float(c.ur[k]) if k else None, "nodes": len(c)}
        # one size field for both surfaces, as in the mesh generator: it holds the gap between them
        tmpl, o = pb.active_mesh_template(), m["chains"][-1]
        need = size_field([(o.r, o.z), (c.r, c.z)], pb.mesh_settings, h_floor=tmpl.h_floor).needed
        m["refine_measure"] = max(m["refine_measure"],
                                  float(np.max(element_lengths(o.r, o.z) / need[0])),
                                  float(np.max(element_lengths(c.r, c.z)
                                               / np.maximum(need[1], tmpl.pocket_floor))))
        ds = np.hypot(np.diff(c.r), np.diff(c.z)); du = np.hypot(np.diff(c.ur), np.diff(c.uz))
        m["S"] = max(m["S"], float(np.max(du / np.maximum(ds, 1e-300))))
        m["U"] = max(m["U"], float(np.max(np.hypot(c.ur, c.uz))))

    def _pocket_limit(self, m):
        p = m.get("pocket")
        if not (p and p["neck_r"]):
            return math.inf
        w = self.pb.phys.weber
        if self.pocket_step_sigma is not None:      # the tension the pocket really has; none: no capillary wave
            w = 1.0 / self.pocket_step_sigma if self.pocket_step_sigma > 0 else math.inf
        dt = self.s.capillary * math.sqrt(w * p["neck_r"] ** 3)
        return min(dt, 0.25 * self.s.courant * p["neck_r"] / -p["neck_ur"]) if p["neck_ur"] < 0 else dt

    pocket_step_sigma = None

    land = ()          # radii r_j to be met by a step and stored, rising
    land_tol = 1e-3
    _land_rows = ()

    def _step_size(self, m, t):
        dt = min(super()._step_size(m, t), self._pocket_limit(m))
        if self.land and len(self._land_rows) == 2:      # shorten the steps just before a wanted radius
            (t0, r0), (t1, r1) = self._land_rows
            if t1 > t0 and r1 > r0:
                need = (self.land[0] - r1) * (t1 - t0) / (r1 - r0)
                if 0 < need < 2 * dt:
                    dt = need if need <= dt else need / 2
        return dt

    def _maybe_snapshot(self, m, forced=None):
        before = self.state.snapshots
        super()._maybe_snapshot(m, forced)
        r = m.get("r_j", math.nan)
        if self.state.phase != "post" or not math.isfinite(r):
            return
        self._land_rows = (*self._land_rows, (m["time"], r))[-2:]
        if self.land and r >= self.land[0] * (1 - self.land_tol):
            x = self.land[0]; self.land = tuple(y for y in self.land if y > r * (1 + self.land_tol))
            self._state_landed = math.isfinite(self.state_wall_s)
            if self.state.snapshots == before:
                self._snapshot(m, "landed")
            self._event("landed", m, wanted=x, miss=r / x - 1, profile=self.state.snapshots - 1)

    def _event_step(self, m):
        return min(super()._event_step(m), self._pocket_limit(m), self._flow_limit(m))

    def _flow_limit(self, m):
        """The ordinary step limits at the flow ``m``, without the growth from the step before."""
        st = self.state; keep = st.dt_prev, st.ell_prev
        st.dt_prev, st.ell_prev = math.inf, math.nan
        try:
            return self._step_size(m, self._t())
        finally:
            st.dt_prev, st.ell_prev = keep

    def _restart_impulsive(self, m):
        """Every restart, inherited ones too, obeys the event step AND the ordinary limits."""
        super()._restart_impulsive(m)
        st, dt = self.state, self._flow_limit(m)
        if dt < st.dt_event:
            st.dt_event = st.dt_prev = dt
            self.pb.assign_initial_values_impulsive(dt); self.pb.timestepper.set_num_unsteady_steps_done(0)

    dt_project = 1e-10      # longest projection step

    def _project_dt(self, m):
        """Short against the flow, too. The limit is 1% of the step that follows, which is known only after
        the projection: a quarter of that is aimed at, and ``_projection_ratio`` checks what came out."""
        return min(self.dt_project, 0.0025 * min(self._event_dt(m), self._flow_limit(m)))

    def _projection_ratio(self, m, dt, step):
        """Projection length over the step that followed; above 1% the run says so and is not used."""
        if dt > 0.01 * step:
            self._event("projection-too-long", m, dt_projection=dt, dt_event=step)
        return dt / step

    def _local(self, zc, rc, ref=None):
        """Liquid in the local window and in one of 6 rc around the event (0, zc): momentum, energy, divergence and,
        against the velocity field ``ref`` (nodes, triangles, values), the rms change over the rms speed."""
        from velocity import divergence
        xy, tri, u = self.pb.p2_mesh()
        if ref is not None:         # on another mesh only if the projection was followed by a rebuild
            ref = ref[2] if np.array_equal(ref[1], tri) else femstate.Locator(*ref)(xy)
        wins = {"local": window, "cut": lambda r, z: np.exp(-((r ** 2 + (z - zc) ** 2) / (6 * rc) ** 2) ** 2)}
        out = {}
        for k, w in wins.items():
            b = budget_mesh(xy, tri, u, win=w, ref=ref)
            out[k] = {q: float(b[q]) for q in ("mass", "momentum_z", "kinetic_energy")}
            if ref is not None:
                out[k]["correction"] = float(b["rms_change"] / b["rms_speed"])
        for k, x in divergence(xy, tri, u, wins).items():
            out[k]["divergence"] = x
        return out, (xy, tri, u)

    def project(self, m, dt):
        """One implicit step of negligible length: the velocity becomes solenoidal and the pressure
        consistent, on the same mesh; its history is discarded by the
        caller. Returns (measurement, length)."""
        st, pb = self.state, self.pb
        for _ in range(3):
            pb.assign_initial_values_impulsive(dt); pb.timestepper.set_num_unsteady_steps_done(0)
            st.dt_event = st.dt_prev = dt; st.restart_bdf1 = True
            count = pb.remesh_count
            fail, _, info = self._advance(dt, m)
            subs = list(info.get("substeps") or [])
            # a first solve that does not converge is split by the driver; the parts together are the same negligible
            # length, and the callers check that length and the change of the velocity
            if fail is not None or not subs or abs(sum(subs) - dt) > 1e-3 * dt:
                raise RuntimeError(f"the projection failed: {fail}, {subs} for {dt}")
            if len(subs) > 1:
                self._event("projection-split", m, parts=subs)
            pb.accepted_dts.clear()
            if pb.remesh_count == count:
                break
            m = self.measure()          # the mesh was rebuilt after the solve: project once more, on the new mesh
        else:
            raise RuntimeError("the projection rebuilt the mesh three times")
        return self.measure(), sum(subs)

    save_necks = ()   # before closure: neck radii at which the state is stored; the last one stops

    def _cut_due(self, m):
        return None if self.save_necks or self.necks_done else super()._cut_due(m)

    necks_done = False
    post_floor = 0.0        # smallest element after the cut, in place of the parent's; the widths of its cuts do not move with it

    def _post_floor(self):
        return self.post_floor or super()._post_floor()

    recut_width = 1.0       # control: radius at which the tube is cut again, over the first cut's; nothing else changes

    thread_refused = -10     # step of the last refused cut of a thread

    def _thread(self, c):
        """The tube over the floor can stop closing and leave a gas thread on the axis: too thin for the mesh, kept open by
        the viscosity of its own gas, and for the parent's trigger a fresh cap that is not cut again. A stretch from its tip
        narrower than two elements (radius) and longer than four such radii is cut where the tube is as wide as the smallest
        resolved scale. The tip must be the lowest point: a jet, whose tip is above its base, is never taken for a thread."""
        thin = 2 * self._post_floor(); r, z = np.asarray(c.r), np.asarray(c.z); i = int(np.argmax(r >= thin))
        if self.state.phase != "post" or i < 3 or z[i] - z[0] < 4 * thin or z[:i + 1].min() < z[0] - 0.5 * thin:
            return None
        return ("floor", i - i % 2, float(r[1:i].max()), float(max(self._scale_floor(), 2 * thin)))

    def _recut_candidate(self, c, m):
        s, st = self.s, self.state
        found = self._recut_parent(c, m)
        if found is None and s.recut and s.r_cut is not None and st.recuts < s.max_recuts and st.step >= self.thread_refused + 10:
            found = self._thread(c)
        return found

    def _recut_parent(self, c, m):
        s = self.s
        if self.recut_width == 1.0 or s.r_cut is None:
            return super()._recut_candidate(c, m)
        # the parent's trigger and splice width are read from s.r_cut; its smallest resolved scale must not move with them
        self.s = replace(s, r_cut=self.recut_width * s.r_cut, post_scale_floor=s.post_scale_floor / self.recut_width)
        try:
            return super()._recut_candidate(c, m)
        finally:
            self.s = s

    def _neck_gas(self, m):
        """One row per step before closure: gas speed and pressure in the neck. Reads the solution, changes nothing."""
        r, z, row = m["r_n"], m["z_n"], {"step": self.state.step, "time": m["time"], "r_n": m["r_n"], "z_n": m["z_n"], "ur_n": m["ur_n"]}
        c = self.pb.get_cached_mesh_data("gas", nondimensional=True, tesselate_tri=False)
        x = np.asarray(c.get_coordinates()).T; near = (x[:, 0] < 30 * r) & (np.abs(x[:, 1] - z) < 30 * r); x = x[near]
        ur, uz, p = (np.asarray(c.get_data(q))[near] for q in ("velocity_x", "velocity_y", "pressure"))
        u = np.hypot(ur, uz); k = int(np.argmax(u)); ok = np.isfinite(p); ax = ok & (x[:, 0] < 1e-9)
        row.update(u_gas_max=float(u[k]), at_r=float(x[k, 0] / r), at_dz=float((x[k, 1] - z) / r))
        o = np.argsort(x[ax, 1]); s, q = (x[ax, 1][o] - z) / r, p[ax][o]
        row.update({f"p_{a}": float(np.interp(v, s, q)) for a, v in (("neck", 0), ("up5", 5), ("down5", -5), ("up25", 25), ("down25", -25))})
        row.update(p_max=float(q.max()), p_max_at=float(s[int(np.argmax(q))]))
        axis = x[:, 0] < 1e-9; o = np.argsort(x[axis, 1]); za, wa = x[axis, 1][o], uz[axis][o]; row["u_axis_neck"] = float(np.interp(z, za, wa))
        row.update({f"u_axis_{a}": float(np.interp(z + v * r, za, wa)) for a, v in (("up25", 25), ("down25", -25))})
        row.update(self._wall_balance(r, z, m["R_z"]))
        with open(self.out / "neckgas.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def _wall_balance(self, r, z, R_z):
        """The wall at the neck, where it is vertical: gas pressure less liquid pressure = tension less the normal viscous
        stress of the liquid, plus that of the gas. The velocity is continuous and both fluids are incompressible, so
        du_r/dr = -(u_r/r + du_z/dz) is the same on both sides and comes from the wall nodes. ``wall_misfit``: what does not add up."""
        c, ph = self.pb.surface_chain(), self.pb.phys
        rr, zz = np.asarray(c.r), np.asarray(c.z); k = (rr < 3 * r) & (np.abs(zz - z) < 0.75 * r)
        if k.sum() < 5:
            return {}
        d = zz[k] - z; ur = np.polyfit(d, np.asarray(c.ur)[k], 2)[-1]; dw = np.polyfit(d, np.asarray(c.uz)[k], 2)[-2]
        e = -(ur / r + dw); mu = float(ph.viscosity); out = {}
        for side in ("liquid", "gas"):
            q = self.pb.get_cached_mesh_data(side, nondimensional=True, tesselate_tri=False)
            x = np.asarray(q.get_coordinates()).T; p = np.asarray(q.get_data("pressure"))
            near = np.where(np.isfinite(p) & (x[:, 0] < 3 * r) & (np.abs(x[:, 1] - z) < 0.75 * r))[0]
            on = near[np.min(np.abs(x[near, None, 0] - rr[None, k]) + np.abs(x[near, None, 1] - zz[None, k]), axis=1) < 1e-6 * r]
            out[f"p_wall_{side}"] = float(np.polyval(np.polyfit(x[on, 1] - z, p[on], min(2, len(on) - 1)), 0.0)) if len(on) else math.nan
        out.update(wall_tension=float(ph.surface_tension) * (1 / r - (1 / R_z if math.isfinite(R_z) else 0.0)), wall_viscous_liquid=2 * mu * e,
                   wall_viscous_gas=2 * mu * self.pb.mu_ratio * e, wall_dur_dr=e)
        out["wall_misfit"] = (out["p_wall_gas"] - out["p_wall_liquid"]
                              - (out["wall_tension"] - out["wall_viscous_liquid"] + out["wall_viscous_gas"]))
        return out

    def _stop(self, m):
        stop = super()._stop(m)
        if self.save_necks and "gas" in getattr(self.pb, "domains", ()) and math.isfinite(m["r_n"]) and m["r_n"] < 8e-3:
            self._neck_gas(m)
        if stop is None and self.save_necks and m["r_n"] <= self.save_necks[0]:
            while self.save_necks and m["r_n"] <= self.save_necks[0]:
                femstate.save(self.pb, self.out / f"neck-r{self.save_necks[0]:.6f}.npz", m["time"])
                self._event("neck-saved", m, r_target=self.save_necks[0], r_n=m["r_n"], z_n=m["z_n"],
                            ur_n=m["ur_n"], uz_n=m["uz_n"])
                self.save_necks = self.save_necks[1:]
            if not self.save_necks:
                self.necks_done = True
                return {"reason": "neck-reached", "r_n": m["r_n"]}
        return stop

    def _recut(self, m):
        """The gas tube over the cavity's floor closes again after the break: its narrow end becomes
        liquid at rest under a contained cap (``femstate.floor_cut``); then the velocity is
        projected and the history restarts. The narrow base of a jet is never cut: that would remove liquid."""
        st, pb = self.state, self.pb
        what, index, radius, width = m["recut"]
        try:
            if what != "floor":
                raise ValueError("the narrow bottom is the base of a jet")
            c = m["chains"][-1]
            plan = femstate.floor_cut(np.c_[c.r, c.z], index, width)
        except ValueError as exc:
            st.recut_ref = min(st.recut_ref, radius); st.recuts_refused += 1; self.thread_refused = st.step
            self._event("recut-refused", m, why=str(exc), what=what, radius=radius, width=width)
            return dict(m, recut=None)
        before = {k: m[k] for k in self._BUDGETS}; b0 = pb.budgets()
        where = plan["z_splice"], plan["r_splice"]; l0, _ = self._local(*where)
        pb.active_mesh_template().pending_chains = [[], [tuple(map(float, q)) for q in plan["chain"]]]
        pb.force_remesh(interpolator=self._located_interpolator())
        self._after_rebuild(m, "recut")
        moved = pb.budgets()
        stilled = pb.still_cut(plan["gone"], plan["cap_length"],
                               *((np.c_[c.r, c.z], np.c_[c.ur, c.uz]) if self.cut_extend else ()))
        still = pb.budgets(); l1, u1 = self._local(*where)
        st.recuts += 1; st.recut_volume += plan["gas_removed"]
        st.recut_ref = math.inf
        fresh = self.measure()
        st.recut_ref = self._cap_scale(fresh, plan["r_splice"])
        after, dt = self.project(fresh, self._project_dt(fresh)); l2, _ = self._local(*where, ref=u1)
        self._restart_impulsive(after)
        after["recut"] = None; ratio = self._projection_ratio(after, dt, st.dt_event)
        self._event("recut", m, recuts=st.recuts, what=what, radius=radius, width=width, r_splice=plan["r_splice"],
                    z_splice=plan["z_splice"], z_upper_tip=plan["z_tip"], volume_added=plan["gas_removed"],
                    volume_transfer_error=after["volume"] - before["volume"] - plan["gas_removed"],
                    stilled_nodes=stilled, budgets=[b0, moved, still, pb.budgets()], local=[l0, l1, l2], dt_projection=dt, projection_over_step=ratio,
                    dt_event=st.dt_event, before=before, after={k: after[k] for k in before})
        return after

    cut_extend = False       # control: liquid that replaces gas moves with the old surface
    r_pocket_cut = 1.0e-4    # a neck of the trapped pocket below this radius is a break

    def _handle_events(self, m, rounds=4):
        m = super()._handle_events(m, rounds)
        p = m.get("pocket")
        if p and p["neck_r"] and p["neck_r"] < self.r_pocket_cut:
            return self._break_pocket(m)
        if p:
            c = self.pb.pocket_chain(); k = needle(np.c_[c.r, c.z], self.r_pocket_cut)
            if k is not None:
                return self._break_pocket(m, k)
        return m

    _break_refusal = None

    def _break_pocket(self, m, tip=None):
        """The trapped pocket has necked, or (``tip``) its top has closed to a needle: keep the larger part,
        ended by a cap inside the old gas; the rest becomes liquid that moves with the old surface. Every
        volume, momentum and energy is recorded before, after the filling and after the projection."""
        from interface import revolved
        pb, c = self.pb, self.pb.pocket_chain()
        x = np.c_[c.r, c.z]
        what, k = ("neck", gas_neck(x[:, 0])) if tip is None else ("needle", tip)
        v = revolved(*x[:k+1].T), revolved(*x[k:].T)
        side = 1 if v[0] >= v[1] else -1
        if tip is None and side > 0:      # cut the kept thread back to where it is not about to close too
            while k > 3 and x[k, 0] < 2 * self.r_pocket_cut:
                k -= 1
        try:
            if side > 0:
                new, gas_removed = femstate.closed_end(x, k)
            else:                              # the upper part is kept: the same, upside down
                new, gas_removed = femstate.closed_end(x[::-1] * [1, -1], len(x) - 1 - k)
                new = new[::-1] * [1, -1]
        except ValueError as exc:
            if self._break_refusal != str(exc):
                self._break_refusal = str(exc); self._event("pocket-break-refused", m, why=str(exc), what=what)
            return m
        b0 = pb.budgets(); where = float(x[k, 1]), float(x[k, 0]); l0, _ = self._local(*where)
        before = {q: m[q] for q in self._BUDGETS}; vol = pb.pocket_volume()
        self.save_state("prebreak")
        pb.active_mesh_template().pending_pocket = [tuple(map(float, p)) for p in new]
        base = self._located_interpolator()

        class Located(base):
            def __init__(self, old, new):
                super().__init__(old, new)
                self.bulk_locate_boundaries |= {"pocket"}

        drift = pb.pocket_drift
        pb.force_remesh(interpolator=Located)
        self._after_rebuild(m, "pocket-break")
        pb.pocket_drift = drift
        filled = pb.fill_velocity(x, np.c_[c.ur, c.uz], new)
        raw = pb.budgets(); l1, u1 = self._local(*where); fresh = self.measure()
        after, dt = self.project(fresh, self._project_dt(fresh)); l2, _ = self._local(*where, ref=u1)
        self._restart_impulsive(after); ratio = self._projection_ratio(after, dt, self.state.dt_event)
        self._event("pocket-break", m, what=what, neck_r=float(x[k, 0]), neck_z=float(x[k, 1]),
                    parts=list(map(float, v)), gas_removed=float(gas_removed), filled_nodes=filled, dt_projection=dt, projection_over_step=ratio,
                    budgets=[b0, raw, pb.budgets()], local=[l0, l1, l2],
                    volume_transfer_error=after["volume"] - before["volume"] - gas_removed, volume_before=vol, volume_after=pb.pocket_volume(),
                    base_before=[m["r_j"], m["z_b"], m["Q_j"]],
                    base_after=[after["r_j"], after["z_b"], after["Q_j"]],
                    before=before, after={q: after[q] for q in self._BUDGETS})
        return after

    def _write_row(self, m, dt, wall, step=None):
        super()._write_row(m, dt, wall, step)
        while self.save_at and m["r_j"] >= self.save_at[0]:
            femstate.save(self.pb, self.out / f"state-r{self.save_at[0]:.5f}.npz", m["time"])
            self.save_at = [x for x in self.save_at if x > m["r_j"]]
        if "pocket" in m and self.state.step % 10 == 0:
            with (self.out / "pocket.jsonl").open("a") as f:
                f.write(json.dumps({"t": m["time"], **m["pocket"], "drift": self.pb.pocket_drift}) + "\n")


def last_refused(events, step):
    """Step of the last refused cut up to ``step`` in the run that wrote the state: the wait of ten steps survives a restart."""
    rows = [json.loads(l) for l in events.read_text().splitlines()] if events.exists() else []
    return max([r["step"] for r in rows if r.get("event") == "recut-refused" and r["step"] <= step], default=-10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dump"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pocket", choices=("full", "cup", "none"), default="full")
    p.add_argument("--h-scale", type=float, default=1.0)
    p.add_argument("--dt-scale", type=float, default=1.0)
    p.add_argument("--pocket-floor", type=float, default=0.0,
                   help="smallest element on the closed pocket's surface (0: a fifth of the cut, 3e-5 from 1.5e-4 on); for a pocket with a sharp rim")
    p.add_argument("--post-floor", type=float, default=0.0,
                   help="smallest element after the cut (0: the larger of cut/18 and a quarter of that scale); for a tip sharper than the cut")
    p.add_argument("--dt-project", type=float, default=1e-10)
    p.add_argument("--r-j-end", type=float, default=0.03)
    p.add_argument("--max-wall-s", type=float, default=14400)
    p.add_argument("--before", default="", help="start before closure and stop at the neck radii given")
    p.add_argument("--cut", type=float, default=0.0,
                   help="DUMP is a saved state before closure: break its neck at this radius and follow the jet")
    p.add_argument("--cut-gap", type=float, default=1.0, help="control: distance of the cap tips, neck radii")
    p.add_argument("--cut-power", type=int, choices=(2, 4), default=2, help="control: profile of the caps")
    p.add_argument("--cut-extend", action="store_true", help="control: the new liquid moves with the old neck")
    p.add_argument("--cut-thread", action="store_true",
                   help="with --cut and --pocket none: DUMP has a gas thread without a neck; cut it where its wall is this wide")
    p.add_argument("--recut-width", type=float, default=1.0,
                   help="control: radius at which the tube is cut again, over the first cut's")
    p.add_argument("--growth", type=float, default=0.0, help="largest ratio of successive steps; default 1.2, after a cut 1.5")
    p.add_argument("--dt-first", type=float, default=1.0, help="control: factor on the first step after a cut")
    p.add_argument("--r-pocket-cut", type=float, default=1e-4)
    p.add_argument("--stop-after-start", action="store_true")
    p.add_argument("--fem-state", action="store_true", help="DUMP is a saved finite-element state")
    p.add_argument("--save-at", default="", help="comma-separated radii at which to store the state")
    p.add_argument("--gas", type=float, default=0.0,
                   help="0: passive; otherwise mesh the gas, this factor times density 1e-3 and viscosity 0.02")
    p.add_argument("--gas-density", type=float, default=1.0, help="further factor on the density of the meshed gas")
    p.add_argument("--gas-viscosity", type=float, default=1.0, help="further factor on the viscosity of the meshed gas")
    p.add_argument("--oh", type=float, default=0.03, help="Ohnesorge number of the liquid from this start on; the gas is unchanged")
    p.add_argument("--pocket-empty", action="store_true", help="no gas: the trapped pocket stays at the outside pressure, its volume free")
    p.add_argument("--sigma", type=float, default=1.0, help="surface tension of both surfaces from this start on, over that of the units")
    p.add_argument("--sigma-step", type=float, default=1.0, help="control: step limit at least as tight as at this surface tension")
    p.add_argument("--state-wall-s", type=float, default=math.inf, help="write a restart state at least this often (wall clock) and after each --land radius")
    p.add_argument("--pocket-step-sigma", type=float, default=None, help="tension in the capillary step limit at the pocket's neck; default: at least that of the units")
    p.add_argument("--land", default="", help="comma-separated radii r_j to be met by a step and stored")
    p.add_argument("--t-end", type=float, default=0.8, help="the run stops at this time")
    p.add_argument("--max-steps", type=int, default=400000, help="the run stops after this many steps")
    p.add_argument("--trim-length", type=float, default=10.0,
                   help="a stretch of the jet thinner than a quarter of its base and longer than this many base radii is cut off")
    p.add_argument("--resume", type=Path, help="continue a run from this saved state (.dump, its .json beside it); "
                   "every other argument as in the run that wrote it, except where to stop, what to store, "
                   "--dt-scale, --trim-length and --pocket-step-sigma")
    a = p.parse_args()
    if a.resume:
        meta = json.loads(a.resume.with_suffix(".json").read_text())
        then = json.loads((a.resume.resolve().parents[1] / "transfer.json").read_text())["args"]
        free = {"out", "r_j_end", "max_wall_s", "resume", "dt_scale", "save_at", "trim_length", "t_end", "land", "state_wall_s", "pocket_step_sigma", "max_steps"}
        # an argument the older run did not have yet had its default there
        other = {k: (then.get(k), str(v)) for k, v in vars(a).items() if k not in free and then.get(k, str(p.get_default(k))) != str(v)}
        if other:
            raise SystemExit(f"refused: not the arguments of the run that wrote the state: {other}")
        # an argument this version does not have (tags twofluid-tension-v4 and -v5) must have been off
        gone = {k: v for k, v in then.items() if k not in vars(a) and v not in ("", "None", "False", "0", "0.0")}
        if gone:
            raise SystemExit(f"refused: the run that wrote the state used {gone}, which this version does not have; use its tag")
        if meta["phase"] != "post":
            raise SystemExit("refused: only a jet can be resumed")
    out = a.out.resolve(); out.mkdir(parents=True)
    t0 = time.time()
    S = femstate.FemState(a.dump) if a.fem_state else BasiliskState(a.dump)
    if a.cut:
        S.extend = a.cut_extend
    if a.cut_thread and (not a.cut or a.pocket != "none" or a.cut_gap != 1.0 or a.cut_power != 2 or a.before):
        raise SystemExit("--cut-thread needs --cut and --pocket none, and takes no --before, --cut-gap or --cut-power")
    cut = (S.cut_thread(a.cut) if a.cut_thread else S.cut(a.cut, a.cut_gap, a.cut_power)) if a.cut else None
    main_pts, _, _ = S.curve(S.main)
    pocket = None
    necks = sorted((float(x) for x in a.before.split(",") if x), reverse=True)
    rec = {"dump": S.path, "t": S.t, "args": {k: str(v) for k, v in vars(a).items()},
           "cut": cut, "crumbs": getattr(S, "crumbs", []), "liquid_volume_cells": S.liquid_volume_cells}
    if necks and (a.pocket != "none" or S.pockets):
        raise SystemExit("a start before closure has one surface: use --pocket none")
    if a.pocket != "none":
        c = S.pockets[0]
        pocket, delta, vol = S.curve(c, c["volume_cells"])
        rec["pocket"] = {"volume_cells": c["volume_cells"], "volume_curve": vol, "offset_cells": delta / c["h"]}
        if a.pocket == "cup":
            pocket = cup_only(pocket)
    if a.pocket_empty and a.gas > 0:
        raise SystemExit("an empty pocket is for runs without gas")
    n = 18.0 / a.h_scale
    smallest = necks[-1] if necks else a.cut
    h_floor = (min(1.4e-5, smallest / 18) if smallest else 1.4e-5) * a.h_scale
    args = base.build_parser().parse_args([
        "x.json", "--out", str(out), "--t-end", str(a.t_end), "--t-post-end", "1.0", "--r-j-end", str(a.r_j_end),
        "--r-cut", str(smallest or 5e-4), "--h-floor", str(h_floor), "--elements-per-scale", str(n),
        "--h-interface", str(0.012 * a.h_scale), "--h-far", str(0.3 * a.h_scale), "--h-max", str(0.8 * a.h_scale),
        "--elements-per-gap", str(3 / a.h_scale),
        "--pocket-corner", "join", "--recut", "--post-pits", "--post-scale", "local",
        "--post-scale-floor", "0.25" if a.cut else "0.125", "--courant", str(0.4 * a.dt_scale), "--capillary", str(0.25 * a.dt_scale),
        "--scale-rate", str(0.04 * a.dt_scale), "--post-rate", str(0.01 * a.dt_scale),
        "--trim-length", str(a.trim_length), "--max-steps", str(a.max_steps), "--max-wall-s", str(a.max_wall_s)])
    res, drv = base.settings(args)
    if a.dt_scale != 1:
        drv = replace(drv, **{k: getattr(drv, k) * a.dt_scale
                              for k in ("dt0", "dt_max", "dt_cut", "event_courant")})
    # 0.2: the surface beyond r_near. A finer mesh is finer everywhere: sizes also grow half as fast, and
    # start to grow at the same distance.
    drv = replace(drv, growth=a.growth or (1.5 if a.cut else 1.2), fold_narrow_join=True)
    res = replace(res, far_growth=0.2 * a.h_scale * res.far_growth, grading=a.h_scale * res.grading,
                  surface_grading=a.h_scale * res.surface_grading, buffer_elements=res.buffer_elements / a.h_scale)
    if a.gas > 0:
        # the gas viscosity is given over the liquid's at Oh 0.03: another liquid viscosity does not change the gas
        pb = TwoPhaseProblem(Physics(ohnesorge=a.oh, sigma=a.sigma, sigma_step=a.sigma_step), mesh=res, main=main_pts, pocket=pocket,
                             rho_ratio=1e-3 * a.gas * a.gas_density,
                             mu_ratio=0.02 * a.gas * a.gas_viscosity * (0.03 / a.oh))
        fields = (S.velocity("liquid"), S.velocity("gas"))
    else:
        pb = HybridProblem(Physics(ohnesorge=a.oh, sigma=a.sigma, sigma_step=a.sigma_step), mesh=res, main=main_pts, pocket=pocket)
        pb.pocket_empty = a.pocket_empty
        fields = (S.velocity("liquid"),)
    pb.before = bool(necks)
    # five elements per cut radius at least on the pocket's cap; unchanged for cuts of 1.5e-4 and wider
    pb.pocket_floor = a.pocket_floor or (a.cut / 5 if 0 < a.cut < 1.5e-4 else 3e-5) * a.h_scale
    pb.set_output_directory(str(out))
    with pb:
        pb.initialise()
        pb.active_mesh_template().control_fraction = 0.3
        pb.set_time_offset(S.t)
        if pocket is not None:
            pb.hold_pocket_volume()
            rec["pocket"]["volume_mesh"] = pb.pocket_volume()
        rec["liquid_volume_mesh"] = float(pb.observables()["volume"])
        d = HandoverDriver(pb, drv, out)
        d.r_pocket_cut, d.cut_extend, d.dt_project, d.recut_width, d.post_floor = a.r_pocket_cut, a.cut_extend, a.dt_project, a.recut_width, a.post_floor
        d.state_wall_s, d.pocket_step_sigma = a.state_wall_s, a.pocket_step_sigma
        d.land = tuple(sorted(float(x) for x in a.land.split(",") if x))
        d.save_at = sorted(float(x) for x in a.save_at.split(",") if x)
        st = d.state
        d.save_necks = necks
        if a.resume:
            from pyoomph.output.states import copy_state_file
            local = out / "restart" / a.resume.name; local.parent.mkdir()
            copy_state_file(str(a.resume.resolve()), str(local))
            tmpl = pb.active_mesh_template(); tmpl.control_fraction = 1.0; tmpl.pinched = True
            pb.load_state(str(local)); d.restore(meta)
            d.thread_refused = last_refused(a.resume.resolve().parents[1] / "events.jsonl", st.step)
            m = d.measure()
            rec["resumed"] = {"state": str(a.resume.resolve()), "step": st.step, "t": m["time"], "r_j": m["r_j"], "z_b": m["z_b"],
                              "Q_j": m["Q_j"], "ndof": int(pb.ndof()), "pocket_volume": pb.pocket_volume() if pocket is not None else None}
            (out / "transfer.json").write_text(json.dumps(rec, indent=1, default=float))
            print(json.dumps(rec, indent=1, default=float), flush=True)
            r = d.run()
            (out / "summary.json").write_text(json.dumps(r, indent=1, default=float))
            print(json.dumps(r["stop"], default=float))
            return 0 if r["stop"]["reason"] in DECLARED_STOPS else 1
        if not necks:
            st.phase, st.t_cut, st.up_born = "post", S.t, cut is None
        st.cut_offset, st.cut_internal = pb.time_offset, pb.internal_time()
        d._apply_floor()
        # this first mesh only gives the driver its sizes and is thrown away: a node of it may miss a sharp
        # rim of the source by up to one element. The mesh the run starts on is held to the source's own limit.
        limit = getattr(S, "outside_limit", None)
        if limit is not None:
            S.outside_limit = max(limit, 1.0)
        pb.set_velocity(*fields)
        if limit is not None:
            S.outside_limit = limit; rec["first_mesh_miss"] = S.largest_miss; S.largest_miss = None
        # one rebuild on the driver's own size field, then the velocity again from the source
        m = d.measure(); d._follow_floor(m["bottom_radius"])
        tmpl = pb.active_mesh_template()      # through the source's own points, not the first mesh's
        tmpl.pending_chains = [[], [tuple(map(float, p)) for p in main_pts]]
        if pocket is not None:
            tmpl.pending_pocket = [tuple(map(float, p)) for p in pocket]
        pb.force_remesh()
        # the coarse outer surface makes the meshed volume wrong by about 1e-5: level it, far from the jet
        target = S.liquid_volume_cells + (cut["gas_removed"] if cut else 0.0) + (sum(c["volume_cells"] for c in S.pockets) if pocket is None else 0.0)
        rec["liquid_volume_target"] = target
        for _ in range(2):
            err = float(pb.observables()["volume"]) - target
            if abs(err) < 2e-6:
                break
            ramp = np.clip((main_pts[:, 0] - 0.3) / 0.4, 0, 1); ramp = ramp ** 2 * (3 - 2 * ramp)
            main_pts[:, 1] -= err / (math.pi * (100.0 - 0.25)) * ramp
            rec["levelled"] = rec.get("levelled", 0.0) - err / (math.pi * (100.0 - 0.25))
            tmpl = pb.active_mesh_template()
            tmpl.pending_chains = [[], [tuple(map(float, p)) for p in main_pts]]
            if pocket is not None:
                tmpl.pending_pocket = [tuple(map(float, p)) for p in pocket]
            pb.force_remesh()
        S.stilled = []
        pb.set_velocity(*fields)
        if pocket is not None:
            pb.hold_pocket_volume(); pb.pocket_drift = 0.0
        xy, tri, u0 = pb.p2_mesh()
        m0 = d.measure()
        keys = ("r_n", "z_n", "ur_n", "uz_n") if necks else ("r_j", "z_b", "Q_j")
        rec["start_unprojected"] = {k: m0[k] for k in keys}
        wins = {"local": window}
        if cut:      # the break's own surroundings
            wins["cut"] = lambda r, z: np.exp(-((r ** 2 + (z - cut["z_n"]) ** 2) / (6 * cut["r_n"]) ** 2) ** 2)
        if not necks and not cut:
            wins["column"] = column(m0["r_j"], m0["z_b"])
        rec["budget_source"] = {k: (S.budget(w) if S.d is None else budget_cells(S.d, win=w))
                                for k, w in wins.items()}
        rec["budget_transferred"] = {k: budget_mesh(xy, tri, u0, win=w) for k, w in wins.items()}
        pb.active_mesh_template().control_fraction = 1.0
        # volumes of the mesh the run starts on
        rec["liquid_volume_mesh"] = float(pb.observables()["volume"])
        if pocket is not None:
            rec["pocket"]["volume_mesh"] = pb.pocket_volume()
        rec["budgets"] = [pb.budgets()]
        gas0 = {g: pb.p2_mesh(g) for g in getattr(pb, "domains", ())[1:]}
        # the projection: one implicit step of negligible length, then its history is discarded
        m, rec["dt_projected"] = d.project(m0, min(a.dt_first, 1.0) * d._project_dt(m0) if cut else a.dt_project)
        xy1, tri1, u1 = pb.p2_mesh()
        rec["budget_projected"] = {k: budget_mesh(xy1, tri1, u1, win=w, ref=u0) for k, w in wins.items()}
        if len(xy1) != len(xy) or not np.array_equal(tri, tri1):
            raise RuntimeError("the projection changed the mesh")
        rec["budgets"].append(pb.budgets())
        rec["gas_correction"] = {g: budget_mesh(*pb.p2_mesh(g), win=window, ref=q[2]) for g, q in gas0.items()}
        if cut:
            rec["gas_correction_cut"] = {g: budget_mesh(*pb.p2_mesh(g), win=wins["cut"], ref=q[2]) for g, q in gas0.items()}
        from velocity import divergence
        rec["divergence"] = {"before": divergence(xy, tri, u0, wins), "after": divergence(xy1, tri1, u1, wins)}
        rec["moved"] = float(np.abs(xy1 - xy).max())
        pb.set_current_time(0.0, dimensional=False)
        dt1 = 1e-8 * a.dt_scale
        if cut:      # the caps' own limits, from the projected flow
            m = d.measure(); dt1 = min(dt1, d._event_dt(m), d._flow_limit(m)) * min(a.dt_first, 1.0)
            st.entrapped, st.bubble_volume = not a.cut_thread, cut["pocket_volume"]     # a thread leaves no pocket
        pb.assign_initial_values_impulsive(dt1); pb.timestepper.set_num_unsteady_steps_done(0)
        st.dt_event = st.dt_prev = dt1; st.restart_bdf1 = True; pb.accepted_dts.clear()
        rec["projection_over_step"] = rec["dt_projected"] / dt1
        if cut and rec["projection_over_step"] > 0.01:
            raise RuntimeError(f"the projection took {rec['projection_over_step']:.2%} of the first step")
        m = d.measure()
        if cut:      # as after a cut of the parent driver: a fresh cap is not cut again at once
            st.recut_ref = d._cap_scale(m, cut["r_cap_up"]); m = d.measure()
            rec["cut"]["stilled_nodes"] = S.stilled
        rec["largest_miss"] = getattr(S, "largest_miss", None)
        if S.d is not None:
            rec["surface"] = {"outer": surface_error(pb.surface_chain(), S.points, S.main["idx"])}
            if pocket is not None and a.pocket == "full":
                rec["surface"]["pocket"] = surface_error(pb.pocket_chain(), S.points, S.pockets[0]["idx"])
        rec["start"] = {k: m[k] for k in keys}
        if not necks and not cut:
            rec["start"]["We_j"] = m["Q_j"] ** 2 / math.pi ** 2 / m["r_j"] ** 3
        rec["dt_first"] = dt1
        P = xy[tri[:, :3]]; c, e = P.mean(1), P[:, 1:] - P[:, :1]
        size = np.sqrt(0.5 * np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0])); far = np.hypot(c[:, 0], c[:, 1] + 1.55)
        rec["mesh_sizes"] = {f"{lo:g}-{hi:g}": [int(q.sum()), float(np.exp(np.log(size[q]).mean())) if q.any() else None]
                             for lo, hi in zip((0, .01, .03, .1, .3, 1, 3), (.01, .03, .1, .3, 1, 3, 99)) for q in [(far >= lo) & (far < hi)]}
        rec["mesh"] = {"elements": len(tri), "nodes": len(xy), "surface_elements": m["elements"], "ndof": int(pb.ndof())}
        rec["wall_s_start"] = time.time() - t0
        (out / "transfer.json").write_text(json.dumps(rec, indent=1, default=float))
        print(json.dumps(rec, indent=1, default=float), flush=True)
        if a.stop_after_start:
            return 0
        r = d.run()
    (out / "summary.json").write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps(r["stop"], default=float))
    return 0 if r["stop"]["reason"] in DECLARED_STOPS | {"neck-reached"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
