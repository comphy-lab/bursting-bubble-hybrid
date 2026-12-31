"""Time stepping, resolution control, the cut at bubble entrapment and the observables.

:class:`BurstingDriver` subclasses :class:`gravity_collapse.driver.CollapseDriver`. Inherited
unchanged: the step with rollback, rescue and precision retry (``_advance``), the time rebase, the
records (``_event``, ``_write_row``, ``_snapshot``, ``_field_snapshot``, ``save_state``,
``restore``), and the post-cut events on the main free surface: the joining of closing gas folds,
the opening of thin sheets, jet trimming and the closing of pits at the jet tip. Replaced here:
``measure``, ``_cut``, ``_stop``, ``_maybe_remesh`` and ``run``.

Chains. The free surface is one chain from its end on the axis to the outer wall. The inherited
event code expects the library's pair ``[lower, upper]`` after the cut; here ``upper`` is the
main free surface and ``lower`` is empty, because the entrapped bubble is removed at the cut.

Phases. ``pre``: from the start until the neck above the cavity bottom is cut. ``post``: after the
cut, or, when the cavity bottom reverses into a jet without entrapping a bubble, from the moment
the tip stands ``free_jet_rise`` above the jet base (a ``jet-without-entrapment`` event; no cut is
made, and the time since that moment is recorded as ``tau``).

Resolution. The element size on the free surface is the field of :mod:`bursting_fem.resolution`,
computed from the shape at every measurement. The mesh is rebuilt when an element is longer than
``refine_ratio`` times the needed size, when the free surface holds ``coarsen_count`` times the
elements the target field asks for, or when elements are distorted (pyoomph's criteria). After the
cut no size is required below ``post_scale_floor r_cut / elements_per_scale``: the declared
regularisation scale of the post-pinch flow.

Step. The smallest of ``dt_max``; ``courant`` times the smallest ``h/|u|`` over the free-surface
nodes (``h`` the local element length) before the cut; ``courant/S`` with ``S`` the largest strain
rate along the free surface (both phases); the capillary limit ``capillary sqrt(ell^3)``; the
limit on the relative decrease of the local scale per step (``scale_rate``); ``growth`` times the
previous step; and after a rebuild ``post_remesh_ratio`` times the previous step. ``ell`` is the
smallest local scale of the size field before the cut and the library's post-cut scale after.

The cut (:mod:`bursting_fem.cut`). The neck is the narrowest interior minimum of ``r`` along the
chain; it counts when it lies below ``cut_z_max``, closes, is traversed upwards and has gas on its
axis side. The gas below it is a small pocket that collapses with it. The cut is made

* when the neck is narrower than ``cut_landing r_cut`` (trigger ``neck``), with the cut radius
  ``r_cut``; or
* when the walls of the pocket below the neck touch (a closing gas fold of the free surface
  between the cavity bottom and the neck, narrower than ``fold_stop`` element lengths) while the
  neck is narrower than ``fold_cut_factor r_cut`` (trigger ``fold``), with the effective cut
  radius ``max(r_cut, fold_cut_margin r_n)``: the pocket has then closed by itself, off the axis,
  before its neck reached the cut radius.

The chain below the first node above the neck that is at least the cut radius wide is deleted and
replaced by one cap on the axis; everything below, the pocket and the neck, is removed: the rebuilt
mesh has no free surface there, the region becomes liquid, and every mesh node inside it or on the
axis through it starts at rest (the library's rule for merged gas pockets). The history then
restarts impulsively with a BDF1 step, as in the library. The record ``cut_diagnostics.json``
holds the trigger, the nominal and the effective cut radius, the pocket's volume, area, height and
largest radius, the volume of gas turned into liquid, the kinetic energy before and after the
stilling, and the global budgets on both sides. The liquid volume grows by the removed gas volume
and the surface energy falls by the deleted area less the cap's: both are budget terms of the cut,
not errors. A closing gas fold that no cut removes stops the run (``self-contact-approach``).

Observables (``collapse.txt``, one row per step). The library's columns keep their meaning,
with ``z_tip``, ``uz_tip`` the height and speed of the free surface on the axis in both phases
(the cavity bottom, then the jet tip). The jet base is the lowest point of the free surface within
``r_search`` of the axis (``r_j``, ``z_b``), the definition of the Basilisk reference; ``Q_j`` is
the volume flux ``2 pi int_0^{r_j} u_z r dr`` through the horizontal disc at the base and
``V_j = Q_j/(pi r_j^2)``, so that the Letter's ``q_j = Q_j/(pi r_j)`` and
``We_j = Q_j^2/(pi^2 r_j^3)`` follow from the row. Added columns: ``q_l`` (``int_0^{r_j} u_z dr``),
the largest curvature of the free surface below ``z = curvature_z_max`` and its position
(``kappa_max``, ``r_kappa``, ``z_kappa``), the smallest element length and the number of
free-surface elements (``h_min``, ``elements``), the two rebuild measures (``refine_measure``,
``count_measure``) and the time integral of the viscous dissipation (``dissipated``).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import numpy as np

from gravity_collapse.driver import (CollapseDriver, DriverSettings, DriverState, axis_crossings,
                                     post_cut_scales)
from gravity_collapse.geometry import (find_neck, gauss_disc_points, jet_base,
                                       tip_curvature_radius)
from gravity_collapse.selfcontact import axis_fold, fold_gap
from gravity_collapse.timebase import position_resolution, smallest_resolved_step

from .cut import plan_upper_cut, revolved_area, revolved_volume
from .problem import empty_chain
from .resolution import curvatures, element_count, element_lengths, size_field

# the declared stops of this driver; anything else is a failure
DECLARED_STOPS = frozenset({"end-time", "post-cut-end", "pinch-off-approach",
                            "self-contact-approach", "jet-neck-approach", "precision-limit",
                            "wall-time", "max-steps"})


@dataclass(frozen=True)
class BurstingSettings(DriverSettings):
    t_end: float = 0.8
    t_post_end: float = 0.02
    dt0: float = 1e-5
    dt_max: float = 2e-3
    r_cut: float | None = 5e-4
    snapshot_dt: float = 0.01
    snapshot_dt_post: float = 2e-4
    state_dt: float = 0.05
    # the jet base is the lowest point of the free surface within this radius of the axis
    r_search: float = 1.2
    # rebuild when the free surface holds this many times the elements the target field asks for
    coarsen_count: float = 1.6
    # a neck is cut only below this height and while it closes
    cut_z_max: float = -0.3
    # the cut triggered by the pocket below the neck closing on itself: only while the neck is
    # narrower than fold_cut_factor r_cut, with the cut radius max(r_cut, fold_cut_margin r_n)
    fold_cut_factor: float = 4.0
    fold_cut_margin: float = 1.3
    # without entrapment: the post phase starts once the tip stands this far above the jet base
    free_jet_rise: float = 0.1
    # the largest curvature is recorded for the free surface below this height
    curvature_z_max: float = -0.05
    # after the cut, also write a profile whenever r_j changes by this many decades
    snapshot_rj_decades: float = 0.04
    # rebuild when an element has shrunk to this fraction of its volume at the last rebuild (the
    # smallest ratio of the current to the reference Jacobian at the integration points), or
    # when a step needed more than max_substeps solves
    min_volume_ratio: float = 0.35
    max_substeps: int = 4
    # pyoomph may halve a rejected step down to this fraction of it before the driver restores the
    # state, rebuilds the mesh and retries (the library: 1e-4)
    retry_floor: float = 0.02

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.min_volume_ratio < 1:
            raise ValueError("min_volume_ratio must lie in [0, 1)")
        if not self.fold_cut_margin > 1:
            raise ValueError("fold_cut_margin must exceed 1")
        for name in ("r_search", "coarsen_count", "free_jet_rise", "snapshot_rj_decades",
                     "fold_cut_factor"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")


@dataclass
class BurstingState(DriverState):
    dissipated: float = 0.0  # time integral of the viscous dissipation
    dissipation_prev: float = math.nan
    last_snapshot_rj: float = math.nan
    entrapped: bool = False  # a bubble was cut off and removed
    bubble_volume: float = 0.0


class BurstingDriver(CollapseDriver):
    COLUMNS = CollapseDriver.COLUMNS + ("q_l", "kappa_max", "r_kappa", "z_kappa", "h_min",
                                        "elements", "refine_measure", "count_measure",
                                        "dissipated", "volume_ratio_min")

    def __init__(self, problem, settings: BurstingSettings, out):
        super().__init__(problem, settings, out)
        self.state = BurstingState()
        self._apply_floor()

    # ------------------------------------------------------------------ resolution

    def _post_floor(self) -> float:
        """The smallest element size required after the cut."""
        s = self.s
        return max(s.h_floor, self._scale_floor() / s.elements_per_scale)

    def _apply_floor(self) -> None:
        tmpl = self.pb.active_mesh_template()
        tmpl.h_floor = self._post_floor() if self.state.phase == "post" else self.s.h_floor

    def restore(self, meta: dict):
        super().restore(meta)
        st = self.state
        for k in ("dissipated", "dissipation_prev", "last_snapshot_rj", "entrapped",
                  "bubble_volume"):
            if k in meta and meta[k] is not None:
                setattr(st, k, meta[k])
        self._apply_floor()

    def _set_focus(self, size: float, m: dict):
        """The inherited event code asks for a focus size before its rebuilds. The size field is
        computed from the chain being meshed, which already resolves the caps and the jet, so no
        focus is set."""
        self.pb.active_mesh_template().focus = None

    def _maybe_remesh(self, m: dict) -> bool:
        s, st = self.s, self.state
        if st.step - st.last_remesh_step < s.min_steps_between_remesh:
            return False
        if m["refine_measure"] > s.refine_ratio:
            why = "refine"
        elif m["count_measure"] > s.coarsen_count:
            why = "coarsen"
        else:
            return False
        self.pb.force_remesh()
        self._after_rebuild(m, "resolution")
        st.last_remesh_step = st.step
        after = self.measure()
        self._event("remesh", m, why=why, refine_measure=m["refine_measure"],
                    count_measure=m["count_measure"], refine_after=after["refine_measure"],
                    count_after=after["count_measure"], elements_after=after["elements"])
        return True

    def _quality_rebuild(self, m: dict, substeps: int = 0) -> bool:
        """Rebuild a distorted mesh: pyoomph's criteria (an element expanded, shrunk or of
        degraded quality), an element compressed below ``min_volume_ratio``, or a step that needed
        more than ``max_substeps`` solves. Records a ``remesh-distortion`` event."""
        s, st, pb = self.s, self.state, self.pb
        why = pb.needs_remesh()
        if why is None and m["volume_ratio_min"] < s.min_volume_ratio:
            why = "element volume ratio %.3f" % m["volume_ratio_min"]
        if why is None and substeps > s.max_substeps:
            why = "%d solves in one step" % substeps
        if why is None:
            return False
        pb.force_remesh()
        self._event("remesh-distortion", m, why=why)
        self._after_rebuild(m, "distortion")
        st.last_remesh_step = st.step
        return True

    # ------------------------------------------------------------------ measurement

    def _line_flux(self, r_j: float, z_b: float) -> float:
        """``int_0^{r_j} u_z dr`` at the height of the jet base."""
        if not (r_j > 0 and math.isfinite(r_j)):
            return math.nan
        x, w = np.polynomial.legendre.leggauss(16)
        rr = 0.5 * r_j * (x + 1.0)
        _, uz, found = self.pb.velocity_at([(r, z_b) for r in rr])
        if not found or not np.all(np.isfinite(uz)):
            return math.nan
        return float(np.sum(0.5 * r_j * w * uz))

    def measure(self) -> dict:
        s, st, pb = self.s, self.state, self.pb
        res = pb.mesh_settings
        chains = pb.chains()
        c = chains[-1]
        nan = math.nan
        m: dict = {"time": self._t(), "z_disk": nan, "tau": self._tau(),
                   "internal_time": pb.internal_time(), "time_offset": pb.time_offset}
        obs = pb.observables()
        for k in ("r_n", "z_n", "ur_n", "uz_n", "R_z", "z_n_fit", "r_j", "z_b", "Q_j", "V_j",
                  "q_l", "z_tip", "uz_tip", "r_jd", "z_bd", "Q_jd", "V_jd", "z_tipd", "uz_tipd",
                  "R_tip", "R_tipd", "z_tipd_ballistic"):
            m[k] = nan
        m["neck_index"] = -1
        m["up_index"], m["down_index"] = -1, -1
        m["up_born"], m["down_born"] = False, False

        # the size field and the two rebuild measures
        floor = pb.active_mesh_template().h_floor
        field = size_field([(c.r, c.z)], res, h_floor=floor)
        h_act = element_lengths(c.r, c.z)
        m["refine_measure"] = float(np.max(h_act / field.needed[0]))
        m["elements"] = (len(c) - 1) // 2
        m["count_measure"] = m["elements"] / max(element_count(c.r, c.z, field.target[0]), 1.0)
        i_min = int(np.argmin(field.required[0]))
        m["h_focus"] = float(field.required[0][i_min])
        m["h_near"] = float(h_act[i_min])
        m["h_min"] = float(np.min(h_act))
        scale_geom = float(np.clip(field.scale_min, s.elements_per_scale * (floor or s.h_floor),
                                   1.0))

        # the largest curvature of the cavity (the focusing capillary wave)
        k1, k2 = curvatures(c.r, c.z, True, False)
        kap = np.where(c.z < s.curvature_z_max, np.maximum(k1, k2), 0.0)
        ik = int(np.argmax(kap))
        m["kappa_max"], m["r_kappa"], m["z_kappa"] = float(kap[ik]), float(c.r[ik]), float(c.z[ik])

        # the free surface on the axis and the jet base, in both phases
        ref = s.r_cut if s.r_cut is not None else s.h_floor
        up = jet_base(c, r_search=s.r_search, rise_tol=s.rise_tol_factor * ref, upward=True)
        m.update(z_tip=up.z_tip, uz_tip=up.uz_tip)
        m["up_born"], m["up_index"] = up.jet_born, up.index
        m["rise"] = up.z_tip - up.z_b
        if up.jet_born:
            q, v = self._flux(up.r_j, up.z_b)
            m.update(r_j=up.r_j, z_b=up.z_b, Q_j=q, V_j=v, q_l=self._line_flux(up.r_j, up.z_b))

        if st.phase == "pre":
            neck = find_neck(c)
            if neck is not None:
                m.update(r_n=neck.r_n, z_n=neck.z_n, ur_n=neck.ur_n, uz_n=neck.uz_n, R_z=neck.R_z,
                         z_n_fit=neck.z_fit, neck_index=neck.index)
            ell = ell_rate = scale_geom
            m["rate_key"] = "pre"
        else:
            m["R_tip"] = tip_curvature_radius(c)
            scale_floor = self._scale_floor()
            tip_floor = max(s.elements_per_scale * s.h_floor, scale_floor)
            ell, ell_rate = post_cut_scales((m["r_j"],), (m["R_tip"],), ref=ref,
                                            tip_floor=tip_floor, scale_floor=scale_floor)
            m["rate_key"] = (f"post:{'u' if math.isfinite(m['r_j']) else '-'}-:"
                             f"{st.merges + st.openings}")
        m["ell"], m["ell_rate"] = ell, ell_rate
        radius = max(s.focus_factor * ell, 4 * m["h_focus"])
        if st.phase == "post" and math.isfinite(m["r_j"]):
            radius = max(radius, s.focus_factor * m["r_j"])
        m["focus_radius"] = radius

        # speeds, strain rate and the Courant time of the free surface
        speed = np.hypot(c.ur, c.uz)
        seg = np.hypot(np.diff(c.r), np.diff(c.z))
        du = np.hypot(np.diff(c.ur), np.diff(c.uz))
        near = c.r[1:] <= s.r_search
        m["S"] = float(np.max(du[near] / np.maximum(seg[near], 1e-300))) if near.any() else 0.0
        m["U"] = max(1.0, float(np.max(speed)))
        with np.errstate(divide="ignore"):
            m["t_courant"] = float(np.min(h_act / np.maximum(speed, 1e-300)))

        m["fold_score"], m["fold_gap"], m["fold_r"], m["fold_z"] = math.inf, nan, nan, nan
        m["fold"] = None
        m["pit_score"], m["tip_folds"] = math.inf, {}
        if st.phase == "post":
            f = fold_gap(c.r, c.z, r_max=radius)
            if f.score < m["fold_score"]:
                m["fold_score"], m["fold_gap"], m["fold_r"], m["fold_z"] = f.score, f.gap, f.r, f.z
                m["fold"] = (len(chains) - 1, f.i, f.j)
        else:
            # before the cut: a closing gas fold of the cavity bottom (the chain from the axis up
            # to cut_z_max). A fold across liquid, the film of the bursting cap, is not one.
            above = np.flatnonzero(c.z >= s.cut_z_max)
            K = int(above[0]) if len(above) else len(c)
            f = fold_gap(c.r[:K], c.z[:K], r_max=s.r_search) if K >= 5 else None
            if f is not None and f.score < s.fold_stop:
                _, _, in_liquid = pb.velocity_at([(f.r, f.z)])
                if not in_liquid:
                    m["fold_score"], m["fold_gap"], m["fold_r"], m["fold_z"] = (f.score, f.gap,
                                                                                 f.r, f.z)
                    m["fold"] = (0, f.i, f.j)
            f = axis_fold(c.r, c.z, r_max=radius, stop=s.fold_stop, upward=True)
            m["tip_folds"]["upward"] = f
            m["pit_score"] = f.score
        # the guard against a free surface across the axis; the chain starts on the axis
        m["axis_margin"], m["axis_crossing"] = axis_crossings([empty_chain(), c], s.axis_tolerance,
                                                              post=True)
        m["z_extent"] = float(np.max(np.abs(c.z)))
        m.update(obs)
        for k in ("gas_power", "gas_force_z", "gas_power_next"):
            m.setdefault(k, 0.0)
        m["edge_power"] = 0.0
        m["surface_energy"] = pb.phys.surface_tension * obs["area"]
        m["remesh_count"] = pb.remesh_count
        # the most compressed element: current over reference Jacobian at the integration points
        m["volume_ratio_min"] = float(pb.guess_jacobian())
        m["chains"] = chains if st.phase == "post" else [c]
        m["dissipated"] = st.dissipated
        return m

    def _precision_speed(self, m: dict) -> float:
        """The speed whose displacement over a step the node coordinates must resolve: the largest
        free-surface speed (the library uses a speed of its own)."""
        return max(float(m.get("U", 1.0)), 1.0)

    def _maybe_snapshot(self, m: dict, forced: str | None = None):
        s, st = self.s, self.state
        before = st.snapshots
        super()._maybe_snapshot(m, forced)
        r_j = m.get("r_j", math.nan)
        if st.snapshots == before and st.phase == "post" and math.isfinite(r_j) and r_j > 0:
            last = st.last_snapshot_rj
            if not math.isfinite(last) or abs(math.log10(r_j / last)) >= s.snapshot_rj_decades:
                self._snapshot(m, "jet-radius")
        if st.snapshots != before and math.isfinite(r_j) and r_j > 0:
            st.last_snapshot_rj = r_j

    # ------------------------------------------------------------------ the cut

    def _cut_due(self, m: dict) -> str | None:
        """Why the neck of ``m`` is to be cut now (``"neck"`` or ``"fold"``, module docstring), or
        None. The neck must lie below ``cut_z_max``, be closing, be traversed upwards along the
        chain and have gas on its axis side."""
        s = self.s
        if s.r_cut is None or not math.isfinite(m["r_n"]) or m.get("axis_crossing"):
            return None
        if not (m["z_n"] < s.cut_z_max and m["ur_n"] < 0):
            return None
        c, i = m["chains"][-1], m["neck_index"]
        if not (2 <= i < len(c) - 2 and c.z[i + 2] > c.z[i - 2]):
            return None
        if m["r_n"] < s.cut_landing * s.r_cut:
            trigger = "neck"
        elif (m.get("fold") is not None and max(m["fold"][1:]) < i
              and m["r_n"] < s.fold_cut_factor * s.r_cut):
            trigger = "fold"
        else:
            return None
        _, _, in_liquid = self.pb.velocity_at([(0.25 * m["r_n"], m["z_n"])])
        return None if in_liquid else trigger

    def _cut(self, m: dict, trigger: str = "neck") -> dict:
        s, st, pb = self.s, self.state, self.pb
        before = {k: m[k] for k in self._BUDGETS}
        self.save_state("precut")
        self._snapshot(m, "precut")
        c = m["chains"][-1]
        r_eff = s.r_cut if trigger == "neck" else max(s.r_cut, s.fold_cut_margin * m["r_n"])
        h_cut = max(self._post_floor(), min(m["h_focus"], r_eff / s.elements_per_scale))
        try:
            plan = plan_upper_cut(c.r, c.z, m["neck_index"], r_eff, spacing=h_cut)
        except ValueError as exc:
            self._event("cut-deferred", m, error=str(exc), trigger=trigger)
            return m
        tmpl = pb.active_mesh_template()
        tmpl.pending_cut = plan
        st.phase = "post"
        self._apply_floor()
        pb.force_remesh(interpolator=self._located_interpolator())
        self._after_rebuild(m, "cut")
        ke_transfer = pb.observables()["kinetic_energy"]
        # the gas below the cap is now liquid: it held no mass and no momentum and starts at rest
        stilled = pb.still_region(plan.loop, (plan.bubble["z_bottom"], plan.z_upper_tip), tol=1e-9)
        ke_stilled = pb.observables()["kinetic_energy"]
        st.dt_event = self._event_dt(m)
        pb.assign_initial_values_impulsive(st.dt_event)
        pb.timestepper.set_num_unsteady_steps_done(0)
        info = pb.rebase_time()
        st.rebases += 1
        self._event("time-rebase", m, dt=st.dt_event, rebases=st.rebases, at="cut", **info)
        st.t_cut = self._t()
        st.cut_offset, st.cut_internal = pb.time_offset, pb.internal_time()
        st.restart_bdf1 = True
        st.dt_prev = st.dt_event
        st.last_remesh_step = st.step
        st.ell_prev = math.nan
        st.entrapped = True
        st.bubble_volume = plan.bubble["volume"]
        after = self.measure()
        sigma = pb.phys.surface_tension
        rec = {"trigger": trigger, "r_cut": s.r_cut, "r_cut_effective": r_eff,
               "scale_floor": self._scale_floor(), "h_floor_post": self._post_floor(),
               "time_at_cut": m["time"], "r_n_at_cut": m["r_n"], "z_n_at_cut": m["z_n"],
               "z_n_fit_at_cut": m["z_n_fit"], "ur_n_at_cut": m["ur_n"], "R_z_at_cut": m["R_z"],
               "z_bottom_at_cut": m["z_tip"], "uz_bottom_at_cut": m["uz_tip"],
               "fold_score_at_cut": m["fold_score"] if math.isfinite(m["fold_score"]) else None,
               "fold_r": m["fold_r"] if math.isfinite(m["fold_r"]) else None,
               "fold_z": m["fold_z"] if math.isfinite(m["fold_z"]) else None,
               "z_upper_tip": plan.z_upper_tip, "r_splice": plan.r_splice,
               "z_splice": plan.z_splice, "cap_height": plan.cap_height,
               "removed_nodes": plan.removed_nodes,
               "gas_volume_removed": plan.gas_volume_removed,
               "area_removed": plan.area_removed, "cap_area": plan.cap_area,
               "bubble_model": pb.phys.bubble, "bubble": plan.bubble,
               "stilled_nodes": stilled, "kinetic_energy_transferred": ke_transfer,
               "kinetic_energy_stilled": ke_stilled,
               "before": before, "after": {k: after[k] for k in before},
               "volume_transfer_error": after["volume"] - before["volume"]
                                        - plan.gas_volume_removed,
               "surface_energy_transfer_error": after["surface_energy"] - before["surface_energy"]
                                                + sigma * (plan.area_removed - plan.cap_area)}
        (self.out / "cut_diagnostics.json").write_text(json.dumps(rec, indent=1, default=float))
        self._event("cut", m, **{k: v for k, v in rec.items() if k not in ("before", "after")})
        self._snapshot(after, "postcut")
        self.save_state("postcut")
        return after

    def _free_jet(self, m: dict) -> dict:
        """Start the post phase without a cut: the cavity bottom has reversed into a jet without
        entrapping a bubble."""
        st, pb = self.state, self.pb
        self.save_state("prejet")
        st.phase = "post"
        pb.active_mesh_template().pinched = True
        self._apply_floor()
        st.t_cut = self._t()
        st.cut_offset, st.cut_internal = pb.time_offset, pb.internal_time()
        st.ell_prev = math.nan
        self._event("jet-without-entrapment", m, rise=m["rise"], z_tip=m["z_tip"],
                    uz_tip=m["uz_tip"])
        return self.measure()

    # ------------------------------------------------------------------ stops

    def _stop(self, m: dict) -> dict | None:
        s, st = self.s, self.state
        crossing = m.get("axis_crossing")
        if crossing:
            worst = crossing[0]
            edges = sum(1 for d in crossing if d.get("edge"))
            rec = {"reason": "axis-crossing", "nodes": len(crossing) - edges, "edges": edges,
                   "worst": worst, "axis_tolerance": s.axis_tolerance}
            if m.get("pit_refused"):
                rec["pit_refused"] = m["pit_refused"]
            return rec
        if st.phase == "pre":
            r_n = m["r_n"]
            if (s.r_cut is None and math.isfinite(r_n) and r_n < s.neck_stop
                    and m["z_n"] < s.cut_z_max):
                return {"reason": "pinch-off-approach", "r_n": r_n}
            if m["fold_score"] < s.fold_stop and self._cut_due(m) is None:
                # a closing gas fold of the cavity bottom that no cut removes
                return {"reason": "self-contact-approach", "fold_score": m["fold_score"],
                        "fold_gap": m["fold_gap"], "fold_r": m["fold_r"], "fold_z": m["fold_z"],
                        "r_n": r_n if math.isfinite(r_n) else None}
            return None
        tau = self._tau()
        if tau >= s.t_post_end:
            return {"reason": "post-cut-end", "t_after_cut": tau}
        if m["fold_score"] < s.fold_stop:
            rec = {"reason": "self-contact-approach", "fold_score": m["fold_score"],
                   "fold_gap": m["fold_gap"], "fold_r": m["fold_r"], "fold_z": m["fold_z"]}
            if m.get("fold_refused"):
                rec["fold_refused"] = m["fold_refused"]
            return rec
        if s.tip_trim:
            refused = m.get("trim_refused")
            if refused:
                return {"reason": "jet-neck-approach", "jet": refused["jet"],
                        "r_neck": refused["r_neck"], "r_head": refused["r_head"],
                        "trim_refused": refused["why"]}
            return None
        jn = self._jet_neck(m)
        if jn is not None and jn[0] < self._neck_stop_limit(jn[1]):
            return {"reason": "jet-neck-approach", "jet": jn[2], "r_neck": jn[0], "r_head": jn[1]}
        return None

    # ------------------------------------------------------------------ main loop

    def _step_size(self, m: dict, t: float) -> float:
        s, st = self.s, self.state
        dt = min(s.dt_max, s.t_end - t, s.courant / max(m["S"], 1e-12))
        if st.phase == "pre":
            dt = min(dt, s.courant * m["t_courant"])
        dt = min(dt, s.capillary * math.sqrt(self.pb.phys.weber * m["ell"] ** 3))
        dt = self._rate_limited(dt, t, m)
        return min(dt, s.growth * st.dt_prev) if st.dt_prev is not None else min(dt, s.dt0)

    def run(self) -> dict:
        s, st, pb = self.s, self.state, self.pb
        wall_start = time.time()
        m = self.measure()
        st.dissipation_prev = m["dissipation"]
        self._write_row(m, 0.0, 0.0)
        self._maybe_snapshot(m, "start")
        stop = {"reason": "end-time"}
        while True:
            t = self._t()
            if s.t_end - t <= 1e-12:
                break
            if st.step >= s.max_steps:
                stop = {"reason": "max-steps"}
                break
            if s.max_wall_s is not None and time.time() - wall_start > s.max_wall_s:
                stop = {"reason": "wall-time"}
                break
            trigger = self._cut_due(m) if st.phase == "pre" else None
            if trigger is not None:
                m = self._cut(m, trigger)
                if st.phase == "pre" and m["r_n"] < 0.2 * s.r_cut:
                    stop = {"reason": "cut-impossible", "r_n": m["r_n"]}
                    break
            elif (st.phase == "pre" and m["up_born"] and m["rise"] > s.free_jet_rise
                  and m["uz_tip"] > 0):
                m = self._free_jet(m)
            m = self._handle_events(m)
            geometry_stop = self._stop(m)
            if geometry_stop is not None:
                stop = geometry_stop
                break
            if not st.restart_bdf1 and self._quality_rebuild(m):
                # a state may be continued from a distorted mesh (a restart, an event)
                m = self.measure()
                m["dissipated"] = st.dissipated
            dt = self._event_step(m) if st.restart_bdf1 else self._step_size(m, t)
            rebuilt = pb.remesh_count != st.remesh_count_seen
            if rebuilt:
                st.remesh_count_seen = pb.remesh_count
                if not st.restart_bdf1 and st.dt_prev is not None:
                    # the guess and the BDF2 history after a rebuild are the transferred ones
                    dt = min(dt, s.post_remesh_ratio * st.dt_prev)
            precision_stop = self._precision_stop(dt, m)
            if precision_stop is not None:
                stop = precision_stop
                break
            if dt < s.dt_min:
                stop = {"reason": "dt-floor", "dt": dt}
                break
            self._maybe_rebase(dt, m)
            st.ell_prev, st.t_prev, st.rate_key = m["ell_rate"], t, m["rate_key"]
            wall0 = time.time()
            failure, m, info = self._advance(dt, m)
            if failure is not None:
                stop = failure
                break
            st.restart_bdf1 = False
            subs = info["substeps"]
            st.step += max(1, len(subs))
            dt = pb.internal_time() - info["t_int"]
            st.span_prev = dt
            if len(subs) > 1:
                st.dt_prev = min(dt, max(max(subs), s.cascade_restart * dt))
            else:
                last = float(pb.time_pt().dt(0))
                st.dt_prev = last if 0 < last <= dt else dt
            pb.accepted_dts.clear()
            m = self.measure()
            # the dissipated energy, by the trapezoidal rule over the step
            if math.isfinite(st.dissipation_prev):
                st.dissipated += 0.5 * dt * (st.dissipation_prev + m["dissipation"])
            st.dissipation_prev = m["dissipation"]
            m["dissipated"] = st.dissipated
            self._write_row(m, dt, time.time() - wall0,
                            {"substeps": len(subs), "precision_ratio": info["precision_ratio"]})
            if st.phase == "pre" and math.isfinite(m["r_n"]) and not st.neck_seen:
                st.neck_seen = True
                self._event("neck", m)
            if st.phase == "post" and m.get("up_born") and not st.up_born:
                st.up_born = True
                self._event("upward-jet-born", m, z_tip=m["z_tip"], uz_tip=m["uz_tip"])
            m = self._handle_events(m)
            geometry_stop = self._stop(m)
            if geometry_stop is not None:
                stop = geometry_stop
                break
            self._maybe_snapshot(m)
            if self._maybe_remesh(m) or self._quality_rebuild(m, len(subs)):
                m = self.measure()
            m["dissipated"] = st.dissipated
            st.dissipation_prev = m["dissipation"]
            if self._t() - st.last_state_t >= s.state_dt:
                self.save_state()
        self._event("stop", m, **stop)
        self._snapshot(m, "stop")
        self.save_state("final")
        return {"stop": stop, "steps": st.step, "remesh_count": pb.remesh_count,
                "t_cut": st.t_cut, "phase": st.phase, "snapshots": st.snapshots,
                "entrapped": st.entrapped, "bubble_volume": st.bubble_volume,
                "fold_merges": st.merges, "merged_gas_volume": st.merged_gas,
                "tip_trims": st.trims, "trimmed_volume": st.trimmed_volume,
                "tip_pits": st.pits, "pit_volume": st.pit_volume,
                "sheet_openings": st.openings, "opened_volume": st.opened_volume,
                "time_rebases": st.rebases, "time_offset": pb.time_offset,
                "rescues": st.rescues, "dissipated": st.dissipated,
                "wall_s": time.time() - wall_start}


__all__ = ["BurstingDriver", "BurstingSettings", "BurstingState", "DECLARED_STOPS",
           "position_resolution", "smallest_resolved_step", "gauss_disc_points"]
