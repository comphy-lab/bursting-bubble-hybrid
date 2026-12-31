"""Passive-gas continuation of a transferred Basilisk state: the bursting-bubble solver
(``bursting_fem``, imported unchanged) plus a trapped pocket of constant volume.

The pocket is a second closed free surface, boundary ``pocket``, with its own kinematic condition
and surface tension. Its gas has a uniform pressure, the Lagrange multiplier of its volume, written
with V = -int (r n_r)/2 dA (n out of the liquid), which vanishes on the axis and needs no origin.
"""
from __future__ import annotations

import math

import numpy as np
from pyoomph.equations.ALE import HyperelasticSmoothedMesh
from pyoomph.equations.generic import (AxisymmetryBC, DirichletBC, GlobalLagrangeMultiplier,
                                       IntegralObservables, RemeshingOptions, RemeshWhen,
                                       WeakContribution)
from pyoomph.equations.navier_stokes import NavierStokesEquations, NavierStokesFreeSurface
from pyoomph.expressions import dot, double_dot, grad, testfunction, transpose, var
from pyoomph.meshes.zeta import AssignZetaCoordinatesByEulerianCoordinate

from bursting_fem.mesh import BurstingMesh
from bursting_fem.problem import BurstingProblem, FreeSurfaceMeetsAxis
from bursting_fem.resolution import decimate, size_classes, size_field
from gravity_collapse.chart import ProjectedArclengthChart
from gravity_collapse.geometry import Chain
from gravity_collapse.meshguard import (NodalState, boundary_mask, element_nodes, folded_elements,
                                        straightening_shifts)
from gravity_collapse.problem import TIME_OFFSET
from gravity_collapse.selfcontact import InterfaceSelfIntersection, check_simple
from singular_geometry.twofluid_newton import shift_positions


def mirrored(chain):
    """The closed loop of an axis-to-axis chain and its image across the axis: points on the axis
    are then inside it."""
    c = np.asarray(chain, float)
    return np.r_[c, c[-2:0:-1] * [-1.0, 1.0]]


class GivenShape:
    def __init__(self, points):
        self.points = np.asarray(points, float)

    def polyline(self, r_max):
        r, z = self.points.T.copy()
        r[-1] = r_max
        return r, z


class HybridMesh(BurstingMesh):
    """:class:`BurstingMesh` with an optional closed pocket on the axis."""

    pocket = None            # initial control points, axis to axis, bottom first
    pending_pocket = None    # replacement chain for the next rebuild
    pocket_floor = 3e-5      # smallest element on the pocket
    gas_roof = None          # height of the open top: mesh the gas too (twophase.py)

    def _pocket_chain(self):
        segs = self.get_boundary_coordinates(self.domain_name + "/pocket",
                                             start_near_point=(0.0, -1000.0), nondimensional=True)
        if len(segs) != 1:
            raise RuntimeError(f"the pocket has {len(segs)} segments; expected one")
        c = [(float(x), float(y)) for x, y in segs[0]]
        return c[::-1] if c[0][1] > c[-1][1] else c

    control_fraction = 1.0   # spacing of the spline's control points over the element size

    def _decimated(self, r, z, target):
        keep = decimate(r, z, target * self.control_fraction)
        try:
            check_simple([list(zip(map(float, r[keep]), map(float, z[keep])))])
        except InterfaceSelfIntersection:
            keep = np.arange(len(r))
            self.undecimated_rebuilds += 1
            check_simple([list(zip(map(float, r), map(float, z)))])
        return keep

    def define_geometry(self):
        s = self.settings
        focus = self.focus if self.is_remeshing() else None
        self.mesh_mode = "tris"
        for k, v in (("General.NumThreads", 1), ("Mesh.MeshSizeMax", s.h_max),
                     ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.MeshSizeFromPoints", 0),
                     ("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.Algorithm", 6)):
            self.set_gmsh_parameter(k, v)
        self.default_resolution = s.h_max
        if self.is_first_time():
            r, z = self.shape.polyline(self.Rc)
            chain = list(zip(map(float, r), map(float, z)))
        elif self.pending_chains is not None:
            chain = [tuple(p) for p in self.pending_chains[-1]]
            self.pending_chains = None
        elif self.pending_cut is not None:
            chain = list(self.pending_cut.upper)
            self.pending_cut = None
            self.pinched = True
        else:
            chain = self._current_chain()
        r = np.array([p[0] for p in chain], float); z = np.array([p[1] for p in chain], float)
        r[0], r[-1] = 0.0, self.Rc
        lists, extra = [(r, z)], [self._extra(r, focus)]
        has_pocket = self.pocket is not None
        if has_pocket:
            if self.pending_pocket is not None:
                pc = self.pending_pocket; self.pending_pocket = None
            elif self.is_first_time():
                pc = self.pocket
            else:
                pc = self._pocket_chain()
            pr = np.array([p[0] for p in pc], float); pz = np.array([p[1] for p in pc], float)
            pr[0] = pr[-1] = 0.0
            lists.append((pr, pz)); extra.append(self._extra(pr, focus))
        field = size_field(lists, s, h_floor=self.h_floor, extra=extra)
        chains, sizes = [], []
        for k, (a, b) in enumerate(lists):
            t = field.target[k] if k == 0 else np.maximum(field.target[k], self.pocket_floor)
            keep = self._decimated(a, b, t)
            chains.append(list(zip(map(float, a[keep]), map(float, b[keep]))))
            sizes.append(t[keep])
        self.last_sizes = {"h_min": float(sizes[0].min()), "h_max": float(sizes[0].max()),
                           "points": len(sizes[0]), "undecimated": False}
        pts = [[self.point(x, y) for x, y in c] for c in chains]
        self.spline(pts[0], name="interface")
        p_bottom_axis = self.point(0.0, -self.H); p_bottom_wall = self.point(self.Rc, -self.H)
        self.line(pts[0][-1], p_bottom_wall, name="wall")
        self.line(p_bottom_wall, p_bottom_axis, name="bottom")
        names = ["interface", "wall", "bottom", "axis"]
        if has_pocket:
            self.spline(pts[1], name="pocket"); names.append("pocket")
            self.line(p_bottom_axis, pts[1][0], name="axis")
            self.line(pts[1][-1], pts[0][0], name="axis")
        else:
            self.line(p_bottom_axis, pts[0][0], name="axis")
        self.plane_surface(*names, name=self.domain_name)
        if self.gas_roof is not None:
            top_axis, top_wall = self.point(0.0, self.gas_roof), self.point(self.Rc, self.gas_roof)
            self.line(pts[0][0], top_axis, name="gas_axis")
            self.line(top_axis, top_wall, name="roof")
            self.line(top_wall, pts[0][-1], name="gas_side")
            self.plane_surface("interface", "gas_axis", "roof", "gas_side", name="gas")
            if has_pocket:
                self.line(pts[1][0], pts[1][-1], name="pocket_axis")
                self.plane_surface("pocket", "pocket_axis", name="pocketgas")
        h = np.concatenate(sizes); allp = sum(pts, [])
        self.set_gmsh_parameter("Mesh.MeshSizeMin", 0.5 * float(h.min()))
        fields = []
        for size, idx in size_classes(h, s.class_ratio):
            d = self.add_mesh_size_field("Distance", PointsList=[allp[int(i)] for i in idx])
            fields.append(self.add_mesh_size_field(
                "MathEval", F=f"min({s.h_max!r}, {size!r} + {s.grading!r}*F{d})"))
        self.set_mesh_size_background_field(self.add_mesh_size_field("Min", FieldsList=fields))


class HybridProblem(BurstingProblem):
    pocket_floor = 3e-5
    before = False    # the state is taken before the cavity has closed
    pocket_empty = False   # without gas: the pocket keeps the pressure outside (zero) and its volume is free, not held

    def __init__(self, physics, *, mesh, main, pocket=None):
        super().__init__(physics, mesh=mesh, shape=GivenShape(main))
        self.pocket_points = pocket
        self._pocket_volume = None
        self.pocket_drift = 0.0

    def define_problem(self):
        ph = self.phys
        self.set_coordinate_system("axisymmetric")
        self.mesh_template = HybridMesh(ph.domain_radius, ph.domain_depth, self.initial_shape,
                                        self.mesh_settings)
        self.mesh_template.pocket = self.pocket_points
        self.mesh_template.pocket_floor = self.pocket_floor
        self.mesh_template.pinched = not self.before
        self.add_mesh(self.mesh_template)
        self._time_offset = self.define_global_parameter(**{TIME_OFFSET: 0.0})
        u = var("velocity")
        eqs = NavierStokesEquations(mass_density=1, dynamic_viscosity=ph.viscosity)
        eqs += HyperelasticSmoothedMesh()
        eqs += RemeshWhen(RemeshingOptions(active=False))
        eqs += AxisymmetryBC() @ "axis"
        eqs += DirichletBC(velocity_x=0, mesh_x=True) @ "wall"
        eqs += DirichletBC(velocity_x=0, velocity_y=0, mesh_x=True, mesh_y=True) @ "bottom"
        eqs += AssignZetaCoordinatesByEulerianCoordinate("y") @ "axis"
        eqs += AssignZetaCoordinatesByEulerianCoordinate("y") @ "wall"
        eqs += AssignZetaCoordinatesByEulerianCoordinate("x") @ "bottom"
        self.interface_chart = ProjectedArclengthChart(start_near_point=(0.0, -1000.0))
        eqs += self.interface_chart @ "interface"
        strain = (grad(u) + transpose(grad(u))) / 2
        eqs += IntegralObservables(volume=1, kinetic_energy=dot(u, u) / 2,
                                   momentum_z=var("velocity_y"),
                                   dissipation=2 * ph.viscosity * double_dot(strain, strain))
        surf = NavierStokesFreeSurface(surface_tension=ph.surface_tension)
        surf += IntegralObservables(area=1)
        surf += FreeSurfaceMeetsAxis() @ "axis"
        eqs += surf @ "interface"
        if self.pocket_points is not None:
            self._pocket_volume = self.define_global_parameter(_pocket_volume=0.0)
            self.add_equations(GlobalLagrangeMultiplier(pocket_pressure=0 if self.pocket_empty else self._pocket_volume)
                               @ "globals")
            p_gas = var("pocket_pressure", domain="globals")
            half = var("coordinate_x") * var("normal_x") / 2   # -dV of the gas
            pk = NavierStokesFreeSurface(surface_tension=ph.surface_tension,
                                         additional_normal_traction=p_gas)
            # held: the volume equals its target; empty: the pressure times the surface's area is zero
            pk += WeakContribution(p_gas if self.pocket_empty else half, testfunction("pocket_pressure", domain="globals"))
            pk += IntegralObservables(pocket_area=1, pocket_gas=-half)
            pk += FreeSurfaceMeetsAxis() @ "axis"
            pk += ProjectedArclengthChart(start_near_point=(0.0, -1000.0))
            eqs += pk @ "pocket"
        self.add_equations(eqs @ "liquid")

    # --- the pocket

    def pocket_volume(self) -> float:
        return float(self.get_mesh("liquid/pocket").evaluate_observable("pocket_gas"))

    def hold_pocket_volume(self) -> float:
        """Make the present volume of the meshed pocket the volume to hold; returns the change.
        A rebuild changes the discrete volume slightly: that must not become a source of flow."""
        v = self.pocket_volume()
        old = float(self._pocket_volume.value)
        self._pocket_volume.value = v
        return v - old if old else 0.0

    def actions_after_remeshing(self):
        super().actions_after_remeshing()
        if self.pocket_points is not None and self._rebuilding:
            self.pocket_drift += self.hold_pocket_volume()

    def pocket_chain(self) -> Chain:
        cache = self.get_cached_mesh_data("liquid/pocket", nondimensional=True, tesselate_tri=False)
        xy = cache.get_coordinates()
        segs, _ = cache.get_interface_line_segments()
        s = list(segs[0]); ur, uz = cache.get_data("velocity_x"), cache.get_data("velocity_y")
        c = Chain(xy[0, s], xy[1, s], ur[s], uz[s])
        return c.reversed() if c.z[0] > c.z[-1] else c

    # --- rollback: the pocket pressure is a global unknown with its own history

    def _global_data(self):
        if self._pocket_volume is None:
            return []
        ode = self.get_ode("globals").get_element()
        _, inds = ode._ode_elem_to_numpy()
        return [ode.internal_data_pt(i) for _, i in sorted(inds.items())]

    def _global_state(self):
        return [[d.value_at_t(t, v) for v in range(d.nvalue()) for t in range(d.ntstorage())]
                for d in self._global_data()]

    def take_snapshot(self):
        snap = super().take_snapshot()
        object.__setattr__(snap, "globals_", (self._global_state(), self._pocket_volume and
                                              float(self._pocket_volume.value)))
        return snap

    def restore_snapshot(self, snap):
        super().restore_snapshot(snap)
        values, target = snap.globals_
        for d, x in zip(self._global_data(), values):
            it = iter(x)
            for v in range(d.nvalue()):
                for t in range(d.ntstorage()):
                    d.set_value_at_t(t, v, next(it))
        if self._pocket_volume is not None:
            self._pocket_volume.value = target
        self.invalidate_cached_mesh_data()

    def snapshot_matches(self, snap):
        return super().snapshot_matches(snap) and self.take_snapshot().globals_ == snap.globals_

    # --- Newton: a damped or refused update never counts as converged; each mesh has its own scale

    newton_meshes = ("liquid",)
    SURFACES = ("interface", "pocket")
    refused_updates = 0
    _damped = False

    def actions_before_newton_solve(self):
        self._damped = False
        super().actions_before_newton_solve()

    def _backtrack_inverting_update(self):
        old, self._dofs_before = self._dofs_before, None
        self._damped = False
        if old is None or self.guess_jacobian() > 0:
            return
        self._damped = True
        new = self._dof_values()
        if new.shape != old.shape:
            return
        self.backtracked_updates += 1
        step, lam = new - old, 1.0
        if np.all(np.isfinite(step)):
            for _ in range(self.newton_backtracks):
                lam *= 0.5
                self.set_current_dofs((old + lam * step).tolist())
                if self.guess_jacobian() > 0:
                    return
        self.set_current_dofs(old.tolist())       # no valid part of the update: give the step up
        self.refused_updates += 1
        self._request_newton_abort("no part of the Newton update leaves a valid mesh")

    def repair_folded_elements(self):
        """Straighten folded elements after a rebuild. Only positions move, not the stored
        derivatives; a shift of a surface node goes to its copies in every mesh; a fold that
        remains is an error."""
        out = {"folded": 0, "straightened": 0, "remaining": 0, "max_shift": 0.0, "sliver_area": 0.0}
        data, shared = {}, {}
        for d in self.newton_meshes:
            mesh = self.get_mesh(d); s = NodalState(mesh); xy = s.positions(); tri = element_nodes(mesh)
            on = np.zeros(len(xy), bool)
            for name in self.SURFACES:
                if name in mesh.get_boundary_names():
                    on |= boundary_mask(mesh, xy, name)
            bad = folded_elements(xy, tri); out["folded"] += int(len(bad))
            sh = straightening_shifts(xy, tri, bad, on) if len(bad) else {}
            data[d] = (mesh, s, xy, tri, on, sh)
            shared.update({tuple(xy[k]): v for k, v in sh.items() if on[k]})
        if not out["folded"]:
            return out
        for d, (mesh, s, xy, tri, on, sh) in data.items():
            sh = dict(sh)
            for k in np.flatnonzero(on):
                v = shared.get(tuple(xy[k]))
                if v is not None:
                    sh[int(k)] = v
            if sh:
                shift_positions(s, sh); s.load(mesh); out["straightened"] += len(sh)
                out["max_shift"] = max(out["max_shift"], max(float(np.hypot(*v)) for v in sh.values()))
            out["remaining"] += int(len(folded_elements(NodalState(mesh).positions(), tri)))
        if out["remaining"]:
            raise RuntimeError(f"rebuilt mesh keeps folded elements after repair: {out}")
        self.invalidate_cached_mesh_data()
        return out

    def _split(self, a):
        out, i = [], 0
        for d in self.newton_meshes:
            n = self.get_mesh(d).nnode(); out.append(a[i:i + n]); i += n
        return out

    def actions_after_newton_step(self):
        before = self._newton_before
        super().actions_after_newton_step()
        if not (self.newton_certificate and before is not None):
            return
        after = self._newton_state()
        if before[0].shape != after[0].shape or not self._certifying():
            return
        dx, du = self.last_newton_update
        for u0, u1 in zip(self._split(before[1]), self._split(after[1])):
            v = np.hypot(*u1.T); floor = max(1e-3 * float(v.max()), 1e-12)
            du = max(du, float((np.hypot(*(u1 - u0).T) / np.maximum(v, floor)).max()))
        self.last_newton_update = (dx, du)
        good = (not self._damped and dx <= self.newton_certificate_dx
                and du <= self.newton_certificate_du)
        self.newton_solver_tolerance = self.certified_tolerance if good else 0.0

    def nodal(self):
        """Nodes of the liquid: positions (n, 2), velocities (n, 2), the node objects."""
        bulk = self.get_mesh("liquid")
        idx = bulk.get_nodal_field_indices(); iu, iv = idx["velocity_x"], idx["velocity_y"]
        nodes = list(bulk.nodes())
        x = np.array([(n.x(0), n.x(1)) for n in nodes])
        u = np.array([(n.value(iu), n.value(iv)) for n in nodes])
        return x, u, nodes, (iu, iv)

    def set_velocity(self, field):
        """Give every free velocity node the value ``field(positions)``; returns those values."""
        x, u, nodes, (iu, iv) = self.nodal()
        w = field(x)
        rc, h = self.phys.domain_radius, self.phys.domain_depth
        w[x[:, 0] <= 1e-12, 0] = 0.0
        w[np.abs(x[:, 0] - rc) < 1e-9, 0] = 0.0
        w[np.abs(x[:, 1] + h) < 1e-9] = 0.0
        for n, v in zip(nodes, w):
            n.set_value(iu, float(v[0])); n.set_value(iv, float(v[1]))
        self.invalidate_cached_mesh_data()
        return w

    def fill_velocity(self, old, u_old, new):
        """After a break of the pocket (old chain ``old`` with velocities ``u_old``, new chain
        ``new``): give the liquid that replaced gas, and the new cap in every mesh, the velocity
        of the nearest old surface point, its radial part falling linearly to zero on the axis."""
        import shapely
        from scipy.spatial import cKDTree
        gone = shapely.Polygon(mirrored(old)).difference(shapely.Polygon(mirrored(new)))
        tree, count = cKDTree(old), 0
        for d in self.newton_meshes:
            mesh = self.get_mesh(d); idx = mesh.get_nodal_field_indices()
            iu, iv = idx["velocity_x"], idx["velocity_y"]
            nodes = list(mesh.nodes()); x = np.array([(n.x(0), n.x(1)) for n in nodes])
            p = shapely.points(x)
            off = shapely.distance(shapely.LineString(old), p) > 1e-9
            cap = np.zeros(len(x), bool)
            if "pocket" in mesh.get_boundary_names():
                cap = boundary_mask(mesh, x, "pocket") & off
                # a node of the kept wall lies on the old curve, not on its polyline
                cap &= shapely.distance(gone, p) < 1e-9
            inside = shapely.contains(gone, p) & off if d == "liquid" else np.zeros(len(x), bool)
            for k in np.flatnonzero(cap | inside):
                j = tree.query(x[k])[1]
                nodes[k].set_value(iu, float(u_old[j, 0] * min(1.0, x[k, 0] / max(old[j, 0], 1e-300))))
                nodes[k].set_value(iv, float(u_old[j, 1])); count += 1
        self.invalidate_cached_mesh_data()
        return count

    def still_cut(self, gone, cap_length, old=None, u_old=None):
        """After a cut of the open cavity's floor: the liquid that replaced gas (inside ``gone``) and
        every copy of the new cap's nodes (the first ``cap_length`` of the surface) start at rest, or, as a
        control, move like the nearest point of the old surface. Returns the numbers of cap nodes and of
        interior nodes set."""
        import shapely
        from scipy.spatial import cKDTree
        c = self.surface_chain()
        s = np.r_[0.0, np.cumsum(np.hypot(np.diff(c.r), np.diff(c.z)))]
        cap = {(float(r), float(z)) for r, z in zip(c.r[s < 0.999 * cap_length], c.z[s < 0.999 * cap_length])}
        tree = cKDTree(old) if old is not None else None
        inside = 0
        for d in self.newton_meshes:
            if d == "pocketgas":
                continue
            mesh = self.get_mesh(d); idx = mesh.get_nodal_field_indices()
            iu, iv = idx["velocity_x"], idx["velocity_y"]
            nodes = list(mesh.nodes()); x = np.array([(n.x(0), n.x(1)) for n in nodes])
            on = boundary_mask(mesh, x, "interface")
            m = on & np.array([tuple(q) in cap for q in x.tolist()])
            if int(m.sum()) != len(cap):
                raise RuntimeError(f"{d}: {int(m.sum())} of {len(cap)} cap nodes found")
            if d == "liquid":
                new = shapely.contains(gone, shapely.points(x)) & ~on; inside = int(new.sum()); m |= new
            for i in np.flatnonzero(m):
                u = (0.0, 0.0)
                if tree is not None:
                    j = tree.query(x[i])[1]
                    u = (u_old[j, 0] * min(1.0, x[i, 0] / max(old[j, 0], 1e-300)), u_old[j, 1])
                nodes[i].set_value(iu, float(u[0])); nodes[i].set_value(iv, float(u[1]))
        self.invalidate_cached_mesh_data()
        if not cap:
            raise RuntimeError("the new cap has no nodes")
        return {"cap": len(cap), "inside": inside}

    def budgets(self):
        """Volume, axial momentum and kinetic energy of every mesh (density included), both surface areas,
        and the largest velocity difference between the copies of a surface node."""
        out = {d: {q: float(self.get_mesh(d).evaluate_observable(q)) for q in ("volume", "momentum_z", "kinetic_energy")}
               for d in self.newton_meshes}
        out["area"] = float(self.get_mesh("liquid/interface").evaluate_observable("area"))
        if self.pocket_points is not None:
            out["pocket_area"] = float(self.get_mesh("liquid/pocket").evaluate_observable("pocket_area"))
        copies, jump = {}, 0.0
        for d in self.newton_meshes:
            mesh = self.get_mesh(d); idx = mesh.get_nodal_field_indices(); iu, iv = idx["velocity_x"], idx["velocity_y"]
            nodes = list(mesh.nodes()); x = np.array([(n.x(0), n.x(1)) for n in nodes])
            for name in self.SURFACES:
                if name in mesh.get_boundary_names():
                    for k in np.flatnonzero(boundary_mask(mesh, x, name)):
                        u = np.array([nodes[k].value(iu), nodes[k].value(iv)])
                        o = copies.setdefault(tuple(x[k]), u); jump = max(jump, float(np.hypot(*(u - o))))
        out["trace_jump"] = jump
        return out

    def p2_mesh(self, domain="liquid"):
        """(positions, triangles with midsides 01, 12, 20, velocities) for the budgets."""
        c = self.get_cached_mesh_data(domain, nondimensional=True, tesselate_tri=False)
        xy = np.asarray(c.get_coordinates()).T[:, :2]
        e = np.asarray(c.elem_indices)
        u = np.c_[c.get_data("velocity_x"), c.get_data("velocity_y")]
        return xy, e, u
