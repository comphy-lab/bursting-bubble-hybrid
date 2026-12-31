"""The transferred state with the gas meshed as well: the same mesh generator, time stepping, event
handling and measurements as the passive run, plus a gas domain above the outer surface and one
inside the trapped pocket.

Across each surface velocity and mesh are continuous and the full stress jump acts (pyoomph's
``ConnectVelocityAtInterface`` and ``ConnectMeshAtInterface``, as in the component's two-fluid
solver). The pocket needs no volume constraint: its gas is incompressible. The element guards and
the Newton certificate of the passive solver are evaluated over all meshes together."""
from __future__ import annotations

import numpy as np
from pyoomph.equations.ALE import ConnectMeshAtInterface, HyperelasticSmoothedMesh
from pyoomph.equations.generic import (AxisymmetryBC, DirichletBC, IntegralObservables,
                                       RemeshingOptions, RemeshWhen)
from pyoomph.equations.navier_stokes import (ConnectVelocityAtInterface, NavierStokesEquations,
                                             NavierStokesFreeSurface, NavierStokesNormalTraction)
from pyoomph.expressions import dot, double_dot, grad, transpose, var
from pyoomph.meshes.zeta import AssignZetaCoordinatesByEulerianCoordinate

from bursting_fem.problem import FreeSurfaceMeetsAxis
from gravity_collapse.chart import ProjectedArclengthChart
from gravity_collapse.meshguard import NodalState, boundary_mask, element_nodes, min_jacobian_ratio
from gravity_collapse.problem import TIME_OFFSET
from passive import HybridMesh, HybridProblem


class TwoPhaseProblem(HybridProblem):
    def __init__(self, physics, *, mesh, main, pocket=None, rho_ratio=1e-3, mu_ratio=0.02, roof=4.0):
        super().__init__(physics, mesh=mesh, main=main, pocket=pocket)
        self.rho_ratio, self.mu_ratio, self.roof = float(rho_ratio), float(mu_ratio), float(roof)
        self.domains = ("liquid", "gas") + (("pocketgas",) if pocket is not None else ())
        self.newton_meshes = self.domains

    def _phase(self, rho, mu):
        u = var("velocity")
        strain = (grad(u) + transpose(grad(u))) / 2
        eqs = NavierStokesEquations(mass_density=rho, dynamic_viscosity=mu)
        eqs += HyperelasticSmoothedMesh()
        eqs += RemeshWhen(RemeshingOptions(active=False))
        eqs += IntegralObservables(volume=1, kinetic_energy=rho * dot(u, u) / 2,
                                   momentum_z=rho * var("velocity_y"),
                                   dissipation=2 * mu * double_dot(strain, strain))
        return eqs

    @staticmethod
    def _chart():
        return ProjectedArclengthChart(start_near_point=(0.0, -1000.0))

    def define_problem(self):
        ph = self.phys
        self.set_coordinate_system("axisymmetric")
        self.mesh_template = HybridMesh(ph.domain_radius, ph.domain_depth, self.initial_shape,
                                        self.mesh_settings)
        self.mesh_template.pocket = self.pocket_points
        self.mesh_template.pocket_floor = self.pocket_floor
        self.mesh_template.gas_roof = self.roof
        self.mesh_template.pinched = not self.before
        self.add_mesh(self.mesh_template)
        self._time_offset = self.define_global_parameter(**{TIME_OFFSET: 0.0})
        y, x = AssignZetaCoordinatesByEulerianCoordinate("y"), AssignZetaCoordinatesByEulerianCoordinate("x")
        eqs = self._phase(1, ph.viscosity)
        eqs += AxisymmetryBC() @ "axis"
        eqs += DirichletBC(velocity_x=0, mesh_x=True) @ "wall"
        eqs += DirichletBC(velocity_x=0, velocity_y=0, mesh_x=True, mesh_y=True) @ "bottom"
        eqs += y @ "axis"; eqs += y @ "wall"; eqs += x @ "bottom"
        for name in self.SURFACES[:1 if self.pocket_points is None else 2]:
            surf = NavierStokesFreeSurface(surface_tension=ph.surface_tension, static_interface=False)
            surf += ConnectVelocityAtInterface() + ConnectMeshAtInterface()
            surf += IntegralObservables(**({"area": 1} if name == "interface" else {"pocket_area": 1}))
            surf += FreeSurfaceMeetsAxis() @ "axis"
            chart = self._chart()
            if name == "interface":
                self.interface_chart = chart
            eqs += (surf + chart) @ name
        self.add_equations(eqs @ "liquid")
        rho, mu = self.rho_ratio, self.mu_ratio * ph.viscosity
        gas = self._phase(rho, mu)
        gas += AxisymmetryBC() @ "gas_axis"
        gas += DirichletBC(velocity_x=0, mesh_x=True) @ "gas_side"
        gas += DirichletBC(mesh_x=True, mesh_y=True) @ "roof"
        gas += NavierStokesNormalTraction(0) @ "roof"
        gas += y @ "gas_axis"; gas += y @ "gas_side"; gas += x @ "roof"
        gas += self._chart() @ "interface"
        self.add_equations(gas @ "gas")
        if self.pocket_points is not None:
            pk = self._phase(rho, mu)
            pk += AxisymmetryBC() @ "pocket_axis"
            pk += y @ "pocket_axis"
            pk += self._chart() @ "pocket"
            self.add_equations(pk @ "pocketgas")

    # --- the pocket: incompressible, no constraint

    def pocket_volume(self):
        return float(self.get_mesh("pocketgas").evaluate_observable("volume"))

    def hold_pocket_volume(self):
        return 0.0

    def gas_kinetic_energy(self):
        return sum(float(self.get_mesh(d).evaluate_observable("kinetic_energy")) for d in self.domains[1:])

    # --- velocity on all meshes; a surface node carries the liquid's value in both

    def _domain_nodes(self, domain):
        mesh = self.get_mesh(domain)
        idx = mesh.get_nodal_field_indices(); iu, iv = idx["velocity_x"], idx["velocity_y"]
        nodes = list(mesh.nodes())
        return mesh, np.array([(n.x(0), n.x(1)) for n in nodes]), nodes, iu, iv

    def set_velocity(self, liquid, gas=None):
        w = super().set_velocity(liquid)
        rc = self.phys.domain_radius
        for d in self.domains[1:]:
            mesh, x, nodes, iu, iv = self._domain_nodes(d)
            on = boundary_mask(mesh, x, "interface" if d == "gas" else "pocket")
            v = np.empty_like(x)
            v[on] = liquid(x[on])
            v[~on] = (gas or liquid)(x[~on])
            v[x[:, 0] <= 1e-12, 0] = 0.0
            v[np.abs(x[:, 0] - rc) < 1e-9, 0] = 0.0
            for n, q in zip(nodes, v):
                n.set_value(iu, float(q[0])); n.set_value(iv, float(q[1]))
        self.invalidate_cached_mesh_data()
        return w

    # --- guards over all meshes

    def _element_nodes(self):
        key = (self.remesh_count, tuple((self.get_mesh(d).nnode(), self.get_mesh(d).nelement())
                                        for d in self.domains))
        if self._tri_cache is None or self._tri_cache[0] != key:
            tri, shift = [], 0
            for d in self.domains:
                mesh = self.get_mesh(d)
                tri.append(element_nodes(mesh) + shift); shift += mesh.nnode()
            self._tri_cache = (key, np.concatenate(tri))
        return self._tri_cache[1]

    def guess_jacobian(self):
        s = [NodalState(self.get_mesh(d)) for d in self.domains]
        return min_jacobian_ratio(np.concatenate([a.positions() for a in s]),
                                  np.concatenate([a.lagrangian() for a in s]), self._element_nodes())

    def _newton_state(self):
        X, U = [], []
        for d in self.domains:
            mesh = self.get_mesh(d); s = NodalState(mesh); idx = mesh.get_nodal_field_indices()
            b = s.starts + s.ndim * s.nt + s.ndim
            X.append(s.positions())
            U.append(np.column_stack([s.data[b + idx[f] * s.nt] for f in ("velocity_x", "velocity_y")]))
        return np.concatenate(X), np.concatenate(U)

    def needs_remesh(self, max_expansion=1.75, min_expansion=0.6, min_quality_decrease=0.2):
        for d in self.domains:
            for e in self.get_mesh(d).elements():
                size = e.get_initial_cartesian_nondim_size()
                if size > 0:
                    ratio = e.get_current_cartesian_nondim_size() / size
                    if ratio > max_expansion:
                        return f"{d}: element expanded by {ratio:.3f}"
                    if ratio < min_expansion:
                        return f"{d}: element shrunk by {ratio:.3f}"
                q = e.get_initial_quality_factor()
                if q > 0 and e.get_quality_factor() / q < min_quality_decrease:
                    return f"{d}: element quality decreased"
        return None

    def take_snapshot(self):
        snap = super().take_snapshot()
        extra = {}
        for d in self.domains[1:]:
            mesh = self.get_mesh(d)
            n, e = mesh.save_nodal_state(), mesh.save_elemental_state()
            extra[d] = tuple(np.array(a) for a in (*n, *e))
        object.__setattr__(snap, "extra", extra)
        return snap

    def snapshot_matches(self, snap):
        now = self.take_snapshot()
        return super().snapshot_matches(snap) and all(
            np.array_equal(a, b) for d in self.domains[1:] for a, b in zip(now.extra[d], snap.extra[d]))

    def restore_snapshot(self, snap):
        if snap.remesh_count != self.remesh_count:
            raise RuntimeError("a snapshot can only be restored on the mesh it was taken on")
        for d, (a, b, c, e) in snap.extra.items():
            mesh = self.get_mesh(d)
            mesh.load_nodal_state(a.astype(float).tolist(), b.astype(int).tolist())
            mesh.load_elemental_state(c.astype(float).tolist(), e.astype(int).tolist())
        super().restore_snapshot(snap)
