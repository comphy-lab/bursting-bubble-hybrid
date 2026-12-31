"""pyoomph problem: a bubble bursting at a free surface, with no gas.

Incompressible Navier-Stokes equations in capillary units (:mod:`bursting_fem.parameters`):
density 1, dynamic viscosity ``Oh``, surface tension 1, no gravity. Coordinates are
``(r, z) = (x, y)`` with pyoomph's axisymmetric measure.

Boundary conditions:

* ``interface``: kinematic condition and the normal-stress balance with zero gas pressure and unit
  surface tension; no shear stress. Where the free surface meets the axis (the bottom of the
  cavity, later the jet tip) it meets it at right angles
  (:class:`gravity_collapse.problem.FreeSurfaceMeetsAxis`).
* ``axis``: axisymmetry.
* ``wall`` (``r = R_c``): no penetration and free slip; the contact line slides along the wall and
  the free surface meets it at right angles (the natural condition of the surface-tension term).
  This is the symmetry condition the Basilisk reference applies there.
* ``bottom`` (``z = -H``): no slip (or free slip, by the case).

:class:`BurstingProblem` subclasses the problem class of :mod:`gravity_collapse.problem` and
replaces what is its own there: the equations and boundary conditions, the mesh template,
the reading of the free-surface chains and the observables. The time offset, the rollback
snapshot, the guarded extrapolated Newton guess, the update certificate, the backtracking of
inverting updates and the repair of folded elements are inherited unchanged.
"""

from __future__ import annotations

import numpy as np
from pyoomph.equations.ALE import HyperelasticSmoothedMesh
from pyoomph.equations.generic import (AxisymmetryBC, DirichletBC, IntegralObservables,
                                       RemeshingOptions, RemeshWhen)
from pyoomph.equations.navier_stokes import NavierStokesEquations, NavierStokesFreeSurface
from pyoomph.expressions import dot, double_dot, grad, transpose, var
from pyoomph.meshes.zeta import AssignZetaCoordinatesByEulerianCoordinate

from gravity_collapse.chart import ProjectedArclengthChart
from gravity_collapse.geometry import Chain
from gravity_collapse.meshguard import boundary_mask
from gravity_collapse.problem import TIME_OFFSET, DiskCavityProblem, FreeSurfaceMeetsAxis
from gravity_collapse.selfcontact import inside_loop

from .mesh import BurstingMesh
from .parameters import Physics
from .resolution import Resolution
from .shape import InitialShape

OBSERVABLES = ("volume", "kinetic_energy", "momentum_z", "dissipation")


def empty_chain() -> Chain:
    return Chain(np.empty(0), np.empty(0), np.empty(0), np.empty(0))


class BurstingProblem(DiskCavityProblem):
    def __init__(self, physics: Physics, *, mesh: Resolution, remesh: bool = True, shape=None):
        """``shape`` replaces the initial free surface (any object with
        ``polyline(r_max) -> (r, z)`` from the axis to the wall); verification cases use it."""
        super().__init__(physics, mesh=mesh, remesh=remesh)
        self.gas = None  # no gas: the library's own gas is not used
        self.initial_shape = shape if shape is not None else InitialShape(physics.bridge)

    def define_problem(self):
        ph = self.phys
        self.set_coordinate_system("axisymmetric")
        self.mesh_template = BurstingMesh(ph.domain_radius, ph.domain_depth,
                                          self.initial_shape, self.mesh_settings)
        self.add_mesh(self.mesh_template)

        # absolute time: pyoomph's time plus the offset T (no equation here depends on it)
        self._time_offset = self.define_global_parameter(**{TIME_OFFSET: 0.0})
        u = var("velocity")

        eqs = NavierStokesEquations(mass_density=1, dynamic_viscosity=ph.viscosity)
        eqs += HyperelasticSmoothedMesh()
        if self.remesh:
            # the driver decides every rebuild between converged steps
            eqs += RemeshWhen(RemeshingOptions(active=False))

        eqs += AxisymmetryBC() @ "axis"
        eqs += DirichletBC(velocity_x=0, mesh_x=True) @ "wall"
        if ph.bottom == "no-slip":
            eqs += DirichletBC(velocity_x=0, velocity_y=0, mesh_x=True, mesh_y=True) @ "bottom"
        else:
            eqs += DirichletBC(velocity_y=0, mesh_y=True) @ "bottom"

        eqs += AssignZetaCoordinatesByEulerianCoordinate("y") @ "axis"
        eqs += AssignZetaCoordinatesByEulerianCoordinate("y") @ "wall"
        eqs += AssignZetaCoordinatesByEulerianCoordinate("x") @ "bottom"
        # absolute arclength from the end on the axis; a rebuild charts the new nodes by
        # projection onto the old surface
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
        self.add_equations(eqs @ "liquid")

    # ------------------------------------------------------------------ readback

    def active_mesh_template(self) -> BurstingMesh:
        sibling = getattr(self.get_mesh("liquid"), "_templatemesh", None)
        return sibling if isinstance(sibling, BurstingMesh) else self.mesh_template

    def observables(self) -> dict[str, float]:
        bulk = self.get_mesh("liquid")
        out = {name: float(bulk.evaluate_observable(name)) for name in OBSERVABLES}
        out["potential_energy"] = 0.0
        out["area"] = float(self.get_mesh("liquid/interface").evaluate_observable("area"))
        out["disk_power"] = 0.0
        out["gas_power"] = 0.0
        out["gas_force_z"] = 0.0
        return out

    def gas_power(self) -> float:
        return 0.0

    def surface_chain(self) -> Chain:
        """The free surface with its nodal velocities, from its end on the axis to the wall."""
        cache = self.get_cached_mesh_data("liquid/interface", nondimensional=True,
                                          tesselate_tri=False)
        xy = cache.get_coordinates()
        segs, _ = cache.get_interface_line_segments()
        ur, uz = cache.get_data("velocity_x"), cache.get_data("velocity_y")
        if len(segs) != 1:
            raise RuntimeError(f"the free surface has {len(segs)} segments; expected one")
        seg = list(segs[0])
        c = Chain(xy[0, seg], xy[1, seg], ur[seg], uz[seg])
        return c.reversed() if c.r[0] > c.r[-1] else c

    def chains(self) -> list[Chain]:
        """The free-surface chains in the library's order ``[lower, upper]``: before the cut
        the single chain; after it an empty lower chain (the entrapped bubble is removed) and the
        main surface."""
        c = self.surface_chain()
        if not self.active_mesh_template().pinched:
            return [c]
        return [empty_chain(), c]

    def still_region(self, loop, z_axis: tuple[float, float], tol: float) -> int:
        """Set the velocity of the liquid that replaces a removed gas region to zero: the nodes
        inside the closed polygon ``loop`` and those on the axis (``r <= tol``) between the
        heights ``z_axis``; returns the number of nodes changed. The free-surface nodes keep
        their transferred velocity."""
        bulk = self.get_mesh("liquid")
        idx = bulk.get_nodal_field_indices()
        iu, iv = idx["velocity_x"], idx["velocity_y"]
        nodes = list(bulk.nodes())
        pts = np.array([(n.x(0), n.x(1)) for n in nodes])
        mask = inside_loop(np.asarray(loop), pts)
        lo, hi = min(z_axis), max(z_axis)
        mask |= (np.abs(pts[:, 0]) <= tol) & (pts[:, 1] > lo) & (pts[:, 1] < hi)
        mask &= ~boundary_mask(bulk, pts, "interface")
        for k in np.flatnonzero(mask):
            nodes[k].set_value(iu, 0.0)
            nodes[k].set_value(iv, 0.0)
        return int(mask.sum())
