"""Unstructured triangular mesh of the liquid round the bursting bubble, rebuilt from the live surface.

The meridional liquid domain lies inside the cylinder ``0 <= r <= R_c``, ``z >= -H``, below the
free surface. Named boundaries:

* ``axis``: the symmetry axis from the bottom to the lowest point of the free surface on it (the
  bottom of the cavity; after the cut, the tip of the main surface);
* ``interface``: the free surface, one chain from the axis to the outer wall;
* ``wall`` (``r = R_c``) and ``bottom`` (``z = -H``).

The first mesh puts the free surface on the initial shape (:mod:`bursting_fem.shape`). Every
rebuild passes a spline through the current interface nodes. A pending cut plan
(:class:`gravity_collapse.geometry.CutPlan`) or pending replacement chains (a merged fold, a
trimmed jet) are consumed by the next rebuild, as in the library. The chains are kept in the
library's order ``[lower, upper]``: ``upper`` is the main free surface, from its end on the
axis to the wall; ``lower``, the chain of the entrapped bubble, is empty here because the bubble
is removed at the cut (its region becomes liquid), so the liquid domain stays simply connected and
bounded by a single free-surface chain.

The element size on the free surface is the target field of :mod:`bursting_fem.resolution`,
computed from the chain being meshed; in the bulk it grows from each free-surface point at the
rate ``grading``, up to ``h_max``. A focus set by the driver (the library's event sizes)
bounds the size of the nodes within its radius of the axis.
"""

from __future__ import annotations

import numpy as np
from pyoomph.meshes.gmsh import GmshTemplate

from gravity_collapse.geometry import CutPlan
from gravity_collapse.mesh import Focus
from gravity_collapse.selfcontact import InterfaceSelfIntersection, check_simple

from .resolution import Resolution, decimate, size_classes, size_field
from .shape import InitialShape


class BurstingMesh(GmshTemplate):
    def __init__(self, domain_radius: float, domain_depth: float, shape: InitialShape,
                 settings: Resolution, domain_name: str = "liquid"):
        super().__init__()
        self.Rc = float(domain_radius)
        self.H = float(domain_depth)
        self.shape = shape
        self.settings = settings
        self.domain_name = domain_name
        self.focus: Focus | None = None  # set by the driver before an event rebuild
        self.pending_cut: CutPlan | None = None  # consumed by the next rebuild
        self.pending_chains: list | None = None  # replacement chains, likewise
        self.pinched = False  # whether the free surface has been cut at the neck
        self.h_floor: float | None = None  # the driver raises the floor after the cut
        self.last_sizes: dict | None = None  # sizes of the last rebuild, for records and tests
        self.undecimated_rebuilds = 0  # rebuilds whose decimated control polygon crossed itself

    # ------------------------------------------------------------------ current boundaries

    def _current_chain(self) -> list[tuple[float, float]]:
        """The current free surface, from its end on the axis to the wall."""
        segs = self.get_boundary_coordinates(self.domain_name + "/interface",
                                             start_near_point=(0.0, -1000.0), nondimensional=True)
        chains = [[(float(x), float(y)) for x, y in seg] for seg in segs]
        if len(chains) != 1:
            raise RuntimeError(f"the free surface has {len(chains)} segments; expected one")
        c = chains[0]
        if c[0][0] > c[-1][0]:
            c = c[::-1]
        return c

    def _extra(self, r: np.ndarray, focus: Focus | None) -> np.ndarray | None:
        if focus is None:
            return None
        return np.where(np.abs(r) <= focus.radius, focus.size, np.inf)

    # ------------------------------------------------------------------ geometry

    def define_geometry(self):
        s = self.settings
        focus = self.focus if self.is_remeshing() else None
        self.mesh_mode = "tris"
        self.set_gmsh_parameter("General.NumThreads", 1)  # deterministic meshes
        self.set_gmsh_parameter("Mesh.MeshSizeMax", s.h_max)
        self.set_gmsh_parameter("Mesh.MeshSizeFromCurvature", 0)
        self.set_gmsh_parameter("Mesh.MeshSizeFromPoints", 0)
        self.set_gmsh_parameter("Mesh.MeshSizeExtendFromBoundary", 0)
        self.set_gmsh_parameter("Mesh.Algorithm", 6)
        self.default_resolution = s.h_max

        if self.is_first_time():
            r, z = self.shape.polyline(self.Rc)
            chain = list(zip(map(float, r), map(float, z)))
        elif self.pending_cut is not None:
            # the bubble below the neck is removed: only the main surface is meshed
            chain = list(self.pending_cut.upper)
            self.pending_cut = None
            self.pinched = True
        elif self.pending_chains is not None:
            chain = [tuple(p) for p in self.pending_chains[-1]]
            self.pending_chains = None
        else:
            chain = self._current_chain()

        r = np.array([p[0] for p in chain], dtype=float)
        z = np.array([p[1] for p in chain], dtype=float)
        r[0] = 0.0  # the ends lie on their boundaries
        r[-1] = self.Rc
        field = size_field([(r, z)], s, h_floor=self.h_floor, extra=[self._extra(r, focus)])
        keep = decimate(r, z, field.target[0])
        undecimated = False
        try:
            check_simple([list(zip(map(float, r[keep]), map(float, z[keep])))])
        except InterfaceSelfIntersection:
            # dropping nodes round a corner sharper than the size floor can make the control
            # polygon cross itself although the surface does not: keep every node instead. A
            # polygon through all the nodes that still crosses cannot be meshed and is refused
            # here, with its location
            keep = np.arange(len(r))
            undecimated = True
            check_simple([list(zip(map(float, r), map(float, z)))])
        r, z, h = r[keep], z[keep], field.target[0][keep]
        chain = list(zip(map(float, r), map(float, z)))
        self.last_sizes = {"h_min": float(h.min()), "h_max": float(h.max()), "points": len(h),
                           "undecimated": undecimated}
        self.undecimated_rebuilds += int(undecimated)

        pts = [self.point(x, y) for x, y in chain]
        self.spline(pts, name="interface")
        p_tip, p_wall_top = pts[0], pts[-1]
        p_bottom_axis = self.point(0.0, -self.H)
        p_bottom_wall = self.point(self.Rc, -self.H)
        self.line(p_wall_top, p_bottom_wall, name="wall")
        self.line(p_bottom_wall, p_bottom_axis, name="bottom")
        self.line(p_bottom_axis, p_tip, name="axis")
        self.plane_surface("interface", "wall", "bottom", "axis", name=self.domain_name)

        self.set_gmsh_parameter("Mesh.MeshSizeMin", 0.5 * float(h.min()))
        fields = []
        for size, idx in size_classes(h, s.class_ratio):
            d = self.add_mesh_size_field("Distance", PointsList=[pts[int(i)] for i in idx])
            fields.append(self.add_mesh_size_field(
                "MathEval", F=f"min({s.h_max!r}, {size!r} + {s.grading!r}*F{d})"))
        self.set_mesh_size_background_field(self.add_mesh_size_field("Min", FieldsList=fields))
