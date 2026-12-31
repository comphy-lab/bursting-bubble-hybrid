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

import gravity_collapse.driver as _base_driver
from gravity_collapse.driver import (CollapseDriver, DriverSettings, DriverState, axis_crossings,
                                     post_cut_scales)
from gravity_collapse.geometry import (find_neck, gauss_disc_points, jet_base,
                                       tip_curvature_radius)
from gravity_collapse.selfcontact import axis_fold, fold_gap, interior_points
from gravity_collapse.timebase import position_resolution, smallest_resolved_step

from .corner import (closing_wedge, floor_edge, plan_corner_join, pocket_corner,
                     wall_curvature)
from .cut import plan_upper_cut, revolved_area, revolved_volume
from .problem import empty_chain
from .resolution import curvatures, element_count, element_lengths, size_field

# the declared stops of this driver; anything else is a failure
DECLARED_STOPS = frozenset({"end-time", "post-cut-end", "pinch-off-approach",
                            "self-contact-approach", "jet-neck-approach", "precision-limit",
                            "wall-time", "max-steps", "jet-radius-end"})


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
    # the pocket counts as closed when a fold of the cavity bottom is narrower than this many
    # element lengths (None: fold_stop). For a corner this is a condition on its angle: node
    # pairs closer than a quarter of the arclength between them, an interior angle below 29
    # degrees, are folds whatever the element size, and the score of the pair nearest the corner
    # is then of order one
    pocket_fold_stop: float | None = None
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
    # --- stage 2 ---
    # the gas wedge at the floor-wall corner of the pocket below the neck, once its faces close:
    # "cut" cuts the neck there (stage 1); "join" joins the two faces and removes the closed
    # part, so that the neck goes on closing; "none" leaves it (diagnostic runs only)
    pocket_corner: str = "cut"
    # the faces count as closing when node pairs across the wedge are closer than their
    # arclength separation over this ratio: an interior angle below 2 asin(1/ratio), 29 degrees
    # for 4 (the fold criterion of the library)
    corner_ratio: float = 4.0
    # removal radius of a join, in units of the library's (twice the gap plus eight node
    # spacings)
    corner_trim: float = 1.0
    # the free-surface nodes across a joined wedge keep the velocity transferred to them (off:
    # every node inside the removed loop starts at rest, the library's rule)
    corner_keep_surface_velocity: bool = False
    max_corner_joins: int = 5000
    # a join whose removal would reach the neck: "cut" refuses it (the neck is then cut there
    # if it is narrower than fold_cut_factor r_cut, and the run stops otherwise); "absorb" lets
    # the join take the neck with it, which ends the pocket, and the run goes on with the floor
    # of the cavity bottom, which is cut once its edge is narrower than cut_landing r_cut
    # (trigger "floor")
    pocket_end: str = "cut"
    # the post phase also starts without a cut once the free surface on the axis stands this
    # many jet-base radii above the jet base and above the neck of the pocket (None: only the
    # stage-1 rule, free_jet_rise)
    free_jet_aspect: float | None = None
    # the tip must stand this far above the jet base for the jet to count as born (None:
    # rise_tol_factor times the cut radius, as in the library)
    rise_tol: float | None = None
    # after the first cut (or the start of the jet without one), cut again whenever the bottom
    # of the free surface is still closing below the cut scale: a gas neck, or the base of a
    # young jet standing free_jet_aspect base radii high, narrower than cut_landing r_cut and
    # moving inwards. Everything below the first node at least r_cut wide above it is replaced
    # by a cap, as in the first cut. Off: one cut only (stage 1)
    recut: bool = False
    max_recuts: int = 500
    # after the cut, look for a gas pit closing onto the axis (the library's fold across
    # the axis) so that the inherited pit closure acts on it. Off: as in stage 1, where that
    # fold was evaluated before the cut only and no pit was ever closed
    post_pits: bool = False
    # before the cut the size floor follows the neck of the cavity bottom: floor_neck_fraction
    # r_n / elements_per_scale, between h_floor (below) and h_floor_start (above; the floor
    # before a neck exists). None: h_floor throughout (stage 1). The floor never rises again
    floor_neck_fraction: float | None = None
    h_floor_start: float | None = None
    # before the cut, also write a profile whenever the neck radius changes by this many decades
    snapshot_rn_decades: float = 0.05
    # times since the cut met exactly by a step and stored (the last two gaps before one are halved)
    snapshot_tau: tuple = ()
    # a second, narrower attempt at a refused join of a gas fold near the apex (:meth:`_merge`);
    # on in the hybrid, off in the gas-free runs
    fold_narrow_join: bool = False
    # the local scale of the capillary step limit after the cut: "cut" caps it at r_cut (the
    # library, stage 1); "local" lets it follow the jet-base radius and the tip radius of
    # curvature, with the growth of the jet-base radius per step limited to post_rate
    post_scale: str = "cut"
    post_rate: float = 0.01
    # stop once the jet-base radius has reached this (None: only t_post_end)
    r_j_end: float | None = None
    # windows (in neck radii) of the two wall fits of the axial radius of curvature at the neck
    wall_windows: tuple = (1.1, 1.03)

    def __post_init__(self):
        super().__post_init__()
        if self.pocket_corner not in ("cut", "join", "none"):
            raise ValueError("pocket_corner must be 'cut', 'join' or 'none'")
        if self.post_scale not in ("cut", "local"):
            raise ValueError("post_scale must be 'cut' or 'local'")
        if self.pocket_end not in ("cut", "absorb"):
            raise ValueError("pocket_end must be 'cut' or 'absorb'")
        if self.free_jet_aspect is not None and not self.free_jet_aspect > 0:
            raise ValueError("free_jet_aspect must be positive or None")
        if self.rise_tol is not None and not self.rise_tol > 0:
            raise ValueError("rise_tol must be positive or None")
        if not self.corner_ratio > 1 or not self.corner_trim > 0 or not self.post_rate > 0:
            raise ValueError("corner_ratio must exceed 1; corner_trim and post_rate be positive")
        if self.floor_neck_fraction is not None and not self.floor_neck_fraction > 0:
            raise ValueError("floor_neck_fraction must be positive or None")
        if self.h_floor_start is not None and not self.h_floor_start >= self.h_floor:
            raise ValueError("h_floor_start must be at least h_floor")
        if self.r_j_end is not None and not self.r_j_end > 0:
            raise ValueError("r_j_end must be positive or None")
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
    corner_joins: int = 0  # joins of the corner wedge before the cut
    corner_gas: float = 0.0  # gas volume they turned into liquid
    corner_area: float = 0.0  # free-surface area they removed, net of the fillets
    pre_floor: float = math.nan  # the size floor before the cut, when it follows the neck
    last_snapshot_rn: float = math.nan
    pockets_closed: int = 0  # joins that took the neck with them (pocket_end "absorb")
    pocket_closed_rn: float = math.nan  # the neck radius at the last of them
    recuts: int = 0  # cuts made after the first (settings.recut)
    recut_volume: float = 0.0  # net volume they added to the liquid
    recut_ref: float = math.inf  # the bottom scale right after the last cut
    recuts_refused: int = 0  # later cuts refused because they would remove liquid


class BurstingDriver(CollapseDriver):
    COLUMNS = CollapseDriver.COLUMNS + ("q_l", "kappa_max", "r_kappa", "z_kappa", "h_min",
                                        "elements", "refine_measure", "count_measure",
                                        "dissipated", "volume_ratio_min",
                                        # stage 2: the wall fit at the neck with two windows,
                                        # the pocket's corner, the size floor, the corner joins
                                        "R_z_wall", "z_n_wall", "wall_nodes", "R_z_wall2",
                                        "r_corner", "z_corner", "floor", "corner_joins",
                                        "corner_gas",
                                        # the edge of the floor and the bottom scale (kind 1:
                                        # the neck, 2: the floor edge, 0: neither)
                                        "r_floor", "z_floor", "ur_floor", "uz_floor",
                                        "bottom_radius", "bottom_kind")

    def __init__(self, problem, settings: BurstingSettings, out):
        super().__init__(problem, settings, out)
        self.state = BurstingState()
        self._corner_refusal: str | None = None  # why the last corner join was refused
        self._recut_refusal: str | None = None  # why the last cut after the first was deferred
        self._apply_floor()

    # ------------------------------------------------------------------ resolution

    def _post_floor(self) -> float:
        """The smallest element size required after the cut: the floor that follows the bottom
        scale (``floor_neck_fraction``), or the stage-1 floor ``max(h_floor, post_scale_floor
        r_cut / elements_per_scale)``."""
        s = self.s
        if s.floor_neck_fraction is not None:
            return self._pre_floor()
        return max(s.h_floor, self._scale_floor() / s.elements_per_scale)

    def _pre_floor(self) -> float:
        """The size floor before the cut: ``h_floor``, or the floor that follows the neck."""
        s, st = self.s, self.state
        if s.floor_neck_fraction is None:
            return s.h_floor
        start = s.h_floor_start if s.h_floor_start is not None else s.h_floor
        return st.pre_floor if math.isfinite(st.pre_floor) else start

    def _follow_floor(self, radius: float) -> None:
        """Set the size floor from the bottom scale ``radius`` (before the cut the neck radius,
        or the radius of the floor edge without a neck; after it the jet-base radius, or the
        radius of the floor edge before a jet is born; NaN: no change): ``floor_neck_fraction
        radius / elements_per_scale`` within ``[h_floor, h_floor_start]``. Before the cut the
        floor never rises; after it, it follows the scale both ways, so that the jet base is
        resolved in proportion to its radius and the floor returns to ``h_floor_start`` as the
        jet widens."""
        s, st = self.s, self.state
        if s.floor_neck_fraction is None:
            return
        floor = self._pre_floor()
        if math.isfinite(radius) and radius > 0:
            start = s.h_floor_start if s.h_floor_start is not None else s.h_floor
            want = min(start, max(s.h_floor,
                                  s.floor_neck_fraction * radius / s.elements_per_scale))
            if st.phase == "post" and st.up_born:
                floor = want  # the jet base, both ways
            else:
                floor = min(floor, want)
        st.pre_floor = floor
        self.pb.active_mesh_template().h_floor = floor

    def _apply_floor(self) -> None:
        tmpl = self.pb.active_mesh_template()
        tmpl.h_floor = self._post_floor() if self.state.phase == "post" else self._pre_floor()

    def restore(self, meta: dict):
        super().restore(meta)
        st = self.state
        for k in ("dissipated", "dissipation_prev", "last_snapshot_rj", "entrapped",
                  "bubble_volume", "corner_joins", "corner_gas", "corner_area", "pre_floor",
                  "last_snapshot_rn", "pockets_closed", "pocket_closed_rn", "recuts",
                  "recut_volume", "recut_ref", "recuts_refused"):
            if k in meta and meta[k] is not None:
                setattr(st, k, meta[k])
        self._apply_floor()

    def _set_focus(self, size: float, m: dict):
        """The inherited event code asks for a focus size before its rebuilds. The size field is
        computed from the chain being meshed, which already resolves the caps and the jet, so no
        focus is set."""
        self.pb.active_mesh_template().focus = None

    def _state_due(self):
        """Whether a run asks for a restart state at the end of this step, whatever ``state_dt``."""
        return False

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
        for k in ("R_z_wall", "z_n_wall", "R_z_wall2", "r_corner", "z_corner"):
            m[k] = nan
        m["wall_nodes"] = 0
        m["neck_index"] = -1
        m["up_index"], m["down_index"] = -1, -1
        m["up_born"], m["down_born"] = False, False

        # before the cut: the neck, the edge of the floor, and which of them is the bottom scale
        # (the neck of the pocket while there is one no wider than the floor; otherwise the
        # floor edge). The size floor may follow that scale
        neck = find_neck(c) if st.phase == "pre" else None
        for k in ("r_floor", "z_floor", "ur_floor", "uz_floor", "bottom_radius"):
            m[k] = nan
        m["floor_index"], m["bottom_index"], m["bottom_kind"] = -1, -1, 0
        # the free surface on the axis and the jet base, in both phases
        ref = s.r_cut if s.r_cut is not None else s.h_floor
        rise_tol = s.rise_tol if s.rise_tol is not None else s.rise_tol_factor * ref
        up = jet_base(c, r_search=s.r_search, rise_tol=rise_tol, upward=True)
        kf = floor_edge(c.r, c.z, r_max=s.r_search)
        if kf is not None and kf > 0 and c.z[kf] < s.cut_z_max:
            m.update(r_floor=float(c.r[kf]), z_floor=float(c.z[kf]), ur_floor=float(c.ur[kf]),
                     uz_floor=float(c.uz[kf]), floor_index=kf)
        if st.phase == "pre":
            necked = neck is not None and neck.z_n < s.cut_z_max
            if necked and not (m["floor_index"] > 0 and m["r_floor"] < neck.r_n):
                m.update(bottom_radius=neck.r_n, bottom_index=neck.index, bottom_kind=1)
            elif m["floor_index"] > 0:
                m.update(bottom_radius=m["r_floor"], bottom_index=m["floor_index"], bottom_kind=2)
        else:
            # after the cut: the jet-base radius (kind 3) once the jet stands free_jet_aspect
            # base radii (by default a quarter) above its base; before that the floor edge (kind
            # 2), so that a shallow dimple of a cap or of a flat floor is not taken for a base
            aspect = s.free_jet_aspect if s.free_jet_aspect is not None else 0.25
            standing = up.jet_born and up.r_j > 0 and up.z_tip - up.z_b > aspect * up.r_j
            if standing or (up.jet_born and up.r_j > 0 and not m["floor_index"] > 0):
                m.update(bottom_radius=up.r_j, bottom_index=up.index, bottom_kind=3)
            elif m["floor_index"] > 0:
                m.update(bottom_radius=m["r_floor"], bottom_index=m["floor_index"],
                         bottom_kind=2)
        self._follow_floor(m["bottom_radius"])

        # the size field and the two rebuild measures
        floor = pb.active_mesh_template().h_floor
        m["floor"] = float(floor) if floor is not None else s.h_floor
        m["corner_joins"], m["corner_gas"] = st.corner_joins, st.corner_gas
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

        m.update(z_tip=up.z_tip, uz_tip=up.uz_tip)
        m["up_born"], m["up_index"] = up.jet_born, up.index
        m["rise"] = up.z_tip - up.z_b
        if up.jet_born:
            q, v = self._flux(up.r_j, up.z_b)
            m.update(r_j=up.r_j, z_b=up.z_b, Q_j=q, V_j=v, q_l=self._line_flux(up.r_j, up.z_b))

        if st.phase == "pre":
            if neck is not None:
                m.update(r_n=neck.r_n, z_n=neck.z_n, ur_n=neck.ur_n, uz_n=neck.uz_n, R_z=neck.R_z,
                         z_n_fit=neck.z_fit, neck_index=neck.index)
                # the wall fit of the axial curvature (two windows) and the pocket's corner
                R1, z1, n1 = wall_curvature(c.r, c.z, neck.index, s.wall_windows[0])
                R2, _, _ = wall_curvature(c.r, c.z, neck.index, s.wall_windows[1])
                kc = pocket_corner(c.r, c.z, neck.index)
                m.update(R_z_wall=R1, z_n_wall=z1, wall_nodes=n1, R_z_wall2=R2,
                         r_corner=float(c.r[kc]), z_corner=float(c.z[kc]))
            ell = ell_rate = scale_geom
            m["rate_key"] = "pre"
        else:
            m["R_tip"] = tip_curvature_radius(c)
            scale_floor = self._scale_floor()
            tip_floor = max(s.elements_per_scale * s.h_floor, scale_floor)
            local = s.post_scale == "local"
            ell, ell_rate = post_cut_scales((m["r_j"],), (m["R_tip"],),
                                            ref=math.inf if local else ref,
                                            tip_floor=tip_floor, scale_floor=scale_floor)
            if not math.isfinite(ell_rate):
                # no jet base yet: the rate scale is the cut radius, as in the library (the
                # tip radius of curvature is not a rate scale: it passes through infinity when
                # the cap reverses into the jet)
                ell_rate = max(ref, scale_floor)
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
        m["wedge"] = None
        if st.phase == "post":
            f = fold_gap(c.r, c.z, r_max=radius)
            if f.score < m["fold_score"]:
                m["fold_score"], m["fold_gap"], m["fold_r"], m["fold_z"] = f.score, f.gap, f.r, f.z
                m["fold"] = (len(chains) - 1, f.i, f.j)
            if s.pocket_corner == "join":
                # a closing gas wedge (at the jet base, where the cavity wall overhangs the
                # jet): joined as before the cut, with the same ratio and removal radius
                w = closing_wedge(c.r, c.z, r_max=radius, ratio=s.corner_ratio, stop=s.fold_stop)
                if w is not None and w.encloses_left:
                    m["wedge"] = w
            m["recut"] = self._recut_candidate(c, m)
            if s.post_pits:
                # a gas pit on the axis whose wall closes onto it within fold_stop element
                # lengths: found here, closed by the inherited _handle_pits (the library's
                # pit closure, which never cuts through the liquid). Stage 1 evaluated this fold
                # only before the cut, where nothing acts on it
                f = axis_fold(c.r, c.z, r_max=radius, stop=s.fold_stop, upward=True)
                m["tip_folds"]["upward"] = f
                m["pit_score"] = f.score
        else:
            # before the cut: a closing gas fold of the cavity bottom (the chain from the axis up
            # to cut_z_max). A fold across liquid, the film of the bursting cap, is not one.
            above = np.flatnonzero(c.z >= s.cut_z_max)
            K = int(above[0]) if len(above) else len(c)
            f = closing_wedge(c.r[:K], c.z[:K], r_max=s.r_search, ratio=s.corner_ratio,
                              stop=s.pocket_fold_stop or s.fold_stop) if K >= 5 else None
            if f is not None:
                # gas between the faces, not a liquid sheet (the film of the bursting cap). Stage
                # 1 ("cut") locates the midpoint of the pair in the mesh; a wedge closed to less
                # than the location tolerance is then taken for liquid, so the join and the
                # diagnostic mode use the side of the chain the wedge encloses instead
                if s.pocket_corner == "cut":
                    _, _, in_liquid = pb.velocity_at([(f.r, f.z)])
                else:
                    in_liquid = not f.encloses_left
                if not in_liquid:
                    m["fold_score"], m["fold_gap"], m["fold_r"], m["fold_z"] = (f.score, f.gap,
                                                                                 f.r, f.z)
                    m["fold"] = (0, f.i, f.j)
                    m["wedge"] = f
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
        # before the cut: the bottom scale of the cavity (the neck radius, or the floor edge
        # without a neck), every snapshot_rn_decades of it
        r_n = m.get("bottom_radius", math.nan)
        if st.phase == "pre" and math.isfinite(r_n) and r_n > 0:
            last = st.last_snapshot_rn
            if st.snapshots == before and (
                    not math.isfinite(last)
                    or abs(math.log10(r_n / last)) >= s.snapshot_rn_decades):
                self._snapshot(m, "neck-radius")
            if st.snapshots != before:
                st.last_snapshot_rn = r_n

    # ------------------------------------------------------------------ the cut

    def _cut_due(self, m: dict) -> str | None:
        """Why the neck of ``m`` is to be cut now (``"neck"`` or ``"fold"``, module docstring), or
        None. The neck must lie below ``cut_z_max``, be closing, be traversed upwards along the
        chain and have gas on its axis side."""
        s = self.s
        if s.r_cut is None or m.get("axis_crossing"):
            return None
        if m.get("bottom_kind") == 2 and s.pocket_end == "absorb":
            # no pocket: the floor of the cavity bottom, once its edge is narrower than the
            # landing radius, closing and rising (trigger "floor")
            if (m["r_floor"] < s.cut_landing * s.r_cut and m["ur_floor"] < 0
                    and m["uz_tip"] > 0):
                return "floor"
            return None
        if not math.isfinite(m["r_n"]):
            return None
        if not (m["z_n"] < s.cut_z_max and m["ur_n"] < 0):
            return None
        c, i = m["chains"][-1], m["neck_index"]
        if not (2 <= i < len(c) - 2 and c.z[i + 2] > c.z[i - 2]):
            return None
        # the closing corner cuts the neck in stage 1 ("cut"); with "join" only when the join was
        # refused; never with "none"
        fold_cuts = s.pocket_corner == "cut" or (s.pocket_corner == "join"
                                                 and m.get("corner_refused") is not None)
        if m["r_n"] < s.cut_landing * s.r_cut:
            trigger = "neck"
        elif (fold_cuts and m.get("fold") is not None and max(m["fold"][1:]) < i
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
        r_eff = (max(s.r_cut, s.fold_cut_margin * m["r_n"]) if trigger == "fold" else s.r_cut)
        h_cut = max(self._post_floor(), min(m["h_focus"], r_eff / s.elements_per_scale))
        # the node below which the chain is replaced: the neck, or the floor edge without one
        index = m["floor_index"] if trigger == "floor" else m["neck_index"]
        try:
            plan = plan_upper_cut(c.r, c.z, index, r_eff, spacing=h_cut)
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
        st.entrapped = trigger != "floor"  # a floor cut removes no pocket
        st.bubble_volume = plan.bubble["volume"] if st.entrapped else 0.0
        st.recut_ref = math.inf
        after = self.measure()
        st.recut_ref = self._cap_scale(after, plan.r_splice)
        after["recut"] = None
        sigma = pb.phys.surface_tension
        rec = {"trigger": trigger, "r_cut": s.r_cut, "r_cut_effective": r_eff,
               "scale_floor": self._scale_floor(), "h_floor_post": self._post_floor(),
               "time_at_cut": m["time"], "r_n_at_cut": m["r_n"], "z_n_at_cut": m["z_n"],
               "z_n_fit_at_cut": m["z_n_fit"], "ur_n_at_cut": m["ur_n"], "R_z_at_cut": m["R_z"],
               "uz_n_at_cut": m["uz_n"], "R_z_wall_at_cut": m["R_z_wall"],
               "R_z_wall2_at_cut": m["R_z_wall2"], "wall_nodes_at_cut": m["wall_nodes"],
               "r_corner_at_cut": m["r_corner"], "z_corner_at_cut": m["z_corner"],
               "r_floor_at_cut": m["r_floor"], "z_floor_at_cut": m["z_floor"],
               "ur_floor_at_cut": m["ur_floor"], "uz_floor_at_cut": m["uz_floor"],
               "bottom_radius_at_cut": m["bottom_radius"], "bottom_kind": m["bottom_kind"],
               "pocket_end": s.pocket_end, "pockets_closed": st.pockets_closed,
               "pocket_closed_r_n": st.pocket_closed_rn,
               "pocket_corner": s.pocket_corner, "corner_joins": st.corner_joins,
               "corner_gas_volume": st.corner_gas, "corner_area_removed": st.corner_area,
               "floor_at_cut": m["floor"], "h_cut": h_cut, "h_min_at_cut": m["h_min"],
               "elements_at_cut": m["elements"], "dt_event": st.dt_event,
               "U_at_cut": m["U"], "step_at_cut": st.step,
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

    # ------------------------------------------------------------------ cuts after the first

    def _recut_candidate(self, c, m: dict) -> tuple | None:
        """What is to be cut again after the first cut (``recut``), or None: ``(kind, node,
        radius, width)``. ``"floor"``: the edge of a floor (or of the last cap) under a gas tube,
        narrower than ``cut_landing`` times the cut radius; the cap is then ``r_cut`` wide, or,
        once the floor is narrower than ``cut_landing`` times the smallest resolved scale
        ``post_scale_floor r_cut``, that scale wide. ``"base"``: the base of a young jet (it
        stands ``free_jet_aspect`` base radii above its base) narrower than ``cut_landing``
        times the smallest resolved scale; the cap is then that scale wide: a jet is left alone
        while it is resolved. In every case the bottom must also be narrower than
        ``cut_landing`` times what it was right after the last cut or at the last refused one (a
        fresh cap, whose own edge lies inside its width, is not cut at once), move inwards, and
        the free surface on the axis must rise."""
        s, st = self.s, self.state
        if not s.recut or s.r_cut is None or st.recuts >= s.max_recuts:
            return None
        b, k, kind = m["bottom_radius"], m["bottom_index"], m["bottom_kind"]
        if kind not in (2, 3) or not (math.isfinite(b) and b > 0 and 0 < k < len(c) - 2):
            return None
        # a closing gas tube over a floor is cut at the cut radius; once the floor, or the base
        # of a young jet, is narrower than the smallest resolved scale, at that scale
        if not (c.ur[k] < 0 and m["uz_tip"] > 0):
            return None
        what = "floor" if kind == 2 else "base"
        resolved = self._scale_floor()
        if b < s.cut_landing * min(resolved, st.recut_ref):
            return (what, int(k), float(b), float(resolved))
        if kind == 2 and b < s.cut_landing * min(s.r_cut, st.recut_ref):
            return (what, int(k), float(b), float(s.r_cut))
        return None

    @staticmethod
    def _cap_scale(after: dict, r_splice: float) -> float:
        """The bottom scale right after a cut, the reference of the next one: that of the
        measurement ``after`` (the edge of the fresh cap), or the splice radius without one."""
        b = after.get("bottom_radius", math.nan)
        return float(b) if math.isfinite(b) and b > 0 else float(r_splice)

    def _recut(self, m: dict) -> dict:
        """Cut again (``recut``): the chain below the first node at least ``r_cut`` wide above
        the candidate of ``m["recut"]`` is replaced by a cap, as in the first cut; the region
        between the old surface and the cap becomes liquid at rest and the history restarts
        impulsively. The time since the cut keeps its origin. A ``recut`` event records what was
        cut and the budgets: the net volume added to the liquid (gas turned into liquid, less
        any liquid of a young jet that stood above the cap), the area removed and the cap's, the
        kinetic energy before, after the transfer and after the stilling."""
        s, st, pb = self.s, self.state, self.pb
        what, index, radius, width = m["recut"]
        c = m["chains"][-1]
        before = {k: m[k] for k in self._BUDGETS}
        h_cut = max(self._post_floor(), min(m["h_focus"], width / s.elements_per_scale))
        try:
            plan = plan_upper_cut(c.r, c.z, index, width, spacing=h_cut)
        except ValueError as exc:
            if self._recut_refusal != str(exc):
                self._recut_refusal = str(exc)
                self._event("recut-deferred", m, error=str(exc), what=what, radius=radius)
            return m
        if not plan.gas_volume_removed > 0:
            # the cap would remove more liquid than the gas it turns into liquid: what is
            # narrowing is no longer a gas tube but the bowl of the last cap filling with the
            # liquid that flows in, and a cut there would be a sink of that liquid. Refused; the
            # next attempt waits until the bottom is narrower again by the landing fraction
            st.recut_ref = min(st.recut_ref, radius)
            st.recuts_refused += 1
            self._event("recut-refused", m, why="the cap would remove more liquid than gas",
                        what=what, radius=radius, width=width, r_splice=plan.r_splice,
                        volume_added=plan.gas_volume_removed, refused=st.recuts_refused)
            return dict(m, recut=None)
        self._recut_refusal = None
        pb.active_mesh_template().pending_chains = [plan.upper]
        pb.force_remesh(interpolator=self._located_interpolator())
        self._after_rebuild(m, "recut")
        ke_transfer = pb.observables()["kinetic_energy"]
        stilled = pb.still_region(plan.loop, (plan.bubble["z_bottom"], plan.z_upper_tip), tol=1e-9)
        ke_stilled = pb.observables()["kinetic_energy"]
        self._restart_impulsive(m)
        st.recuts += 1
        st.recut_volume += plan.gas_volume_removed
        st.recut_ref = math.inf
        after = self.measure()
        st.recut_ref = self._cap_scale(after, plan.r_splice)
        after["recut"] = None
        sigma = pb.phys.surface_tension
        self._event(
            "recut", m, recuts=st.recuts, what=what, radius=radius, r_cut=s.r_cut, width=width,
            bottom_radius_after=after["bottom_radius"], recut_ref=st.recut_ref,
            r_splice=plan.r_splice, z_splice=plan.z_splice, z_upper_tip=plan.z_upper_tip,
            cap_height=plan.cap_height, removed_nodes=plan.removed_nodes,
            volume_added=plan.gas_volume_removed, area_removed=plan.area_removed,
            cap_area=plan.cap_area, z_tip=m["z_tip"], uz_tip=m["uz_tip"],
            tip_above_cap=m["z_tip"] - plan.z_upper_tip, rise=m["rise"], Q_j=m["Q_j"],
            stilled_nodes=stilled, kinetic_energy_before=before["kinetic_energy"],
            kinetic_energy_transferred=ke_transfer, kinetic_energy_stilled=ke_stilled,
            floor=m["floor"], dt_event=st.dt_event, base_before=self._bases(m),
            base_after=self._bases(after),
            volume_transfer_error=after["volume"] - before["volume"] - plan.gas_volume_removed,
            surface_energy_transfer_error=after["surface_energy"] - before["surface_energy"]
                                          + sigma * (plan.area_removed - plan.cap_area),
            before=before, after={k: after[k] for k in before})
        return after

    # ------------------------------------------------------------------ the corner wedge

    FOLD_AT_END = "the fold reaches the end of its chain"
    # a second attempt at a refused join removes nodes within this fraction of the distance from
    # the contact to the nearer end of the chain (the apex of the jet, for a crease at its foot)
    FOLD_END_FRACTION = 0.7

    def _merge(self, m: dict) -> dict | None:
        """The library's join of a closing gas fold, with a second attempt when the fold lies
        so near the apex that the standard removal radius (twice the gap plus eight node
        spacings) would take the apex with it: at the birth of a jet the crease at its foot can
        be a few nodes from the axis. The removal radius is then ``FOLD_END_FRACTION`` of the
        distance to the end of the chain; every other check of the join is unchanged. Recorded as
        ``fold-narrow-join``. Still refused when that radius is smaller than the gap plus two
        node spacings. A join the standard radius allows is never altered."""
        after = super()._merge(m)
        if not self.s.fold_narrow_join:
            return after
        if after is not None or self._fold_refusal != self.FOLD_AT_END:
            return after
        k, i, j = m["fold"]
        P = np.column_stack([m["chains"][k].r, m["chains"][k].z])
        mid = 0.5 * (P[i] + P[j])
        gap = float(np.hypot(*(P[i] - P[j])))
        ds = np.hypot(*np.diff(P, axis=0).T)
        h = float(np.median(np.concatenate([ds[max(0, i - 3):i + 3], ds[max(0, j - 3):j + 3]])))
        trim = self.FOLD_END_FRACTION * min(float(np.hypot(*(P[0] - mid))),
                                            float(np.hypot(*(P[-1] - mid))))
        if trim < gap + 2.0 * h:
            return None
        standard = _base_driver.plan_merge
        self._fold_refusal = None
        _base_driver.plan_merge = lambda r, z, a, b: standard(r, z, a, b, trim=trim)
        try:
            after = super()._merge(m)
        finally:
            _base_driver.plan_merge = standard
        if after is not None:
            self._event("fold-narrow-join", m, trim=trim, trim_standard=2.0 * gap + 8.0 * h,
                        fold_r=float(mid[0]), fold_z=float(mid[1]), gap=gap, spacing=h)
        return after

    def _join_corner(self, m: dict) -> dict | None:
        """Join the two faces of the closing gas wedge at the pocket's corner
        (:func:`bursting_fem.corner.plan_corner_join`); None if refused, with the reason in
        ``self._corner_refusal``.

        The closed part of the wedge is removed and replaced by a fillet; the gas it held becomes
        liquid, which starts at rest (the library's rule for a merged gas pocket; with
        ``corner_keep_surface_velocity`` the free-surface nodes across it keep the velocity
        transferred to them). The history restarts impulsively with a BDF1 step, as after the
        cut. A ``corner-join`` event records the neck at that instant, the gas volume and the
        area removed, the kinetic energy before the join, after the transfer and after the
        stilling, and the global budgets on both sides."""
        s, st, pb = self.s, self.state, self.pb
        w = m.get("wedge")
        c = m["chains"][-1]
        self._corner_refusal = None
        if w is None:
            return None
        where = {"fold_r": w.r, "fold_z": w.z, "gap": w.gap, "score": w.score}
        if st.corner_joins >= s.max_corner_joins:
            self._corner_refusal = "max_corner_joins"
        # a wedge that starts below the neck must end below it: the join leaves the neck alone
        neck_index = m["neck_index"] if (math.isfinite(m["r_n"]) and m["z_n"] < s.cut_z_max
                                         and m["neck_index"] > w.i_out) else None
        join = None
        absorbed = None
        if self._corner_refusal is None:
            try:
                join = plan_corner_join(c.r, c.z, w, s.corner_trim, keep_above=neck_index)
            except ValueError as exc:
                self._corner_refusal = str(exc)
            if (join is None and neck_index is not None and s.pocket_end == "absorb"
                    and self._corner_refusal == "the wedge reaches the neck"):
                # the pocket has become as short as the wedge is long: the join takes the neck
                # with it, which ends the pocket; the collapse goes on at the floor
                try:
                    join = plan_corner_join(c.r, c.z, w, s.corner_trim)
                    self._corner_refusal = None
                    k = m["neck_index"]
                    absorbed = {"r_n": m["r_n"], "z_n": m["z_n"], "ur_n": m["ur_n"],
                                "uz_n": m["uz_n"], "height": m["z_n"] - m["z_tip"],
                                "r_corner": m["r_corner"], "z_tip": m["z_tip"],
                                "uz_tip": m["uz_tip"],
                                "pocket_volume": revolved_volume(c.r[:k + 1], c.z[:k + 1]),
                                "pocket_area": revolved_area(c.r[:k + 1], c.z[:k + 1])}
                except ValueError as exc:
                    self._corner_refusal = str(exc)
        probe_liquid = probe_points = 0
        if join is not None:
            # the removed loop must hold gas: a liquid lobe would be deleted instead. The side
            # of the chain it lies on decides (Wedge.encloses_left); the interior points found
            # in the mesh are recorded, because points in a wedge closed to less than the
            # location tolerance can be found in the liquid next to it
            if not w.encloses_left:
                self._corner_refusal = "liquid lobe"
            probe = interior_points(join.plan.loop)
            if len(probe):
                ur, _, _ = pb.velocity_at([tuple(q) for q in probe])
                probe_points, probe_liquid = len(probe), int(np.sum(np.isfinite(ur)))
        if self._corner_refusal is not None:
            self._event("corner-join-refused", m, why=self._corner_refusal, **where)
            return None
        plan = join.plan
        before = {key: m[key] for key in self._BUDGETS}
        tmpl = pb.active_mesh_template()
        tmpl.pending_chains = [plan.chain]  # the template meshes the last chain (the main one)
        pb.force_remesh(interpolator=self._located_interpolator())
        self._after_rebuild(m, "corner-join")
        ke_transfer = pb.observables()["kinetic_energy"]
        keep = s.corner_keep_surface_velocity
        stilled = pb.still_liquid_in(plan.loop, keep_surface=keep)
        ke_stilled = pb.observables()["kinetic_energy"]
        self._restart_impulsive(m)
        st.corner_joins += 1
        st.corner_gas += join.gas_volume
        st.corner_area += join.area_removed - join.bridge_area
        if absorbed is not None:
            st.pockets_closed += 1
            st.pocket_closed_rn = float(m["r_n"])
        after = self.measure()
        sigma = pb.phys.surface_tension
        if absorbed is not None:
            self._event("pocket-closed", m, pockets_closed=st.pockets_closed, **absorbed,
                        gas_volume=join.gas_volume, trim=join.trim,
                        r_floor_after=after["r_floor"], r_n_after=after["r_n"],
                        bottom_kind_after=after["bottom_kind"])
        self._event(
            "corner-join", m, joins=st.corner_joins, **where, neck_absorbed=absorbed is not None,
            pairs=w.pairs, gap_outer=w.gap_out, probe_points=probe_points,
            probe_points_in_liquid=probe_liquid, trim=join.trim, r_apex=join.r_apex,
            z_apex=join.z_apex, removed_nodes=plan.removed, bridge_nodes=len(join.bridge) - 2,
            gas_volume=join.gas_volume, area_removed=join.area_removed,
            bridge_area=join.bridge_area, stilled_nodes=stilled, surface_velocity_kept=keep,
            kinetic_energy_before=before["kinetic_energy"],
            kinetic_energy_transferred=ke_transfer, kinetic_energy_stilled=ke_stilled,
            ur_n=m["ur_n"], uz_n=m["uz_n"], R_z_wall=m["R_z_wall"], z_tip=m["z_tip"],
            uz_tip=m["uz_tip"], floor=m["floor"], dt_event=st.dt_event,
            r_n_after=after["r_n"], ur_n_after=after["ur_n"], uz_tip_after=after["uz_tip"],
            phase=st.phase, base_before=self._bases(m), base_after=self._bases(after),
            volume_transfer_error=after["volume"] - before["volume"] - join.gas_volume,
            surface_energy_transfer_error=after["surface_energy"] - before["surface_energy"]
                                          + sigma * (join.area_removed - join.bridge_area),
            before=before, after={key: after[key] for key in self._BUDGETS})
        return after

    def _handle_corner(self, m: dict, max_per_step: int = 4) -> dict:
        """With ``pocket_corner = "join"``, join the closing wedge of the cavity bottom before
        the cut, at most ``max_per_step`` times in a row. A refused join leaves the wedge and
        puts the reason in ``m["corner_refused"]``: the neck is then cut there if it is narrow
        enough (the stage-1 rule), and otherwise the run stops on the closing fold."""
        s = self.s
        if s.pocket_corner != "join":
            return m
        for _ in range(max_per_step):
            if m.get("wedge") is None:
                break
            joined = self._join_corner(m)
            if joined is None:
                m = dict(m, corner_refused=self._corner_refusal or "refused")
                break
            m = joined
        return m

    def _handle_events(self, m: dict, rounds: int = 4) -> dict:
        m = self._handle_corner(m)
        return super()._handle_events(m, rounds)

    def _free_jet_due(self, m: dict) -> bool:
        """Whether the post phase is to start without a cut: the free surface on the axis rises
        and stands above the jet base by ``free_jet_rise`` (stage 1), or, with
        ``free_jet_aspect``, by that many base radii once it has also passed the height of the
        neck of the pocket, if there is one: the floor of the cavity bottom has then become a
        jet that rises through the open neck, and there is nothing left to cut."""
        s = self.s
        if not (m["up_born"] and m["uz_tip"] > 0):
            return False
        if m["rise"] > s.free_jet_rise:
            return True
        if s.free_jet_aspect is None or not m["r_j"] > 0:
            return False
        through = m.get("bottom_kind") != 1 or m["z_tip"] > m["z_n"]
        return bool(through and m["rise"] > s.free_jet_aspect * m["r_j"])

    def _free_jet(self, m: dict) -> dict:
        """Start the post phase without a cut: the cavity bottom has reversed into a jet without
        entrapping a bubble. ``cut_diagnostics.json`` is written with the trigger ``"none"`` and
        the state at that instant, so that every run that reaches the jet has one record."""
        s, st, pb = self.s, self.state, self.pb
        self.save_state("prejet")
        self._snapshot(m, "prejet")
        st.phase = "post"
        pb.active_mesh_template().pinched = True
        self._apply_floor()
        st.t_cut = self._t()
        st.cut_offset, st.cut_internal = pb.time_offset, pb.internal_time()
        st.ell_prev = math.nan
        st.recut_ref = math.inf  # no cap: the first cut after this is at cut_landing r_cut
        rec = {"trigger": "none", "r_cut": s.r_cut, "r_cut_effective": None,
               "scale_floor": self._scale_floor(), "h_floor_post": self._post_floor(),
               "time_at_cut": m["time"], "r_n_at_cut": m["r_n"], "z_n_at_cut": m["z_n"],
               "ur_n_at_cut": m["ur_n"], "uz_n_at_cut": m["uz_n"],
               "R_z_wall_at_cut": m["R_z_wall"], "r_corner_at_cut": m["r_corner"],
               "r_floor_at_cut": m["r_floor"], "bottom_radius_at_cut": m["bottom_radius"],
               "bottom_kind": m["bottom_kind"], "z_bottom_at_cut": m["z_tip"],
               "uz_bottom_at_cut": m["uz_tip"], "r_j_at_cut": m["r_j"], "z_b_at_cut": m["z_b"],
               "rise_at_cut": m["rise"], "Q_j_at_cut": m["Q_j"],
               "pocket_corner": s.pocket_corner, "pocket_end": s.pocket_end,
               "corner_joins": st.corner_joins, "corner_gas_volume": st.corner_gas,
               "corner_area_removed": st.corner_area, "pockets_closed": st.pockets_closed,
               "pocket_closed_r_n": st.pocket_closed_rn, "floor_at_cut": m["floor"],
               "h_min_at_cut": m["h_min"], "elements_at_cut": m["elements"], "U_at_cut": m["U"],
               "step_at_cut": st.step, "gas_volume_removed": 0.0, "bubble_model": pb.phys.bubble,
               "bubble": None, "before": {k: m[k] for k in self._BUDGETS}}
        (self.out / "cut_diagnostics.json").write_text(json.dumps(rec, indent=1, default=float))
        self._event("jet-without-entrapment", m, rise=m["rise"], z_tip=m["z_tip"],
                    uz_tip=m["uz_tip"], r_n_at_start=m["r_n"],
                    bottom_radius=m["bottom_radius"], bottom_kind=m["bottom_kind"])
        after = self.measure()
        self._snapshot(after, "postjet")
        self.save_state("postjet")
        return after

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
            if (m.get("fold") is not None and s.pocket_corner != "none"
                    and self._cut_due(m) is None):
                # a closing gas fold of the cavity bottom that no cut and no join removes
                rec = {"reason": "self-contact-approach", "fold_score": m["fold_score"],
                       "fold_gap": m["fold_gap"], "fold_r": m["fold_r"], "fold_z": m["fold_z"],
                       "r_n": r_n if math.isfinite(r_n) else None}
                if m.get("corner_refused"):
                    rec["corner_refused"] = m["corner_refused"]
                return rec
            return None
        tau = self._tau()
        if tau >= s.t_post_end:
            return {"reason": "post-cut-end", "t_after_cut": tau}
        if s.r_j_end is not None and math.isfinite(m["r_j"]) and m["r_j"] >= s.r_j_end:
            return {"reason": "jet-radius-end", "r_j": m["r_j"], "t_after_cut": tau}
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
        if st.phase == "post" and s.post_scale == "local":
            dt = self._growth_limited(dt, t, m)
        dt = self._rate_limited(dt, t, m)
        dt = min(dt, s.growth * st.dt_prev) if st.dt_prev is not None else min(dt, s.dt0)
        return self._to_wanted_time(dt, t)

    def _to_wanted_time(self, dt: float, t: float) -> float:
        """``dt`` shortened so that a step ends at the next time of ``snapshot_tau``."""
        s, st = self.s, self.state
        if st.phase != "post" or not math.isfinite(st.t_cut):
            return dt
        for tau in s.snapshot_tau:
            gap = tau - (t - st.t_cut)
            if gap > 1e-6 * tau:
                return gap if dt >= gap else (0.5 * gap if dt > 0.5 * gap else dt)
        return dt

    def _wanted_time_reached(self) -> bool:
        st = self.state
        if st.phase != "post" or not math.isfinite(st.t_cut):
            return False
        return any(abs(self._t() - st.t_cut - tau) <= 1e-6 * tau for tau in self.s.snapshot_tau)

    def _growth_limited(self, dt: float, t: float, m: dict) -> float:
        """``dt`` limited by the relative growth of the rate scale (the jet-base radius) per step,
        ``post_rate``: the counterpart of the shrink-rate limit for the jet, whose capillary
        limit no longer holds the step at the cut scale (``post_scale = "local"``). As there, a
        changed definition of the rate scale gives no limit."""
        s, st = self.s, self.state
        if not math.isfinite(st.ell_prev) or (st.rate_key and st.rate_key != m["rate_key"]):
            return dt
        if not math.isfinite(m["r_j"]):
            return dt  # no jet base: the rate scale is a constant
        span = st.span_prev if st.span_prev > 0 else t - st.t_prev
        rate = (m["ell_rate"] - st.ell_prev) / span if span > 0 else 0.0
        if rate > 0:
            dt = min(dt, s.post_rate * m["ell_rate"] / rate)
        return dt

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
            # a jet already rising through the neck is not cut (free_jet_aspect)
            free = st.phase == "pre" and self._free_jet_due(m)
            trigger = self._cut_due(m) if st.phase == "pre" and not free else None
            if trigger is not None:
                m = self._cut(m, trigger)
                if st.phase == "pre" and m["r_n"] < 0.2 * s.r_cut:
                    stop = {"reason": "cut-impossible", "r_n": m["r_n"]}
                    break
            elif free:
                m = self._free_jet(m)
            elif st.phase == "post" and m.get("recut") is not None:
                m = self._recut(m)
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
            if self._wanted_time_reached():
                self._snapshot(m, "wanted-time")
                self.save_state()
            self._maybe_snapshot(m)
            if self._maybe_remesh(m) or self._quality_rebuild(m, len(subs)):
                m = self.measure()
            m["dissipated"] = st.dissipated
            st.dissipation_prev = m["dissipation"]
            if self._t() - st.last_state_t >= s.state_dt or self._state_due():
                self.save_state()
        self._event("stop", m, **stop)
        self._snapshot(m, "stop")
        self.save_state("final")
        return {"stop": stop, "steps": st.step, "remesh_count": pb.remesh_count,
                "t_cut": st.t_cut, "phase": st.phase, "snapshots": st.snapshots,
                "entrapped": st.entrapped, "bubble_volume": st.bubble_volume,
                "corner_joins": st.corner_joins, "corner_gas_volume": st.corner_gas,
                "corner_area_removed": st.corner_area, "pockets_closed": st.pockets_closed,
                "pocket_closed_r_n": st.pocket_closed_rn, "recuts": st.recuts,
                "recut_volume": st.recut_volume, "recuts_refused": st.recuts_refused,
                "fold_merges": st.merges, "merged_gas_volume": st.merged_gas,
                "tip_trims": st.trims, "trimmed_volume": st.trimmed_volume,
                "tip_pits": st.pits, "pit_volume": st.pit_volume,
                "sheet_openings": st.openings, "opened_volume": st.opened_volume,
                "time_rebases": st.rebases, "time_offset": pb.time_offset,
                "rescues": st.rescues, "dissipated": st.dissipated,
                "wall_s": time.time() - wall_start}


__all__ = ["BurstingDriver", "BurstingSettings", "BurstingState", "DECLARED_STOPS",
           "position_resolution", "smallest_resolved_step", "gauss_disc_points"]
