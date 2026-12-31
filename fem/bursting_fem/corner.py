"""The gas wedge at the floor-wall corner of the cavity bottom, and the neck above it.

Just before closure the cavity bottom is a short tube: a flat floor that rises, and a wall that
closes radially and overhangs the edge of the floor. The gas between the floor and the overhanging
wall is a wedge whose faces approach each other. The free surface is a material line of a viscous
flow, so the two faces never meet in finite time: the wedge thins without limit, below any element
size. :func:`closing_wedge` finds it with the fold criterion of the library
(:mod:`gravity_collapse.selfcontact`: node pairs whose distance is less than their arclength
separation over ``ratio``, i.e. an interior angle below ``2 asin(1/ratio)``), and
:func:`plan_corner_join` joins its two faces: the closed part, every node between the outermost
closing pair, is removed and replaced by the fillet of :func:`gravity_collapse.selfcontact.
plan_merge`; the gas it held becomes liquid.

:func:`wall_curvature` is the axial radius of curvature of the tube wall at the neck. The library's
fit (:func:`gravity_collapse.geometry.find_neck`) takes every contiguous node within
three neck radii of the axis, which here includes the corner and the floor; this one keeps to the
wall.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gravity_collapse.selfcontact import MergePlan, _fold_pairs, plan_merge

from .cut import revolved_area


@dataclass(frozen=True)
class Wedge:
    """A closing gas wedge of one chain. ``i < j`` is the closing pair whose gap is smallest in
    element lengths (the pair nearest the apex); ``i_out <= i < j <= j_out`` the outermost pair
    round it that scores below the stop: the closed part of the wedge."""

    score: float  # gap of the pair (i, j) in element lengths
    gap: float
    r: float  # midpoint of the pair (i, j)
    z: float
    i: int
    j: int
    i_out: int
    j_out: int
    gap_out: float  # gap of the outermost pair
    pairs: int  # closing pairs below the stop
    # twice the signed area of the polygon through the nodes i_out..j_out, closed by the chord:
    # positive when the chain turns to its left round the apex
    turn: float = math.nan

    @property
    def encloses_left(self) -> bool:
        """Whether the region between the two faces lies to the left of the chain. On a free
        surface ordered from the cavity bottom on the axis to the wall the liquid lies to the
        right, so a wedge that encloses its left holds gas; one that encloses its right is a
        liquid sheet. The test is geometric: it does not locate a point in the mesh, which
        cannot tell the two apart once the faces are closer than the location tolerance."""
        return self.turn > 0


def closing_wedge(r, z, r_max: float, ratio: float = 4.0, stop: float = 2.0,
                  search_elements: float = 6.0) -> Wedge | None:
    """The closing wedge among the nodes with ``r <= r_max``, or None.

    The pair of smallest score is the one :func:`gravity_collapse.selfcontact.fold_gap` returns;
    a wedge is reported only when that score lies below ``stop``. The outermost pair is the pair
    of largest arclength separation among those that score below ``stop`` and enclose it."""
    P = np.column_stack([np.asarray(r, float), np.asarray(z, float)])
    if len(P) < 5:
        return None
    sel = np.flatnonzero(P[:, 0] <= r_max)
    if len(sel) < 5:
        return None
    i, j, D, score, s = _fold_pairs(P, sel, ratio, search_elements)
    if not len(score):
        return None
    k = int(np.argmin(score))
    if not score[k] < stop:
        return None
    a, b = int(i[k]), int(j[k])
    inside = (score < stop) & (i <= a) & (j >= b)
    arc = np.where(inside, s[j] - s[i], -np.inf)
    q = int(np.argmax(arc))
    loop = P[int(i[q]):int(j[q]) + 1]
    x, y = loop[:, 0], loop[:, 1]
    turn = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return Wedge(score=float(score[k]), gap=float(D[k]), r=float(0.5 * (P[a, 0] + P[b, 0])),
                 z=float(0.5 * (P[a, 1] + P[b, 1])), i=a, j=b, i_out=int(i[q]), j_out=int(j[q]),
                 gap_out=float(D[q]), pairs=int(np.sum(inside)), turn=turn)


@dataclass(frozen=True)
class CornerJoin:
    plan: MergePlan
    trim: float  # the radius round the contact within which nodes were removed
    gas_volume: float  # revolved volume of the removed loop
    area_removed: float  # area of the deleted part of the chain
    bridge_area: float  # area of the fillet that replaces it
    bridge: list  # the fillet, from the last kept node before it to the first kept node after
    r_apex: float  # the removed node farthest from the chord between the kept ends
    z_apex: float


def default_trim(r, z, i: int, j: int) -> float:
    """The removal radius of :func:`gravity_collapse.selfcontact.plan_merge` for the pair
    ``(i, j)``: twice the gap plus eight local node spacings."""
    P = np.column_stack([np.asarray(r, float), np.asarray(z, float)])
    ds = np.hypot(*np.diff(P, axis=0).T)
    h = float(np.median(np.concatenate([ds[max(0, i - 3):i + 3], ds[max(0, j - 3):j + 3]])))
    return 2.0 * float(np.hypot(*(P[i] - P[j]))) + 8.0 * h


def plan_corner_join(r, z, wedge: Wedge, trim_factor: float = 1.0,
                     keep_above: int | None = None) -> CornerJoin:
    """Join the two faces of ``wedge`` on the chain ``(r, z)``.

    The nodes between the outermost closing pair, and those within ``trim_factor`` times the
    default removal radius of its contact, are removed and replaced by a fillet. Raises
    ``ValueError`` when the removal reaches an end of the chain, when the joined chain crosses
    itself, or when it reaches node ``keep_above`` (the neck, which a join must leave alone)."""
    r = np.asarray(r, float)
    z = np.asarray(z, float)
    i, j = wedge.i_out, wedge.j_out
    trim = trim_factor * default_trim(r, z, i, j)
    plan = plan_merge(r, z, i, j, trim=trim)
    if keep_above is not None and plan.j0 >= keep_above:
        raise ValueError("the wedge reaches the neck")
    n_bridge = len(plan.chain) - (plan.i0 + 1) - (len(r) - plan.j0)
    bridge = [tuple(p) for p in plan.chain[plan.i0:plan.i0 + n_bridge + 2]]
    br = np.array([p[0] for p in bridge])
    bz = np.array([p[1] for p in bridge])
    seg_r, seg_z = r[plan.i0:plan.j0 + 1], z[plan.i0:plan.j0 + 1]
    # the apex: the removed node farthest from the chord between the kept ends
    cr, cz = seg_r[-1] - seg_r[0], seg_z[-1] - seg_z[0]
    norm = max(math.hypot(cr, cz), 1e-300)
    dist = np.abs(cr * (seg_z - seg_z[0]) - cz * (seg_r - seg_r[0])) / norm
    q = int(np.argmax(dist))
    return CornerJoin(plan=plan, trim=float(trim), gas_volume=float(plan.gas_volume),
                      area_removed=revolved_area(seg_r, seg_z),
                      bridge_area=revolved_area(br, bz), bridge=bridge,
                      r_apex=float(seg_r[q]), z_apex=float(seg_z[q]))


def floor_edge(r, z, r_max: float = math.inf) -> int | None:
    """The edge of the floor of the cavity bottom: the first node from the axis at which the
    chain turns from floor to wall, i.e. the start of the first element (two node spacings)
    whose chord is steeper than 45 degrees. None when there is none within ``r_max``. On a
    rounded bottom of radius of curvature ``rho`` this is the node at ``r = rho/sqrt(2)``; on a
    flat floor that meets a wall, the corner."""
    r = np.asarray(r, float)
    z = np.asarray(z, float)
    n = len(r)
    for k in range(0, n - 2, 2):
        if r[k] > r_max:
            return None
        if abs(z[k + 2] - z[k]) > abs(r[k + 2] - r[k]):
            return k
    return None


def pocket_corner(r, z, neck_index: int) -> int:
    """The floor-wall corner of the pocket below the neck: the node of largest radius between
    the axis and the neck."""
    return int(np.argmax(np.asarray(r, float)[:neck_index + 1]))


def wall_curvature(r, z, i: int, window: float = 1.1, min_nodes: int = 5
                   ) -> tuple[float, float, int]:
    """``(R_z, z_fit, nodes)``: the axial radius of curvature of the wall ``r(z)`` at its neck
    (node ``i``), the height of the fitted minimum and the number of nodes used.

    The fit takes the contiguous nodes round the neck on which the chain is still a wall: ``r``
    at most ``window`` times the neck radius, ``z`` increasing along the chain and ``|dr| <=
    |dz|`` between neighbours. A quartic in ``z`` (a parabola with fewer than nine nodes) is
    fitted and evaluated at its lowest stationary point in the window. ``R_z`` is NaN with fewer
    than ``min_nodes`` nodes or when the fit is not convex there."""
    r = np.asarray(r, float)
    z = np.asarray(z, float)
    nan = math.nan
    n = len(r)
    if not 0 < i < n - 1:
        return nan, nan, 0
    limit = window * r[i]

    def wall(a: int, b: int) -> bool:  # the step from node a up to node b
        dz, dr = z[b] - z[a], r[b] - r[a]
        return dz > 0 and abs(dr) <= dz

    lo = i
    while lo > 0 and r[lo - 1] <= limit and wall(lo - 1, lo):
        lo -= 1
    hi = i
    while hi < n - 1 and r[hi + 1] <= limit and wall(hi, hi + 1):
        hi += 1
    count = hi - lo + 1
    if count < min_nodes:
        return nan, nan, count
    x = z[lo:hi + 1] - z[i]
    scale = float(np.max(np.abs(x)))
    if not scale > 0:
        return nan, nan, count
    x = x / scale
    c = np.polyfit(x, r[lo:hi + 1], 4 if count >= 9 else 2)
    roots = np.roots(np.polyder(c))
    roots = roots[np.isreal(roots)].real
    roots = roots[(roots >= x[0]) & (roots <= x[-1])]
    if len(roots):
        x0 = float(roots[np.argmin(np.polyval(c, roots))])
        z_fit = float(z[i] + x0 * scale)
    else:
        x0, z_fit = 0.0, nan
    curv = float(np.polyval(np.polyder(c, 2), x0)) / scale**2
    return (1.0 / curv if curv > 0 else nan), z_fit, count
