"""The element-size field on the free surface.

The library refines one region, the interface nodes within a few neck radii of the axis. The
bursting bubble has several small features at once and away from the axis: the rim of the
retracting film, the liquid film itself, the train of capillary waves that travels down the cavity
wall and focuses at its bottom, the neck that entraps the bubble, and the jet. The element size is
therefore a field along the free surface, computed from its shape alone.

At each free-surface node (the nodes include the midside nodes of the quadratic elements):

* ``kappa_1``, the curvature of the meridional curve, from the circle through the node and the
  nodes two places away on either side (one element each way); at an end on the axis the curve is
  continued by its mirror image;
* ``kappa_2 = |t_z|/r``, the azimuthal curvature (``t`` the unit tangent): ``1/r`` on a neck or a
  jet, ``cos(beta)/r`` on a cone of semi-angle ``beta``, zero on a flat surface;
* ``gap``, the distance to the nearest other part of the free surface: the nearest node that is
  farther away along the surface than ``GAP_RATIO`` times the straight distance, or on another
  chain. It is the thickness of a liquid film or of a gas gap.

The required size is

    h_req = clip(min(1/(N max(kappa_1, kappa_2)), gap/N_gap), h_floor, h_cap(r)),

``N`` elements per radius of curvature, ``N_gap`` across a film or gap; ``h_cap`` is
``h_interface`` out to ``r_near`` and grows from there to ``h_far``. The local scale of a node is
``N h_req`` before clipping.

Two fields follow, both graded so that the size grows no faster than ``surface_grading`` per unit
distance from any node (straight distance, so that the two faces of a film grade each other, as
the bulk mesh does):

* ``needed``: ``min_j (h_req_j + g d_ij)``, what the solution needs now;
* ``target``: ``min_j (h_req_j + g max(0, d_ij - B h_req_j))``, the same with a plateau of ``B``
  elements round every node, what a rebuilt mesh is given. A feature can travel about ``B`` of its
  own elements before the mesh must be rebuilt.

The driver rebuilds the mesh when an element is longer than ``refine_ratio`` times ``needed``, or
when the free surface holds ``coarsen_count`` times the elements ``target`` asks for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

GAP_RATIO = 2.5


@dataclass(frozen=True)
class Resolution:
    h_interface: float = 0.02  # cap on the size for r <= r_near (the cavity and its surroundings)
    r_near: float = 1.5
    h_far: float = 0.3  # cap on the far free surface
    far_growth: float = 0.15  # growth of the cap with r beyond r_near
    h_max: float = 0.8  # in the bulk
    grading: float = 0.25  # growth of the bulk size with distance from the free surface
    surface_grading: float = 0.15  # growth along the free surface away from a feature
    elements_per_radius: float = 12.0  # N
    elements_per_gap: float = 3.0  # N_gap
    buffer_elements: float = 6.0  # B
    h_floor: float = 2e-5
    class_ratio: float = 1.25  # size classes of the background field

    def __post_init__(self):
        for name in ("h_interface", "r_near", "h_far", "far_growth", "h_max", "grading",
                     "surface_grading", "elements_per_radius", "elements_per_gap", "h_floor"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.buffer_elements < 0:
            raise ValueError("buffer_elements must be non-negative")
        if not self.class_ratio > 1:
            raise ValueError("class_ratio must exceed 1")
        if not self.h_floor <= self.h_interface <= self.h_far <= self.h_max:
            raise ValueError("need h_floor <= h_interface <= h_far <= h_max")

    def cap(self, r) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        return np.clip(self.h_interface + self.far_growth * (r - self.r_near), self.h_interface,
                       self.h_far)


def _menger(ax, ay, bx, by, cx, cy):
    """Curvature of the circle through three points (arrays)."""
    area2 = np.abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
    d = np.hypot(bx - ax, by - ay) * np.hypot(cx - bx, cy - by) * np.hypot(ax - cx, ay - cy)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(d > 0, 2.0 * area2 / d, 0.0)
    return k


def curvatures(r, z, axis_start: bool, axis_end: bool, stride: int = 2
               ) -> tuple[np.ndarray, np.ndarray]:
    """``(kappa_1, kappa_2)`` at the nodes of a chain (module docstring), both non-negative.

    ``axis_start`` and ``axis_end`` say which ends lie on the axis, where the chain is continued
    by its mirror image; at any other end the values of the nearest interior node are copied."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(r)
    if n < 3:
        return np.zeros(n), np.zeros(n)
    st = stride if n >= 2 * stride + 1 else 1
    # extend by the mirror image (or by nothing) on both sides
    pad_r, pad_z = r, z
    lead = trail = 0
    if axis_start:
        pad_r = np.concatenate([-r[st:0:-1], pad_r])
        pad_z = np.concatenate([z[st:0:-1], pad_z])
        lead = st
    if axis_end:
        pad_r = np.concatenate([pad_r, -r[-2:-st - 2:-1]])
        pad_z = np.concatenate([pad_z, z[-2:-st - 2:-1]])
        trail = st
    m = len(pad_r)
    k1p = np.zeros(m)
    i = np.arange(st, m - st)
    k1p[i] = _menger(pad_r[i - st], pad_z[i - st], pad_r[i], pad_z[i], pad_r[i + st],
                     pad_z[i + st])
    k1p[:st] = k1p[st]
    k1p[m - st:] = k1p[m - st - 1]
    k1 = k1p[lead:m - trail] if trail else k1p[lead:]
    # unit tangent, central differences on the padded chain
    tr = np.gradient(pad_r)
    tz = np.gradient(pad_z)
    norm = np.maximum(np.hypot(tr, tz), 1e-300)
    tzn = (tz / norm)[lead:m - trail] if trail else (tz / norm)[lead:]
    with np.errstate(divide="ignore", invalid="ignore"):
        k2 = np.where(r > 0, np.abs(tzn) / np.maximum(r, 1e-300), k1)
    # next to the axis |t_z|/r is a difference quotient of the same curvature: never let its
    # round-off exceed what the meridional curve shows over the first element
    if axis_start:
        k2[:st] = np.minimum(k2[:st], np.maximum(k1[:st], k2[min(st, n - 1)]))
        k2[0] = k1[0]
    if axis_end:
        k2[-st:] = np.minimum(k2[-st:], np.maximum(k1[-st:], k2[max(n - 1 - st, 0)]))
        k2[-1] = k1[-1]
    return k1, k2


def _pairwise_min(points: np.ndarray, others: np.ndarray, values: np.ndarray, slope: float,
                  buffers: np.ndarray | None, chunk: int = 512) -> np.ndarray:
    """``min_j (values_j + slope max(0, |points_i - others_j| - buffers_j))``."""
    out = np.empty(len(points))
    for a in range(0, len(points), chunk):
        d = np.hypot(points[a:a + chunk, None, 0] - others[None, :, 0],
                     points[a:a + chunk, None, 1] - others[None, :, 1])
        if buffers is not None:
            d = np.maximum(d - buffers[None, :], 0.0)
        out[a:a + chunk] = np.min(values[None, :] + slope * d, axis=1)
    return out


def gaps(chains: list[tuple[np.ndarray, np.ndarray]], chunk: int = 512) -> list[np.ndarray]:
    """Distance from each node to the nearest other part of the free surface (module docstring);
    infinite where there is none."""
    pts, arc, cid = [], [], []
    for k, (r, z) in enumerate(chains):
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        pts.append(np.column_stack([r, z]))
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))]) if len(r) else r
        arc.append(s)
        cid.append(np.full(len(r), k))
    if not pts or not sum(len(p) for p in pts):
        return [np.empty(0) for _ in chains]
    P, S, C = np.vstack(pts), np.concatenate(arc), np.concatenate(cid)
    out = np.full(len(P), np.inf)
    for a in range(0, len(P), chunk):
        d = np.hypot(P[a:a + chunk, None, 0] - P[None, :, 0], P[a:a + chunk, None, 1] - P[None, :, 1])
        along = np.abs(S[a:a + chunk, None] - S[None, :])
        other = (C[a:a + chunk, None] != C[None, :]) | (along > GAP_RATIO * d)
        d = np.where(other, d, np.inf)
        out[a:a + chunk] = np.min(d, axis=1)
    res, start = [], 0
    for p in pts:
        res.append(out[start:start + len(p)])
        start += len(p)
    return res


@dataclass
class SizeField:
    """The size field of a set of chains: per chain, arrays over its nodes."""

    scale: list[np.ndarray]  # N h_req before clipping: the local length scale
    required: list[np.ndarray]
    needed: list[np.ndarray]
    target: list[np.ndarray]

    @property
    def h_min(self) -> float:
        vals = [float(np.min(a)) for a in self.required if len(a)]
        return min(vals) if vals else math.nan

    @property
    def scale_min(self) -> float:
        vals = [float(np.min(a)) for a in self.scale if len(a)]
        return min(vals) if vals else math.nan


def axis_ends(r, tol: float = 1e-9) -> tuple[bool, bool]:
    """Which ends of a chain lie on the axis."""
    r = np.asarray(r, dtype=float)
    if not len(r):
        return False, False
    return bool(abs(r[0]) <= tol), bool(abs(r[-1]) <= tol)


def size_field(chains: list[tuple[np.ndarray, np.ndarray]], res: Resolution,
               h_floor: float | None = None, extra: list[np.ndarray] | None = None) -> SizeField:
    """The size field of ``chains`` (``[(r, z), ...]``; empty chains are allowed).

    ``h_floor`` replaces the floor of ``res`` (the driver raises it after the cut). ``extra``, one
    array per chain, is a further upper bound on the required size at each node (the driver's
    event sizes)."""
    floor = res.h_floor if h_floor is None else float(h_floor)
    gap = gaps(chains)
    scale, required = [], []
    for k, (r, z) in enumerate(chains):
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        if not len(r):
            scale.append(np.empty(0))
            required.append(np.empty(0))
            continue
        k1, k2 = curvatures(r, z, *axis_ends(r))
        kap = np.maximum(np.maximum(k1, k2), 1e-12)
        ell = np.minimum(1.0 / kap, gap[k] * res.elements_per_radius / res.elements_per_gap)
        h = ell / res.elements_per_radius
        if extra is not None and extra[k] is not None and len(extra[k]) == len(h):
            h = np.minimum(h, extra[k])
        scale.append(ell)
        required.append(np.clip(h, floor, res.cap(np.abs(r))))
    P = np.vstack([np.column_stack(c) for c in chains if len(c[0])]) if any(
        len(c[0]) for c in chains) else np.empty((0, 2))
    H = np.concatenate(required) if len(P) else np.empty(0)
    needed_all = _pairwise_min(P, P, H, res.surface_grading, None) if len(P) else H
    target_all = (_pairwise_min(P, P, H, res.surface_grading, res.buffer_elements * H)
                  if len(P) else H)
    needed, target, start = [], [], 0
    for c in chains:
        n = len(c[0])
        needed.append(needed_all[start:start + n])
        target.append(target_all[start:start + n])
        start += n
    return SizeField(scale=scale, required=required, needed=needed, target=target)


def element_lengths(r, z) -> np.ndarray:
    """The local element length at each node of a chain: two node spacings (the nodes include the
    midside nodes of the quadratic elements)."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(r)
    if n < 2:
        return np.zeros(n)
    ds = np.hypot(np.diff(r), np.diff(z))
    h = np.empty(n)
    h[0], h[-1] = 2 * ds[0], 2 * ds[-1]
    h[1:-1] = ds[:-1] + ds[1:]
    return h


def element_count(r, z, h) -> float:
    """``int ds/h`` along a chain: the number of elements a size field asks for."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    if len(r) < 2:
        return 0.0
    ds = np.hypot(np.diff(r), np.diff(z))
    return float(np.sum(ds / (0.5 * (h[1:] + h[:-1]))))


def decimate(r, z, h, keep_fraction: float = 0.6) -> np.ndarray:
    """Indices of the nodes to keep as control points of the rebuilt free surface: interior points
    closer (along the curve) than ``keep_fraction`` times the target size are dropped; the ends
    are always kept."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(r)
    if n <= 3:
        return np.arange(n)
    keep = [0]
    acc = 0.0
    for i in range(1, n - 1):
        acc += float(np.hypot(r[i] - r[i - 1], z[i] - z[i - 1]))
        if acc >= keep_fraction * min(h[keep[-1]], h[i]):
            keep.append(i)
            acc = 0.0
    remaining = acc + float(np.hypot(r[-1] - r[-2], z[-1] - z[-2]))
    if len(keep) > 1 and remaining < 0.3 * keep_fraction * h[-1]:
        keep.pop()
    keep.append(n - 1)
    return np.asarray(keep, dtype=int)


def size_classes(h: np.ndarray, ratio: float) -> list[tuple[float, np.ndarray]]:
    """Group sizes into geometric classes of width ``ratio``: ``[(size, indices), ...]``, each
    class taking the smallest size it holds."""
    h = np.asarray(h, dtype=float)
    if not len(h):
        return []
    base = float(h.min())
    cls = np.floor(np.log(h / base) / math.log(ratio) + 1e-9).astype(int)
    out = []
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        out.append((float(h[idx].min()), idx))
    return out
