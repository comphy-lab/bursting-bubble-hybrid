"""The cut that removes the entrapped bubble: one cap above the neck, nothing kept below it.

The library's cut (:func:`gravity_collapse.geometry.plan_cut`) replaces the neck by two caps
and keeps both sides, so it needs a node at least as wide as the cut radius on each side of the
neck. Here the gas below the neck is a small pocket that collapses together with the neck: it can
be narrower than the cut radius when the neck is cut, and it is removed whatever its size. Only the
side above the neck is kept.

:func:`plan_upper_cut` takes the pre-pinch chain (from the cavity bottom on the axis to the wall)
and the neck node. The splice is the first node above the neck with ``r >= r_cut``. The chain
below the splice is deleted and replaced by a cap from the splice to the axis
(:func:`gravity_collapse.geometry._cap`: vertical at the splice, flat on the axis, so that the new
surface meets the axis at right angles). The cap is as high as the splice radius, but never
reaches below the old cavity bottom. The gas between the deleted chain and the cap becomes
liquid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gravity_collapse.geometry import _cap, cap_point_count


def revolved_area(r, z) -> float:
    """``2 pi int r ds`` along a polyline."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    return float(np.sum(math.pi * (r[1:] + r[:-1]) * np.hypot(np.diff(r), np.diff(z))))


def revolved_volume(r, z) -> float:
    """``pi int r^2 dz`` along a polyline, signed by its direction in ``z``."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    return float(np.sum(math.pi * 0.5 * (r[1:] ** 2 + r[:-1] ** 2) * np.diff(z)))


@dataclass(frozen=True)
class UpperCut:
    upper: list  # the main free surface after the cut: cap tip on the axis first, wall last
    z_upper_tip: float
    r_splice: float
    z_splice: float
    cap_height: float
    splice_index: int  # index of the splice node in the old chain
    removed_nodes: int
    loop: list  # closed polygon of the gas that becomes liquid (old chain below the splice, cap)
    gas_volume_removed: float  # revolved volume of that polygon
    area_removed: float  # area of the deleted chain
    cap_area: float  # area of the new cap
    bubble: dict  # the pocket below the neck: volume, area, extent


def plan_upper_cut(r, z, neck_index: int, r_cut: float, cap_points: int = 8,
                   spacing: float | None = None) -> UpperCut:
    """Plan the cut of the chain ``(r, z)`` (cavity bottom on the axis first) at its neck.

    Raises ``ValueError`` when the neck is not an interior node narrower than ``r_cut``, when no
    node above the neck is as wide as ``r_cut``, or when the splice does not lie above the neck."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(r)
    if not 0 < neck_index < n - 1:
        raise ValueError("the neck must be an interior node")
    if r[neck_index] >= r_cut:
        raise ValueError("the neck is not narrower than the cut radius")
    hi = neck_index
    while hi < n - 1 and r[hi] < r_cut:
        hi += 1
    if r[hi] < r_cut or hi == n - 1:
        raise ValueError("no splice node above the neck")
    r_hi, z_hi = float(r[hi]), float(z[hi])
    if not z_hi > z[neck_index]:
        raise ValueError("the splice does not lie above the neck")
    z_bottom = float(z[0])
    height = min(r_hi, max(z_hi - z_bottom, 0.2 * r_hi))
    cap = _cap(r_hi, z_hi, height, cap_point_count(r_hi, height, spacing, cap_points),
               upward=False)
    upper = cap[::-1] + [(float(a), float(b)) for a, b in zip(r[hi + 1:], z[hi + 1:])]
    upper.insert(len(cap), (r_hi, z_hi))
    upper[0] = (0.0, upper[0][1])
    cr = np.array([r_hi] + [p[0] for p in cap])
    cz = np.array([z_hi] + [p[1] for p in cap])
    old = revolved_volume(r[:hi + 1], z[:hi + 1])  # gas below the splice height
    cap_volume = abs(revolved_volume(cr, cz))  # gas that stays, under the new cap
    loop = ([(float(a), float(b)) for a, b in zip(r[:hi + 1], z[:hi + 1])]
            + [(float(a), float(b)) for a, b in cap])
    k = neck_index
    bubble = {"volume": revolved_volume(r[:k + 1], z[:k + 1]),
              "area": revolved_area(r[:k + 1], z[:k + 1]),
              "z_bottom": z_bottom, "z_neck": float(z[k]), "r_neck": float(r[k]),
              "r_max": float(np.max(r[:k + 1])),
              "z_at_r_max": float(z[int(np.argmax(r[:k + 1]))]),
              "height": float(z[k] - z_bottom), "nodes": int(k + 1)}
    return UpperCut(upper=upper, z_upper_tip=float(upper[0][1]), r_splice=r_hi, z_splice=z_hi,
                    cap_height=float(height), splice_index=int(hi), removed_nodes=int(hi),
                    loop=loop, gas_volume_removed=float(old - cap_volume),
                    area_removed=revolved_area(r[:hi + 1], z[:hi + 1]),
                    cap_area=revolved_area(cr, cz), bubble=bubble)
