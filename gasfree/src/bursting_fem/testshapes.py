"""Free-surface shapes for verification cases and software tests (not used by production runs)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import j0

J1_ZERO = 3.8317059702075125  # first positive zero of J_1


@dataclass(frozen=True)
class BesselWave:
    """``z = a J_0(k r)`` with ``k = j_{1,1}/R_c``: the gravest axisymmetric standing wave of a
    cylinder of radius ``R_c`` whose free surface meets the wall at right angles. It displaces no
    volume."""

    amplitude: float
    domain_radius: float

    @property
    def wavenumber(self) -> float:
        return J1_ZERO / self.domain_radius

    def polyline(self, r_max: float, spacing: float = 2e-3) -> tuple[np.ndarray, np.ndarray]:
        n = max(int(math.ceil(r_max / spacing)), 8)
        r = np.linspace(0.0, r_max, n + 1)
        return r, self.amplitude * j0(self.wavenumber * r)


def tube_bottom(angle_deg: float, h: float = 2e-5, r_c: float = 2e-3, wall: float = 6e-3,
                neck: float = 0.15, R_z: float | None = None, face: int = 30, turn: int = 20):
    """A cavity bottom with a gas wedge at its corner, as node arrays ``(r, z, neck index)``.

    From the axis: a flat floor at ``z = 0`` out to the corner at ``r_c``; a wall that leaves the
    corner inwards at ``angle_deg`` above the floor (the interior angle of the gas wedge) for
    ``face`` node spacings, turns to the vertical over an arc of radius ``turn`` spacings and
    rises ``wall`` with a neck: ``r = r_n + x^2/(2 R_z)`` about the neck height, ``r_n`` narrower
    than the foot of the wall by the fraction ``neck``. Node spacing ``h``."""
    a = math.radians(angle_deg)
    pts = [(x, 0.0) for x in np.arange(0.0, r_c - 0.5 * h, h)] + [(r_c, 0.0)]
    for k in range(1, face + 1):
        pts.append((r_c - k * h * math.cos(a), k * h * math.sin(a)))
    # clockwise from just left of the lowest point of the circle (tangent along the face) to
    # its leftmost point (tangent vertical, upwards)
    r0, z0 = pts[-1]
    rad = turn * h
    cx, cz = r0 + rad * math.sin(a), z0 + rad * math.cos(a)
    start = -math.pi / 2 - a
    steps = max(int((math.pi / 2 - a) * rad / h), 2)
    for k in range(1, steps + 1):
        t = start + (-math.pi - start) * k / steps
        pts.append((cx + rad * math.cos(t), cz + rad * math.sin(t)))
    r_w, z_w = pts[-1]
    r_n = (1 - neck) * r_w
    z_n = z_w + 0.5 * wall
    R = R_z if R_z is not None else (0.5 * wall) ** 2 / (2 * (r_w - r_n))
    for zz in np.arange(z_w + h, z_w + wall, h):
        pts.append((r_n + (zz - z_n) ** 2 / (2 * R), zz))
    r = np.array([p[0] for p in pts])
    z = np.array([p[1] for p in pts])
    i_n = int(np.argmin(np.where(z > z_w, r, np.inf)))
    return r, z, i_n


@dataclass(frozen=True)
class TubeCavity:
    """A conical cavity whose bottom is the tube of :func:`tube_bottom`: a floor, a gas wedge at
    the floor-wall corner and a necked wall, joined to a cone of semi-angle ``beta`` up to
    ``z = 0`` and the plane out to the wall. Used to exercise the corner join."""

    angle_deg: float = 40.0
    corner: float = 0.03  # radius of the floor-wall corner
    spacing: float = 5e-4  # node spacing of the tube
    z_bottom: float = -1.0
    beta_deg: float = 40.0

    def polyline(self, r_max: float, spacing: float = 2e-3) -> tuple[np.ndarray, np.ndarray]:
        r1, z1, _ = tube_bottom(self.angle_deg, h=self.spacing, r_c=self.corner,
                                wall=3 * self.corner)
        z1 = z1 + self.z_bottom
        tb = math.tan(math.radians(self.beta_deg))
        n = max(int(math.ceil(-z1[-1] / (spacing * math.cos(math.radians(self.beta_deg))))), 8)
        z3 = np.linspace(z1[-1], 0.0, n + 1)[1:]
        r3 = r1[-1] + (z3 - z1[-1]) * tb
        m = max(int(math.ceil((r_max - r3[-1]) / spacing)), 8)
        r4 = np.linspace(r3[-1], r_max, m + 1)[1:]
        return (np.concatenate([r1, r3, r4]), np.concatenate([z1, z3, np.zeros(len(r4))]))


@dataclass(frozen=True)
class NeckedCavity:
    """A conical cavity whose bottom is a small spherical bubble joined to it through a neck.

    From the axis: a sphere of radius ``bubble`` whose south pole lies at ``z_bottom``, up to the
    polar angle where its radius falls to ``1.5 neck``; a neck of radius ``neck`` (a parabola in
    ``z`` on both sides, of half-height ``bubble/2``); a cone of semi-angle ``beta`` from the axis
    up to ``z = 0``; the plane ``z = 0`` out to the wall. Used to exercise the cut."""

    bubble: float = 0.05
    neck: float = 3e-4
    z_bottom: float = -1.0
    beta_deg: float = 40.0

    def polyline(self, r_max: float, spacing: float = 2e-3) -> tuple[np.ndarray, np.ndarray]:
        a, rn = self.bubble, self.neck
        zc = self.z_bottom + a
        # sphere from the south pole to the polar angle (from the north pole) th1
        th1 = math.asin(min(1.5 * rn / a, 1.0))
        th = np.linspace(math.pi, th1, 400)
        r1, z1 = a * np.sin(th), zc + a * np.cos(th)
        r1[0] = 0.0
        # neck: r = rn + c (z - zn)^2 between the sphere and the cone
        half = 0.5 * a
        zn = z1[-1] + half
        c = (r1[-1] - rn) / half**2
        zz = np.linspace(z1[-1], zn + half, 400)[1:]
        r2, z2 = rn + c * (zz - zn) ** 2, zz
        # cone from the top of the neck to z = 0
        tb = math.tan(math.radians(self.beta_deg))
        z_top = 0.0
        n = max(int(math.ceil((z_top - z2[-1]) / (spacing * math.cos(math.radians(self.beta_deg))))), 8)
        z3 = np.linspace(z2[-1], z_top, n + 1)[1:]
        r3 = r2[-1] + (z3 - z2[-1]) * tb
        # plane
        m = max(int(math.ceil((r_max - r3[-1]) / spacing)), 8)
        r4 = np.linspace(r3[-1], r_max, m + 1)[1:]
        z4 = np.zeros(len(r4))
        return np.concatenate([r1, r2, r3, r4]), np.concatenate([z1, z2, z3, z4])
