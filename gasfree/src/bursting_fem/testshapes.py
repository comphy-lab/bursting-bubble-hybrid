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
