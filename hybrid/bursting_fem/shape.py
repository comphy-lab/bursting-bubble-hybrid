"""The initial free surface: a sphere under a flat surface, joined by a rounded rim.

This is the Bo = 0 initial condition of the Basilisk reference (the sphere-plane contact
regularised by a fillet of size ``delta``; public generator ``postProcess/generate_Bo0_IC.py`` of
``comphy-lab/Bursting-Bubble``), written here in closed form. With ``phi = asin(2 delta)``:

* the bubble is a sphere of radius 1 centred on the axis at ``z_s = -(1 + delta) - R_f``;
* the rim is a circle of radius ``R_f = (1 + delta)/cos(phi) - 1`` centred at
  ``(r, z) = ((1 + delta) tan(phi), -R_f)``, externally tangent to the sphere at
  ``(sin(phi), z_s + cos(phi))`` and tangent to the flat surface ``z = 0`` at its top;
* the free surface follows the sphere from its south pole ``(0, z_s - 1)`` up to the tangent
  point, the axis-facing side of the rim circle through its innermost point
  ``((1 + delta) tan(phi) - R_f, -R_f)`` to its top, and the plane ``z = 0`` outwards.

The liquid lies outside the sphere and below the plane, so the rim circle is filled with liquid:
the liquid cap over the bubble is a film of thickness ``delta + R_f + r^2/2 + O(r^4)`` that ends
in a convex rim of radius ``R_f`` around a hole of inner radius ``(1 + delta) tan(phi) - R_f``.
For ``delta = 0.01``: ``R_f = 0.010202``, film thickness ``0.020202`` on the axis, hole radius
``0.010002``, rim centre at ``r = 0.020204`` and south pole at ``z = -2.020202``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InitialShape:
    delta: float = 0.01

    @property
    def phi(self) -> float:
        return math.asin(2 * self.delta)

    @property
    def rim_radius(self) -> float:
        return (1 + self.delta) / math.cos(self.phi) - 1

    @property
    def rim_centre(self) -> tuple[float, float]:
        return (1 + self.delta) * math.tan(self.phi), -self.rim_radius

    @property
    def sphere_centre_z(self) -> float:
        return -(1 + self.delta) - self.rim_radius

    @property
    def south_pole_z(self) -> float:
        return self.sphere_centre_z - 1

    @property
    def hole_radius(self) -> float:
        return self.rim_centre[0] - self.rim_radius

    @property
    def tangent_point(self) -> tuple[float, float]:
        return math.sin(self.phi), self.sphere_centre_z + math.cos(self.phi)

    def film_thickness(self, r: float) -> float:
        """Distance from the plane to the sphere below it at radius ``r < 1``."""
        return -(self.sphere_centre_z + math.sqrt(1 - r * r))

    def polyline(self, r_max: float, spacing: float = 2e-3,
                 rim_points: int = 400) -> tuple[np.ndarray, np.ndarray]:
        """The free surface from the south pole to ``(r_max, 0)`` as a dense polyline ``(r, z)``:
        points ``spacing`` apart on the sphere and the plane (finer on the plane next to the rim)
        and ``rim_points`` points on the rim."""
        phi, rf = self.phi, self.rim_radius
        rc, zc = self.rim_centre
        zs = self.sphere_centre_z
        # sphere: polar angle from the north pole, pi at the south pole down to phi
        n = max(int(math.ceil((math.pi - phi) / spacing)), 8)
        th = np.linspace(math.pi, phi, n + 1)
        r1, z1 = np.sin(th), zs + np.cos(th)
        r1[0] = 0.0
        # rim: angle a from the direction pointing at the sphere centre round to the top
        # (pointing down-inwards at -(pi/2 + phi) from the r axis, through pi, to pi/2)
        a = np.linspace(-(0.5 * math.pi + phi), -1.5 * math.pi, rim_points + 1)[1:]
        r2, z2 = rc + rf * np.cos(a), zc + rf * np.sin(a)
        z2[-1] = 0.0
        # plane: geometric start at the rim's own spacing, then uniform
        ds0 = rf * (math.pi - phi) / rim_points
        out = [rc]
        ds = ds0
        while out[-1] < r_max:
            out.append(out[-1] + ds)
            ds = min(1.15 * ds, spacing)
        r3 = np.array(out[1:])
        r3[-1] = r_max
        if len(r3) > 1 and r3[-1] - r3[-2] < 0.3 * spacing:
            r3 = np.delete(r3, -2)
        z3 = np.zeros(len(r3))
        return np.concatenate([r1, r2, r3]), np.concatenate([z1, z2, z3])

    def gas_volume_below_plane(self) -> float:
        """Volume of the gas below ``z = 0``: the sphere, plus the hole between the rim and the
        axis from the tangent point up to the plane (numerical quadrature of ``pi r^2 dz``)."""
        phi, rf = self.phi, self.rim_radius
        rc, zc = self.rim_centre
        a = np.linspace(-(0.5 * math.pi + phi), -1.5 * math.pi, 20001)
        r, z = rc + rf * np.cos(a), zc + rf * np.sin(a)
        hole = float(np.sum(math.pi * 0.5 * (r[1:] ** 2 + r[:-1] ** 2) * np.diff(z)))
        # sphere below the tangent height: cap of height 1 + cos(phi) measured from the south pole
        h = 1 + math.cos(phi)
        return math.pi * h * h * (3 - h) / 3 + hole
