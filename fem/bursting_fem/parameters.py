"""Physical parameters of the bursting bubble in capillary units.

Lengths are scaled by the bubble radius ``R``, velocities by ``V_c = sqrt(sigma/(rho R))``, times
by ``R/V_c`` and pressures by ``sigma/R`` (= ``rho V_c^2``). The liquid has density 1, surface
tension 1 and dynamic viscosity ``Oh``. There is no gravity and no gas: the pressure on the free
surface is zero.

In the inertial units of the library this is ``We = 1``, ``Re = 1/Oh`` with ``V0 := V_c`` and
``R0 := R``; the attributes ``weber``, ``surface_tension``, ``viscosity`` and ``gravity`` keep the
names that the library reads.

The container is the cylinder ``0 <= r <= domain_radius``, ``-domain_depth <= z``, with the
undisturbed free surface at ``z = 0``. The Basilisk reference uses ``domain_radius = 10`` and
``domain_depth = 6`` with a no-slip bottom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

BOTTOM = ("no-slip", "free-slip")
BUBBLE = ("remove",)


@dataclass(frozen=True)
class Physics:
    ohnesorge: float
    bridge: float = 0.01  # delta_b: the regularisation of the sphere-plane contact
    domain_radius: float = 10.0
    domain_depth: float = 6.0
    bottom: str = "no-slip"
    # the entrapped bubble: "remove" fills it with liquid at rest at the cut
    bubble: str = "remove"
    # surface tension over that of the units (lengths R, times sqrt(rho R^3/sigma_0)); 0: none
    sigma: float = 1.0
    sigma_step: float = 1.0  # the capillary step limit is at least that of this surface tension
    # the capillary step limit is that of exactly this surface tension, whatever ``sigma`` (the
    # gas-free runs, 1.0); None: that of the largest of 1, ``sigma`` and ``sigma_step``
    step_tension: float | None = None

    # read by the constructor of the library's problem; not used here
    gas_model = "passive"
    gas_applied = False
    gas_density_ratio = 0.0
    gas_sound_speed = 1.0
    gas_mouth_z = 0.0
    gas_unsteady = False
    gas_gamma = 1.4

    def __post_init__(self):
        if not (self.ohnesorge > 0 and math.isfinite(self.ohnesorge)):
            raise ValueError("ohnesorge must be positive")
        if not (self.sigma >= 0 and math.isfinite(self.sigma)):
            raise ValueError("sigma must not be negative")
        if not 0 < self.bridge <= 0.1:
            raise ValueError("bridge must lie in (0, 0.1]")
        if not self.domain_radius > 2:
            raise ValueError("domain_radius must exceed 2")
        if not self.domain_depth > 2.5:
            raise ValueError("domain_depth must exceed 2.5 (the bubble reaches z = -2.02)")
        if self.bottom not in BOTTOM:
            raise ValueError(f"bottom must be one of {BOTTOM}")
        if self.bubble not in BUBBLE:
            raise ValueError(f"bubble must be one of {BUBBLE}")

    @classmethod
    def from_case(cls, physics: dict) -> "Physics":
        return cls(ohnesorge=float(physics["ohnesorge"]),
                   bridge=float(physics.get("bridge", 0.01)),
                   domain_radius=float(physics.get("domain_radius", 10.0)),
                   domain_depth=float(physics.get("domain_depth", 6.0)),
                   bottom=str(physics.get("bottom", "no-slip")),
                   bubble=str(physics.get("bubble", "remove")))

    # the names the library reads
    @property
    def weber(self) -> float:
        """Sets the capillary step limit only: that of the units for weaker tension (none included)."""
        if self.step_tension is not None:
            return 1.0 / self.step_tension
        return 1.0 / max(1.0, self.sigma, self.sigma_step)

    @property
    def surface_tension(self) -> float:
        return float(self.sigma)

    @property
    def viscosity(self) -> float:
        return self.ohnesorge

    @property
    def gravity(self) -> float:
        return 0.0
