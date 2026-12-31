"""Move nodes of a finite-element mesh without touching their velocities.

Origin: ``shift_positions`` and its table of time slots, copied unchanged on 31 December 2026 from
``src/singular_geometry/twofluid_newton.py`` of https://github.com/comphy-lab/singular-geometry-collapse, development
commit 397d214 (not published), the version of all runs. Author V. Sanjay, GPL-3.0.
"""
from __future__ import annotations

from gravity_collapse.meshguard import NodalState


# Time-storage slots of a nodal position that hold derivatives, not positions, for the pinned
# adaptive BDF2 time stepper (7 slots: 0 current, 1-2 history, 3 velocity, 4 acceleration,
# 5 predictor velocity, 6 predicted position). A geometric repair moves only the position slots.
_DERIVATIVE_SLOTS = {7: (3, 4, 5)}


def shift_positions(state: NodalState, shifts: dict) -> None:
    """Move nodes by ``shifts`` in every position slot and in their Lagrangian coordinates,
    leaving derivative slots (velocity, acceleration, predictor velocity) untouched."""
    nt, nd = state.nt, state.ndim
    if nt not in _DERIVATIVE_SLOTS and nt > 3:
        raise RuntimeError(f"unknown time-storage layout with {nt} slots; refusing to shift")
    skip = set(_DERIVATIVE_SLOTS.get(nt, ()))
    for k, d in shifts.items():
        s = state.starts[k]
        for i in range(nd):
            for slot in range(nt):
                if slot not in skip:
                    state.data[s + i * nt + slot] += d[i]
            state.data[s + nd * nt + i] += d[i]
