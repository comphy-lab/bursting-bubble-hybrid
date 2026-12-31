"""Validation of bursting-bubble case files (``pyoomph-case-v1``) before a run."""

from __future__ import annotations

from typing import Any

from gravity_collapse.cases import CASE_ID, SCHEMA, _positive

PROBLEM = "bursting_bubble"


def case_problems(case: Any) -> list[str]:
    """Every way ``case`` departs from what the runner supports; empty when it is valid."""
    if not isinstance(case, dict):
        return ["the case is not a JSON object"]
    problems = []
    if case.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}")
    case_id = case.get("case_id")
    if not isinstance(case_id, str) or not CASE_ID.fullmatch(case_id):
        problems.append("case_id must be 1-80 letters, digits, '.', '_' or '-'")
    geometry = case.get("geometry")
    if not isinstance(geometry, dict):
        problems.append("geometry must be an object")
    else:
        if geometry.get("kind") != "axisymmetric" or geometry.get("coordinates") != ["r", "z"]:
            problems.append("geometry must be axisymmetric with coordinates ['r', 'z']")
        if geometry.get("frame") != "laboratory":
            problems.append("geometry.frame must be 'laboratory'")
    scales = case.get("nondimensionalization")
    if not isinstance(scales, dict) or not scales:
        problems.append("nondimensionalization must be a non-empty object")
    physics = case.get("physics")
    if not isinstance(physics, dict) or not physics:
        problems.append("physics must be a non-empty object")
        return problems
    if physics.get("problem") != PROBLEM:
        problems.append(f"physics.problem must be {PROBLEM!r}")
    if not _positive(physics.get("ohnesorge")):
        problems.append("physics.ohnesorge must be a positive number")
    if physics.get("bond", 0) != 0:
        problems.append("physics.bond must be 0 (no gravity)")
    bridge = physics.get("bridge", 0.01)
    if not _positive(bridge) or bridge > 0.1:
        problems.append("physics.bridge must be a number in (0, 0.1]")
    if not _positive(physics.get("domain_radius", 10.0)) or physics.get("domain_radius", 10.0) <= 2:
        problems.append("physics.domain_radius must exceed 2")
    if not _positive(physics.get("domain_depth", 6.0)) or physics.get("domain_depth", 6.0) <= 2.5:
        problems.append("physics.domain_depth must exceed 2.5")
    if physics.get("bottom", "no-slip") not in ("no-slip", "free-slip"):
        problems.append("physics.bottom must be 'no-slip' or 'free-slip'")
    if physics.get("gas", "none") != "none":
        problems.append("physics.gas must be 'none' (the free surface carries zero pressure)")
    if physics.get("bubble", "remove") != "remove":
        problems.append("physics.bubble must be 'remove'")
    return problems


def validate_case(case: Any) -> None:
    problems = case_problems(case)
    if problems:
        raise SystemExit("invalid case: " + "; ".join(problems))
