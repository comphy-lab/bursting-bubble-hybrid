"""bursting_bubble: a bubble bursting at a free surface with no gas, through entrapment and jetting.

    python run_bursting.py cases/bursting_oh0p03.json --out <new folder> [options]

The case file supplies the physics; the options supply every numerical parameter and the stop
criterion, and the run manifest records both. The runner refuses an invalid case or option and an
output folder that already holds anything, before it creates any output. A restart
(``--restart-from``) continues a state of the same case into its own new folder. ``--check`` stops
after these checks.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bursting_fem  # noqa: E402  (puts the libraries on the path)
from bursting_fem.cases import validate_case  # noqa: E402
from gravity_collapse.provenance import (  # noqa: E402
    MANIFEST, component_commit, create_run_manifest, pyoomph_revision, require_pinned_revision)

RUNNER_SCHEMA = "pyoomph-runner-manifest-v1"
GRAVITY_ROOT = bursting_fem.GRAVITY_SRC.parent
UNITS = "capillary: lengths R, velocities V_c = sqrt(sigma/(rho R)), time R/V_c, pressure sigma/R"
CASE_FIELDS_USED = ["schema", "case_id", "physics.ohnesorge", "physics.bridge",
                    "physics.domain_radius", "physics.domain_depth", "physics.bottom",
                    "physics.bubble"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes() -> dict:
    files = sorted((HERE / "bursting_fem").glob("*.py")) + [Path(__file__).resolve()]
    return {str(p.relative_to(HERE)): sha256(p) for p in files}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("case", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--restart-from", type=Path, default=None)
    p.add_argument("--t-end", type=float, default=0.8, help="stop time")
    p.add_argument("--t-post-end", type=float, default=0.02,
                   help="stop this long after the cut (or after a jet without entrapment)")
    p.add_argument("--max-steps", type=int, default=400000)
    p.add_argument("--max-wall-s", type=float, default=None)
    p.add_argument("--r-cut", type=float, default=5e-4,
                   help="cut radius of the neck; 0 stops at the pinch-off approach instead")
    p.add_argument("--pocket-fold-stop", type=float, default=None,
                   help="the pocket below the neck counts as closed when a fold of the cavity "
                        "bottom is narrower than this many element lengths (default: 2, the "
                        "fold criterion of the library)")
    p.add_argument("--fold-cut-margin", type=float, default=1.3,
                   help="effective cut radius of a cut triggered by the pocket closing, in neck "
                        "radii (at least --r-cut)")
    p.add_argument("--fold-cut-factor", type=float, default=4.0,
                   help="the pocket closing triggers the cut only while the neck is narrower "
                        "than this many cut radii")
    p.add_argument("--pocket-corner", choices=("cut", "join", "none"), default="cut",
                   help="the closing gas wedge at the floor-wall corner below the neck: cut the "
                        "neck there (stage 1), join its faces and go on, or leave it (diagnostic)")
    p.add_argument("--corner-ratio", type=float, default=4.0,
                   help="the wedge counts as closing when node pairs across it are closer than "
                        "their arclength separation over this ratio (4: 29 degrees)")
    p.add_argument("--corner-trim", type=float, default=1.0,
                   help="removal radius of a corner join, in units of the default")
    p.add_argument("--corner-keep-surface-velocity", action="store_true")
    p.add_argument("--pocket-end", choices=("cut", "absorb"), default="cut",
                   help="a corner join that would reach the neck: refuse it and cut the neck "
                        "there, or let it take the neck and go on to a cut of the floor")
    p.add_argument("--free-jet-aspect", type=float, default=None,
                   help="start the jet phase without a cut once the free surface on the axis "
                        "stands this many jet-base radii above the jet base and above the neck")
    p.add_argument("--recut", action="store_true",
                   help="after the first cut, cut again whenever a gas neck or the base of a "
                        "young jet is still closing below the cut scale")
    p.add_argument("--post-pits", action="store_true",
                   help="after the cut, close a gas pit whose wall closes onto the axis (the "
                        "library's pit closure; stage 1 never evaluated it after the cut)")
    p.add_argument("--rise-tol", type=float, default=None,
                   help="the tip must stand this far above the jet base for the jet to count as "
                        "born (default: 0.05 cut radii)")
    p.add_argument("--floor-neck-fraction", type=float, default=None,
                   help="the size floor follows the bottom scale (neck radius, floor edge, then "
                        "the jet-base radius): this fraction of it over --elements-per-scale, "
                        "between --h-floor and --h-floor-start")
    p.add_argument("--h-floor-start", type=float, default=None,
                   help="the size floor before the neck (with --floor-neck-fraction)")
    p.add_argument("--snapshot-rn-decades", type=float, default=0.05)
    p.add_argument("--post-scale", choices=("cut", "local"), default="cut",
                   help="local scale of the capillary step limit after the cut: capped at the "
                        "cut radius (stage 1) or following the jet base and the tip")
    p.add_argument("--post-rate", type=float, default=0.01,
                   help="with --post-scale local: relative growth of r_j per step at most this")
    p.add_argument("--r-j-end", type=float, default=None,
                   help="stop once the jet-base radius has reached this")
    p.add_argument("--no-fold-merge", action="store_true")
    p.add_argument("--no-tip-trim", action="store_true")
    p.add_argument("--no-tip-pit", action="store_true")
    p.add_argument("--trim-length", type=float, default=10.0)
    p.add_argument("--elements-per-scale", type=float, default=12.0,
                   help="elements per radius of curvature of the free surface")
    p.add_argument("--elements-per-gap", type=float, default=3.0,
                   help="elements across a liquid film or a gas gap")
    p.add_argument("--buffer-elements", type=float, default=6.0)
    p.add_argument("--h-interface", type=float, default=0.02)
    p.add_argument("--h-far", type=float, default=0.3)
    p.add_argument("--h-max", type=float, default=0.8)
    p.add_argument("--grading", type=float, default=0.25)
    p.add_argument("--surface-grading", type=float, default=0.15)
    p.add_argument("--h-floor", type=float, default=2e-5)
    p.add_argument("--post-scale-floor", type=float, default=0.25)
    p.add_argument("--courant", type=float, default=0.4)
    p.add_argument("--capillary", type=float, default=0.25)
    p.add_argument("--scale-rate", type=float, default=0.04)
    p.add_argument("--dt-max", type=float, default=2e-3)
    p.add_argument("--refine-ratio", type=float, default=1.4)
    p.add_argument("--coarsen-count", type=float, default=1.6)
    p.add_argument("--snapshot-dt", type=float, default=0.01)
    p.add_argument("--snapshot-dt-post", type=float, default=2e-4)
    p.add_argument("--snapshot-decades", type=float, default=0.1)
    p.add_argument("--state-dt", type=float, default=0.05)
    p.add_argument("--no-field-snapshots", action="store_true")
    p.add_argument("--sigma", type=float, default=1.0,
                   help="surface-stress coefficient in capillary units, in [0, 100]: 0 switches it off; the viscosity is unchanged")
    p.add_argument("--snapshot-tau", type=float, nargs="+", default=[],
                   help="times since the cut that are met exactly by a step and stored")
    p.add_argument("--viscosity-factor", type=float, default=1.0,
                   help="the liquid viscosity of the case times this, from the restart on, in (0, 10]")
    p.add_argument("--check", action="store_true")
    return p


POSITIVE = ("t_end", "t_post_end", "elements_per_scale", "elements_per_gap", "h_interface",
            "h_far", "h_max", "grading", "surface_grading", "h_floor", "courant", "capillary",
            "scale_rate", "dt_max", "refine_ratio", "coarsen_count", "snapshot_dt",
            "snapshot_dt_post", "snapshot_decades", "state_dt", "corner_trim", "post_rate",
            "snapshot_rn_decades")


def option_problems(args: argparse.Namespace) -> list[str]:
    problems = []
    for name in POSITIVE:
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            problems.append(f"--{name.replace('_', '-')} must be finite and positive")
    if args.max_steps < 1:
        problems.append("--max-steps must be at least 1")
    if not math.isfinite(args.r_cut) or args.r_cut < 0 or args.r_cut >= 0.25:
        problems.append("--r-cut must lie in [0, 0.25)")
    if not 0 <= args.post_scale_floor <= 1:
        problems.append("--post-scale-floor must lie in [0, 1]")
    if args.buffer_elements < 0 or args.trim_length < 0:
        problems.append("--buffer-elements and --trim-length must be non-negative")
    if args.pocket_fold_stop is not None and not args.pocket_fold_stop > 0:
        problems.append("--pocket-fold-stop must be positive")
    if not args.fold_cut_margin > 1 or not args.fold_cut_factor > 0:
        problems.append("--fold-cut-margin must exceed 1 and --fold-cut-factor be positive")
    if args.max_wall_s is not None and not args.max_wall_s > 0:
        problems.append("--max-wall-s must be positive")
    if not (math.isfinite(args.corner_ratio) and args.corner_ratio > 1):
        problems.append("--corner-ratio must exceed 1")
    for name in ("floor_neck_fraction", "h_floor_start", "r_j_end", "free_jet_aspect",
                 "rise_tol"):
        value = getattr(args, name)
        if value is not None and not (math.isfinite(value) and value > 0):
            problems.append(f"--{name.replace('_', '-')} must be finite and positive")
    if args.h_floor_start is not None and math.isfinite(args.h_floor_start):
        if args.floor_neck_fraction is None:
            problems.append("--h-floor-start needs --floor-neck-fraction")
        if not args.h_floor <= args.h_floor_start <= args.h_interface:
            problems.append("need --h-floor <= --h-floor-start <= --h-interface")
    if not args.h_floor <= args.h_interface <= args.h_far <= args.h_max:
        problems.append("need --h-floor <= --h-interface <= --h-far <= --h-max")
    return problems


def output_problems(out: Path) -> list[str]:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        return [f"{out} already holds a run or other files; every run needs its own new folder"]
    return []


def settings(args: argparse.Namespace):
    from bursting_fem.driver import BurstingSettings
    from bursting_fem.resolution import Resolution

    res = Resolution(h_interface=args.h_interface, h_far=args.h_far, h_max=args.h_max,
                     grading=args.grading, surface_grading=args.surface_grading,
                     elements_per_radius=args.elements_per_scale,
                     elements_per_gap=args.elements_per_gap,
                     buffer_elements=args.buffer_elements, h_floor=args.h_floor)
    drv = BurstingSettings(
        t_end=args.t_end, t_post_end=args.t_post_end, max_steps=args.max_steps,
        max_wall_s=args.max_wall_s, r_cut=args.r_cut if args.r_cut > 0 else None,
        fold_merge=not args.no_fold_merge, pocket_fold_stop=args.pocket_fold_stop,
        fold_cut_margin=args.fold_cut_margin, fold_cut_factor=args.fold_cut_factor,
        tip_trim=not args.no_tip_trim, tip_pit=not args.no_tip_pit,
        trim_length=args.trim_length, elements_per_scale=args.elements_per_scale,
        h_floor=args.h_floor, post_scale_floor=args.post_scale_floor, courant=args.courant,
        capillary=args.capillary, scale_rate=args.scale_rate, dt_max=args.dt_max,
        refine_ratio=args.refine_ratio, coarsen_count=args.coarsen_count,
        snapshot_dt=args.snapshot_dt, snapshot_dt_post=args.snapshot_dt_post,
        snapshot_decades=args.snapshot_decades, state_dt=args.state_dt,
        field_snapshots=not args.no_field_snapshots,
        pocket_corner=args.pocket_corner, corner_ratio=args.corner_ratio,
        corner_trim=args.corner_trim,
        corner_keep_surface_velocity=args.corner_keep_surface_velocity,
        pocket_end=args.pocket_end, free_jet_aspect=args.free_jet_aspect,
        rise_tol=args.rise_tol, recut=args.recut, post_pits=args.post_pits,
        floor_neck_fraction=args.floor_neck_fraction, h_floor_start=args.h_floor_start,
        snapshot_rn_decades=args.snapshot_rn_decades, post_scale=args.post_scale,
        post_rate=args.post_rate, r_j_end=args.r_j_end,
        snapshot_tau=tuple(sorted(args.snapshot_tau)))
    return res, drv


def solve(args: argparse.Namespace, case: dict, restart: Path | None) -> dict:
    from bursting_fem.driver import DECLARED_STOPS, BurstingDriver
    from bursting_fem.parameters import Physics
    from bursting_fem.problem import BurstingProblem

    if not 0.0 <= args.sigma <= 100.0:
        raise SystemExit("--sigma must lie in [0, 100]")
    if not 0.0 < args.viscosity_factor <= 10.0:
        raise SystemExit("--viscosity-factor must lie in (0, 10]")
    physics = Physics.from_case(case["physics"])
    physics = dataclasses.replace(physics, sigma=args.sigma,
                                  ohnesorge=physics.ohnesorge * args.viscosity_factor,
                                  step_tension=1.0)      # the step limits do not follow --sigma
    res, drv = settings(args)
    out = args.out.resolve()
    (out / "parameters.json").write_text(json.dumps(
        {"physics": physics.__dict__, "resolution": res.__dict__, "driver": drv.__dict__},
        indent=1, default=str) + "\n")
    problem = BurstingProblem(physics, mesh=res)
    problem.set_output_directory(str(out))
    with problem:
        problem.initialise()
        driver = BurstingDriver(problem, drv, out)
        if restart is not None:
            from pyoomph.output.states import copy_state_file

            local = out / "restart" / restart.name
            local.parent.mkdir(exist_ok=True)
            copy_state_file(str(restart), str(local))
            meta = json.loads(restart.with_suffix(".json").read_text(encoding="utf-8"))
            # the template must know the phase before the state rebuilds the mesh
            problem.active_mesh_template().pinched = bool(meta.get("pinched", False))
            problem.load_state(str(local))
            driver.restore(meta)
        result = driver.run()
    (out / "summary.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    reason = result["stop"]["reason"]
    return {"status": "reached_stop" if reason in DECLARED_STOPS else "stopped_early", **result}


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw)
    case_path = args.case.resolve()
    try:
        case = json.loads(case_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"refused: cannot read case {args.case}: {exc}") from exc
    validate_case(case)
    problems = option_problems(args) + output_problems(args.out)
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    restart = None
    if args.restart_from is not None:
        restart = args.restart_from.resolve()
        if not restart.is_file() or not restart.with_suffix(".json").is_file():
            raise SystemExit(f"refused: restart state {restart} or its JSON does not exist")
        parent = next((p for p in (restart.parent, *list(restart.parents)[1:3])
                       if (p / MANIFEST).is_file()), None)
        if parent is None:
            raise SystemExit("refused: the restart state has no run manifest")
        record = json.loads((parent / MANIFEST).read_text(encoding="utf-8"))
        if record.get("case_sha256") != sha256(case_path):
            raise SystemExit("refused: the restart state belongs to another case")
        if args.out.resolve().is_relative_to(parent):
            raise SystemExit("refused: a restart writes to its own folder")
    if args.check:
        print(json.dumps({"check": "passed", "case_id": case["case_id"],
                          "case_sha256": sha256(case_path)}))
        return 0
    import pyoomph

    revision = require_pinned_revision(HERE.parent, pyoomph_revision())      # the pin of this repository
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": RUNNER_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "case_file": str(case_path), "case_sha256": sha256(case_path),
        "case_id": case["case_id"], "case_fields_used": CASE_FIELDS_USED, "units": UNITS,
        "argv": [str(Path(__file__).resolve()), *raw], "cwd": str(Path.cwd()),
        "out": str(args.out.resolve()),
        "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        "source_sha256": source_hashes(),
        "base_solver": {"component": "gravity", "commit": component_commit(GRAVITY_ROOT)},
        "pyoomph": revision, "pyoomph_module": getattr(pyoomph, "__file__", None),
    }
    if restart is not None:
        manifest["restart_from"] = {"path": str(restart), "sha256": sha256(restart)}
    try:
        create_run_manifest(args.out, manifest)
    except FileExistsError as exc:
        raise SystemExit(f"refused: {args.out / MANIFEST} exists") from exc
    with (args.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
        cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        stream.write(json.dumps({"event": "start", "case_id": case["case_id"],
                                 "cpus_allowed": cpus,
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}) + "\n")
    summary = solve(args, case, restart)
    with (args.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "end", "status": summary.get("status")}) + "\n")
    return 0 if summary.get("status") == "reached_stop" else 1


if __name__ == "__main__":
    raise SystemExit(main())
