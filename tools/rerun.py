#!/usr/bin/env python3
"""Run again one row of runs/commands.csv, with the version and the options of that row.

    python tools/rerun.py NAME                                   # says what the run needs, starts nothing
    python tools/rerun.py NAME --start FILE --out FOLDER         # runs it
    python tools/rerun.py NAME --start STATE.dump --input NECK.npz --out FOLDER      # a jet that is carried on
    python tools/rerun.py --all                                  # checks every row, starts nothing

FILE is the stored state named in `start_file`. Everything else is done here: the tag is checked out in versions/TAG,
the one function that older versions import from a library that is not public is taken from fem/nodeshift.py, and the
library singular-jets-gravity is found as everywhere (README, Install). One thread, unless OMP_NUM_THREADS says otherwise.

A jet that is carried on needs more than the state, all as the first run left it: states/STATE.dump with its .json, and one folder up
transfer.json, events.jsonl and the mesh _gmsh/..._REMESH_....msh that the state names. They are copied into FOLDER-start, and the path of the neck is set to NECK.npz there,
because the program refuses a state whose first input has another path.

--add "OPTIONS" appends options, for example --add "--max-wall-s 600" for a short test.
"""
import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = "singular_geometry/twofluid_newton.py"


def rows():
    with open(ROOT / "runs/commands.csv", newline="", encoding="utf-8") as handle:
        return {r["run"]: r for r in csv.DictReader(handle)}


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def version(code):
    """Git name, folder of the runner and runner of the entry in the column `code`."""
    name = code.split()[-1]
    if code.startswith("gasfree-"):
        return name, "gasfree", "run_bursting.py"
    return name, "fem" if code.startswith("main ") else "hybrid", "run_handover.py"


def root_run(table, name):
    """The first run of a jet that was carried on."""
    while "carried on" in table[name]["stage"]:
        name = table[name]["start"].removeprefix("state of ")
    return name


def broken(table, name):
    """What is wrong with a row: version, start, options. Empty if nothing is."""
    row, found = table[name], []
    tag, folder, runner = version(row["code"])
    code = git("show", f"{tag}:{folder}/{runner}")
    if code.returncode:
        return [f"{tag}:{folder}/{runner} is not in this clone (git fetch --tags)"]
    found += [f"{tag} has no option {o}" for o in re.findall(r"--[a-z][a-z-]*", row["options"]) if f'"{o}"' not in code.stdout]
    start = row["start"]
    with open(ROOT / "runs/collapses.csv", newline="", encoding="utf-8") as handle:
        collapses = {r["name"]: r for r in csv.DictReader(handle)}
    if m := re.fullmatch(r"(neck-\S+), neck (\S+)", start):
        kept = re.search(r"--before (\S+)", table.get(m[1], {"options": ""})["options"])
        if not kept or float(m[2]) not in map(float, kept[1].split(",")):
            found.append(f"no run {m[1]} that stores the neck {m[2]}")
    elif m := re.fullmatch(r"frame-(\S+), t (\S+)", start):
        if collapses.get(m[1], {}).get("frame") != f"t {m[2]}":
            found.append(f"no collapse {m[1]} with a frame at t {m[2]}")
        elif (oh := re.search(r"--oh (\S+)", row["options"])) and float(oh[1]) != float(collapses[m[1]]["Oh"]):
            found.append(f"Oh {oh[1]}, but the collapse has {collapses[m[1]]['Oh']}")
    elif m := re.fullmatch(r"(?:state|\S+_\d+) of (\S+)", start):
        if m[1] not in table:
            found.append(f"no run {m[1]}")
    elif not re.match(r"state of run oh\S+, t |t 0, ", start):
        found.append(f"start '{start}' is not understood")
    if not row["start_file"] and not start.startswith("t 0"):
        found.append("no start file")
    return found


def checkout(tag, folder):
    """The version in versions/TAG, and what it needs on the Python path."""
    place = ROOT / "versions" / tag
    if not place.exists() and git("worktree", "add", "--detach", str(place), tag).returncode:
        sys.exit(f"cannot check out {tag}")
    module = ROOT / "versions" / "library" / MODULE
    module.parent.mkdir(parents=True, exist_ok=True)
    (module.parent / "__init__.py").touch()
    shutil.copyfile(ROOT / "fem/nodeshift.py", module)
    return place / folder, [module.parents[1]]


def meshes(state):
    """Mesh files that a stored state names; they lie in _gmsh, beside the folder of the state."""
    return sorted({n.decode() for n in re.findall(rb"\w+_REMESH_\d+\.msh", state.read_bytes())})


def carried(state, neck, out):
    """A copy of what the older run left, with the path of its neck as it is here."""
    place = Path(f"{out}-start")
    (place / "states").mkdir(parents=True)
    for name in (state, state.with_suffix(".json")):
        shutil.copyfile(name, place / "states" / name.name)
    (place / "_gmsh").mkdir()
    for name in meshes(state):
        shutil.copyfile(state.parents[1] / "_gmsh" / name, place / "_gmsh" / name)
    if (state.parents[1] / "events.jsonl").exists():
        shutil.copyfile(state.parents[1] / "events.jsonl", place / "events.jsonl")
    record = json.loads((state.parents[1] / "transfer.json").read_text())
    record["args"]["dump"] = str(neck)
    (place / "transfer.json").write_text(json.dumps(record, indent=1))
    return place / "states" / state.name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?")
    p.add_argument("--start", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--add", default="")
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    table = rows()
    if a.all:
        bad = [f"{n}: {x}" for n in table for x in broken(table, n)]
        print("\n".join(bad + [f"{len(table)} runs, {len(bad)} broken links"]))
        return 1 if bad else 0
    if a.name not in table:
        sys.exit(f"no run {a.name} in runs/commands.csv")
    row = table[a.name]
    tag, folder, runner = version(row["code"])
    more, first = "carried on" in row["stage"], table[root_run(table, a.name)]
    from_start = row["start"].startswith("t 0")
    print(f"{a.name}: {row['stage']}, version {tag}")
    print(f"starts from: {row['start']}" + (f", file {row['start_file']}" if row["start_file"] else "") + (f", r_j {row['start_r_j']}" if row["start_r_j"] else ""))
    if more:
        print(f"first input: {first['start']}, file {first['start_file']}")
    print(f"options: {row['options']}")
    if bad := broken(table, a.name):
        sys.exit("broken: " + "; ".join(bad))
    if not a.out:
        return 0
    if not from_start and not a.start or more and not a.input:
        sys.exit("give the start: --start FILE" + (" --input NECK.npz" if more else ""))
    out = a.out.resolve()
    if out.exists():
        sys.exit(f"{out} is there already")
    here, path = checkout(tag, folder)
    options = shlex.split(row["options"] + " " + a.add)
    if runner == "run_bursting.py":
        command = [runner, "cases/bursting_oh0p03.json", "--out", str(out), *options]
        command += [] if from_start else ["--restart-from", str(a.start.resolve())]
    elif more:
        neck = a.input.resolve()
        command = [runner, str(neck), "--out", str(out), *options, "--resume", str(carried(a.start.resolve(), neck, out))]
    else:
        command = [runner, str(a.start.resolve()), "--out", str(out), *options]
    library = os.environ.get("GRAVITY_COLLAPSE_SRC") or str(ROOT / "libs/singular-jets-gravity/src")
    env = {"OMP_NUM_THREADS": "1", **os.environ, "GRAVITY_COLLAPSE_SRC": library, "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": os.pathsep.join([*map(str, path), *filter(None, [os.environ.get("PYTHONPATH")])])}
    print("command:", shlex.join(["python", *command]), f"\nin: {here}", flush=True)
    return subprocess.run([sys.executable, *command], cwd=here, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
