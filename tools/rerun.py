#!/usr/bin/env python3
"""Run again a neck or a jet of runs/commands.csv, with the version and the options it had.

    python tools/rerun.py NAME                               # says what the run needs, starts nothing
    python tools/rerun.py NAME --start FROM --out FOLDER     # runs it
    python tools/rerun.py --check                            # checks every run and every collapse, starts nothing

NAME is a row, or a jet without its part: jet-0.025-20-0.000155 runs all the parts of jet-0.025-20-0.000155.1, .2, ... in turn.
Most parts only go further in r_j with the same options. They run as one; a new one starts where the version or an option
changes. Each goes on from the stored state nearest to the r_j at which ours did, in FOLDER/1, FOLDER/2, ...

FROM is the folder of the run before, or one file. In a folder the state is picked by radius, as in the column `pick`
(tools/state.py); the file names in `start_file` are those of our runs, and yours can have other numbers.

One part that carries a jet on also needs --input NECK.npz, the neck its first part started from. FROM must be as the run left it:
the state needs its .json, and one folder up transfer.json, events.jsonl and the mesh in _gmsh. They are copied into FOLDER-start, with the path of the neck changed.

The tag is checked out in versions/TAG, and singular-jets-gravity is found as everywhere (README, Install). One thread,
unless OMP_NUM_THREADS says otherwise. No limit of the running time. --add "OPTIONS" appends options, for example --add "--max-wall-s 600" for a test.
"""
import argparse
import ast
import csv
import functools
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import collapse
import state as stored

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


class Refused(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Refused(message)


@functools.cache
def parser(tag, folder, runner):
    """The parser of that version: its own add_argument calls, read from its source."""
    code = git("show", f"{tag}:{folder}/{runner}")
    if code.returncode:
        raise Refused(f"{tag}:{folder}/{runner} is not in this clone (git fetch --tags)")
    p, known = Parser(add_help=False, allow_abbrev=False), {"float": float, "int": int, "str": str, "Path": Path}
    for c in ast.walk(ast.parse(code.stdout)):
        if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "add_argument":
            value = lambda v: known[v.id] if isinstance(v, ast.Name) else math.inf if ast.unparse(v) == "math.inf" else ast.literal_eval(v)
            p.add_argument(*map(value, c.args), **{k.arg: value(k.value) for k in c.keywords if k.arg != "help"})
    return p


def parse(code, options):
    """The options of a row as that version reads them. Raises Refused."""
    _, folder, runner = version(code)
    words = ["START", "--out", "OUT", *shlex.split(options)]
    given = vars(parser(version(code)[0], folder, runner).parse_args(words))
    for key in ("land", "before"):                # lists in one word, which the program splits itself
        for x in filter(None, str(given.get(key) or "").split(",")):
            try:
                float(x)
            except ValueError:
                raise Refused(f"--{key}: '{x}' is not a number") from None
    for key, x in given.items():
        if isinstance(x, float) and math.isnan(x):
            raise Refused(f"--{key.replace('_', '-')} {x}")
    return given


def parent(table, name):
    """The run that a run carries on, or None. Raises Refused if it is not in the table."""
    if "carried on" not in table[name]["stage"]:
        return None
    before = table[name]["start"].removeprefix("state of ")
    if before not in table:
        raise Refused(f"carries on {before}, which is not in the table")
    return before


def chain(table, name):
    """The runs from the first part of a jet up to `name`."""
    out = [name]
    while before := parent(table, out[0]):
        if before in out:
            raise Refused(f"carries on itself, through {before}")
        out.insert(0, before)
    return out


def whole(table, name):
    """All parts of the jet whose first part is NAME.1."""
    out = [f"{name}.1"]
    while after := [n for n, r in table.items() if "carried on" in r["stage"] and r["start"] == f"state of {out[-1]}"]:
        if len(after) > 1 or after[0] in out:
            raise Refused(f"{out[-1]} is carried on by {', '.join(after)}")
        out.append(after[0])
    lost = [n for n, r in table.items() if re.fullmatch(re.escape(name) + r"\.\d+", n) and "carried on" in r["stage"] and n not in out]
    if lost:
        raise Refused(f"{lost[0]} does not go on from {out[-1]}, but from '{table[lost[0]]['start']}'")
    return out


def split(options):
    """Options as a dict without --r-j-end and --land, and these two."""
    words, out, key = shlex.split(options), {}, None
    for w in words:
        if re.match(r"--[a-z]", w):
            key = w
            out[key] = []
        else:
            out[key].append(w)
    end, land = out.pop("--r-j-end", None), out.pop("--land", None)
    return out, end[0] if end else None, land[0].split(",") if land else []


def stages(table, names):
    """Parts that differ only in how far they go, as one: [code, options, r_j at which it starts, names]."""
    out = []
    for n in names:
        row = table[n]
        options, end, land = split(row["options"])
        if out and out[-1][0] == row["code"] and out[-1][1] == options:
            out[-1][3].append(n)
            out[-1][4] = end
            out[-1][5] += [x for x in land if x not in out[-1][5]]
        else:
            out.append([row["code"], options, row["start_r_j"], [n], end, land])
    done = []
    for i, (code, options, start, parts, end, land) in enumerate(out):
        end = out[i + 1][2] if i + 1 < len(out) else end
        words = [w for k, v in options.items() for w in (k, *v)] + (["--land", ",".join(land)] if land else []) + (["--r-j-end", end] if end else [])
        done.append((code, shlex.join(words), start, parts))
    return done


STATE = r"(final|state|prebreak|postcut)_\d{4}\.dump"


def broken(table, name):
    """What is wrong with a row: version, options, start, and the rule that picks the start. Empty if nothing is."""
    row, found = table[name], []
    start, pick, file = row["start"], row["pick"], row["start_file"]
    try:
        mine = parse(row["code"], row["options"])
    except Refused as e:
        return [str(e)]
    def need(ok, text):
        if not ok:
            found.append(text)
    collapses = {r["name"]: r for r in collapse.read("collapses.csv")}
    if m := re.fullmatch(r"(neck-\S+), neck (\S+)", start):
        try:
            kept = str(parse(table[m[1]]["code"], table[m[1]]["options"]).get("before") or "") if m[1] in table else ""
        except Refused:
            kept = ""
        need(float(m[2]) in [float(x) for x in kept.split(",") if x], f"no run {m[1]} that stores the neck {m[2]}")
        need(pick == f"r_n {m[2]}" and file == f"neck-r{float(m[2]):.6f}.npz", f"start {start}, but pick '{pick}' and file '{file}'")
    elif m := re.fullmatch(r"frame-(\S+), t (\S+)", start):
        if collapses.get(m[1], {}).get("frame") != f"t {m[2]}":
            found.append(f"no collapse {m[1]} with a frame at t {m[2]}")
        else:
            need(mine.get("oh") is None or mine["oh"] == float(collapses[m[1]]["Oh"]), f"Oh {mine.get('oh')}, but the collapse has {collapses[m[1]]['Oh']}")
        need(pick == "r_n 0.0144" and file == f"rn0.01440-t{m[2]}", f"start {start}, but pick '{pick}' and file '{file}'")
    elif "carried on" in row["stage"]:
        try:
            before = table[parent(table, name)]
        except Refused as e:
            return found + [str(e)]
        try:
            earlier = parse(before["code"], before["options"])
        except Refused:
            return found                          # said at that row
        need(file == "not recorded" or re.fullmatch(STATE, file), f"'{file}' is not a name of a stored state")
        need(earlier["cut"] == mine["cut"], f"cut {mine['cut']:g}, but the run it carries on has {earlier['cut']:g}")
        if row["start_r_j"]:
            r = float(row["start_r_j"])
            need(pick == f"r_j {row['start_r_j']}", f"pick '{pick}', but start_r_j {row['start_r_j']}")
            need(float(before["start_r_j"] or 0) < r < 1.06 * earlier["r_j_end"], f"{before['run']} does not pass r_j {r:g}")
            need(r < mine["r_j_end"], f"starts at r_j {r:g}, beyond its end {mine['r_j_end']:g}")
        else:
            need(pick == "before the jet base", f"no start_r_j, and pick '{pick}'")
    elif m := re.fullmatch(r"(\S+_\d+) of (\S+)", start):
        need(m[2] in table, f"no run {m[2]}")
        need(file == m[1] + ".dump" and re.fullmatch(STATE, file), f"start {start}, but file '{file}'")
        need(pick == ("after the cut" if m[1].startswith("postcut") else f"t {float(row['start_t'] or 'nan'):.6f}"), f"start {start}, but pick '{pick}'")
    elif m := re.fullmatch(r"state of run oh\S+, t (\S+)", start):
        need(file == f"snapshot-{m[1]}" and re.fullmatch(r"r_n 0\.\d+", pick), f"start {start}, but pick '{pick}' and file '{file}'")
    else:
        need(start.startswith("t 0, ") and not file and not pick, f"start '{start}' is not understood")
    if m := re.fullmatch(r"r_j (\S+)", row["stop"]):
        need(any(r["start"] == f"state of {name}" and r["start_r_j"] == m[1] for r in table.values()), f"no run goes on from its stop, {row['stop']}")
    else:
        need(row["stop"] in ("", "before the jet base"), f"stop '{row['stop']}'")
    return found


def changed():
    """Files under runs/ that differ from runs/SHA256SUMS, are missing, or are not listed."""
    import hashlib
    runs = ROOT / "runs"
    listed = {line.split(None, 1)[1].strip(): line.split()[0] for line in (runs / "SHA256SUMS").read_text().splitlines()}
    here = {str(p.relative_to(runs)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [*runs.glob("*.csv"), *runs.glob("collapses/*/*")]}
    return [f"runs/{f}: {'missing' if f not in here else 'not listed' if f not in listed else 'changed'}, by runs/SHA256SUMS"
            for f in sorted(set(listed) | set(here)) if listed.get(f) != here.get(f)]


def find(start, pick):
    """The start as a file: itself, or the one in a folder that `pick` asks for."""
    if start.is_file():
        return start.resolve()
    if not start.is_dir():
        sys.exit(f"{start} is not there")
    if pick == "after the cut":
        file = start / "states/postcut_0001.dump"
        return file.resolve() if file.is_file() else sys.exit(f"no {file}")
    key, _, value = pick.partition(" ")
    if key not in ("t", "r_n", "r_j"):
        sys.exit("this part starts before the jet base is there and has no radius to pick by: run the whole jet, by its name without the part")
    return stored.pick(start, key, float(value)).resolve()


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
    lost = [f for f in (state.with_suffix(".json"), state.parents[1] / "transfer.json", *(state.parents[1] / "_gmsh" / n for n in meshes(state))) if not f.is_file()]
    if lost:
        sys.exit("the state needs " + ", ".join(map(str, lost)))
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


def one(code, options, start, neck, out):
    """Runs one command. `neck` is the first input of a jet that is carried on, else None."""
    tag, folder, runner = version(code)
    if out.exists():
        sys.exit(f"{out} is there already")
    here, path = checkout(tag, folder)
    words = shlex.split(options)
    if any(c.dest == "max_wall_s" for c in parser(tag, folder, runner)._actions) and "--max-wall-s" not in words:
        words += ["--max-wall-s", "1e9"]
    if runner == "run_bursting.py":
        command = [runner, "cases/bursting_oh0p03.json", "--out", str(out), *words, *(["--restart-from", str(start)] if start else [])]
    elif neck:
        command = [runner, str(neck), "--out", str(out), *words, "--resume", str(carried(start, neck, out))]
    else:
        command = [runner, str(start), "--out", str(out), *words]
    library = os.environ.get("GRAVITY_COLLAPSE_SRC") or str(ROOT / "libs/singular-jets-gravity/src")
    env = {"OMP_NUM_THREADS": "1", **os.environ, "GRAVITY_COLLAPSE_SRC": library, "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": os.pathsep.join([*map(str, path), *filter(None, [os.environ.get("PYTHONPATH")])])}
    print("command:", shlex.join(["python", *command]), f"\nin: {here}", flush=True)
    return subprocess.run([sys.executable, *command], cwd=here, env=env).returncode


def check(table):
    bad = [f"{n}: {x}" for n in table for x in broken(table, n)] + collapse.broken() + changed()
    print("\n".join(bad + [f"{len(table)} runs and {len(collapse.read('collapses.csv'))} collapses, {len(bad)} faults"]))
    return 1 if bad else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?")
    p.add_argument("--start", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--add", default="")
    p.add_argument("--check", "--all", action="store_true")
    a = p.parse_args()
    table = rows()
    if a.check:
        return check(table)
    jet = a.name not in table and f"{a.name}.1" in table
    if not jet and a.name not in table:
        sys.exit(f"no run {a.name} in runs/commands.csv")
    try:
        names = whole(table, a.name) if jet else chain(table, a.name)
        bad = [f"{n}: {x}" for n in names for x in broken(table, n)]
    except Refused as e:
        bad = [f"{a.name}: {e}"]
    if bad:
        sys.exit("broken: " + "\n        ".join(bad))
    first, row = table[names[0]], table[names[-1]]
    def shown(r):
        return r["start"] + (f"; pick: {r['pick']}" if r["pick"] else "") + (f"; our file: {r['start_file']}" if r["start_file"] else "")
    if jet:
        todo = stages(table, names)
        print(f"{a.name}: {len(names)} parts, run as {len(todo)}\nstarts from: {shown(first)}")
        for i, (code, options, start, parts) in enumerate(todo, 1):
            print(f"{i}: {parts[0]}" + (f" to {parts[-1].removeprefix(a.name)}" if len(parts) > 1 else "") + (f", from r_j {start}" if start else "") + f"; version {version(code)[0]}\n   {options}")
    else:
        more = "carried on" in row["stage"]
        options = row["options"] + (" --r-j-end " + row["stop"][4:] if row["stop"].startswith("r_j") else "")
        print(f"{a.name}: {row['stage']}, version {version(row['code'])[0]}\nstarts from: {shown(row)}")
        if more:
            print(f"first input: {shown(first)}")
        if row["stop"]:
            print(f"the next part starts at: {row['stop']}")
        print(f"options: {options}")
    if not a.out:
        return 0
    from_zero = row["start"].startswith("t 0")
    if not from_zero and not a.start or not jet and more and not a.input:
        sys.exit("give the start: --start FROM" + ("" if jet or not more else " --input NECK.npz"))
    out = a.out.resolve()
    if not jet:
        start = None if from_zero else find(a.start, row["pick"])
        neck = find(a.input, first["pick"]) if more else None
        return one(row["code"], f"{options} {a.add}", start, neck, out)
    neck = find(a.start, first["pick"])
    for i, (code, options, start, _) in enumerate(todo, 1):
        here = out / str(i)
        if here.exists() and i < len(todo):
            print(f"{here} is there already: used as it is")
            continue
        out.mkdir(parents=True, exist_ok=True)
        if end := one(code, f"{options} {a.add}", find(out / str(i - 1), f"r_j {start}") if i > 1 else neck, neck if i > 1 else None, here):
            return end
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
