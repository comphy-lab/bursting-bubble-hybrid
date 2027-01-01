#!/usr/bin/env python3
"""The shell commands of one collapse in Basilisk C, leg by leg: when to stop, which state to take. Starts nothing.

    python tools/collapse.py 0.030-20            # the commands of every leg and of the second stage
    python tools/collapse.py --check             # input files and runs/legs.csv of every collapse

The commands are made from runs/legs.csv. Run them by hand or paste them in a job script, from the top of a clone.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
NEEDED = {"first": "Oh MAXlevel MINlevel tsnap tmax drillNcellsK drillMaxlevelFocus drillMaxlevelBelow",
          "second": "Oh MAXlevel MINlevel tsnap tmax drillNcellsK"}


def read(name):
    with open(RUNS / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def numbers(path):
    """NAME=NUMBER of a parameter file. Raises ValueError with the line that is not one."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line := line.split("#")[0].strip():
            key, _, value = line.partition("=")
            try:
                out[key.strip()] = float(value)
            except ValueError:
                raise ValueError(f"'{line}' is not NAME=NUMBER") from None
    return out


def broken(names=None):
    """What is wrong with the collapses: files, numbers, order of the legs, stops."""
    found, table, legs = [], {r["name"]: r for r in read("collapses.csv")}, read("legs.csv")
    for name in sorted({r["collapse"] for r in legs} - set(table)):
        found.append(f"{name}: in legs.csv, not in collapses.csv")
    for name, row in table.items():
        if names and name not in names:
            continue
        mine, folder, last = [r for r in legs if r["collapse"] == name], RUNS / "collapses" / name, 0.
        here = {p.name for p in folder.glob("*.params")}
        want = {r["params"] for r in mine} | {"second-stage.params", "hybrid.params"}
        found += [f"{name}: {f} is missing" for f in sorted(want - here)]
        found += [f"{name}: {f} is in no row of legs.csv" for f in sorted(here - want)]
        if not mine or mine[-1]["stage"] != "second":
            found.append(f"{name}: legs.csv does not end with the second stage")
        if row["start"] != "t 0" and not re.fullmatch(r"run oh[\d.]+-[a-z] of Bursting-Bubble", row["start"]):
            found.append(f"{name}: start '{row['start']}' is not understood")
        if row["start"] == "t 0" and not (mine and mine[0]["start"] == "t 0"):
            found.append(f"{name}: legs.csv does not start at t 0")
        for f in sorted(want & here):
            try:
                n = numbers(folder / f)
            except ValueError as e:
                found.append(f"{name}: {f}: {e}")
                continue
            need = "hyMode hyRjStop" if f == "hybrid.params" else NEEDED["second" if f.startswith("second") else "first"]
            found += [f"{name}: {f} has no {k}" for k in need.split() if k not in n]
            if "Oh" in n and n["Oh"] != float(row["Oh"]):
                found.append(f"{name}: {f} has Oh {n['Oh']}, the table {row['Oh']}")
        for r in mine:
            m, where = re.fullmatch(r"(t|r_n|r_j) ([\d.]+)", r["until"]), f"{name}, leg {r['leg']}"
            if not m:
                found.append(f"{where}: stop '{r['until']}' is not understood")
            elif m[1] == "t":
                if float(m[2]) <= last:
                    found.append(f"{where}: stops at t {m[2]}, not after the leg before it")
                last = float(m[2])
            if not (r["processes"].isdigit() or r["processes"] == "not recorded"):
                found.append(f"{where}: number of processes '{r['processes']}'")
            if r["stage"] == "first" and m and m[1] == "r_n":
                after = mine[mine.index(r) + 1:]
                if not after or after[0]["start"] != r["until"]:
                    found.append(f"{where}: the second stage does not start at its {r['until']}")
                if not (re.fullmatch(r"[\d.]+", r["near_t"]) and last < float(r["near_t"])):
                    found.append(f"{where}: near_t '{r['near_t']}' is not after the leg before it")
            want = "t 0" if r is mine[0] and row["start"] == "t 0" else r["start"] if r["stage"] == "second" else "last restart"
            if r["start"] != want or r["stage"] == "second" and not re.fullmatch(r"r_n 0\.\d+", r["start"]):
                found.append(f"{where}: start '{r['start']}' is not understood")
            if r["TSNAPFAC"] and not (re.fullmatch(r"[\d.]+", r["TSNAPFAC"]) and 0 < float(r["TSNAPFAC"]) <= 1):
                found.append(f"{where}: TSNAPFAC {r['TSNAPFAC']}")
    return found


def commands(name):
    row = next(r for r in read("collapses.csv") if r["name"] == name)
    legs = [r for r in read("legs.csv") if r["collapse"] == name]
    say = [f"# collapse {name}: {row['basilisk']}"]
    say += ["CLONE=$PWD"]
    folder = {"first": "basilisk-first-stage-v2/basilisk/first-stage", "second": "basilisk-approach-v2/basilisk/approach"}
    def program(r):                             # one program for each compiler
        return ("first-stage" if r["stage"] == "first" else "approach") + "-gcc" + r["gcc"]
    for stage, where in folder.items():
        built, tag = set(), where.split("/")[0]
        for r in legs:
            if r["stage"] == stage and program(r) not in built:
                if not built:
                    say += [f"[ -d versions/{tag} ] || git worktree add --detach versions/{tag} {tag}"]
                built.add(program(r))
                say += [f"# with qcc of Basilisk {r['basilisk']}; for gcc put the path of GCC {r['gcc']}",
                        f"(cd versions/{where} && OMPI_CC=gcc CC99='mpicc -std=gnu99' qcc -D_DEFAULT_SOURCE=1 -D_MPI=1 -O2{' -Wall' if stage == 'second' else ''} "
                        f"-disable-dimensions -Isrc-local {where.split('/')[-1]}.c -o {program(r)} -lm)"]
    say += [f"mkdir -p out/{name}/first out/{name}/second/dumps"]
    for r in legs:
        np = r["processes"] if r["processes"].isdigit() else "32"
        note = "" if r["processes"].isdigit() else ", number of processes not recorded"
        if r["stage"] == "first":
            key, value = r["until"].split()
            say += ["", f"# first stage, leg {r['leg']}: from {r['start']} until {r['until']}{note}; {r['basilisk']}, GCC {r['gcc']}", f"cd $CLONE/out/{name}/first"]
            if r["start"] == "t 0":
                say += ["cp STATE restart                 # the state at t = 0, step 1 of the main README", 'echo "0 0 0 0" > drillstate']
            source, run = f"$CLONE/runs/collapses/{name}/{r['params']}", (f"TSNAPFAC={r['TSNAPFAC']} " if r["TSNAPFAC"] else "") + f"mpirun -np {np} $CLONE/versions/{folder['first']}/{program(r)} case.params"
            if key == "t":
                say += [f"sed 's/^tmax=.*/tmax={value}/' {source} > case.params       # stops there", run]
            else:
                say += [f"cp {source} case.params", run + " &", "RUN=$!",
                        f"(cd $CLONE && uv run python tools/state.py out/{name}/first --r-n {value} --wait $RUN) || echo 'do what the line above says before the second stage'",
                        "kill $RUN 2>/dev/null; wait $RUN || true      # the neck is stored, or closure has passed"]
        else:
            first = any(x["stage"] == "first" for x in legs)
            source = f"$CLONE/out/{name}/first" if first else f"FOLDER    # the {row['start']}, papers/basilisk-drivers; our state: {row['second_stage_from']}"
            value = r["start"].split()[1]
            stop = ("# it stops by itself" if r["until"].startswith("r_j") else "# when dumps/rn0.00510-t... is there: touch STOP")
            say += ["", f"# second stage: from {r['start']} until {r['until']}{note}; {r['basilisk']}, GCC {r['gcc']}", f"cd $CLONE/out/{name}/second",
                    f"FROM={source}",
                    f"cp $(cd $CLONE && uv run python tools/state.py $FROM --r-n {value}) restart      # the stored state nearest to that neck",
                    f"cp $CLONE/runs/collapses/{name}/second-stage.params case.params", f"cp $CLONE/runs/collapses/{name}/hybrid.params .",
                    "(cd $CLONE && uv run python tools/neck.py $OLDPWD/restart)      # put this r_n and z_n in hybrid.params as hyRn0 and hyZn0",
                    'echo "0 0 0 1" > drillstate', f"mpirun -np {np} $CLONE/versions/{folder['second']}/{program(r)} case.params      {stop}"]
    if row["frame"] != "-":
        say += ["", f"# the frame for the finite-element code: tools/state.py $CLONE/out/{name}/second --r-n 0.0144"]
    return say


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and a.name not in {r["name"] for r in read("collapses.csv")}:
        sys.exit("give a collapse: " + " ".join(r["name"] for r in read("collapses.csv")))
    if bad := broken({a.name} if a.name else None):
        sys.exit("\n".join(bad))
    print("ok" if a.check else "\n".join(commands(a.name)))
