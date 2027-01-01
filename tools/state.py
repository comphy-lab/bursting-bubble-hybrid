#!/usr/bin/env python3
"""The stored state of a run nearest to a neck radius, a radius of the jet base, or a time.

    python tools/state.py FOLDER                  # every stored state, with its radius
    python tools/state.py FOLDER --r-n 0.0236     # neck radius: first and second stage, necks
    python tools/state.py FOLDER --r-j 0.0302     # radius of the jet base: jets
    python tools/state.py FOLDER --t 0.45269      # time
    ... --before                                  # the last one before that point, not the nearest
    ... --r-n 0.0236 --wait PID                   # first waits until the running program PID has stored such a neck

FOLDER is the folder of a run. Use radii to go from one run to the next: the numbers in names such as final_0001.dump depend on
when a run was stopped. r_n falls and r_j grows with time, so "before" is a larger r_n and a smaller r_j.
After closure the radius measured in a Basilisk state grows again and is that of the jet base. Such states are never taken for a neck.
"""
import argparse
import csv
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

FAR = .05                                       # a state further off than this, relative, is refused


def history(folder):
    """time, r_n, r_j of every step of a finite-element run."""
    if not (folder / "collapse.txt").is_file():
        return []
    with open(folder / "collapse.txt", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        names = {n.lstrip("# "): n for n in rows.fieldnames}
        return [tuple(float(r[names[n]]) for n in ("time", "r_n", "r_j")) for r in rows if r[names["r_j"]]]


measured = {}


def necks(folder):
    """(time, r_n, file) of the Basilisk snapshots up to closure, and the first one after it or None. 1 s for each new one."""
    from neck import neck
    out = []
    for p in sorted(p for p in Path(folder).glob("intermediate/snapshot-*") if re.fullmatch(r"snapshot-[\d.]+", p.name)):
        if p not in measured:
            measured[p] = neck(p)[:2]
        t, r_n = measured[p]
        if out and out[-1][1] < .1 and not r_n < 1.02 * out[-1][1]:
            return out, p                       # r_n only falls before closure
        out.append((t, r_n, p))
    return out, None


def states(folder):
    """(time, r_n, r_j, file) of every stored state, by time. nan where a run has no such number."""
    folder, out, steps = Path(folder), [], None
    for p in folder.glob("neck-r*.npz"):
        out.append((math.nan, float(p.stem.removeprefix("neck-r")), math.nan, p))
    for p in folder.glob("states/*.json"):
        if p.with_suffix(".dump").exists():
            steps = history(folder) if steps is None else steps
            t = json.loads(p.read_text())["time"]
            step = min(steps, key=lambda s: abs(s[0] - t), default=(math.nan,) * 3)
            out.append((t, *(step[1:] if abs(step[0] - t) < 1e-9 else (math.nan, math.nan)), p.with_suffix(".dump")))
    for p in folder.glob("dumps/rn*-t*"):
        if m := re.fullmatch(r"rn([\d.]+)-t([\d.]+)", p.name):
            out.append((float(m[2]), float(m[1]), math.nan, p))
    if not any(p.parent.name == "dumps" for *_, p in out):
        out += [(t, r_n, math.nan, p) for t, r_n, p in necks(folder)[0]]
    return sorted(out, key=lambda s: (s[0] if s[0] == s[0] else -s[1], str(s[3])))


def pick(folder, key, value, before=False):
    """The stored state nearest to `value` of `key` (r_n, r_j or t). Ends with one line if there is none within 5 %."""
    k = ("t", "r_n", "r_j").index(key)
    have = [s for s in states(folder) if math.isfinite(s[k])]
    if key == "r_n":                            # a neck is a file made for the next run, not a restart state
        have = [s for s in have if s[3].parent.name != "states"]
    if before:
        have = [s for s in have if (s[k] >= value if key == "r_n" else s[k] <= value)]
    if not have:
        sys.exit(f"no stored state with a {key} in {folder}")
    best = min(have, key=lambda s: abs(s[k] - value))
    off = best[k] / value - 1
    if abs(off) > (1e-3 if key == "t" else FAR):
        text = f"the nearest state in {folder} is {best[3].name} at {key} {best[k]:.6g}, {100 * off:+.1f} % from {value:g}: "
        if key == "r_n" and best[3].name.startswith("snapshot-"):
            have, after = necks(folder)
            wider = [p for _, r_n, p in have if r_n > value]
            if wider and (after or have[-1][1] < value):
                sys.exit(text + f"the run has passed this neck between two stored states. Go back and store more often: cp {wider[-1]} {folder}/restart; "
                         f"echo '0 0 0 1' > {folder}/drillstate; move the later snapshots away; start the leg again with half its TSNAPFAC")
        sys.exit(text + "run that stage further, or store more states")
    print(f"start: {best[3]} at {key} {best[k]:.6g}, wanted {value:g}", file=sys.stderr)
    return best[3]


def wait(folder, value, pid):
    """Until a neck below `value` is stored, closure has passed, or the program has ended."""
    while True:
        have, after = necks(folder)
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        if after or have and have[-1][1] <= value or not state or state[0] == "Z":
            return
        time.sleep(10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    g = p.add_mutually_exclusive_group()
    for name in ("r_n", "r_j", "t"):
        g.add_argument("--" + name.replace("_", "-"), type=float)
    p.add_argument("--before", action="store_true")
    p.add_argument("--wait", type=int, metavar="PID")
    a = p.parse_args()
    if not a.folder.is_dir():
        sys.exit(f"no folder {a.folder}")
    if a.wait and a.r_n is None:
        sys.exit("--wait goes with --r-n")
    if a.wait:
        wait(a.folder, a.r_n, a.wait)
    for name in ("r_n", "r_j", "t"):
        if getattr(a, name) is not None:
            print(pick(a.folder, name, getattr(a, name), a.before))
            break
    else:
        for t, r_n, r_j, path in states(a.folder):
            print(f"t {t:.8f}  r_n {r_n:.6g}  r_j {r_j:.6g}  {path}")
