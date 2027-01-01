#!/usr/bin/env python3
"""The stored state of a run nearest to a neck radius, a radius of the jet base, or a time.

    python tools/state.py FOLDER                  # every stored state, with its radius
    python tools/state.py FOLDER --r-n 0.0236     # neck radius: first and second stage, necks
    python tools/state.py FOLDER --r-j 0.0302     # radius of the jet base: jets
    python tools/state.py FOLDER --t 0.45269      # time
    ... --before                                  # the last one before that point, not the nearest

FOLDER is the folder of a run. Use radii to go from one run to the next: the numbers in names such as final_0001.dump depend on
when a run was stopped. r_n falls and r_j grows with time, so "before" is a larger r_n and a smaller r_j.
"""
import argparse
import csv
import json
import math
import re
import sys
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
    snapshots = [p for p in folder.glob("intermediate/snapshot-*") if re.fullmatch(r"snapshot-[\d.]+", p.name)]
    if snapshots and not any(p.parent.name == "dumps" for *_, p in out):
        from neck import neck
        for p in sorted(snapshots)[-40:]:       # the neck is measured, 1 s each; the last ones are enough
            t, r_n, *_ = neck(p)
            out.append((t, r_n, math.nan, p))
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
        sys.exit(f"the nearest state in {folder} is {best[3].name} at {key} {best[k]:.6g}, {100 * off:+.1f} % from {value:g}: run that stage further, or store more states")
    print(f"start: {best[3]} at {key} {best[k]:.6g}, wanted {value:g}", file=sys.stderr)
    return best[3]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    g = p.add_mutually_exclusive_group()
    for name in ("r_n", "r_j", "t"):
        g.add_argument("--" + name.replace("_", "-"), type=float)
    p.add_argument("--before", action="store_true")
    a = p.parse_args()
    if not a.folder.is_dir():
        sys.exit(f"no folder {a.folder}")
    for name in ("r_n", "r_j", "t"):
        if getattr(a, name) is not None:
            print(pick(a.folder, name, getattr(a, name), a.before))
            break
    else:
        for t, r_n, r_j, path in states(a.folder):
            print(f"t {t:.8f}  r_n {r_n:.6g}  r_j {r_j:.6g}  {path}")
