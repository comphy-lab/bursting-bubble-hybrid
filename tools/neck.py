#!/usr/bin/env python3
"""Neck of the cavity in a stored Basilisk state: time, radius r_n and height z_n.

    python tools/neck.py DUMP [DUMP ...]

These are the values hyRn0 and hyZn0 of hybrid.params: they place the fine mesh before the first step
of the second stage. The rule is the one that chose the starts of the runs: the neck is the smallest
radius of the cavity wall between 0.012 and 0.12 above the floor of the open cavity. The wall radius
at a height is the gas length along the radius from the axis to the first full liquid cell. Heights
are sampled every 2e-4. The last column says how much wider the cavity is below the neck, in per cent.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fem"))


def neck(path):
    from bdump import read
    dump = read(path)
    z, r, d, f = (np.asarray(dump[k]) for k in ("z", "r", "dx", "f"))
    near = (z > -1.8) & (z < -1.2) & (r < 0.5)
    z, r, d, f = z[near], r[near], d[near], f[near]
    height = np.arange(-1.78, -1.25, 2e-4) + 1.1e-5
    wall = np.full(len(height), np.nan)
    for i, h in enumerate(height):
        k = np.where(np.abs(z - h) <= d / 2)[0]
        k = k[np.argsort(r[k])]
        gas = f[k] < 1e-6
        if gas.any():
            full = np.where(f[k] > 1 - 1e-6)[0]
            full = full[full > np.argmax(gas)]
            end = full[0] if len(full) else len(k)
            wall[i] = np.sum((1 - f[k][:end]) * d[k][:end])
    has = np.where(wall > 0)[0]
    if not len(has):
        return dump["meta"]["t"], np.nan, np.nan, np.nan
    # the floor of the open cavity: down from the top as long as every height meets gas
    empty = np.where(~(wall > 0))[0]
    floor = height[max([g + 1 for g in empty if g < has[-1]], default=has[0])]
    span = np.where((height > floor + 0.012) & (height < floor + 0.12) & (wall > 0))[0]
    if not len(span):
        return dump["meta"]["t"], np.nan, np.nan, np.nan
    j = span[np.argmin(wall[span])]
    below = np.where((height >= floor) & (height < height[j]) & (wall > 0))[0]
    return dump["meta"]["t"], wall[j], height[j], 100 * (wall[below].max() / wall[j] - 1)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        raise SystemExit(__doc__)
    for name in sys.argv[1:]:
        t, r_n, z_n, wider = neck(name)
        print(f"t = {t:.8f}  hyRn0={r_n:.5f}  hyZn0={z_n:.5f}  wider below {wider:.1f} %")
