"""The transferred state of one Basilisk dump: chains, velocities, reference budgets."""
import numpy as np
from bdump import read
from interface import plic, chains_from_points, fit, revolved
from velocity import PhaseVelocity, budget_cells


def graded_samples(sp, L, h, fine=0.5, frac=0.05, cap=0.02):
    """Arclengths of the control points: at most ``frac`` radii of curvature (and of r) apart,
    never finer than ``fine`` cells."""
    s = np.linspace(0, L, int(L / (0.5 * h)) + 1)
    d1, d2 = sp(s, 1), sp(s, 2)
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
    r = np.abs(sp(s)[:, 0])
    ds = np.clip(np.minimum(frac / np.maximum(k, 1e-9), frac * r + 2 * fine * h), fine * h, cap)
    # limit the growth of the spacing along the curve
    g = 0.05; step = s[1] - s[0]
    for i in range(1, len(ds)):
        ds[i] = min(ds[i], ds[i - 1] + g * step)
    for i in range(len(ds) - 2, -1, -1):
        ds[i] = min(ds[i], ds[i + 1] + g * step)
    n = np.r_[0, np.cumsum(step / ds[:-1])]
    m = int(np.ceil(n[-1])); m += m % 2
    return np.interp(np.linspace(0, n[-1], m + 1), n, s)


class BasiliskState:
    def __init__(self, path, h=None):
        self.d = d = read(path)
        self.path = str(path)
        self.t = d["meta"]["t"]
        p = plic(d)
        self.points = p
        chains, used = chains_from_points(p)
        self.unused = int((~used).sum())
        self.h = h or float(p["h"].min())
        dv = 2 * np.pi * d["r"] * d["dx"] ** 2
        self.liquid_volume_cells = float((dv * d["f"]).sum())
        self.chains, self.crumbs = [], []
        for c in chains:
            if len(c) < 24 and p["r"][c].max() < 6 * self.h:
                # a bubble or drop a few cells wide on the axis: left out, its cells recorded
                m = ((np.abs(d["z"] - p["z"][c].mean()) < np.ptp(p["z"][c]) / 2 + 1.5 * self.h)
                     & (d["r"] < p["r"][c].max() + 1.5 * self.h))
                gas = float((dv * (1 - d["f"]))[m].sum()); liq = float((dv * d["f"])[m].sum())
                self.crumbs.append({"z": float(p["z"][c].mean()), "r": float(p["r"][c].max()),
                                    "gas": gas, "liquid": liq, "facets": len(c)})
                continue
            closed = p["r"][c[-1]] < 0.01
            hc = float(np.median(p["h"][c][p["r"][c] < 0.1]))
            sp, L, info = fit(p, c, hc, end_axis=closed)
            self.chains.append({"idx": c, "spline": sp, "L": L, "info": info, "closed": closed, "h": hc})
        self.main = [c for c in self.chains if not c["closed"]][-1]
        self.pockets = [c for c in self.chains if c["closed"]]
        # exact gas volume of each pocket: the cells of its own region
        for c in self.pockets:
            z = p["z"][c["idx"]]; r = p["r"][c["idx"]].max()
            m = (d["z"] > z.min() - 2 * self.h) & (d["z"] < z.max() + 2 * self.h) & (d["r"] < r + 2 * self.h)
            c["volume_cells"] = float((dv[m] * (1 - d["f"][m])).sum())

    def curve(self, c, volume=None, **kw):
        """Control points of a chain, moved along the normal so that the revolved volume matches."""
        s = graded_samples(c["spline"], c["L"], c["h"], **kw)
        def pts(delta, s):
            x, t = c["spline"](s), c["spline"](s, 1)
            n = np.c_[t[:, 1], -t[:, 0]] / np.hypot(*t.T)[:, None]
            y = x + delta * n
            y[0, 0] = 0.0
            if c["closed"]:
                y[-1, 0] = 0.0
            return y
        fine = np.linspace(0, c["L"], 200001)
        delta = 0.0
        if volume is not None:
            f0 = pts(0.0, fine); v0 = revolved(*f0.T)
            e = 1e-3 * c["h"]; v1 = revolved(*pts(e, fine).T)
            delta = (volume - v0) * e / (v1 - v0)
        return pts(delta, s), delta, revolved(*pts(delta, fine).T)

    def velocity(self, phase):
        return PhaseVelocity(self.d, phase)

    def budgets(self, phase="liquid"):
        return budget_cells(self.d, phase)
