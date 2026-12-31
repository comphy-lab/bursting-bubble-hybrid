"""Sharp interface from VOF fractions: PLIC points -> ordered chains -> least-squares spline with
adaptive knots -> exact-volume normal offset. Coordinates (r, z); f is the liquid fraction."""
import numpy as np
from scipy.interpolate import BSpline, make_lsq_spline
from scipy.spatial import cKDTree, Delaunay


class Cells:
    """Same-level lookup on leaves with a coarser/finer fallback."""

    def __init__(self, d):
        self.d = d
        self.z0, self.r0 = d["meta"]["origin"]
        self.box = d["meta"]["box"]
        self.lev = d["level"].astype(np.int64)
        i = np.floor((d["z"] - self.z0) / d["dx"]).astype(np.int64)
        j = np.floor((d["r"] - self.r0) / d["dx"]).astype(np.int64)
        self.key = self._key(self.lev, i, j)
        self.order = np.argsort(self.key)
        self.sorted = self.key[self.order]
        self.i, self.j = i, j

    @staticmethod
    def _key(l, i, j):
        return (l << 52) | (i << 26) | j

    def find(self, l, i, j):
        k = self._key(l, i, j)
        p = np.clip(np.searchsorted(self.sorted, k), 0, len(self.sorted) - 1)
        return np.where(self.sorted[p] == k, self.order[p], -1)

    def value(self, q, l, i, j):
        """Cell average of q at (l, i, j); r < 0 mirrors (q even)."""
        top = np.left_shift(1, l)
        j = np.where(j < 0, -1 - j, np.where(j >= top, 2 * top - 1 - j, j))
        i = np.clip(i, 0, top - 1)
        out = np.full(i.shape, np.nan)
        p = self.find(l, i, j)
        out[p >= 0] = q[p[p >= 0]]
        for up in (1, 2, 3):
            m = np.isnan(out)
            if not m.any():
                return out
            p = self.find(l[m] - up, i[m] >> up, j[m] >> up)
            v = np.full(m.sum(), np.nan); v[p >= 0] = q[p[p >= 0]]
            out[m] = v
        m = np.isnan(out)
        if m.any():
            out[m] = self._children(q, l[m], i[m], j[m])
        return out

    def _children(self, q, l, i, j, depth=3):
        """Area average over the four children; a child that is refined itself is averaged in turn
        (a leaf's neighbour may hold leaves two levels finer on its far side)."""
        acc = np.zeros(len(l))
        for a in (0, 1):
            for b in (0, 1):
                ic, jc = 2 * i + a, 2 * j + b
                p = self.find(l + 1, ic, jc)
                v = np.where(p >= 0, q[p], np.nan)
                n = p < 0
                if n.any() and depth > 1:
                    v[n] = self._children(q, l[n] + 1, ic[n], jc[n], depth - 1)
                acc += v
        return acc / 4


def plic(d, eps=1e-6):
    """Facet midpoints and unit normals (out of the liquid) of all mixed cells, plus sizes, f."""
    c = Cells(d)
    f = d["f"]
    m = np.flatnonzero((f > eps) & (f < 1 - eps))
    l, i, j, h = c.lev[m], c.i[m], c.j[m], d["dx"][m]
    s = {(a, b): c.value(f, l, i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
    nz = sum(w * (s[1, b] - s[-1, b]) for b, w in ((-1, 1), (0, 2), (1, 1)))
    nr = sum(w * (s[a, 1] - s[a, -1]) for a, w in ((-1, 1), (0, 2), (1, 1)))
    # centred-columns candidates, chosen as in Basilisk's mixed-Youngs-centred rule
    hz = {b: s[-1, b] + s[0, b] + s[1, b] for b in (-1, 0, 1)}
    hr = {a: s[a, -1] + s[a, 0] + s[a, 1] for a in (-1, 0, 1)}
    slope_r = (hz[1] - hz[-1]) / 2   # d(column of f along z)/dr
    slope_z = (hr[1] - hr[-1]) / 2
    n1 = np.stack([np.sign(nz), slope_r]); n2 = np.stack([slope_z, np.sign(nr)])
    a1, a2 = [v / np.maximum(np.abs(v).sum(0), 1e-30) for v in (n1, n2)]
    ny = np.stack([nz, nr]) / np.maximum(np.abs(nz) + np.abs(nr), 1e-30)
    vert = np.abs(slope_r) <= np.abs(slope_z)
    n = np.where(vert, a1, a2)
    big = np.where(vert, np.abs(a1[0]), np.abs(a2[1]))
    n = np.where(big < np.max(np.abs(ny), 0), n, ny)
    n = -n / np.maximum(np.hypot(*n), 1e-30)  # out of the liquid
    # facet midpoint: liquid is n.x <= alpha in the unit cell centred on 0
    a, b = np.sort(np.abs(n), 0)              # a <= b, positive normal components
    F = np.minimum(f[m], 1 - f[m])
    # area below alpha' (corner-based) for a line a x + b y = al
    small = F * 2 * a * b < a * a
    al = np.where(small, np.sqrt(np.maximum(2 * a * b * F, 0)), F * b + a / 2)
    # end points in (x along a, y along b), origin at the corner
    with np.errstate(divide="ignore", invalid="ignore"):
        x1 = np.where(small, np.where(a > 0, al / a, 1.0), 1.0)
        y1 = np.where(small, 0.0, (al - a) / b)
        y0 = al / b
    mx, my = x1 / 2 - 0.5, (y0 + y1) / 2 - 0.5
    flip = np.where(f[m] <= 0.5, 1.0, -1.0)   # solved for the minority phase
    zmaj = np.abs(n[0]) >= np.abs(n[1])
    oz = np.where(zmaj, my, mx) * np.where(n[0] >= 0, 1, -1) * flip
    orr = np.where(zmaj, mx, my) * np.where(n[1] >= 0, 1, -1) * flip
    return {"r": d["r"][m] + orr * h, "z": d["z"][m] + oz * h, "nr": n[1], "nz": n[0],
            "h": h, "f": f[m], "cell": m}


def chains_from_points(p, gap=2.6):
    """Order the facet midpoints into chains by marching along the tangent."""
    P = np.c_[p["r"], p["z"]]; h = p["h"]
    t = np.c_[-p["nz"], p["nr"]]
    tree = cKDTree(P)
    used = np.zeros(len(P), bool)
    chains = []
    starts = np.flatnonzero(p["r"] < 1.01 * h)
    starts = starts[np.argsort(p["z"][starts])]
    def march(k, sign):
        out = [k]; used[k] = True; direction = sign * t[k]
        while True:
            q = tree.query_ball_point(P[k], gap * h[k])
            q = np.array([x for x in q if not used[x]], int)
            if not len(q):
                return out
            dv = P[q] - P[k]; dist = np.hypot(*dv.T)
            along = dv @ direction
            ok = (along > -0.15 * dist) & (np.abs(t[q] @ direction) > 0.2) 
            if not ok.any():
                return out
            q, dist, along = q[ok], dist[ok], along[ok]
            b = q[np.argmin(dist + 0.7 * (dist - along))]
            used[b] = True
            nd = t[b] * np.sign(t[b] @ direction)
            step = P[b] - P[k]; step = step / max(np.hypot(*step), 1e-30)
            direction = nd + 0.5 * step; direction /= np.hypot(*direction)
            k = b; out.append(b)
    for k in starts:
        if used[k]:
            continue
        s = 1.0 if t[k][0] > 0 else -1.0
        chains.append(np.array(march(k, s)))
    return chains, used


def fit(p, idx, h_ref, knot0=12.0, knot_min=2.5, tol=0.05, r_wall=None, grow=0.03, end_axis=False,
        wall=None):
    """LSQ cubic spline (r(s), z(s)) through the ordered points idx; mirrored at the axis ends.

    Knots start knot0 cells apart (wider away from the axis: grow * r) and are halved, down to
    knot_min cells, wherever the smoothed residual exceeds tol cells. Returns (spline, L, info)."""
    r, z, h = p["r"][idx].copy(), p["z"][idx].copy(), p["h"][idx]
    s = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(z)))]
    # marching order is locally irregular: re-parameterise by projection on a smoothed copy
    for _ in range(3):
        w = 7
        ker = np.ones(w) / w
        rs = np.convolve(np.pad(r, w // 2, mode="reflect", reflect_type="odd"), ker, "valid")
        zs = np.convolve(np.pad(z, w // 2, mode="edge"), ker, "valid")
        S = np.r_[0, np.cumsum(np.hypot(np.diff(rs), np.diff(zs)))]
        tr = np.gradient(rs, S + np.arange(len(S)) * 1e-15); tz = np.gradient(zs, S + np.arange(len(S)) * 1e-15)
        nn = np.hypot(tr, tz) + 1e-30
        s = S + ((r - rs) * tr + (z - zs) * tz) / nn
        o = np.argsort(s, kind="stable")
        r, z, h, s = r[o], z[o], h[o], s[o]
    # arclength origin on the axis: extrapolate to r = 0
    s = s - s[0] + r[0]
    L = s[-1] + (r[-1] if end_axis else 0.0)
    n_m = min(len(s) - 1, 60)
    R = np.r_[-r[:n_m][::-1], r]; Z = np.r_[z[:n_m][::-1], z]; SS = np.r_[-s[:n_m][::-1], s]
    if end_axis:
        R = np.r_[R, -r[-n_m:][::-1]]; Z = np.r_[Z, z[-n_m:][::-1]]
        SS = np.r_[SS, 2 * L - s[-n_m:][::-1]]
    if wall is not None:
        pass
    keep = np.r_[True, np.diff(SS) > 1e-9]
    R, Z, SS = R[keep], Z[keep], SS[keep]
    H = np.r_[np.full(0, h_ref)]
    # initial knots
    kn = [SS[0]]
    while kn[-1] < SS[-1]:
        x = kn[-1]
        loc = abs(np.interp(x, SS, R))
        kn.append(x + max(knot0 * h_ref, grow * loc))
    kn = np.array(kn); kn = kn[kn < SS[-1] - 4 * h_ref]
    kn = np.r_[kn, SS[-1]]
    for it in range(8):
        cnt = np.histogram(SS, kn)[0]
        ok = np.r_[True, cnt >= 2]; ok[-1] = True
        kn = kn[ok] if ok.all() else np.r_[kn[0], kn[1:-1][ok[1:-1]], kn[-1]]
        T = np.r_[[kn[0]] * 3, kn, [kn[-1]] * 3]
        sp = make_lsq_spline(SS, np.c_[R, Z], T, k=3)
        der = sp(SS, 1); nrm = np.c_[der[:, 1], -der[:, 0]] / (np.hypot(*der.T)[:, None] + 1e-30)
        res = ((np.c_[R, Z] - sp(SS)) * nrm).sum(1) / h_ref
        c = np.convolve(res, np.ones(5) / 5, "same")
        iv = np.clip(np.searchsorted(kn, SS, "right") - 1, 0, len(kn) - 2)
        worst = np.zeros(len(kn) - 1); np.maximum.at(worst, iv, np.abs(c))
        split = (worst > tol) & (np.diff(kn) > 2 * knot_min * h_ref)
        if not split.any():
            break
        kn = np.sort(np.r_[kn, 0.5 * (kn[1:] + kn[:-1])[split]])
    inside = (SS >= 0) & (SS <= L)
    info = {"knots": len(kn), "rms": float(np.sqrt(np.mean(res[inside] ** 2))),
            "max": float(np.abs(res[inside]).max()), "s": SS[inside], "res": res[inside], "iter": it}
    return sp, L, info


def revolved(r, z):
    """pi int r^2 dz along a polyline (exact for straight segments)."""
    return np.pi / 3 * np.sum((r[1:] ** 2 + r[1:] * r[:-1] + r[:-1] ** 2) * np.diff(z))
