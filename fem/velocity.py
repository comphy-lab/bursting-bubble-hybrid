"""One-sided transfer of a Basilisk velocity to finite-element nodes.

At each node a quadratic polynomial is fitted (weighted least squares) to the nearest cells of the
node's own phase, mirrored across the axis (u_r odd, u_z even), with a Gaussian weight of width ``width``
local cells. Only cells filled by that phase (fraction above ``fmin``) give a value: a mixed cell
stores one velocity for both phases, and the shear of the gas beside the surface would leak in.
"""
import numpy as np
from scipy.spatial import cKDTree


class PhaseVelocity:
    def __init__(self, d, phase="liquid", fmin=0.999, k=40, width=1.6, mirror=0.1):
        frac = d["f"] if phase == "liquid" else 1.0 - d["f"]
        m = frac > fmin
        z, r, h = d["z"][m], d["r"][m], d["dx"][m]
        ur, uz, w = d["u.y"][m], d["u.x"][m], frac[m] ** 2
        a = r < mirror
        self.P = np.r_[np.c_[r, z], np.c_[-r[a], z[a]]]
        self.U = np.r_[np.c_[ur, uz], np.c_[-ur[a], uz[a]]]
        self.w = np.r_[w, w[a]]
        self.h = np.r_[h, h[a]]
        self.tree = cKDTree(self.P)
        self.k, self.width = k, width

    def __call__(self, x, chunk=20000):
        x = np.asarray(x, float)
        out = np.empty((len(x), 2))
        self.far = np.zeros(len(x))
        for s in range(0, len(x), chunk):
            q = x[s:s + chunk]
            dist, i = self.tree.query(q, k=self.k)
            hl = self.h[i[:, 0]]
            D = (self.P[i] - q[:, None]) / hl[:, None, None]
            # a node just off its phase sees the nearest cells one or two away: widen with it
            wid = np.maximum(self.width, 0.45 * dist[:, self.k // 2] / hl)
            W = np.sqrt(self.w[i]) * np.exp(-0.25 * (D ** 2).sum(2) / wid[:, None] ** 2)
            a, b = D[..., 0], D[..., 1]
            A = np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], -1) * W[..., None]
            B = self.U[i] * W[..., None]
            G = np.einsum("nki,nkj->nij", A, A) + 1e-10 * np.eye(6)
            H = np.einsum("nki,nkj->nij", A, B)
            out[s:s + chunk] = np.linalg.solve(G, H)[:, 0]
            self.far[s:s + chunk] = dist[:, 0] / hl
        ax = x[:, 0] <= 1e-12
        out[ax, 0] = 0.0
        return out


def window(r, z, box=(0.12, -1.62, -1.46), soft=0.004):
    """Smooth window of the local control volume (r < box[0], box[1] < z < box[2])."""
    t = np.tanh
    return (0.125 * (1 - t((r - box[0]) / soft)) * (1 + t((z - box[1]) / soft))
            * (1 - t((z - box[2]) / soft)))


def budget_cells(d, phase="liquid", win=window):
    """Mass, axial momentum and kinetic energy (unit density) of one phase in the window."""
    frac = d["f"] if phase == "liquid" else 1.0 - d["f"]
    dv = 2 * np.pi * d["r"] * d["dx"] ** 2 * frac * win(d["r"], d["z"])
    ur, uz = d["u.y"], d["u.x"]
    return {"mass": dv.sum(), "momentum_z": (dv * uz).sum(), "abs_momentum_z": (dv * np.abs(uz)).sum(),
            "kinetic_energy": 0.5 * (dv * (ur ** 2 + uz ** 2)).sum()}


# six-point rule of degree 4 on the unit triangle
_a, _b = 0.445948490915965, 0.091576213509771
_L = np.array([[_a, _a], [1 - 2 * _a, _a], [_a, 1 - 2 * _a], [_b, _b], [1 - 2 * _b, _b], [_b, 1 - 2 * _b]])
_W = np.r_[np.full(3, 0.223381589678011), np.full(3, 0.109951743655322)] / 2


def _p2(L):
    s, t = L[:, 0], L[:, 1]; q = 1 - s - t
    N = np.stack([q * (2 * q - 1), s * (2 * s - 1), t * (2 * t - 1), 4 * q * s, 4 * s * t, 4 * t * q], 1)
    dNs = np.stack([1 - 4 * q, 4 * s - 1, 0 * s, 4 * (q - s), 4 * t, -4 * t], 1)
    dNt = np.stack([1 - 4 * q, 0 * s, 4 * t - 1, -4 * s, 4 * s, 4 * (q - t)], 1)
    return N, dNs, dNt


def budget_mesh(xy, tri, u, win=window, ref=None):
    """The same integrals on a P2 mesh: xy (n, 2), tri (m, 6) with midsides (01, 12, 20), u (n, 2).
    With ``ref`` (another nodal velocity) also the mass-weighted rms difference and rms speed."""
    N, dNs, dNt = _p2(_L)
    X = xy[tri]
    x = np.einsum("qi,eid->eqd", N, X)
    js, jt = np.einsum("qi,eid->eqd", dNs, X), np.einsum("qi,eid->eqd", dNt, X)
    det = np.abs(js[..., 0] * jt[..., 1] - js[..., 1] * jt[..., 0])
    dv = 2 * np.pi * x[..., 0] * det * _W * win(x[..., 0], x[..., 1])
    v = np.einsum("qi,eid->eqd", N, u[tri])
    out = {"mass": dv.sum(), "momentum_z": (dv * v[..., 1]).sum(),
           "abs_momentum_z": (dv * np.abs(v[..., 1])).sum(),
           "kinetic_energy": 0.5 * (dv * (v ** 2).sum(-1)).sum()}
    if ref is not None:
        w = np.einsum("qi,eid->eqd", N, (u - ref)[tri])
        out["rms_change"] = float(np.sqrt((dv * (w ** 2).sum(-1)).sum() / dv.sum()))
        out["rms_speed"] = float(np.sqrt((dv * (v ** 2).sum(-1)).sum() / dv.sum()))
    return out


def divergence(xy, tri, u, wins):
    """rms of div u over rms of |grad u| (axisymmetric) in each window."""
    N, dNs, dNt = _p2(_L)
    X = xy[tri]; U = u[tri]
    x, v = np.einsum("qi,eid->eqd", N, X), np.einsum("qi,eid->eqd", N, U)
    js, jt = np.einsum("qi,eid->eqd", dNs, X), np.einsum("qi,eid->eqd", dNt, X)
    us, ut = np.einsum("qi,eid->eqd", dNs, U), np.einsum("qi,eid->eqd", dNt, U)
    det = js[..., 0] * jt[..., 1] - js[..., 1] * jt[..., 0]
    dr = (us * jt[..., 1:2] - ut * js[..., 1:2]) / det[..., None]
    dz = (ut * js[..., 0:1] - us * jt[..., 0:1]) / det[..., None]
    hoop = v[..., 0] / x[..., 0]
    div2 = (dr[..., 0] + dz[..., 1] + hoop) ** 2
    g2 = (dr ** 2).sum(-1) + (dz ** 2).sum(-1) + hoop ** 2
    dv = 2 * np.pi * x[..., 0] * np.abs(det) * _W
    return {k: float(np.sqrt((dv * w(x[..., 0], x[..., 1]) * div2).sum() / (dv * w(x[..., 0], x[..., 1]) * g2).sum()))
            for k, w in wins.items()}
