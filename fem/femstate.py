"""Known-answer source: a finite-element state saved by a run, and the same state written on the
leaves of a real Basilisk dump.

``save(problem, path)`` stores every mesh (P2 nodes, triangles, velocity). ``FemState`` offers the
interface of ``BasiliskState`` with exact interpolation: a restart from it is the restart-only
control. ``to_leaves`` fills the leaves of a dump with exact planar volume fractions and the
volume average of the two phases' velocities, so that a mixed cell mixes liquid and gas as a
one-fluid code does. ``read`` in ``bdump`` accepts the resulting file.
"""
import json
import numpy as np
from scipy.spatial import cKDTree
from interface import revolved
from velocity import _p2, budget_mesh, window


def capture(pb, t):
    """Every mesh of the problem (P2 nodes, triangles, velocity) and its surfaces, as arrays."""
    out = {"t": t, "domains": np.array(getattr(pb, "domains", ("liquid",)))}
    for d in out["domains"]:
        c = pb.get_cached_mesh_data(str(d), nondimensional=True, tesselate_tri=False)
        out[f"{d}_xy"] = np.asarray(c.get_coordinates()).T[:, :2]
        out[f"{d}_tri"] = np.asarray(c.elem_indices)
        out[f"{d}_u"] = np.c_[c.get_data("velocity_x"), c.get_data("velocity_y")]
    ch = pb.surface_chain()
    main = np.c_[ch.r, ch.z]
    out["main"] = main if main[0, 0] < main[-1, 0] else main[::-1]
    if pb.pocket_points is not None:
        c = pb.pocket_chain(); out["pocket"] = np.c_[c.r, c.z]
    return out


def save(pb, path, t):
    np.savez(path, **capture(pb, t))


def capped(x, lo, hi, i, tip, n=17, power=2, follow=False):
    """The old wall ``x[lo:hi + 1]`` (z increasing) narrowed by sqrt(1 - s^2) from node ``i`` (s = 0)
    to the axis at height ``tip`` (s = 1): inside the old gas by construction, smooth at the
    splice and round at the tip. ``power`` 4: the blunter (1 - s^4)^(1/4)."""
    a = np.linspace(0, np.pi / 2, n)[1:]
    s = np.sin(a)
    if power != 2 or follow:      # where chords would cross a flaring wall: the wall's own nodes too
        w = (x[lo:hi + 1, 1] - x[i, 1]) / (tip - x[i, 1])
        s = np.unique(np.r_[s, w[(w > 1e-9) & (w < 0.98)]])
    zc = x[i, 1] + (tip - x[i, 1]) * s
    c = np.c_[np.interp(zc, x[lo:hi + 1, 1], x[lo:hi + 1, 0]) * (1 - s ** power) ** (1 / power), zc]; c[-1, 0] = 0.0
    return c


def closed_end(x, k):
    """The gas body ``x`` (z increasing, both ends on the axis) ended at node ``k`` by a cap inside the old
    gas; everything above it becomes liquid. ValueError unless the new surface is simple, lies inside
    the old gas and holds less of it. An old top that already crosses itself (liquid through a thin nub)
    is judged by the wall below it alone, and must stay clear above the cap. Returns (chain, gas removed)."""
    import shapely
    x = np.asarray(x, float); hi = k
    while hi < len(x) - 1 and x[hi + 1, 1] > x[hi, 1]:
        hi += 1
    if hi == k:
        raise ValueError("no gas above the node to end in")
    new = np.r_[x[:k + 1], capped(x, k, hi, k, x[k, 1] + min(x[k, 0], 0.9 * (x[hi, 1] - x[k, 1])), follow=True)]
    A, B = shapely.Polygon(mirrored(x)), shapely.Polygon(mirrored(new))
    if not A.is_valid and x[hi:, 1].min() > new[-1, 1]:
        A = shapely.Polygon(mirrored(np.r_[x[:hi + 1], [[0.0, x[hi, 1]]]]))
    v = revolved(*x.T) - revolved(*new.T)
    if not (A.is_valid and B.is_valid and shapely.LineString(new).is_simple and v > 0
            and B.difference(A).area <= 1e-9 * A.area):
        raise ValueError("the new end does not lie inside the old gas")
    return new, float(v)


def floor_cut(x, k, width):
    """The gas tube over the floor of the open cavity has closed to a narrow edge (node ``k`` of the
    outer chain ``x``, axis first). Its lowest part, up to the first node ``width`` wide, becomes liquid;
    the kept gas ends in a contained cap. ValueError if the wall is not single-valued there or if
    liquid (a jet in the tube) would stand above the cap: such a jet is never cut."""
    import shapely
    x = np.asarray(x, float); hi = k
    while hi < len(x) - 1 and x[hi, 0] < width:
        hi += 1
    if hi >= len(x) - 1:
        raise ValueError("no splice node above the floor")
    hi += hi % 2
    lo = hi
    while lo > 0 and x[lo - 1, 1] < x[lo, 1]:         # the single-valued stretch below the splice
        lo -= 1
    below = float(x[:lo + 1, 1].max())                 # the highest liquid under the tube
    rs, zs = x[hi]
    tip = max(zs - rs, below + 0.1 * rs)
    if not (lo < hi and zs - tip >= 0.3 * rs):
        raise ValueError("liquid stands in the tube up to the splice")
    cap = capped(x, lo, hi, hi, tip)
    loop = np.r_[x[:hi + 1], cap]
    gone = shapely.Polygon(mirrored(loop))
    if not gone.is_valid:
        raise ValueError("the removed gas is not a simple region")
    new = np.r_[cap[::-1], x[hi:]]
    v = revolved(*x[:hi + 1].T) - revolved(*np.r_[cap[::-1], x[hi:hi + 1]].T)
    if not v > 0:
        raise ValueError("the cut would remove more liquid than gas")
    return {"chain": new, "gone": gone, "r_splice": float(rs), "z_splice": float(zs), "z_tip": float(tip),
            "cap_length": float(np.hypot(*np.diff(np.r_[cap[::-1], x[hi:hi + 1]], axis=0).T).sum()),
            "gas_removed": float(v)}


class Locator:
    """Values of a P2 field at arbitrary points (curved elements, Newton inversion)."""

    def __init__(self, xy, tri, u):
        self.X, self.U = xy[tri], u[tri]
        self.tree = cKDTree(self.X[:, :3].mean(1)); self.ne = len(tri)

    def __call__(self, x, k=24, tol=1e-7):
        x = np.asarray(x, float); n = len(x)
        out = np.zeros((n, 2)); best = np.full(n, np.inf)
        todo = np.arange(n); k = min(k, self.ne)
        _, cand = self.tree.query(x, k=k)
        for j in range(k):
            if not len(todo):
                break
            e = cand[todo, j]; X = self.X[e]; q = x[todo]
            L = np.full((len(todo), 2), 1 / 3)
            for _ in range(8):
                N, ds, dt = _p2(L)
                f = np.einsum("ni,nid->nd", N, X) - q
                a, b = np.einsum("ni,nid->nd", ds, X), np.einsum("ni,nid->nd", dt, X)
                det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
                step = np.c_[(f[:, 0] * b[:, 1] - f[:, 1] * b[:, 0]), (a[:, 0] * f[:, 1] - a[:, 1] * f[:, 0])]
                L = np.clip(L - step / np.where(det == 0, 1e-300, det)[:, None], -2, 3)
            N, _, _ = _p2(L)
            miss = np.hypot(*(np.einsum("ni,nid->nd", N, X) - q).T)
            over = np.maximum(0, np.maximum(-L.min(1), L.sum(1) - 1)); over[miss > 1e-9] = np.inf
            # keep the least-outside candidate, with its local coordinates pulled into the element
            better = over < best[todo]
            if better.any():
                Lc = np.clip(L[better], 0, None); Lc /= np.maximum(1, Lc.sum(1))[:, None]
                Nc, _, _ = _p2(Lc)
                out[todo[better]] = np.einsum("ni,nid->nd", Nc, self.U[e[better]])
                best[todo[better]] = over[better]
            todo = todo[best[todo] > tol]
        self.outside = best
        return out


def mirrored(chain):
    c = np.asarray(chain, float)
    return np.r_[c, c[-2:0:-1] * [-1.0, 1.0]]


class FemState:
    def __init__(self, path):
        a = np.load(path); self.a = {k: a[k] for k in a.files}
        self.path, self.t = str(path), float(a["t"])
        self.d = None
        self.main = {"p": self.a["main"], "h": 10 / 65536}
        self.pockets = []
        if "pocket" in self.a:
            self.pockets.append({"p": self.a["pocket"], "h": 10 / 65536, "volume_cells": revolved(*self.a["pocket"].T)})
        self.liquid_volume_cells = budget_mesh(self.a["liquid_xy"], self.a["liquid_tri"], self.a["liquid_u"],
                                               win=lambda r, z: 1.0)["mass"]

    outside_limit = 0.05   # of an element, for a node of a rebuilt curved surface
    stilled = None      # nodes given the new liquid's velocity, one count per mesh evaluated
    largest_miss = None # largest distance outside the source over ALL evaluations, per phase (elements)
    removed = None      # polygon of gas that a cut turned into liquid

    extend = False      # control: the new liquid moves with the old surface instead of being at rest

    def cut(self, r_cut, gap=1.0, power=2):
        """Break the gas neck: the outer surface and the pocket each end in a half-ellipse cap that
        lies inside the old gas, their tips ``gap`` neck radii apart. The liquid that replaces the
        short removed stretch starts at rest. Returns the record of the cut."""
        x = self.a["main"]
        z = x[:, 1]
        inner = [i for i in range(3, len(x) - 3) if x[i, 0] <= x[i-1, 0] and x[i, 0] < x[i+1, 0]
                 and x[i, 0] <= 1.05 * r_cut]
        if not inner:
            raise ValueError("no neck at the cut radius")
        n = min(inner, key=lambda i: x[i, 0]); rn, zn = x[n]
        if rn < 0.9 * r_cut:
            raise ValueError(f"the neck is {rn:.3e} wide already, not {r_cut:.3e}")
        lo = n - 1
        while lo > 0 and zn - z[lo] < (0.5 * gap * rn + x[lo, 0]):
            lo -= 1
        hi = n + 1
        while hi < len(x) - 1 and z[hi] - zn < (0.5 * gap * rn + x[hi, 0]):
            hi += 1
        lo -= lo % 2; hi += hi % 2                   # corner nodes of the quadratic edges
        if not np.all(np.diff(z[lo:hi + 1]) > 0):
            raise ValueError("the neck's wall is not single-valued in z")
        cap = lambda i, side: capped(x, lo, hi, i, zn - side * 0.5 * gap * rn, power=power)
        up, down = cap(hi, -1), cap(lo, +1)
        main, pocket = np.r_[up[::-1], x[hi:]], np.r_[x[:lo + 1], down]
        import shapely
        self.removed = shapely.Polygon(mirrored(np.r_[down[::-1], x[lo:hi + 1], up]))
        v0, v1 = revolved(*x[:hi + 1].T), revolved(*pocket.T) + revolved(*np.r_[up[::-1], x[hi:hi+1]].T)
        if not (self.removed.is_valid and up[-1, 1] > down[-1, 1] and v0 > v1):
            raise ValueError("the break does not remove a simple piece of gas")
        self.reach = 0.05 * rn                       # a rebuilt cap node may lie this far off the polygon
        self.main = {**self.main, "p": main}
        self.pockets = [{"p": pocket, "h": self.main["h"], "volume_cells": revolved(*pocket.T)}]
        return {"r_n": rn, "z_n": zn, "r_cap_up": x[hi, 0], "z_tip_up": up[-1, 1], "r_cap_down": x[lo, 0],
                "z_tip_down": down[-1, 1], "gap": gap, "power": power, "pocket_volume": revolved(*pocket.T), "gas_removed": v0 - v1}

    def cut_thread(self, r_cut):
        """Cut a gas thread that hangs from the open cavity and has no neck (its end retracts, its wall
        widens upwards): everything below the first wall node ``r_cut`` wide becomes liquid, the kept
        gas ends in a cap inside the old gas (``floor_cut``, the cut the driver makes in a run). There is
        no pocket. Returns the record of the cut."""
        x = self.a["main"]
        if "pocket" in self.a or x[0, 0] > 1e-12:
            raise ValueError("a thread is cut only where one open surface ends on the axis")
        plan = floor_cut(x, 0, r_cut); rs, zs = plan["r_splice"], plan["z_splice"]
        if not 0.95 * r_cut <= rs <= 1.1 * r_cut:
            raise ValueError(f"the wall's node at the cut is {rs:.3e} wide, not {r_cut:.3e}")
        length = zs - float(x[0, 1])
        if length < 4 * rs:
            raise ValueError(f"no thread: {length:.3e} below the cut is under four radii")
        self.removed, self.reach = plan["gone"], 0.05 * rs
        self.main = {**self.main, "p": plan["chain"]}; self.pockets = []
        return {"r_n": rs, "z_n": zs, "r_cap_up": rs, "z_tip_up": plan["z_tip"], "thread_length": length, "gap": None, "power": 2,
                "thread": True, "pocket_volume": 0.0, "gas_removed": plan["gas_removed"]}

    def curve(self, c, volume=None):
        return c["p"].copy(), 0.0, revolved(*c["p"].T)

    def velocity(self, phase):
        doms = ["liquid"] if phase == "liquid" else [d for d in map(str, self.a["domains"]) if d != "liquid"]
        if not doms:
            raise ValueError(f"{self.path} was saved without gas: a meshed run needs a meshed start")
        L = [Locator(self.a[f"{d}_xy"], self.a[f"{d}_tri"], self.a[f"{d}_u"]) for d in doms]
        wall = self.a["main"]
        if self.removed is not None and self.extend:
            u_wall = Locator(self.a["liquid_xy"], self.a["liquid_tri"], self.a["liquid_u"])(wall); near = cKDTree(wall)
        def fill(y):
            """Velocity of the liquid that replaces gas, and of the caps: rest, or that of the nearest
            point of the old neck with its radial part falling linearly to zero on the axis."""
            if not self.extend:
                return 0.0
            j = near.query(y)[1]
            return np.c_[u_wall[j, 0] * np.minimum(1.0, y[:, 0] / np.maximum(wall[j, 0], 1e-300)), u_wall[j, 1]]
        def f(x):
            v = L[0](x); o = L[0].outside
            for l in L[1:]:
                w = l(x); m = l.outside < o
                v[m] = w[m]; o = np.minimum(o, l.outside)
            if phase == "liquid" and self.removed is not None:
                import shapely
                new = (shapely.distance(self.removed, shapely.points(x)) <= self.reach) & (o > 1e-6)
                v[new] = fill(x[new]); o = np.where(new, 0.0, o)
                self.stilled = (self.stilled or []) + [int(new.sum())]
            miss = float(o.max()); self.largest_miss = dict(self.largest_miss or {})
            self.largest_miss[phase] = max(miss, self.largest_miss.get(phase, 0.0))
            if miss > self.outside_limit:
                k = np.argsort(-o)[:3]
                raise RuntimeError(f"{int((o > self.outside_limit).sum())} points lie outside the {phase}: "
                                   f"{x[k].tolist()}, by {o[k].tolist()} elements")
            v[x[:, 0] <= 1e-12, 0] = 0.0
            return v
        return f

    def budget(self, win=window):
        return budget_mesh(self.a["liquid_xy"], self.a["liquid_tri"], self.a["liquid_u"], win=win)


def to_leaves(state, leaves, path, shift=(0.0, 0.0), sub=8, edge=16):
    """Write ``state`` (saved with meshed gas) on the leaves of the dump ``leaves``; the grid is
    moved by ``shift`` cells in z before the overlap, to sample the subcell position."""
    import shapely
    from bdump import read
    S = FemState(state); d = read(leaves)
    hm = float(d["dx"].min())
    # dense polylines through the quadratic edges
    def dense(p):
        q = [p[:1]]
        t = np.linspace(0, 1, edge + 1)[1:]
        N = np.c_[(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)]
        for i in range(0, len(p) - 2, 2):
            q.append(N @ p[i:i + 3])
        return np.concatenate(q)
    ztop, zbot, R = 4.0, -6.0, 10.0
    main = dense(S.a["main"]); main[0, 0] = 0
    P = [shapely.Polygon(np.r_[main, [[R + 1, main[-1, 1]], [R + 1, zbot - 1], [0, zbot - 1]]])]
    if S.pockets:
        pk = dense(S.a["pocket"]); P.append(shapely.Polygon(pk))
    z, r, h = d["z"] + shift[0] * hm, d["r"], d["dx"]
    f = np.zeros(len(z))
    box = shapely.box(r - h / 2, z - h / 2, r + h / 2, z + h / 2)
    lines = [shapely.LineString(main)] + ([shapely.LineString(pk)] if S.pockets else [])
    shapely.prepare(P); shapely.prepare(lines)
    cut = np.zeros(len(z), bool)
    for l in lines:
        cut |= shapely.intersects(l, box)
    C = shapely.points(r, z)
    f[shapely.contains(P[0], C)] = 1.0
    if S.pockets:
        f[shapely.contains(P[1], C)] = 0.0
    from shapely import STRtree
    def pieces(poly, idx):
        """Overlap area of a large polygon with many cells: clip it recursively first."""
        out = np.zeros(len(idx))
        stack = [(poly, np.arange(len(idx)))]
        while stack:
            g, i = stack.pop()
            if len(i) <= 16 or shapely.get_num_coordinates(g) < 60:
                out[i] = shapely.area(shapely.intersection(g, box[idx[i]])); continue
            c = np.c_[r[idx[i]], z[idx[i]]]; ax = int(np.ptp(c[:, 1]) > np.ptp(c[:, 0]))
            m = np.median(c[:, ax]); a = c[:, ax] <= m
            if a.all() or not a.any():
                out[i] = shapely.area(shapely.intersection(g, box[idx[i]])); continue
            for s in (i[a], i[~a]):
                b = shapely.bounds(box[idx[s]])
                stack.append((shapely.clip_by_rect(g, b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()), s))
        return out
    I = np.flatnonzero(cut)
    area = pieces(P[0], I)
    if S.pockets:
        area -= pieces(P[1], I)
    f[I] = np.clip(area / h[I] ** 2, 0, 1)
    d["f"] = f
    # velocity: cell averages near the pocket and jet, centre values elsewhere
    vl, vg = S.velocity("liquid"), S.velocity("gas")
    u = np.zeros((len(z), 2)); x = np.c_[r, z]
    near = (r < 0.13) & (z > -1.7) & (z < -1.4)
    for v, m in ((vl, ~near & (f >= 0.5)), (vg, ~near & (f < 0.5))):
        u[m] = v(x[m])
    s = (np.arange(sub) + 0.5) / sub - 0.5
    I = np.flatnonzero(near); acc = np.zeros((len(I), 2)); mixed = (f[I] > 0) & (f[I] < 1)
    g, w = np.polynomial.legendre.leggauss(2)
    for a, wa in zip(g / 2, w / 2):
        for b, wb in zip(g / 2, w / 2):
            q = np.c_[r[I] + a * h[I], z[I] + b * h[I]]
            for v, m in ((vl, f[I] == 1), (vg, f[I] == 0)):
                acc[m] += wa * wb * v(q[m])
    J = I[mixed]; am = np.zeros((len(J), 2))
    for a in s:
        for b in s:
            q = np.c_[r[J] + a * h[J], z[J] + b * h[J]]
            C = shapely.points(q); L = shapely.contains(P[0], C)
            if S.pockets:
                L &= ~shapely.contains(P[1], C)
            for v, m in ((vl, L), (vg, ~L)):
                if m.any():
                    am[m] += v(q[m]) / sub ** 2
    acc[mixed] = am; u[I] = acc
    # the source state seen by the reader has the grid at rest: shift the state instead
    np.savez(path, z=d["z"], r=r, dx=h, level=d["level"], f=f, u_x=u[:, 1], u_y=u[:, 0],
             meta=json.dumps({"t": S.t, "origin": d["meta"]["origin"], "box": d["meta"]["box"],
                              "shift_z": shift[0] * hm, "source": str(state), "leaves": str(leaves)}))
    return d
