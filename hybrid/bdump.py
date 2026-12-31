"""Read a Basilisk quadtree dump (axi, x = z axial, y = r radial) into flat leaf arrays. Read-only."""
import struct
import numpy as np


def read(path, region=None):
    """Leaves as dict of arrays: z, r (centres), dx, level and every stored field.

    region = (zlo, zhi, rmax) keeps only leaves overlapping that box (whole subtrees are skipped).
    """
    if str(path).endswith(".npz"):      # a state written on leaves by femstate.to_leaves
        import json
        a = np.load(path)
        out = {k: a[k] for k in ("z", "r", "dx", "level", "f")}
        out["u.x"], out["u.y"] = a["u_x"], a["u_y"]
        m = json.loads(str(a["meta"])); m["origin"] = tuple(m["origin"])
        return {**out, "meta": m}
    with open(path, "rb") as fh:
        head = fh.read(4096)
    t, n, it, depth = struct.unpack_from("<dqii", head)
    off = 56
    names = []
    for _ in range(n):
        m = struct.unpack_from("<I", head, off)[0]
        off += 4
        names.append(head[off:off + m].decode())
        off += m
    z0, r0, _, box = struct.unpack_from("<4d", head, off)
    off += 32
    dt = np.dtype([("flag", "<u4")] + [(k if k else f"f{i}", "<f8") for i, k in enumerate(names)])
    a = np.memmap(path, dtype=dt, mode="r", offset=off)
    assert int(a["size"][0]) == len(a), "record count disagrees with the root subtree size"
    size = np.asarray(a["size"]).astype(np.int64)
    idx = np.array([0]); z = np.array([z0]); r = np.array([r0]); h = box
    keep_i, keep_z, keep_r, keep_h, keep_l = [], [], [], [], []
    lev = 0
    while len(idx):
        if region is not None:
            zlo, zhi, rmax = region
            m = (z + h > zlo) & (z < zhi) & (r < rmax)
            idx, z, r = idx[m], z[m], r[m]
        leaf = size[idx] == 1
        keep_i.append(idx[leaf]); keep_z.append(z[leaf] + h / 2); keep_r.append(r[leaf] + h / 2)
        keep_h.append(np.full(leaf.sum(), h)); keep_l.append(np.full(leaf.sum(), lev))
        idx, z, r = idx[~leaf], z[~leaf], r[~leaf]
        h /= 2
        c0 = idx + 1; c1 = c0 + size[c0]; c2 = c1 + size[c1]; c3 = c2 + size[c2]
        idx = np.concatenate([c0, c1, c2, c3])
        z, r = (np.concatenate([z, z, z + h, z + h]), np.concatenate([r, r + h, r, r + h]))
        lev += 1
    i = np.concatenate(keep_i)
    out = {"z": np.concatenate(keep_z), "r": np.concatenate(keep_r),
           "dx": np.concatenate(keep_h), "level": np.concatenate(keep_l)}
    for k in dt.names[1:]:
        if k != "size":
            out[k] = np.asarray(a[k][i])
    out["meta"] = {"t": t, "it": it, "depth": depth, "names": names, "origin": (z0, r0), "box": box}
    return out
