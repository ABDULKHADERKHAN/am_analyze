"""Sinter supports: find where the part will sag in the furnace, and build the support
(negative) geometry that holds it up.

A binder jet part needs no supports while it prints, but while it sinters it softens and
anything that hangs out sags. Down-facing faces that lean further than the limit from
vertical are grouped into patches. Each patch is measured from where it is held: the
edges where the part carries on downward (a wall under it) are its anchors.

  cantilever   held on one side: length = furthest reach from the anchor
  bridge       held on opposite sides: length = span between the anchors
  floating     not held at all (its whole width counts)

A patch longer than the limit (profile: sinter_overhang_mm, sinter_bridge_mm) needs support.

build() makes the setter for the part as it lies now: one solid block that fills the space
under the part, from the setter surface up to the part's underside less a small gap
(gap_mm) for the ceramic coating, so the part sits in it as in a cradle and goes into the
furnace in the same orientation. Optionally only under the faces that need support, and
optionally joined to a flat base plate. It is written as its own STL.

No graphics in this file.
"""
# Part of AM_analyze (built on DimViewer). Copyright (c) 2026 Abdul Khader Khan.
# Free for noncommercial use. License and contact details are in README.md.

import math

import numpy as np

from model import _cc, _groups


def _nearest_dist(src, pts):
    """Distance from every point in pts to the nearest point in src (2D or 3D)."""
    if len(src) == 0:
        return np.full(len(pts), np.inf), np.zeros(len(pts), np.int64)
    try:
        from scipy.spatial import cKDTree
        d, i = cKDTree(src).query(pts)
        return d, i
    except ImportError:
        pass
    out_d = np.empty(len(pts))
    out_i = np.empty(len(pts), np.int64)
    step = max(1, int(2e6 // max(1, len(src))))
    for a in range(0, len(pts), step):
        D = ((pts[a:a + step, None, :] - src[None]) ** 2).sum(2)
        out_i[a:a + step] = D.argmin(1)
        out_d[a:a + step] = np.sqrt(D.min(1))
    return out_d, out_i


def _samples(T, most=6000):
    """Points spread over triangles T (n, 3, 2): the corners, plus a barycentric grid fine
    enough that no spot of the patch is far from a sample."""
    pts = [T.reshape(-1, 2)]
    ext = float(np.ptp(pts[0], axis=0).max()) if len(pts[0]) else 0.0
    if ext <= 0:
        return pts[0]
    a1, a2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    area = float(np.abs(a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]).sum() / 2.0)
    step = max(ext / 40.0, math.sqrt(2.0 * area / most))
    edge = np.max([np.hypot(*(T[:, (j + 1) % 3] - T[:, j]).T) for j in range(3)], axis=0)
    div = np.clip(np.ceil(edge / step).astype(np.int64), 1, 40)
    for d in np.unique(div):
        if d < 2:
            continue
        i, j = np.meshgrid(np.arange(d + 1), np.arange(d + 1))
        keep = i + j <= d
        a, b = i[keep] / d, j[keep] / d
        W = np.c_[1 - a - b, a, b]                       # barycentric weights
        sel = T[div == d]
        pts.append(np.einsum("pk,tkc->tpc", W, sel).reshape(-1, 2))
    return np.concatenate(pts)


def patches(m, R, prof, over=None):
    """Down-facing patches for rotation R (model -> machine frame). Returns a list of dicts:
    tris (triangle numbers), area, kind (cantilever / bridge / floating), length (model units),
    needs (support needed), tip (2D point of furthest reach, machine frame), anchors (count)."""
    from orient import mm_per_unit
    R = np.asarray(R, float)
    k = mm_per_unit(m)
    r = prof.rules
    V = m.V @ R.T
    N = m.N @ R.T
    C = V[m.F].mean(1)
    z0 = float(V[:, 2].min())
    if over is None:
        nz = N[:, 2]
        tol = r["contact_tol_mm"] / k
        contact = (nz < -math.cos(math.radians(5.0))) & (C[:, 2] - z0 < tol + 1e-9 * m.diag)
        over = (nz < -math.sin(math.radians(r["sinter_face_from_vertical_deg"]))) & ~contact
    idx = np.flatnonzero(over)
    if len(idx) == 0:
        return []
    num = np.full(len(m.F), -1, np.int64)
    num[idx] = np.arange(len(idx))
    a = np.repeat(idx, 3)
    b = m.nbr[idx].ravel()
    ok = (b >= 0) & over[np.maximum(b, 0)]
    lab = _cc(len(idx), num[a[ok]], num[b[ok]])
    out = []
    tiny = 1e-6 * m.area
    for g in _groups(lab):
        tris = idx[g]
        area = float(m.A[tris].sum())
        if area <= tiny:
            continue
        Pc = V[np.unique(m.F[tris])][:, :2]
        ext = float(np.ptp(Pc, axis=0).max()) if len(Pc) else 0.0
        if ext * k <= r["sinter_overhang_mm"] and ext * k <= r["sinter_bridge_mm"]:
            # too small to reach either limit: no need to find its anchors
            out.append(dict(tris=tris, area=area, kind="cantilever", length=ext, needs=False,
                            tip=Pc.mean(0), anchors=0, z=float(C[tris, 2].mean()) - z0))
            continue
        # boundary edges, and which of them are anchors (the part carries on downward there)
        anchors = []
        inpatch = np.zeros(len(m.F), bool)
        inpatch[tris] = True
        for j in range(3):
            nb = m.nbr[tris, j]
            edge = np.c_[m.F[tris, j], m.F[tris, (j + 1) % 3]]
            border = (nb < 0) | ~inpatch[np.maximum(nb, 0)]
            if not border.any():
                continue
            e = edge[border]
            mid = (V[e[:, 0]] + V[e[:, 1]]) / 2.0
            nbb = nb[border]
            down = (nbb >= 0) & (C[np.maximum(nbb, 0), 2] < mid[:, 2] - 1e-7 * m.diag)
            if down.any():
                anchors.append(e[down])
        P2 = _samples(V[m.F[tris]][:, :, :2])
        if anchors:
            E = np.concatenate(anchors)
            p0, p1 = V[E[:, 0], :2], V[E[:, 1], :2]
            L = np.hypot(*(p1 - p0).T)
            step = max(float(np.ptp(P2, axis=0).max()) / 60.0, 1e-9)
            n = np.clip(np.ceil(L / step).astype(np.int64), 1, 200)
            t = np.concatenate([np.linspace(0, 1, c + 1) for c in n])
            s0 = np.repeat(p0, n + 1, axis=0)
            s1 = np.repeat(p1, n + 1, axis=0)
            A2 = s0 + t[:, None] * (s1 - s0)
            d, nearest = _nearest_dist(A2, P2)
            far = int(np.argmax(d))
            reach = float(d[far])
            tip = P2[far]
            # bridge: anchors also on the opposite side of the furthest point
            v1 = A2[nearest[far]] - tip
            rel = A2 - tip
            dist = np.hypot(*rel.T)
            near = dist < 1.6 * max(reach, 1e-12)
            cosang = (rel[near] @ v1) / np.maximum(dist[near] * max(np.hypot(*v1), 1e-12), 1e-300)
            opp = cosang < -0.5
            if opp.any():
                kind = "bridge"
                length = reach + float(dist[near][opp].min())
            else:
                kind, length = "cantilever", reach
        else:
            H = P2 - P2.mean(0)
            ev = np.linalg.eigh(H.T @ H)[1] if len(H) > 1 else np.eye(2)
            length = float(np.ptp(H @ ev[:, 1])) if len(H) > 1 else 0.0
            kind, tip = "floating", P2.mean(0)
        lim = r["sinter_bridge_mm"] if kind == "bridge" else r["sinter_overhang_mm"]
        out.append(dict(tris=tris, area=area, kind=kind, length=length, needs=length * k > lim,
                        tip=tip, anchors=sum(len(x) for x in anchors),
                        z=float(C[tris, 2].mean()) - z0))
    out.sort(key=lambda p: -p["area"])
    return out


# ----------------------------------------------------------------------------
# Setter: one solid block that fills the space under the part
# ----------------------------------------------------------------------------
def column_hits(m, cell):
    """Where vertical lines through a grid of points in X, Y cross the part surface.
    Returns (node number, z, side, triangle) sorted by node then z, plus the grid origin,
    nx and ny. side is -1 where the line enters the part going up (a down-facing face) and
    +1 where it leaves (an up-facing face)."""
    org = m.lo[:2] - cell
    nx = int(np.ceil((m.hi[0] - org[0]) / cell)) + 2
    ny = int(np.ceil((m.hi[1] - org[1]) / cell)) + 2
    face = np.flatnonzero(np.abs(m.N[:, 2]) > 1e-6)      # vertical faces are never crossed
    T = m.V[m.F[face]]
    lo = np.ceil((T[:, :, :2].min(1) - org) / cell - 1e-9).astype(np.int64)
    hi = np.floor((T[:, :, :2].max(1) - org) / cell + 1e-9).astype(np.int64)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, [nx - 1, ny - 1])
    dx, dy = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0), np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    cnt = dx * dy
    keep = cnt > 0
    face, lo, dy, cnt, T = face[keep], lo[keep], dy[keep], cnt[keep], T[keep]
    empty = np.zeros(0, np.int64)
    if not len(face):
        return empty, np.zeros(0), empty, empty, org, nx, ny
    o = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    t = np.repeat(np.arange(len(face)), cnt)
    ci = np.repeat(lo[:, 0], cnt) + o // np.repeat(dy, cnt)
    cj = np.repeat(lo[:, 1], cnt) + o % np.repeat(dy, cnt)
    px, py = org[0] + ci * cell, org[1] + cj * cell
    a, b, c = T[t, 0], T[t, 1], T[t, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    ok = np.abs(det) > 1e-300
    dd = np.where(ok, det, 1.0)
    l1 = ((px - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (py - a[:, 1])) / dd
    l2 = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (px - a[:, 0]) * (b[:, 1] - a[:, 1])) / dd
    l0 = 1 - l1 - l2
    e = -1e-9
    hit = ok & (l0 >= e) & (l1 >= e) & (l2 >= e)
    z = (l0 * a[:, 2] + l1 * b[:, 2] + l2 * c[:, 2])[hit]
    node = (ci * ny + cj)[hit]
    tri = face[t[hit]]
    side = np.where(m.N[tri, 2] > 0, 1, -1)
    order = np.lexsort((z, node))
    node, z, side, tri = node[order], z[order], side[order], tri[order]
    # a line through a shared edge or corner hits two or more faces at one height: keep one
    dup = np.zeros(len(z), bool)
    dup[1:] = (node[1:] == node[:-1]) & (side[1:] == side[:-1]) & (np.abs(z[1:] - z[:-1]) < 1e-6 * cell)
    keep = ~dup
    return node[keep], z[keep], side[keep], tri[keep], org, nx, ny


def _hull_mask(m, org, cell, nx, ny, margin):
    """Grid nodes inside the part's footprint (convex outline) grown by margin."""
    from orient import hull2d
    ang = np.linspace(0, 2 * math.pi, 12, endpoint=False)
    ring = np.c_[np.cos(ang), np.sin(ang)] * max(margin, 1e-9)
    H = hull2d((m.V[:, None, :2] + ring[None]).reshape(-1, 2))
    gx, gy = np.meshgrid(org[0] + np.arange(nx) * cell, org[1] + np.arange(ny) * cell, indexing="ij")
    inside = np.ones((nx, ny), bool)
    for i in range(len(H)):
        p, q = H[i], H[(i + 1) % len(H)]
        inside &= (q[0] - p[0]) * (gy - p[1]) - (q[1] - p[1]) * (gx - p[0]) >= 0
    return inside


def _grow(mask, n):
    """Mask grown by n grid steps (4-neighbour)."""
    for _ in range(n):
        p = np.pad(mask, 1)
        mask = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return mask


def _shrink(mask, n):
    """Mask shrunk by n grid steps (4-neighbour)."""
    return ~_grow(~mask, n)


def _slab(org, cell, cells, top, bot):
    """Closed mesh over the grid cells marked in `cells`: top surface on the node heights
    `top`, bottom on `bot`, upright walls along the border. Returns (V, F)."""
    nx, ny = top.shape
    ci, cj = np.nonzero(cells)
    used = np.zeros((nx, ny), bool)
    for di in (0, 1):
        for dj in (0, 1):
            used[ci + di, cj + dj] = True
    nid = np.full((nx, ny), -1, np.int64)
    nid[used] = np.arange(int(used.sum()))
    gi, gj = np.nonzero(used)
    n = len(gi)
    xy = np.c_[org[0] + gi * cell, org[1] + gj * cell]
    V = np.vstack([np.c_[xy, top[gi, gj]], np.c_[xy, bot[gi, gj]]])
    a, b = nid[ci, cj], nid[ci + 1, cj]
    c, d = nid[ci + 1, cj + 1], nid[ci, cj + 1]
    F = [np.c_[a, b, c], np.c_[a, c, d], np.c_[a + n, c + n, b + n], np.c_[a + n, d + n, c + n]]
    cp = np.pad(cells, 1)
    for (oi, oj), (p0, p1) in (((0, -1), ((0, 0), (1, 0))), ((1, 0), ((1, 0), (1, 1))),
                               ((0, 1), ((1, 1), (0, 1))), ((-1, 0), ((0, 1), (0, 0)))):
        o = ~cp[ci + 1 + oi, cj + 1 + oj]
        u = nid[ci[o] + p0[0], cj[o] + p0[1]]
        v = nid[ci[o] + p1[0], cj[o] + p1[1]]
        F += [np.c_[u, u + n, v + n], np.c_[u, v + n, v]]
    return V, np.vstack(F)


def _cell_links(cells, ci, cj):
    """Pairs of used cells that share a side (to count separate blocks)."""
    idx = np.full(cells.shape, -1, np.int64)
    idx[ci, cj] = np.arange(len(ci))
    a, b = [], []
    for di, dj in ((1, 0), (0, 1)):
        ok = (ci + di < cells.shape[0]) & (cj + dj < cells.shape[1])
        o = idx[np.minimum(ci + di, cells.shape[0] - 1), np.minimum(cj + dj, cells.shape[1] - 1)]
        ok &= o >= 0
        a.append(idx[ci, cj][ok])
        b.append(o[ok])
    return np.concatenate(a), np.concatenate(b)


def build(m, prof, plate=False, patch_list=None, only_needed=None, max_layers=6):
    """The setter for the part as it lies now (build direction +Z, setter surface at the
    lowest point of the part): solid blocks that fill the space under the part, less a small
    gap for the ceramic coating, so the part sits in them as in a cradle.

      cradle   from the setter surface up to the part's underside, everywhere the part is
               above the setter (or only under the red faces with only_needed)
      inserts  in pockets of the part itself (under a ledge that hangs over another part of
               the part), only where the face above needs support
      plate    optional flat base under the whole footprint, joined to the cradle

    Each block is a closed solid; all of them go into one STL, separate from the part.
    Returns dict(V, F, bodies, volume, plate, cell) in model units."""
    from model import _cc
    from orient import mm_per_unit
    k = mm_per_unit(m)
    s = prof.supports
    gap, min_h = s["gap_mm"] / k, s["min_height_mm"] / k
    if only_needed is None:
        only_needed = bool(s.get("only_needed", False))
    size = float((m.hi - m.lo)[:2].max())
    cell = s.get("cell_mm", 0) / k
    if not cell or cell <= 0:
        cell = min(max(size / 250.0, 0.25 / k), 2.0 / k)
    z0 = float(m.lo[2])
    base = z0 - (gap + s["base_mm"] / k if plate else 0.0)
    node, z, side, tri, org, nx, ny = column_hits(m, cell)
    need = np.zeros(len(m.F), bool)
    P = patch_list if patch_list is not None else patches(m, np.eye(3), prof)
    for p in P:
        if p["needs"]:
            need[p["tris"]] = True

    # open intervals along each line: below the first entry, and between an exit and the next entry
    nn = nx * ny
    first = np.ones(len(node), bool)
    first[1:] = node[1:] != node[:-1]
    lower = np.r_[False, (node[1:] == node[:-1]) & (side[:-1] == 1) & (side[1:] == -1)]
    is_top = (first & (side == -1)) | lower              # this hit is the roof of an open interval
    j = np.flatnonzero(is_top)
    bot_z = np.where(first[j], -np.inf, z[np.maximum(j - 1, 0)])
    rank = np.zeros(len(j), np.int64)                    # 0 = from the setter, 1.. = pockets from the bottom
    pocket = ~first[j]
    if pocket.any():
        pj = np.flatnonzero(pocket)
        nd = node[j[pj]]
        st = np.r_[True, nd[1:] != nd[:-1]]
        grp = np.cumsum(st) - 1
        start = np.flatnonzero(st)
        rank[pj] = np.arange(len(pj)) - start[grp] + 1
    Vs, Fs, vol_cells, bodies, off = [], [], [], 0, 0
    foot = _hull_mask(m, org, cell, nx, ny, s["base_margin_mm"] / k) if plate else None
    for L in range(0, max_layers + 1):
        sel = rank == L
        if not sel.any():
            continue
        hi = np.full(nn, np.nan)
        lo = np.full(nn, np.nan)
        nd_ = np.full(nn, False)
        hi[node[j[sel]]] = z[j[sel]]
        lo[node[j[sel]]] = bot_z[sel]
        nd_[node[j[sel]]] = need[tri[j[sel]]]
        hi, lo, nd_ = hi.reshape(nx, ny), lo.reshape(nx, ny), nd_.reshape(nx, ny)
        have = np.isfinite(hi)
        # keep clear of steep faces between grid points: lowest roof and highest floor around each node
        hp = np.pad(np.where(have, hi, np.inf), 1, constant_values=np.inf)
        top = np.minimum.reduce([hp[1:-1, 1:-1], hp[:-2, 1:-1], hp[2:, 1:-1], hp[1:-1, :-2], hp[1:-1, 2:]]) - gap
        if L == 0:
            bot = np.full((nx, ny), base)
            ok = have & (top - z0 > min_h)
            if only_needed:
                ok &= _grow(nd_ & have, 2)
            if plate:
                ok_cells_nodes = foot
                top = np.where(ok, top, z0 - gap)
            else:
                ok_cells_nodes = ok
        else:
            lp = np.pad(np.where(have, lo, -np.inf), 1, constant_values=-np.inf)
            bot = np.maximum.reduce([lp[1:-1, 1:-1], lp[:-2, 1:-1], lp[2:, 1:-1], lp[1:-1, :-2], lp[1:-1, 2:]]) + gap
            ok = have & (top - bot > min_h) & _grow(nd_ & have, 2)
            ok_cells_nodes = _shrink(ok, 1)                  # side clearance from the pocket walls
        top = np.where(np.isfinite(top), top, bot)
        cells = (ok_cells_nodes[:-1, :-1] & ok_cells_nodes[1:, :-1] & ok_cells_nodes[:-1, 1:]
                 & ok_cells_nodes[1:, 1:])
        if L > 0:                                        # the four corners must look into one pocket
            cl = np.maximum.reduce([bot[:-1, :-1], bot[1:, :-1], bot[:-1, 1:], bot[1:, 1:]])
            ch = np.minimum.reduce([top[:-1, :-1], top[1:, :-1], top[:-1, 1:], top[1:, 1:]])
            with np.errstate(invalid="ignore"):
                cells &= ch - cl > min_h
        if not cells.any():
            continue
        top = np.maximum(top, bot + 1e-3 / k)
        V, F = _slab(org, cell, cells, top, bot)
        ci, cj = np.nonzero(cells)
        bodies += len(np.unique(_cc(len(ci), *_cell_links(cells, ci, cj))))
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    if not Vs:
        return dict(V=np.zeros((0, 3)), F=np.zeros((0, 3), np.int64), bodies=0, volume=0.0, plate=plate, cell=cell)
    V, F = np.vstack(Vs), np.vstack(Fs)
    T = V[F]
    vol = float((np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]) * T[:, 0]).sum() / 6.0)
    return dict(V=V, F=F, bodies=bodies, volume=vol, plate=plate, cell=cell)


def describe(P, U, k, prof):
    """Text lines for the support patches."""
    r = prof.rules
    need = [p for p in P if p["needs"]]
    L = ["SINTER SUPPORT CHECK  (build direction +Z, setter at the lowest point)",
         "  Down faces leaning more than %.0f%s from vertical are checked." % (r["sinter_face_from_vertical_deg"], "°"),
         "  Limits: cantilever %.1f mm, bridge %.1f mm." % (r["sinter_overhang_mm"], r["sinter_bridge_mm"]),
         "  Patches: %d, needing support: %d (%s)" % (len(P), len(need), U.A(sum(p["area"] for p in need))), ""]
    if P:
        L.append("  #  needs  kind         length       area        height")
    for i, p in enumerate(P[:30]):
        L.append("  %-2d %-5s  %-11s %10s %12s %10s" % (i + 1, "YES" if p["needs"] else "no", p["kind"],
                                                      U.one(p["length"]), U.A(p["area"]), U.one(p["z"])))
    if len(P) > 30:
        L.append("  ... %d more" % (len(P) - 30))
    return L
