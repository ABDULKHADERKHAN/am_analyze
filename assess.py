"""Part assessment: how well a part suits metal binder jetting followed by sintering.

The assessment does four things:

  1. Recognises the features that matter (holes, bosses, ribs, thin walls and fins,
     overhangs that need sinter support, slots, fillets, sharp corners, thick sections,
     enclosed voids) and describes the part in a few lines.
  2. Checks every design rule and gives each a severity from 0 (fine) to 1 (as bad as it
     gets). Severity grows with how far and how widely the rule is broken: one thin spot
     costs less than a part that is thin all over.
  3. Groups the rules into five categories and scores each 0-100; the printability score
     is the weighted mean. A critical failure (enclosed powder, walls or holes too small to
     print, part too big) caps the score at 40 and marks the part "not printable as is".
  4. Writes the DFM recommendations, most effective first, with the numbers to aim for,
     including a better orientation when one of the six axis orientations scores higher.

Categories (weights in the profile, "assess_weights"):
  sintering    gravity in the furnace: overhangs and bridges, big horizontal holes,
               stability, slenderness                           (orientation dependent)
  shrinkage    even shrinkage: thickest section, wall uniformity, thin links between
               thick sections ("dumbbells")
  strength     the fragile green part: minimum wall for the part size, thin walls and fins,
               standing walls too tall for their thickness, knife edges, fit
  depowder     getting the loose powder out: enclosed voids, small or deep holes, narrow gaps
  cracking     stress raisers: sharp inside corners, small fillets

This is the same structure as the weighted printability-index approach in the literature
(a score per factor, weighted into one index) and the rule checks of tools such as
"Will It Print", applied to the binder jetting rules collected in process.py.

No graphics in this file.
"""
# Part of AM_analyze (built on DimViewer). Copyright (c) 2026 Abdul Khader Khan.
# Free for noncommercial use. License and contact details are in README.md.

import math
import os

import numpy as np

from model import DEG, DIA

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"
CATS = [("sintering", "Sintering distortion"), ("shrinkage", "Shrinkage uniformity"),
        ("strength", "Green strength and fit"), ("depowder", "Depowdering"), ("cracking", "Cracking risk")]
DEFAULT_WEIGHTS = {"sintering": 30, "shrinkage": 20, "strength": 20, "depowder": 15, "cracking": 15}


def _wq(x, w, q):
    """Value of x below which the share q of the weight w lies."""
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(len(x) - 1, np.searchsorted(c, c[-1] * q))])


def _clip(x):
    return float(min(1.0, max(0.0, x)))


def _rule(cat, name, sev, value, limit, note, fix="", weight=1.0, critical=False, source="", tris=None,
          orient=False):
    """One rule result. sev: 0 fine ... 1 worst. weight: how much this rule can take off its
    category (1 = all of it)."""
    sev = _clip(sev)
    if critical and sev > 0:
        status = FAIL
    elif sev >= 0.6:
        status = FAIL
    elif sev > 0:
        status = WARN
    else:
        status = PASS
    return dict(cat=cat, name=name, sev=sev, status=status, value=value, limit=limit, note=note, fix=fix,
                weight=weight, critical=bool(critical and sev > 0), source=source, tris=tris, orient=orient,
                points=0.0)


def _thin_parts(m, t, frag):
    """Number of separate thin walls or fins. The two faces of one fin are separate patches
    of surface, so patches that face each other across the wall are counted once."""
    from model import _cc
    idx = np.flatnonzero(frag)
    if len(idx) == 0:
        return 0
    num = np.full(len(m.F), -1, np.int64)
    num[idx] = np.arange(len(idx))
    a = np.repeat(idx, 3)
    b = m.nbr[idx].ravel()
    ok = (b >= 0) & frag[np.maximum(b, 0)]
    lab = _cc(len(idx), num[a[ok]], num[b[ok]])          # patches on the surface
    from measure import _first_hit
    smp = idx[np.linspace(0, len(idx) - 1, min(len(idx), 3000)).astype(np.int64)]
    C = m.V[m.F[smp]].mean(1)
    _, hit = _first_hit(m, C, -m.N[smp], want_index=True)   # the face on the far side of the wall
    ok = (hit >= 0) & frag[np.maximum(hit, 0)]
    lab2 = _cc(int(lab.max()) + 1, lab[num[smp[ok]]], lab[num[hit[ok]]])   # join patches that face each other
    big = np.bincount(lab2[lab], weights=m.A[idx]) > 1e-3 * m.area
    return int(big.sum())


def size_min_wall(size_mm):
    """Minimum main supporting wall for the part size (ExOne sintered-part guidelines)."""
    for lim, t in ((75, 1.0), (150, 1.5), (200, 2.0)):
        if size_mm <= lim:
            return t
    return 3.0


def voxelize(m, cells=140):
    """Solid voxel grid of the part: True inside. Columns along Z are cut by the surface and
    filled between entry and exit (even-odd rule). Returns (grid, voxel size, origin)."""
    size = m.hi - m.lo
    v = float(size.max()) / cells
    n = np.maximum(np.ceil(size / v).astype(np.int64), 1) + 2
    org = m.lo - v
    T = m.V[m.F]
    lo = np.floor((T[:, :, :2].min(1) - org[:2]) / v - 0.5).astype(np.int64)
    hi = np.floor((T[:, :, :2].max(1) - org[:2]) / v - 0.5).astype(np.int64)
    lo, hi = np.maximum(lo + 1, 0), np.minimum(hi, n[:2] - 1)
    dx, dy = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0), np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    cnt = dx * dy
    keep = cnt > 0
    tri, lo, dy, cnt = np.flatnonzero(keep), lo[keep], dy[keep], cnt[keep]
    o = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    t = np.repeat(tri, cnt)
    ci = np.repeat(lo[:, 0], cnt) + o // np.repeat(dy, cnt)
    cj = np.repeat(lo[:, 1], cnt) + o % np.repeat(dy, cnt)
    px, py = org[0] + (ci + 0.5) * v, org[1] + (cj + 0.5) * v
    a, b, c = T[t, 0], T[t, 1], T[t, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    ok = np.abs(det) > 1e-300
    dd = np.where(ok, det, 1.0)
    l1 = ((px - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (py - a[:, 1])) / dd
    l2 = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (px - a[:, 0]) * (b[:, 1] - a[:, 1])) / dd
    l0 = 1 - l1 - l2
    eps = 1e-9
    hit = ok & (l0 >= -eps) & (l1 >= -eps) & (l2 >= -eps) & ((l0 > eps) | (l1 > eps) | (l2 > eps))
    z = l0 * a[:, 2] + l1 * b[:, 2] + l2 * c[:, 2]
    col = ci * n[1] + cj
    col, z = col[hit], z[hit]
    order = np.lexsort((z, col))
    col, z = col[order], z[order]
    dup = np.zeros(len(z), bool)
    dup[1:] = (col[1:] == col[:-1]) & (np.abs(z[1:] - z[:-1]) < 1e-7 * v)
    col, z = col[~dup], z[~dup]
    first = np.ones(len(col), bool)
    first[1:] = col[1:] != col[:-1]
    start = np.flatnonzero(first)
    rank = np.arange(len(col)) - np.repeat(start, np.diff(np.append(start, len(col))))
    cnts = np.diff(np.append(start, len(col)))
    even = np.repeat(cnts % 2 == 0, cnts)
    sel = even & (rank % 2 == 0) & (np.arange(len(col)) + 1 < len(col))
    i0 = np.flatnonzero(sel)
    k0 = np.ceil((z[i0] - org[2]) / v - 0.5).astype(np.int64)
    k1 = np.floor((z[i0 + 1] - org[2]) / v - 0.5).astype(np.int64)
    run = np.maximum(k1 - k0 + 1, 0)
    grid = np.zeros(int(n.prod()), bool)
    if run.sum():
        oo = np.arange(int(run.sum())) - np.repeat(np.cumsum(run) - run, run)
        kk = np.repeat(k0, run) + oo
        cc = np.repeat(col[i0], run)
        good = (kk >= 0) & (kk < n[2])
        grid[cc[good] * n[2] + kk[good]] = True
    return grid.reshape(n), v, org


def max_section(m):
    """Diameter of the largest ball that fits inside the part (model units): the thickest
    section. Needs SciPy; returns None without it."""
    if "_maxsec" in m.__dict__:
        return m._maxsec
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        m._maxsec = None
        return None
    grid, v, _ = voxelize(m)
    d = distance_transform_edt(grid)
    m._maxsec = (2.0 * float(d.max()) - 1.0) * v if grid.any() else 0.0
    return m._maxsec


# ----------------------------------------------------------------------------
# Features: what is on the part
# ----------------------------------------------------------------------------
def features(m, prof):
    """Counts and sizes of the features that matter for binder jetting (orientation free).
    Cached on the model."""
    cache = m.__dict__.setdefault("_assess", {})
    from orient import mm_per_unit as _mpu
    key = (repr(sorted(prof.rules.items())), _mpu(m))     # limits or units changed: work it out again
    if cache.get("features_key") == key:
        return cache["features"]
    from dfam import _islands, edge_classes, shells, walls
    from measure import _rounds, slots, thickness_map
    from orient import mm_per_unit
    r, k = prof.rules, mm_per_unit(m)
    f = dict(k=k)
    size = (m.hi - m.lo) * k
    f["size"] = size
    f["max_dim"] = float(size.max())
    f["volume_cm3"] = m.volume * k ** 3 / 1000.0
    f["fill"] = m.volume / max(float(np.prod(np.maximum(m.hi - m.lo, 1e-300))), 1e-300)
    f["solid"], f["void"] = shells(m)
    t, _ = thickness_map(m)
    good = np.isfinite(t)
    f["t"], f["t_good"] = t, good
    if good.any():
        f["thin"] = _wq(t[good], m.A[good], 0.01) * k
        f["typical"] = _wq(t[good], m.A[good], 0.5) * k
        f["thick95"] = _wq(t[good], m.A[good], 0.95) * k
        tw = np.average(t[good] * k, weights=m.A[good])
        f["t_cv"] = float(np.sqrt(np.average((t[good] * k - tw) ** 2, weights=m.A[good])) / max(tw, 1e-9))
        frag = good & (t * k < r["fragile_wall_mm"])
        f["fragile_share"] = float(m.A[frag].sum()) / m.area
        f["fragile_mask"] = frag
        f["thin_islands"] = _thin_parts(m, t, frag)
    else:
        f.update(thin=None, typical=None, thick95=None, t_cv=0.0, fragile_share=0.0,
                 fragile_mask=np.zeros(len(m.F), bool), thin_islands=0)
    g, _ = thickness_map(m, gap=True)
    gg = np.isfinite(g)
    f["gap"] = None
    if gg.any():
        # narrowest gap that is a real gap: enough facing area at or below it, so a ray that
        # grazes a neighbouring bump or corner does not count
        o = np.argsort(g[gg])
        ca = np.cumsum(m.A[gg][o])
        amin = max((2.0 * r["min_gap_mm"] / k) ** 2, 2e-4 * m.area)
        i = int(np.searchsorted(ca, amin))
        if i < len(o):
            f["gap"] = float(g[gg][o][i]) * k
    f["gap_mask"] = gg & (g * k < r["min_gap_mm"]) & (f["gap"] is not None and f["gap"] < r["min_gap_mm"])
    sec = max_section(m)
    f["section"] = sec * k if sec is not None else None
    f["holes"], f["bosses"], f["walls"], f["ribs"], f["slots"] = [], [], [], [], []
    f["fillets"], f["sharp_inside"], f["acute"], f["acute_tris"] = [], 0, 0, []
    f["blind"], f["through"] = None, None
    if not m.lazy:
        rounds = _rounds(m)
        for h in rounds:
            d = 2 * h["r"] * k
            L = m.sfit(h["ids"][0])["length"] * k
            item = dict(d=d, L=L, axis=h["axis"], tris=np.concatenate([m.regs[i] for i in h["ids"]]))
            (f["bosses"] if h["external"] else f["holes"]).append(item)
        w = walls(m)
        m._walls = w
        f["walls"] = [x for x in w if not x["rib"]]
        f["ribs"] = [x for x in w if x["rib"]]
        f["slots"] = slots(m)
        fits = [m.sfit(i) for i in range(len(m.regs))]
        f["fillets"] = [(i, fi["r"] * k) for i, fi in enumerate(fits) if fi["kind"] == "cyl" and not fi["full"]
                        and not fi["external"] and fi["span"] < 2.36]
        ed = edge_classes(m)
        f["sharp_inside"] = ed["concave"]
        cen = m.V[m.F].mean(1)
        lim = math.cos(math.radians(180.0 - r["acute_angle_deg"]))
        at = []
        for cid, ch in enumerate(m.chains):
            t0, t1 = m.et0[ch], m.et1[ch]
            ok = t1 >= 0
            if ok.any() and float(m.ecos[ch][ok].mean()) < lim:
                if float((((cen[t1[ok]] - cen[t0[ok]]) * m.N[t0[ok]]).sum(1)).mean()) < 0:
                    f["acute"] += 1
                    at += [t0[ok], t1[ok]]
        f["acute_tris"] = np.unique(np.concatenate(at)) if at else None
        try:
            from dfam import blind_and_through
            bt = blind_and_through(m)
            if bt:
                f["through"], f["blind"] = bt[0], bt[1]
        except Exception:
            pass
    # character of the part
    if f["fragile_share"] > 0.35:
        kind = "thin-walled part"
    elif f["fill"] > 0.6 and (f["thin"] or 0) >= r["fragile_wall_mm"]:
        kind = "compact, solid part"
    elif sorted(size)[0] < 0.2 * sorted(size)[1]:
        kind = "plate-like part"
    elif sorted(size)[2] > 6 * sorted(size)[1]:
        kind = "long, slender part"
    else:
        kind = "general part"
    if len(f["ribs"]) + f["thin_islands"] >= 4 and f["fragile_share"] > 0.1:
        kind = "finned / ribbed part"
    f["kind"] = kind
    cache["features"], cache["features_key"] = f, key
    return f


def feature_lines(m, prof, f, e, U):
    """The short feature summary: a few lines a person reads at a glance."""
    q = e["q"]
    size = f["size"]
    L = ["%s: %s, %.0f x %.0f x %.0f mm, %.1f cm3, fills %.0f%% of its box"
         % (os.path.basename(m.path), f["kind"], size[0], size[1], size[2], f["volume_cm3"], 100 * f["fill"])]
    parts = []

    def add(n, word, extra=""):
        if n:
            parts.append("%d %s%s%s" % (n, word, "" if n == 1 else "s", extra))
    hd = sorted({round(h["d"], 1) for h in f["holes"]})
    add(len(f["holes"]), "hole", " (%s)" % ", ".join(DIA + "%g" % d for d in hd[:4]) + (" ..." if len(hd) > 4 else "") if hd else "")
    add(len(f["bosses"]), "boss/pin")
    add(len(f["ribs"]), "rib")
    if f["thin_islands"]:
        parts.append("thin under %.1f mm: %d wall%s/fin%s" % (prof.rules["fragile_wall_mm"], f["thin_islands"],
                                                              "" if f["thin_islands"] == 1 else "s", "" if f["thin_islands"] == 1 else "s"))
    add(len(f["slots"]), "slot")
    add(q["support_patches"], "overhang", " needing support")
    add(len(f["fillets"]), "fillet")
    add(f["sharp_inside"], "sharp inside edge")
    add(f["void"], "enclosed void")
    L.append("Features: " + (", ".join(parts) if parts else "no holes, ribs or overhangs: a simple solid"))
    if getattr(m, "open_edges", 0):
        L.append("HEADS-UP: the mesh is not closed (%d open edges), so wall thickness and volume may be wrong; "
                 "export it again as a closed solid" % m.open_edges)
    if not getattr(m, "units_from_file", True) and f["max_dim"] < 8.0:
        L.append("HEADS-UP: the part is only %.2f mm across; if the STL is in inches, click 'STL in inches' on the "
                 "View tab" % f["max_dim"])
    if f["thin"] is not None:
        L.append("Walls: thinnest %.2f mm, typical %.2f mm%s" % (
            f["thin"], f["typical"], (", thickest section %.1f mm" % f["section"]) if f["section"] else ""))
    return L


# ----------------------------------------------------------------------------
# Rules
# ----------------------------------------------------------------------------
def geometry_rules(m, prof, f):
    """Rules that do not depend on orientation."""
    r = prof.rules
    out = []
    # ---- depowdering
    out.append(_rule("depowder", "Enclosed voids", 1.0 if f["void"] else 0.0, "%d" % f["void"], "0",
                     "loose powder sealed inside cannot be removed" if f["void"] else "none",
                     "Open each void with a powder drain hole of %s%.1f mm or more, placed centrally; "
                     "large cavities need more than one." % (DIA, r["drain_hole_mm"]),
                     1.0, critical=True, source="ExOne"))
    if f["solid"] > 1:
        out.append(_rule("strength", "Separate bodies", 0.15, "%d" % f["solid"], "1 per file",
                         "several bodies in one file", "Export each part as its own file (one part per file).",
                         0.3, source="ExOne"))
    holes = f["holes"]
    if holes:
        dmin = min(h["d"] for h in holes)
        small = [h for h in holes if h["d"] < r["min_hole_mm"]]
        tight = [h for h in holes if h["d"] < r["good_hole_mm"]]
        sev = 1.0 if small else (0.3 if tight else 0.0)
        out.append(_rule("depowder", "Smallest hole", sev, "%s%.2f mm" % (DIA, dmin),
                         ">= %s%.2f mm (%s%.1f good)" % (DIA, r["min_hole_mm"], DIA, r["good_hole_mm"]),
                         ("%d hole(s) too small to resolve or clear" % len(small)) if small else
                         ("%d hole(s) under %s%.1f mm: hard to clear" % (len(tight), DIA, r["good_hole_mm"])) if tight else "ok",
                         "Open the small holes to %s%.1f mm or more, or drill them after sintering."
                         % (DIA, r["good_hole_mm"]), 0.8, critical=bool(small), source="DM, ExOne, Hubs",
                         tris=np.concatenate([h["tris"] for h in (small or tight)]) if (small or tight) else None))
        deep = []
        for h in holes:
            lim = r["hole_depth_small"] if h["d"] <= 2.0 else r["hole_depth_large"]
            if h["L"] / max(h["d"], 1e-9) > lim:
                deep.append((h["L"] / h["d"] / lim, h, h["L"] / h["d"]))
        worst = max((x[0] for x in deep), default=0.0)
        out.append(_rule("depowder", "Hole depth", _clip((worst - 1.0) / 1.5 + 0.2) if deep else 0.0,
                         ("%.1f x D" % max(x[2] for x in deep)) if deep else "ok",
                         "<= %.0f x D (%.0f x D under %s2 mm)" % (r["hole_depth_large"], r["hole_depth_small"], DIA),
                         "%d deep hole(s): powder hard to clear" % len(deep) if deep else "ok",
                         "Make deep holes through holes, enlarge them, or drill them after sintering.",
                         0.4, source="DM, BS", tris=np.concatenate([x[1]["tris"] for x in deep]) if deep else None))
    if f["gap"] is not None:
        g = f["gap"]
        sev = 1.0 if g < r["fail_gap_mm"] else _clip((r["min_gap_mm"] - g) / (r["min_gap_mm"] - r["fail_gap_mm"]) * 0.6) \
            if g < r["min_gap_mm"] else 0.0
        out.append(_rule("depowder", "Narrowest gap / slot", sev, "%.2f mm" % g, ">= %.2f mm" % r["min_gap_mm"],
                         "faces will fuse" if g < r["fail_gap_mm"] else "may not clear" if g < r["min_gap_mm"] else "ok",
                         "Open gaps and slots to %.1f mm or more." % r["min_gap_mm"], 0.6,
                         critical=g < r["fail_gap_mm"], source="DM", tris=np.flatnonzero(f["gap_mask"])))
    # ---- strength (green part)
    if f["thin"] is not None:
        need = max(r["min_wall_mm"], size_min_wall(f["max_dim"]))
        if f["thin"] < r["min_wall_mm"]:
            sev = 1.0
        elif f["thin"] < need:
            sev = 0.25 + 0.35 * (need - f["thin"]) / max(need - r["min_wall_mm"], 1e-9)
        else:
            sev = 0.0
        out.append(_rule("strength", "Minimum wall", sev, "%.2f mm" % f["thin"],
                         ">= %.2f mm for a %.0f mm part" % (need, f["max_dim"]),
                         "too thin to hold together" if f["thin"] < r["min_wall_mm"] else
                         "thin for the part size" if sev else "ok",
                         "Thicken walls to %.1f mm or more for a part this size." % need, 1.0,
                         critical=f["thin"] < r["min_wall_mm"], source="DM, ExOne",
                         tris=np.flatnonzero(f["t_good"] & (f["t"] * f["k"] < need))))
        sh = f["fragile_share"]
        out.append(_rule("strength", "Thin walls and fins", _clip(sh / 0.4), "%.0f%% of surface" % (100 * sh),
                         "walls >= %.1f mm" % r["fragile_wall_mm"],
                         "%d thin area(s): fragile when depowdering and handling" % f["thin_islands"] if sh > 0.005 else "ok",
                         "Thicken the %d thin wall(s)/fin(s) (now down to %.1f mm) to %.1f mm, or tie them in with ribs "
                         "or fillets." % (max(f["thin_islands"], 1), f["thin"], r["fragile_wall_mm"]),
                         0.7, source="DM, Hubs", tris=np.flatnonzero(f["fragile_mask"]) if sh > 0.005 else None))
    if f["acute"]:
        out.append(_rule("strength", "Knife edges", _clip(0.15 + 0.05 * f["acute"]), "%d" % f["acute"],
                         "angle >= %.0f%s or R >= %.1f mm" % (r["acute_angle_deg"], DEG, r["edge_radius_mm"]),
                         "sharp edges break off in depowdering", "Round knife edges to R%.1f mm or more, or add a small flat."
                         % r["edge_radius_mm"], 0.4, source="DM, ExOne", tris=f["acute_tris"]))
    # ---- shrinkage
    if f["section"] is not None:
        sec = f["section"]
        out.append(_rule("shrinkage", "Thickest section", _clip((sec - r["max_wall_mm"]) / r["max_wall_mm"] + 0.3)
                         if sec > r["max_wall_mm"] else 0.0, "%.1f mm" % sec, "<= %.0f mm" % r["max_wall_mm"],
                         "thick mass sinters slowly and unevenly" if sec > r["max_wall_mm"] else "ok",
                         "Core out or shell the thick section below %.0f mm, keeping walls even." % r["max_wall_mm"],
                         0.8, source="DM, MIM practice"))
    if f["thin"] is not None and f["typical"]:
        ratio = f["typical"] / max(f["thin"], 1e-9)
        out.append(_rule("shrinkage", "Wall uniformity", _clip((ratio - r["wall_ratio_warn"]) / (2 * r["wall_ratio_warn"]) + 0.2)
                         if ratio > r["wall_ratio_warn"] else 0.0, "%.1f x" % ratio, "<= %.0f x" % r["wall_ratio_warn"],
                         "uneven walls shrink unevenly" if ratio > r["wall_ratio_warn"] else "even",
                         "Even out wall thickness; where it must change, taper it gradually.", 0.6,
                         source="MIM practice, metal-am BJT DfAM"))
        if f["section"]:
            db = f["section"] / max(f["thin"], 1e-9)
            out.append(_rule("shrinkage", "Thin links (dumbbell)",
                             _clip((db - r["dumbbell_ratio"]) / (2 * r["dumbbell_ratio"]) + 0.2) if db > r["dumbbell_ratio"] else 0.0,
                             "%.1f x" % db, "<= %.0f x" % r["dumbbell_ratio"],
                             "thin links between thick parts distort" if db > r["dumbbell_ratio"] else "ok",
                             "Thicken the thin links or core out the thick ends so the sections match.", 0.5,
                             source="ExOne (dumbbell)"))
    # ---- cracking
    n = f["sharp_inside"]
    out.append(_rule("cracking", "Sharp inside corners", _clip(0.1 + 0.04 * n) if n else 0.0, "%d" % n, "fillet all",
                     "sharp inside corners crack and distort" if n else "all filleted",
                     "Fillet the %d sharp inside corner(s) with a radius about the wall thickness (about R%.1f mm here, "
                     "R%.1f mm at least)." % (n, max(r["min_fillet_mm"], f["typical"] or 0), r["min_fillet_mm"]),
                     0.8, source="DM, ExOne, metal-am"))
    tight = [x for x in f["fillets"] if x[1] < r["min_fillet_mm"]]
    if f["fillets"]:
        out.append(_rule("cracking", "Fillet radius", _clip(0.1 + 0.05 * len(tight)) if tight else 0.0,
                         ("R%.2f mm" % min(x[1] for x in tight)) if tight else "%d ok" % len(f["fillets"]),
                         ">= R%.1f mm" % r["min_fillet_mm"], "%d small fillet(s)" % len(tight) if tight else "ok",
                         "Grow fillets to R%.1f mm or more." % r["min_fillet_mm"], 0.4, source="DM, ExOne",
                         tris=np.concatenate([m.regs[i] for i, _ in tight]) if tight else None))
    return out


def build_rules(m, prof, e, f):
    """Rules that depend on the orientation e (orient.evaluate / orient.analyse entry)."""
    from orient import geo
    q, r = e["q"], prof.rules
    k = geo(m).k
    sx, sy, sz = prof.scale()
    mach = prof.machine
    out = [_rule("strength", "Fits build unit", 0.0 if q["fits"] else 1.0,
                 "%.0f x %.0f x %.0f mm" % (q["length"] * k * sx, q["width"] * k * sy, q["height"] * k * sz),
                 "%.0f x %.0f x %.0f mm" % (mach["build_x_mm"], mach["build_y_mm"], mach["build_z_mm"]),
                 "printed size, after the print scale" if q["fits"] else "too large in this orientation",
                 "Turn the part, or split it into pieces that fit.", 1.0, critical=True, source="HP", orient=True)]
    need = [p for p in q["patches"] if p["needs"]]
    share = q["support_area"] / max(q["area"], 1e-300)
    worst = max(q["worst_cantilever"] * k / r["sinter_overhang_mm"], q["worst_bridge"] * k / r["sinter_bridge_mm"], 0.0)
    sev = _clip(0.6 * min(1.0, share / 0.15) + 0.4 * min(1.0, max(0.0, worst - 1.0) / 3.0) + (0.1 if need else 0.0)) if need else 0.0
    out.append(_rule("sintering", "Overhangs (sinter support)", sev,
                     "%d area(s), %.1f%% of surface" % (len(need), 100 * share) if need else "none",
                     "cantilever %.1f, bridge %.0f mm" % (r["sinter_overhang_mm"], r["sinter_bridge_mm"]),
                     "longest cantilever %.1f mm, bridge %.1f mm: will sag without a setter"
                     % (q["worst_cantilever"] * k, q["worst_bridge"] * k) if need else "self-supporting",
                     "Add a setter under the red areas (Supports tab), or add a fillet, gusset or chamfer under "
                     "each ledge so it leans no more than %.0f%s from vertical." % (r["sinter_face_from_vertical_deg"], DEG),
                     1.0, source="DM, ExOne, BS, HPL", tris=np.concatenate([p["tris"] for p in need]) if need else None,
                     orient=True))
    big = q["holes_big_horizontal"]
    out.append(_rule("sintering", "Horizontal holes", _clip(0.25 * big), "%d over %s%.0f mm" % (big, DIA, r["horizontal_hole_mm"]),
                     "<= %s%.0f mm" % (DIA, r["horizontal_hole_mm"]), "will sag oval" if big else "ok",
                     "Stand big holes upright, give them a teardrop or arched top, or fill them with a setter insert.",
                     0.5, source="DM", orient=True))
    tip = q["tip_deg"]
    st = 1.0 if (not np.isfinite(q["cg_margin"]) or q["cg_margin"] <= 0) else \
        _clip((r["tip_angle_deg"] - tip) / r["tip_angle_deg"] * 0.6) if tip < r["tip_angle_deg"] else 0.0
    out.append(_rule("sintering", "Stability", st, "%.0f%s tip angle" % (tip, DEG), ">= %.0f%s" % (r["tip_angle_deg"], DEG),
                     "centre of mass outside the footprint: it will fall or lean" if st >= 1 else
                     "close to tipping" if st else "stable",
                     "Rest it on a larger face, or hold it in a setter cradle.", 0.8, source="BJT practice", orient=True))
    asp = q["height"] / max(q["width"], 1e-9)
    out.append(_rule("sintering", "Slenderness", _clip((asp - r["part_aspect"]) / r["part_aspect"] + 0.2) if asp > r["part_aspect"] else 0.0,
                     "%.1f : 1" % asp, "<= %.0f : 1" % r["part_aspect"], "tall and narrow: may bend" if asp > r["part_aspect"] else "ok",
                     "Lay the part down, or support it along its length.", 0.6, source="DM, BS", orient=True))
    bad = []
    R = e["R"]
    for w in getattr(m, "_walls", []) or []:
        nrm = R @ m.sfit(w["a"])["normal"]
        if abs(nrm[2]) > 0.2:
            continue
        zz = (m.V[np.unique(m.F[m.regs[w["a"]]])] @ R.T)[:, 2]
        ratio = float(np.ptp(zz)) / w["t"]
        lim = r["wall_aspect_thin"] if w["t"] * k < 1.0 else r["wall_aspect"]
        if ratio > lim:
            bad.append((ratio / lim, w))
    out.append(_rule("strength", "Standing thin walls", _clip(0.2 + 0.1 * len(bad)) if bad else 0.0,
                     ("%d wall(s)" % len(bad)) if bad else "ok", "height <= %.0f x thickness" % r["wall_aspect"],
                     "too tall for their thickness: may bend in the furnace" if bad else "ok",
                     "Thicken the tall walls, add ribs, or lay the part so they lie flat.", 0.6, source="DM, BS",
                     tris=np.concatenate([np.concatenate([m.regs[b[1]["a"]], m.regs[b[1]["b"]]]) for b in bad]) if bad else None,
                     orient=True))
    return out


def _score(rules, prof):
    """Category scores and the weighted total."""
    w = dict(DEFAULT_WEIGHTS, **prof.data.get("assess_weights", {}))
    cats = {}
    for c, _ in CATS:
        s = 1.0
        for x in rules:
            if x["cat"] == c:
                s *= 1.0 - x["weight"] * x["sev"]
        cats[c] = 100.0 * s
    tw = sum(float(w[c]) for c, _ in CATS) or 1.0
    mean = sum(float(w[c]) * cats[c] for c, _ in CATS) / tw
    wl = float(prof.data.get("weakest_link", 0.4))
    total = (1.0 - wl) * mean + wl * min(cats.values())     # one very weak area pulls the score down
    for x in rules:                                      # points each rule costs, for the report
        x["points"] = float(w[x["cat"]]) / tw * 100.0 * x["weight"] * x["sev"]
    critical = any(x["critical"] for x in rules)
    if critical:
        total = min(total, 40.0)
    return total, cats, critical


def _verdict(total, critical):
    if critical:
        return "NOT PRINTABLE AS IS: fix the critical items first"
    if total >= 85:
        return "Ready to print"
    if total >= 70:
        return "Printable: small DFM changes suggested"
    if total >= 50:
        return "DFM improvements needed before printing"
    return "Redesign advised for binder jetting"


def assess(m, prof, e=None, six=None):
    """Full assessment for orientation e (None: the part as it lies now).
    six: optional list of the six axis orientation results (from the window), used for the
    orientation advice. Returns dict(score, grade, verdict, printable, rules, categories,
    features, fixes, e)."""
    from orient import evaluate
    if e is None:
        e = evaluate(m, prof)
    f = features(m, prof)
    rules = geometry_rules(m, prof, f) + build_rules(m, prof, e, f)
    total, cats, critical = _score(rules, prof)
    verdict = _verdict(total, critical)
    fixes = [x for x in rules if x["sev"] > 0 and x["fix"]]
    fixes.sort(key=lambda x: (not x["critical"], -x["points"]))
    advice = [("CRITICAL: " if x["critical"] else "") + x["fix"] for x in fixes]
    best_score = best_name = None
    if six:
        cur = e["total"]
        best = max(six, key=lambda s: (s["q"]["fits"], s["total"]))
        if best["total"] > cur + 5:
            from orient import evaluate, geo, placement
            eb = evaluate(m, prof, placement(geo(m), np.asarray(best.get("u", best["d"]), float)))
            rb = geometry_rules(m, prof, f) + build_rules(m, prof, eb, f)
            bs = _score(rb, prof)[0]
            _score(rules, prof)                          # restore the points of the rules shown
            if bs > total + 2:
                best_score, best_name = bs, best["name"]
                sp, sc = best["q"]["support_patches"], e["q"]["support_patches"]
                advice.insert(1 if critical else 0, "Turn the part to %s: printability %.0f instead of %.0f%s."
                              % (best["name"], bs, total,
                                 (", %d support area(s) instead of %d" % (sp, sc)) if sp != sc else ""))
    a = dict(score=total, geo_verdict=verdict, rules=rules, categories=cats, features=f, fixes=advice, e=e,
             critical=critical, best_score=best_score, best_name=best_name)
    return set_material(a, prof)


def set_material(a, prof):
    """Apply the selected material to an assessment: the geometry score stays, the verdict
    and the printable flag say whether the part can be made in that material now."""
    mat = material_status(prof)
    v = a["geo_verdict"]
    if not mat["ok"] and not a["critical"]:
        if mat["status"] == "placeholder":
            v = "%s is a placeholder: no %s checks yet (score shown is for metal binder jetting)" % (
                mat["name"], mat["group"].lower())
        else:
            v = "Geometry: %s. Material %s %s: print in %s now" % (
                v, mat["name"], "needs review" if mat["status"] == "review" else "not offered yet",
                ", ".join(prof.released()) or "a released material")
    a.update(material=mat, verdict=v, grade=v, printable=not a["critical"] and mat["ok"])
    return a


def material_status(prof):
    """What the selected material means for printing now."""
    mt = prof.selected()
    rel = prof.released() or ["none"]
    st = mt.get("status", "request")
    if st == "released":
        text, ok = "%s: released, good to print" % mt["name"], True
    elif st == "review":
        text, ok = ("%s: needs review (material availability and qualification) before it can be quoted; "
                    "printable now in %s" % (mt["name"], ", ".join(rel))), False
    elif st == "placeholder":
        text, ok = ("%s: placeholder for %s parts (%s). The checks here are for metal binder jetting and "
                    "sintering, so this score does not apply to it yet" % (mt["name"], mt.get("group", "").lower(),
                                                                          mt.get("note", ""))), False
    else:
        text, ok = ("%s: not offered yet, request it; printable now in %s" % (mt["name"], ", ".join(rel))), False
    return dict(name=mt["name"], status=st, text=text, ok=ok, density=mt["density_g_cm3"], note=mt.get("note", ""),
                group=mt.get("group", "Metal"))


def six_orientations(m, prof):
    """Orientation results for the six axis directions of the file's axes (names as on the
    Orientation tab), worked out on the part in its current position."""
    from orient import evaluate, geo, placement
    g, out = geo(m), []
    P = getattr(m, "placement", np.eye(3))
    for nm, d in (("+Z up", (0, 0, 1)), ("-Z up", (0, 0, -1)), ("+Y up", (0, 1, 0)), ("-Y up", (0, -1, 0)),
                  ("+X up", (1, 0, 0)), ("-X up", (-1, 0, 0))):
        u = P @ np.array(d, float)
        ev = evaluate(m, prof, placement(g, u))
        out.append(dict(name=nm, d=d, u=u, total=ev["total"], q=ev["q"]))
    return out


# ----------------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------------
def brief(m, prof, a, U):
    """The short report: features, score and verdict, top recommendations."""
    L = feature_lines(m, prof, a["features"], a["e"], U)
    L += ["", "MATERIAL  " + a["material"]["text"]]
    L += ["", "PRINTABILITY  %.0f / 100   %s" % (a["score"], a["verdict"]),
          "  " + "   ".join("%s %.0f" % (nm.split()[0], a["categories"][c]) for c, nm in CATS)]
    if a.get("best_score") is not None:
        L.append("  Turned to %s it would score %.0f / 100." % (a["best_name"], a["best_score"]))
    if a["fixes"]:
        L += ["", "RECOMMENDED CHANGES"] + ["  %d. %s" % (i + 1, t) for i, t in enumerate(a["fixes"][:5])]
        if len(a["fixes"]) > 5:
            L.append("  ... %d more in the advanced log" % (len(a["fixes"]) - 5))
    else:
        L += ["", "No changes needed for binder jetting."]
    return L


def report(m, prof, a, U, sens=None):
    """The full report for the advanced log."""
    from orient import euler_xyz
    f = a["features"]
    L = ["PART ASSESSMENT: %s" % os.path.basename(m.path), "  Process: %s" % prof.data["name"]]
    L += ["  " + ln for ln in feature_lines(m, prof, f, a["e"], U)]
    mat = a["material"]
    mass = f["volume_cm3"] * mat["density"]
    L += ["  Material: %s (%s%.2f g/cm3)" % (mat["text"], "" if mat["status"] == "placeholder" else mat["note"] + ", ",
                                               mat["density"]),
          "  Sintered mass about %.0f g" % mass,
          "", "SCORE  %.0f / 100   %s" % (a["score"], a["verdict"])]
    if a.get("best_score") is not None:
        L.append("  Turned to %s it would score %.0f / 100." % (a["best_name"], a["best_score"]))
    w = dict(DEFAULT_WEIGHTS, **prof.data.get("assess_weights", {}))
    for c, nm in CATS:
        L.append("  %-24s %5.0f   (weight %s)" % (nm, a["categories"][c], w[c]))
    L += ["", "RULES  (status, measured, limit, points lost, note)"]
    order = {FAIL: 0, WARN: 1, INFO: 2, PASS: 3}
    for c, nm in CATS:
        rs = [x for x in a["rules"] if x["cat"] == c]
        if not rs:
            continue
        L.append("  %s" % nm.upper())
        for x in sorted(rs, key=lambda x: order[x["status"]]):
            L.append("    %-4s %-28s %-22s %-24s %5s  %s%s" % (
                x["status"], x["name"], x["value"], x["limit"], ("-%.1f" % x["points"]) if x["points"] >= 0.05 else "",
                x["note"], "  [orientation]" if x["orient"] else ""))
    if a["fixes"]:
        L += ["", "RECOMMENDED CHANGES (most effective first)"] + ["  %d. %s" % (i + 1, t) for i, t in enumerate(a["fixes"])]
    if sens:
        L += ["", "IF TURNED  (geometry rules stay, orientation rules change)",
              "  #  printability  orientation  rotate X / Y / Z            name"]
        for i, (e, s) in enumerate(sens):
            ex, ey, ez = euler_xyz(e["R"])
            L.append("  %-2d %6.0f %-6s %8.0f      %6.1f %6.1f %6.1f        %s"
                     % (i + 1, s["score"], "" if s["printable"] else "(NO)", e["total"], ex, ey, ez, e["name"]))
    srcs = sorted({x["source"] for x in a["rules"] if x["source"]})
    L += ["", "Sources: " + "; ".join(srcs) + "  (see process.py; limits and weights are editable in Settings)"]
    return L


def sensitivity(m, prof, candidates):
    """Printability for each candidate orientation: list of (e, assessment)."""
    return [(e, assess(m, prof, e)) for e in candidates]
