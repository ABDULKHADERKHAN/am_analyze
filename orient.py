"""Build orientation analysis for metal binder jetting followed by sintering.

In binder jetting the powder bed carries the part while it prints, so orientation matters
less for printing and much more for sintering: the part rests on a setter in the furnace,
softens, shrinks by up to a fifth, and anything that hangs out sags under its own weight.
So an orientation is scored on what helps it come out of the furnace in shape:

  supports   area of down-facing faces that will need sinter support
  sag        longest unsupported cantilever and bridge against the limits
  stability  centre of mass well inside the footprint (no tipping or leaning)
  contact    a real flat face to stand on, not a point or an edge
  height     lower is better: less weight on the bottom while hot, fewer layers
  holes      holes upright print round; big horizontal holes need support
  surface    gently sloping faces show layer steps

Each part score runs 0 to 1, and the total is their weighted sum on a 0-100 scale
(weights in the profile). An orientation that does not fit the build unit, after the
print scale, is marked and ranked last.

No graphics in this file. A direction `u` is the build-up direction in model
coordinates; a rotation R takes the model into the machine frame (u goes to +Z).
"""
# Part of AM_analyze (built on DimViewer). Copyright (c) 2026 Abdul Khader Khan.
# Free for noncommercial use. License and contact details are in README.md.

import math

import numpy as np

from model import DEG, INCH

Z = np.array([0.0, 0.0, 1.0])
AXES = [("+Z up", (0, 0, 1)), ("-Z up", (0, 0, -1)), ("+X up", (1, 0, 0)), ("-X up", (-1, 0, 0)),
        ("+Y up", (0, 1, 0)), ("-Y up", (0, -1, 0))]
PARTS = ["supports", "sag", "stability", "contact", "height", "holes", "surface"]


# ----------------------------------------------------------------------------
# Rotations
# ----------------------------------------------------------------------------
def rot_axis(axis, deg):
    """Rotation by deg degrees about a unit axis (right-hand rule)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * (K @ K)


def rot_to_up(u):
    """Smallest rotation that turns direction u into +Z."""
    u = np.asarray(u, float)
    u = u / np.linalg.norm(u)
    c = float(u @ Z)
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        return rot_axis((1, 0, 0), 180.0)
    ax = np.cross(u, Z)
    return rot_axis(ax, math.degrees(math.acos(max(-1.0, min(1.0, c)))))


def euler_xyz(R):
    """Angles (degrees) about X, then Y, then Z (fixed axes) that give rotation R."""
    sy = -R[2, 0]
    y = math.asin(max(-1.0, min(1.0, sy)))
    if abs(sy) < 0.999999:
        x = math.atan2(R[2, 1], R[2, 2])
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x, z = math.atan2(-R[1, 2], R[1, 1]), 0.0
    return tuple(round(math.degrees(v), 2) + 0.0 for v in (x, y, z))


def fibonacci_sphere(n):
    """n directions spread evenly over the sphere."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def _basis(u):
    """Two unit vectors square to u and to each other."""
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


# ----------------------------------------------------------------------------
# Flat geometry helpers (convex hull, smallest rectangle, distance to the edge)
# ----------------------------------------------------------------------------
def hull2d(P):
    """Convex hull of 2D points, counter-clockwise, without repeating the first point."""
    P = np.asarray(P, float)
    if len(P) >= 3:
        try:
            from scipy.spatial import ConvexHull
            return P[ConvexHull(P).vertices]
        except Exception:
            pass                                         # no SciPy, or all points on one line
    P = np.unique(np.round(P, 9), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lower, upper = half(P), half(P[::-1])
    return np.array(lower[:-1] + upper[:-1])


def poly_area(H):
    """Area of a polygon given in order."""
    if len(H) < 3:
        return 0.0
    x, y = H[:, 0], H[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def min_rect(H):
    """Smallest rectangle around a convex polygon: (long side, short side, angle of the long side, rad)."""
    if len(H) < 2:
        return 0.0, 0.0, 0.0
    if len(H) == 2:
        d = H[1] - H[0]
        return float(np.hypot(*d)), 0.0, math.atan2(d[1], d[0])
    E = np.roll(H, -1, axis=0) - H
    L = np.hypot(E[:, 0], E[:, 1])
    E = E[L > 1e-12] / L[L > 1e-12, None]
    if len(E) == 0:
        return 0.0, 0.0, 0.0
    pa = H @ E.T                                         # every point on every edge direction
    pb = H @ np.c_[-E[:, 1], E[:, 0]].T
    W, Hh = np.ptp(pa, axis=0), np.ptp(pb, axis=0)
    i = int(np.argmin(W * Hh))
    w, h, ang = float(W[i]), float(Hh[i]), math.atan2(E[i, 1], E[i, 0])
    if h > w:
        w, h, ang = h, w, ang + math.pi / 2
    return w, h, ang


def margin(p, H):
    """Signed distance from point p to the edge of convex polygon H (counter-clockwise):
    positive inside, negative outside. A polygon of fewer than 3 points has no inside."""
    if len(H) == 0:
        return -np.inf
    if len(H) == 1:
        return -float(np.hypot(*(p - H[0])))
    if len(H) == 2:
        d = H[1] - H[0]
        t = np.clip(float((p - H[0]) @ d / max(d @ d, 1e-300)), 0, 1)
        return -float(np.hypot(*(p - H[0] - t * d)))
    A, B = H, np.roll(H, -1, axis=0)
    E = B - A
    L = np.hypot(E[:, 0], E[:, 1])
    ok = L > 1e-12
    A, E, L = A[ok], E[ok], L[ok]
    side = (E[:, 0] * (p[1] - A[:, 1]) - E[:, 1] * (p[0] - A[:, 0])) / L      # > 0: left of edge = inside
    if (side >= 0).all():
        return float(side.min())
    t = np.clip(((p - A) * E).sum(1) / (L * L), 0, 1)
    return -float(np.hypot(*(A + t[:, None] * E - p).T).min())


# ----------------------------------------------------------------------------
# What does not change with orientation (worked out once per model position)
# ----------------------------------------------------------------------------
def mm_per_unit(m):
    """Millimetres in one model unit."""
    return INCH if m.units == "in" else 1.0


class Geo:
    """Arrays that the scoring needs, prepared once: triangle centres, centre of mass,
    hull points, principal extents and round holes."""

    def __init__(self, m):
        self.m = m
        self.k = mm_per_unit(m)
        T = m.V[m.F]
        self.C = T.mean(1)
        self.A, self.N = m.A, m.N
        tet = (T[:, 0] * m.N).sum(1) * m.A / 3.0
        self.cg = (tet[:, None] * T.sum(1) / 4.0).sum(0) / max(float(tet.sum()), 1e-300)
        self.hullpts = self._hull_points(m.V)
        self.Cs = self.Ns = self.As = self.Fs = None    # triangle sample for the orientation map
        if len(m.F) > 60000:
            sub = np.random.default_rng(0).choice(len(m.F), 60000, replace=False)
            self.Cs, self.Ns, self.Fs = self.C[sub], self.N[sub], m.F[sub]
            self.As = m.A[sub] * (m.area / max(float(m.A[sub].sum()), 1e-300))
        Q = m.V - m.V.mean(0)
        ev = np.linalg.eigh(Q.T @ Q)[1]
        ext = np.ptp(m.V @ ev, axis=0)
        self.hmin, self.hmax = float(ext.min()), float(ext.max())
        self.holes = []
        if not m.lazy:
            try:
                from measure import _rounds
                self.holes = [(2 * r["r"], r["axis"], r["point"]) for r in _rounds(m) if not r["external"]]
            except Exception:
                self.holes = []

    @staticmethod
    def _hull_points(V):
        """Vertices on the 3D convex hull (the only points that matter for a footprint or a fit)."""
        try:
            from scipy.spatial import ConvexHull
            H = V[ConvexHull(V).vertices]
            if len(H) > 4000:                            # dense curved hull: keep one point per small cell
                lo, cell = H.min(0), float(np.ptp(H, axis=0).max()) / 150.0
                key = np.floor((H - lo) / max(cell, 1e-300)).astype(np.int64)
                _, first = np.unique(key, axis=0, return_index=True)
                ext = np.concatenate([np.argmin(H, 0), np.argmax(H, 0)])
                H = H[np.unique(np.concatenate([first, ext]))]
            return H
        except Exception:
            pass
        if len(V) <= 4000:
            return V
        idx = np.linspace(0, len(V) - 1, 4000).astype(np.int64)
        ext = np.concatenate([np.argmin(V, 0), np.argmax(V, 0)])
        return V[np.unique(np.concatenate([idx, ext]))]


def geo(m):
    """Cached Geo for the model's current position."""
    g = m.__dict__.get("_jp_cache")
    if g is None:
        g = m._jp_cache = Geo(m)
    return g


# ----------------------------------------------------------------------------
# Measuring one orientation
# ----------------------------------------------------------------------------
def quick(g, u, prof, fast=False):
    """Fast measures for build direction u (no patch analysis): used for the orientation map
    and as the base of the full evaluation. fast=True works on a sample of the triangles
    (large meshes only), which is enough for the map."""
    m, r, k = g.m, prof.rules, g.k
    u = np.asarray(u, float)
    u = u / np.linalg.norm(u)
    e1, e2 = _basis(u)
    C, N, A, F = (g.Cs, g.Ns, g.As, g.Fs) if (fast and g.Cs is not None) else (g.C, g.N, g.A, m.F)
    nz = N @ u
    hp = g.hullpts
    hh = hp @ u                                          # lowest and highest points are on the hull
    z0 = float(hh.min())
    hc = C @ u - z0
    tol = r["contact_tol_mm"] / k
    contact = (nz < -math.cos(math.radians(5.0))) & (hc < tol + 1e-9 * m.diag)
    s_fv = math.sin(math.radians(r["sinter_face_from_vertical_deg"]))
    over = (nz < -s_fv) & ~contact
    flat_down = (nz < -math.cos(math.radians(10.0))) & ~contact
    an = np.abs(nz)
    stair = (an > math.cos(math.radians(r["stair_step_deg"]))) & (an < math.cos(math.radians(0.5)))

    if contact.any():
        cp = m.V[np.unique(F[contact])]
    else:
        cp = hp[hh - z0 < tol + 1e-9 * m.diag]
    H = hull2d(np.c_[cp @ e1, cp @ e2])
    cg2 = np.array([g.cg @ e1, g.cg @ e2])
    h_cg = float(g.cg @ u - z0)
    mg = margin(cg2, H)
    tip = math.degrees(math.atan2(mg, max(h_cg, 1e-12)))

    Hall = hull2d(np.c_[hp @ e1, hp @ e2])
    L, W, ang = min_rect(Hall)
    height = float(hh.max() - z0)

    vert = horiz = big = 0
    for d, ax, _ in g.holes:
        c = abs(float(ax @ u))
        if c > math.cos(math.radians(15)):
            vert += 1
        elif c < math.sin(math.radians(15)):
            horiz += 1
            if d * k > r["horizontal_hole_mm"]:
                big += 1

    sx, sy, sz = prof.scale()
    mach = prof.machine
    clear = 2 * mach.get("edge_clearance_mm", 0.0)
    fits = (L * k * sx <= mach["build_x_mm"] - clear and W * k * sy <= mach["build_y_mm"] - clear
            and height * k * sz <= mach["build_z_mm"])
    return dict(u=u, area=float(m.area), contact_area=float(A[contact].sum()),
                over_area=float(A[over].sum()), flat_down_area=float(A[flat_down].sum()),
                stair_area=float(A[stair].sum()), foot_area=poly_area(Hall), contact_hull=H,
                cg_margin=mg, cg_height=h_cg, tip_deg=tip, height=height, length=L, width=W,
                rect_angle=ang, holes=len(g.holes), holes_vertical=vert, holes_horizontal=horiz,
                holes_big_horizontal=big, fits=fits, masks=dict(contact=contact, over=over),
                e1=e1, e2=e2, z0=z0)


def full(g, R, prof):
    """Quick measures plus the sinter support patches (cantilevers and bridges) for rotation R."""
    from supports import patches
    u = np.asarray(R, float)[2]                          # model direction that ends up as +Z
    q = quick(g, u, prof)
    P = patches(g.m, R, prof, q["masks"]["over"])
    need = [p for p in P if p["needs"]]
    q["patches"] = P
    q["support_area"] = float(sum(p["area"] for p in need))
    q["support_patches"] = len(need)
    q["worst_cantilever"] = max((p["length"] for p in P if p["kind"] == "cantilever"), default=0.0)
    q["worst_bridge"] = max((p["length"] for p in P if p["kind"] == "bridge"), default=0.0)
    q["R"] = np.asarray(R, float)
    return q


def score(q, prof, g):
    """Score parts (0-1 each) and the weighted total (0-100) for measures q."""
    r, k = prof.rules, g.k
    A = max(q["area"], 1e-300)
    sup_area = q.get("support_area", q["over_area"])
    s = {}
    s["supports"] = 1.0 - min(1.0, (sup_area / A) / 0.15)
    flat = 1.0 - min(1.0, (q["flat_down_area"] / A) / 0.10)
    if "patches" in q:
        worst = max(q["worst_cantilever"] * k / r["sinter_overhang_mm"],
                    q["worst_bridge"] * k / r["sinter_bridge_mm"], 0.0)
        span = 1.0 - min(1.0, max(0.0, worst - 0.5) / 1.5)
        s["sag"] = 0.5 * (flat + span)
    else:
        s["sag"] = flat
    s["stability"] = float(np.clip(q["tip_deg"] / (2.0 * r["tip_angle_deg"]), 0.0, 1.0))
    s["contact"] = min(1.0, (q["contact_area"] / max(q["foot_area"], 1e-300)) / 0.25)
    span_h = max(g.hmax - g.hmin, 1e-12)
    s["height"] = float(np.clip((g.hmax - q["height"]) / span_h, 0.0, 1.0))
    if q["holes"]:
        s["holes"] = (0.6 + 0.4 * q["holes_vertical"] / q["holes"]) * (1.0 - min(1.0, 0.34 * q["holes_big_horizontal"]))
    else:
        s["holes"] = 1.0
    s["surface"] = 1.0 - min(1.0, (q["stair_area"] / A) / 0.30)
    w = prof.weights
    tw = sum(float(w.get(p, 0)) for p in PARTS) or 1.0
    total = 100.0 * sum(float(w.get(p, 0)) * s[p] for p in PARTS) / tw
    return total, s


# ----------------------------------------------------------------------------
# Candidates and ranking
# ----------------------------------------------------------------------------
def axis_rotation(u):
    """For u along a coordinate axis: the quarter-turn rotation that puts it up, so the
    part's axes stay lined up with the machine axes. None if u is not along an axis."""
    u = np.asarray(u, float)
    u = u / np.linalg.norm(u)
    i = int(np.argmax(np.abs(u)))
    if abs(u[i]) < 0.9999:
        return None
    s = 1.0 if u[i] > 0 else -1.0
    if i == 2:
        return np.eye(3) if s > 0 else rot_axis((1, 0, 0), 180.0)
    if i == 1:
        return rot_axis((1, 0, 0), 90.0 * s)             # +Y up: quarter turn about X
    return rot_axis((0, 1, 0), -90.0 * s)                # +X up: quarter turn about Y


def placement(g, u, prof=None):
    """Rotation that puts direction u up. Along an axis it turns in quarter turns only (the
    part stays square to the machine axes, longest side along X); otherwise the long side
    of the footprint is laid along X."""
    R = axis_rotation(u)
    if R is not None:
        R = np.round(R, 12)
        ext = np.ptp(g.hullpts @ R.T, axis=0)
        if ext[1] > ext[0] * 1.0001:                     # longest side along X (the long build axis)
            R = np.round(rot_axis((0, 0, 1), 90.0), 12) @ R
        return R
    R = rot_to_up(u)
    hp = g.hullpts @ R.T
    _, _, ang = min_rect(hull2d(hp[:, :2]))
    Rz = rot_axis((0, 0, 1), -math.degrees(ang))
    return Rz @ R


def _unique_dirs(D, tol_deg=4.0):
    """Drop directions within tol_deg of one already kept."""
    keep = []
    c = math.cos(math.radians(tol_deg))
    for d in D:
        d = d / np.linalg.norm(d)
        if all(float(d @ e) < c for e in keep):
            keep.append(d)
    return keep


def analyse(m, prof, top=10, progress=None):
    """Try many build directions. Returns dict(ranked=[...], map=[(u, score)], best=...).
    ranked entries: name, R, total, parts (scores), q (measures)."""
    g = geo(m)
    n = int(prof.data.get("map_samples", 400))
    D = fibonacci_sphere(n)
    mp = []
    for i, u in enumerate(D):
        q = quick(g, u, prof, fast=True)
        t, _ = score(q, prof, g)
        mp.append((u, t if q["fits"] else 0.5 * t))
        if progress and i % 50 == 0:
            progress("Orientation map %d / %d" % (i, n))
    cands = [(nm, np.array(d, float)) for nm, d in AXES]
    if not m.lazy:                                       # rest on each large flat face
        flats = [(i, m.sfit(i)) for i in range(len(m.regs))]
        flats = sorted(((i, f) for i, f in flats if f["kind"] == "plane"), key=lambda e: -e[1]["area"])[:16]
        cands += [("rest on face %d" % (i + 1), -f["normal"]) for i, f in flats]
    order = np.argsort([-s for _, s in mp])
    cands += [("map peak", mp[i][0]) for i in order[:12]]
    kept = _unique_dirs([d for _, d in cands])
    P = getattr(m, "placement", np.eye(3))               # names refer to the axes of the file as loaded
    names = []
    for d in kept:
        nm = next(nm for nm, c in cands if float(c @ d) / np.linalg.norm(c) > 1 - 1e-9)
        df = P.T @ d
        i = int(np.argmax(np.abs(df)))
        if abs(df[i]) > 0.9999:
            nm = "%s%s up" % ("+" if df[i] > 0 else "-", "XYZ"[i])
        names.append(nm)
    ranked = []
    for j, (nm, u) in enumerate(zip(names, kept)):
        R = placement(g, u)
        q = full(g, R, prof)
        t, s = score(q, prof, g)
        ranked.append(dict(name=nm, R=R, total=t, parts=s, q=q))
        if progress:
            progress("Checking candidate %d / %d" % (j + 1, len(kept)))
    # an orientation square to the axes wins over a tilted one that scores barely higher
    for e in ranked:
        e["square"] = axis_rotation(e["q"]["u"]) is not None
    ranked.sort(key=lambda e: (not e["q"]["fits"], -(e["total"] + (3.0 if e["square"] else 0.0))))
    return dict(ranked=ranked[:max(top, 1)], all=ranked, map=mp)


def evaluate(m, prof, R=None):
    """Full measures and score for one rotation (identity = as the part lies now)."""
    g = geo(m)
    R = np.eye(3) if R is None else np.asarray(R, float)
    q = full(g, R, prof)
    t, s = score(q, prof, g)
    return dict(name="current", R=R, total=t, parts=s, q=q)


# ----------------------------------------------------------------------------
# Text and the orientation map page
# ----------------------------------------------------------------------------
def describe(e, prof, g, U, index=None):
    """Text lines for one evaluated orientation."""
    q, s, k = e["q"], e["parts"], g.k
    ex, ey, ez = euler_xyz(e["R"])
    head = "%s%s  score %.0f / 100%s" % ("#%d " % index if index else "", e["name"], e["total"],
                                          "" if q["fits"] else "   ** DOES NOT FIT THE BUILD UNIT **")
    sx, sy, sz = prof.scale()
    L = [head,
         "  Rotate X %.1f%s, Y %.1f%s, Z %.1f%s from the part as it lies now" % (ex, DEG, ey, DEG, ez, DEG),
         "  Build height %s, footprint %s x %s (print size x%.3g x%.3g x%.3g)"
         % (U.one(q["height"]), U.one(q["length"]), U.L(q["width"]), sx, sy, sz),
         "  Sinter support: %d patch(es), %s%s" % (q.get("support_patches", 0), U.A(q.get("support_area", q["over_area"])),
                                                  "" if "patches" in q else " (angle only)"),
         "  Longest cantilever %s, longest bridge %s" % (U.one(q.get("worst_cantilever", 0.0)), U.L(q.get("worst_bridge", 0.0))),
         "  Contact with setter %s (%.0f%% of footprint)" % (U.A(q["contact_area"]),
                                                              100.0 * q["contact_area"] / max(q["foot_area"], 1e-300)),
         "  Centre of mass %s up, %s inside the footprint edge, tip angle %.0f%s"
         % (U.one(q["cg_height"]), U.one(q["cg_margin"]) if np.isfinite(q["cg_margin"]) else "-", q["tip_deg"], DEG),
         "  Holes: %d upright, %d horizontal (%d over %.0f mm)" % (q["holes_vertical"], q["holes_horizontal"],
                                                                q["holes_big_horizontal"], prof.rules["horizontal_hole_mm"]),
         "  Parts: " + ", ".join("%s %.2f" % (p, s[p]) for p in PARTS)]
    return L


def table(res, prof, g, U):
    """Ranking table as text lines."""
    L = ["ORIENTATION RANKING  (score 0-100, higher is better)",
         "  #  score  fit     height  support    canti.    bridge   tip   name"]
    for i, e in enumerate(res["ranked"]):
        q = e["q"]
        L.append("  %-2d %5.0f  %-3s %9s %10s %9s %9s %4.0f%s  %s"
                 % (i + 1, e["total"], "yes" if q["fits"] else "NO", U.one(q["height"]),
                    "%.1f%%" % (100 * q["support_area"] / q["area"]),
                    U.one(q["worst_cantilever"]), U.one(q["worst_bridge"]), q["tip_deg"], DEG, e["name"]))
    return L


def map_html(res, path, title="Orientation map"):
    """Write the orientation map as one HTML page: score for every build direction, drawn
    on a latitude / longitude grid (latitude 90 = +Z up). Returns the path."""
    W, Hh = 720, 360
    pts = []
    for u, s in res["map"]:
        lat = math.degrees(math.asin(max(-1.0, min(1.0, float(u[2])))))
        lon = math.degrees(math.atan2(float(u[1]), float(u[0])))
        pts.append((lon, lat, s))
    lo = min(s for _, _, s in pts)
    hi = max(s for _, _, s in pts)
    stops = [(215, 48, 39), (253, 174, 97), (255, 255, 160), (116, 196, 118), (26, 120, 60)]

    def col(s):
        f = 0.0 if hi <= lo else (s - lo) / (hi - lo)
        x = f * (len(stops) - 1)
        i = min(int(x), len(stops) - 2)
        c = [int(stops[i][j] + (stops[i + 1][j] - stops[i][j]) * (x - i)) for j in range(3)]
        return "rgb(%d,%d,%d)" % tuple(c)
    dots = []
    for lon, lat, s in pts:
        x = (lon + 180) / 360.0 * W
        y = (90 - lat) / 180.0 * Hh
        dots.append('<circle cx="%.1f" cy="%.1f" r="9" fill="%s" opacity="0.9"><title>score %.0f, '
                    'up = lat %.0f, lon %.0f</title></circle>' % (x, y, col(s), s, lat, lon))
    marks = []
    for i, e in enumerate(res["ranked"][:5]):
        u = e["q"]["u"]
        lat = math.degrees(math.asin(max(-1.0, min(1.0, float(u[2])))))
        lon = math.degrees(math.atan2(float(u[1]), float(u[0])))
        x, y = (lon + 180) / 360.0 * W, (90 - lat) / 180.0 * Hh
        marks.append('<circle cx="%.1f" cy="%.1f" r="12" fill="none" stroke="black" stroke-width="2"/>'
                     '<text x="%.1f" y="%.1f" font-size="13" font-weight="bold">#%d</text>' % (x, y, x + 14, y + 4, i + 1))
    grid = []
    for lon in range(-180, 181, 45):
        x = (lon + 180) / 360.0 * W
        grid.append('<line x1="%.1f" y1="0" x2="%.1f" y2="%d" stroke="#999" stroke-width="0.5"/>'
                    '<text x="%.1f" y="%d" font-size="11" text-anchor="middle">%d%s</text>' % (x, x, Hh, x, Hh + 16, lon, DEG))
    for lat in range(-90, 91, 30):
        y = (90 - lat) / 180.0 * Hh
        grid.append('<line x1="0" y1="%.1f" x2="%d" y2="%.1f" stroke="#999" stroke-width="0.5"/>'
                    '<text x="-6" y="%.1f" font-size="11" text-anchor="end">%d%s</text>' % (y, W, y, y + 4, lat, DEG))
    rows = "".join("<tr><td>#%d</td><td>%.0f</td><td>%s</td><td>%s</td></tr>"
                   % (i + 1, e["total"], e["name"], "yes" if e["q"]["fits"] else "no")
                   for i, e in enumerate(res["ranked"]))
    html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>%s</title>
<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222}td,th{padding:3px 10px;text-align:left}
th{border-bottom:1px solid #999}</style></head><body><h2>%s</h2>
<p>Each dot is one build-up direction, placed by where it points on the part as it lies now
(latitude 90%s = the current +Z is up). Colour runs from red (score %.0f) to green (score %.0f).
Hover a dot for its value. The ringed numbers are the best candidates after the full check.</p>
<svg width="%d" height="%d" viewBox="-40 -10 %d %d">%s%s%s</svg>
<table><tr><th>Rank</th><th>Score</th><th>Name</th><th>Fits</th></tr>%s</table>
<p style="color:#666">The map uses the fast check (support area from face angle only). The ranking
uses the full check, which also measures cantilever and bridge lengths.</p></body></html>""" % (
        title, title, DEG, lo, hi, W + 60, Hh + 40, W + 60, Hh + 40, "".join(grid), "".join(dots), "".join(marks), rows)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path
