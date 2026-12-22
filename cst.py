"""Kulfan (CST) shapes at the 101 fixed stations: build, blend and fit. Standard library only.

18 numbers: 8 upper weights, 8 lower weights, leading-edge weight, trailing-edge thickness.
Same formula as AeroSandbox's get_kulfan_coordinates (N1 = 0.5, N2 = 1).
"""
from __future__ import annotations

import math

from aero_data import N_ST, STATIONS

_N = 8
_ORDER = _N - 1


def _basis(x: float) -> list[float]:
    c = math.sqrt(x) * (1 - x)
    return [c * math.comb(_ORDER, i) * x ** i * (1 - x) ** (_ORDER - i) for i in range(_N)]


_B = [_basis(x) for x in STATIONS]
_LE = [x * (1 - x) ** (_N + 0.5) for x in STATIONS]


def heights(k: list[float]) -> tuple[list[float], list[float]]:
    """Upper and lower heights at the fixed stations for 18 CST numbers."""
    wu, wl, le, te = k[:8], k[8:16], k[16], k[17]
    yu, yl = [], []
    for j, x in enumerate(STATIONS):
        b = _B[j]
        yu.append(sum(w * bb for w, bb in zip(wu, b)) + x * te / 2 + le * _LE[j])
        yl.append(sum(w * bb for w, bb in zip(wl, b)) - x * te / 2 + le * _LE[j])
    return yu, yl


def blend(a: list[float], b: list[float], t: float) -> list[float]:
    return [(1 - t) * p + t * q for p, q in zip(a, b)]


def outline(yu: list[float], yl: list[float]) -> list[tuple[float, float]]:
    """Points in Selig order (trailing edge, upper surface, leading edge, lower surface, trailing edge)."""
    up = [(x, y) for x, y in zip(STATIONS, yu)][::-1]
    lo = [(x, y) for x, y in zip(STATIONS, yl)][1:]
    return up + lo


def fit(yu: list[float], yl: list[float]) -> list[float]:
    """Least-squares CST numbers for a shape given at the fixed stations."""
    rows, rhs = [], []
    for j, x in enumerate(STATIONS):
        b = _B[j]
        rows.append(b + [0.0] * 8 + [_LE[j], x / 2]); rhs.append(yu[j])
        rows.append([0.0] * 8 + b + [_LE[j], -x / 2]); rhs.append(yl[j])
    n = 18
    ata = [[sum(r[i] * r[k] for r in rows) for k in range(n)] for i in range(n)]
    atb = [sum(r[i] * y for r, y in zip(rows, rhs)) for i in range(n)]
    for i in range(n):
        ata[i][i] += 1e-10                     # keeps the solve stable
    # Gaussian elimination with partial pivoting
    m = [ata[i] + [atb[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    sol = [0.0] * n
    for r in range(n - 1, -1, -1):
        sol[r] = (m[r][n] - sum(m[r][k] * sol[k] for k in range(r + 1, n))) / m[r][r]
    return sol


def thickness_camber(yu, yl) -> tuple[float, float, float, float]:
    """(max thickness %, at %, max camber %, at %) of chord."""
    t = [u - l for u, l in zip(yu, yl)]
    c = [(u + l) / 2 for u, l in zip(yu, yl)]
    it = max(range(N_ST), key=lambda i: t[i])
    ic = max(range(N_ST), key=lambda i: abs(c[i]))
    return t[it] * 100, STATIONS[it] * 100, c[ic] * 100, STATIONS[ic] * 100


def _interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    t = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + t * (ys[hi] - ys[lo])


def flap(yu, yl, hinge_x=0.75, deflection=10.0):
    """Turn the part of the airfoil behind hinge_x by `deflection` degrees (positive = trailing edge down).

    Same method as AeroSandbox's add_control_surface: the hinge sits on the lower surface for a downward
    flap (upper for upward), and each point behind the line that halves the flap angle turns with the flap.

    Returns a dict:
      points       the flapped outline in the original chord frame (Selig order), for drawing
      yu, yl       the flapped shape re-measured along its own new chord line, at the fixed stations
      d_alpha      degrees to add to the angle of attack for that new chord line
      chord_ratio  new chord length / original chord
    """
    xh = hinge_x
    up_h, lo_h = _interp(STATIONS, yu, xh), _interp(STATIONS, yl, xh)
    camber, thick = (up_h + lo_h) / 2, up_h - lo_h
    yh = camber - thick / 2 if deflection > 0 else camber + thick / 2
    d = math.radians(deflection)
    cd, sd = math.cos(d), math.sin(d)
    ch, sh = math.cos(d / 2), math.sin(d / 2)

    def move(x, y):
        if (x - xh) * ch - (y - yh) * sh > 0:
            dx, dy = x - xh, y - yh
            return xh + dx * cd + dy * sd, yh - dx * sd + dy * cd
        return x, y

    pts = [move(x, y) for x, y in outline(yu, yl)]
    # new chord line: trailing edge = middle of the two end points; leading edge = point farthest from it
    xte, yte = (pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2
    ile = max(range(len(pts)), key=lambda i: (pts[i][0] - xte) ** 2 + (pts[i][1] - yte) ** 2)
    xle, yle = pts[ile]
    chord = math.hypot(xte - xle, yte - yle)
    ang = math.atan2(yte - yle, xte - xle)            # chord line slope (negative when the flap is down)
    ca, sa = math.cos(-ang), math.sin(-ang)
    norm = [(((x - xle) * ca - (y - yle) * sa) / chord, ((x - xle) * sa + (y - yle) * ca) / chord) for x, y in pts]
    upper = norm[:ile + 1][::-1]                      # leading edge to trailing edge
    lower = norm[ile:]

    def resample(side):
        xs, ys, last = [], [], -1.0
        for x, y in side:
            if x > last + 1e-9:
                xs.append(x), ys.append(y)
                last = x
        return [_interp(xs, ys, s) for s in STATIONS]

    return {"points": pts, "yu": resample(upper), "yl": resample(lower),
            "d_alpha": -math.degrees(ang), "chord_ratio": chord}


def reshape(yu, yl, thickness=1.0, camber=1.0, camber_shift=0.0, nose=1.0, tail=0.0):
    """Change a shape by its thickness and camber lines.

    thickness     multiplies the thickness everywhere
    camber        multiplies the camber line
    camber_shift  moves the highest point of the camber line back (+) or forward (-), as a fraction of chord
    nose          multiplies the leading-edge radius (the front 30% of the thickness is scaled to suit)
    tail          adds trailing-edge thickness, as a fraction of chord, growing linearly along the chord
    """
    t = [u - l for u, l in zip(yu, yl)]
    c = [(u + l) / 2 for u, l in zip(yu, yl)]
    if camber_shift:
        im = max(range(N_ST), key=lambda i: abs(c[i]))
        xm = STATIONS[im]
        xn = min(max(xm + camber_shift, 0.05), 0.95)
        if 0.0 < xm < 1.0:
            src = [x * xm / xn if x <= xn else xm + (x - xn) * (1 - xm) / (1 - xn) for x in STATIONS]
            c = [_interp(STATIONS, c, s) for s in src]
    k_nose = math.sqrt(max(nose, 0.05)) - 1
    new_t = []
    for x, ti in zip(STATIONS, t):
        w = (1 - x / 0.3) ** 2 if x < 0.3 else 0.0
        new_t.append(max(ti * thickness * (1 + k_nose * w) + tail * x, 0.0))
    nu = [ci * camber + ti / 2 for ci, ti in zip(c, new_t)]
    nl = [ci * camber - ti / 2 for ci, ti in zip(c, new_t)]
    return nu, nl


def smooth(ys, passes=3, strength=0.5):
    """Gently even out bumps in one surface (the two end points and their neighbours stay put)."""
    y = list(ys)
    for _ in range(passes):
        prev = list(y)
        for i in range(2, len(y) - 2):
            y[i] = prev[i] + strength * ((prev[i - 1] + prev[i + 1]) / 2 - prev[i])
    return y
