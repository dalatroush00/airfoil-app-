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
