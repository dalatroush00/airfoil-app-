"""Add NACA 4-digit and 5-digit airfoils, generated from the NACA equations, to airfoils.json.

    python tools/generate_naca.py            (needs numpy and aerosandbox)

4-digit: max camber 0-9 %, camber position 10-90 %, thickness 6-25 %.
5-digit: the standard 210, 220, 230, 240 and 250 mean lines (design lift 0.3), thickness 6-25 %.
Names already in the file (mostly UIUC copies) are left as they are.
Equations: Abbott & von Doenhoff, "Theory of Wing Sections" (1959), with the usual open
trailing edge (thickness coefficient -0.1015).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import aerosandbox as asb

ROOT = Path(__file__).resolve().parent.parent
N_SIDE = 81
X = (1 - np.cos(np.linspace(0, np.pi, N_SIDE))) / 2
FIVE = {1: (0.0580, 361.4), 2: (0.1260, 51.64), 3: (0.2025, 15.957), 4: (0.2900, 6.643), 5: (0.3910, 3.230)}


def thickness(t):
    return 5 * t * (0.2969 * np.sqrt(X) - 0.1260 * X - 0.3516 * X**2 + 0.2843 * X**3 - 0.1015 * X**4)


def camber_4(m, p):
    if m == 0:
        return np.zeros_like(X), np.zeros_like(X)
    yc = np.where(X < p, m / p**2 * (2 * p * X - X**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * X - X**2))
    dy = np.where(X < p, 2 * m / p**2 * (p - X), 2 * m / (1 - p) ** 2 * (p - X))
    return yc, dy


def camber_5(q):
    m, k1 = FIVE[q]
    yc = np.where(X < m, k1 / 6 * (X**3 - 3 * m * X**2 + m**2 * (3 - m) * X), k1 * m**3 / 6 * (1 - X))
    dy = np.where(X < m, k1 / 6 * (3 * X**2 - 6 * m * X + m**2 * (3 - m)), -k1 * m**3 / 6)
    return yc, dy


def coords(yc, dy, t):
    yt, th = thickness(t), np.arctan(dy)
    xu, yu = X - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = X + yt * np.sin(th), yc - yt * np.cos(th)
    x = np.concatenate([xu[::-1], xl[1:]])
    y = np.concatenate([yu[::-1], yl[1:]])
    return np.stack([x, y], axis=1)


def geometry(xy):
    af = asb.Airfoil(coordinates=xy)
    xs = np.linspace(0, 1, 401)
    t, c = af.local_thickness(x_over_c=xs), af.local_camber(x_over_c=xs)
    it, ic = int(np.argmax(t)), int(np.argmax(np.abs(c)))
    return round(float(t[it] * 100), 2), round(float(xs[it] * 100), 1), round(float(c[ic] * 100), 2), round(float(xs[ic] * 100), 1)


def make_all():
    out = []
    for tt in range(6, 26):
        t = tt / 100
        out.append((f"naca00{tt:02d}", f"NACA 00{tt:02d}", coords(*camber_4(0, 0.4), t)))
        for mm in range(1, 10):
            for pp in range(1, 10):
                out.append((f"naca{mm}{pp}{tt:02d}", f"NACA {mm}{pp}{tt:02d}", coords(*camber_4(mm / 100, pp / 10), t)))
        for q in FIVE:
            out.append((f"naca2{q}0{tt:02d}", f"NACA 2{q}0{tt:02d}", coords(*camber_5(q), t)))
    return out


def main() -> int:
    path = ROOT / "airfoils.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    have = {a["id"].lower() for a in data["airfoils"]}
    added = 0
    for aid, title, xy in make_all():
        if aid in have:
            continue
        t, tx, c, cx = geometry(xy)
        data["airfoils"].append({"id": aid, "title": f"{title} (generated from the NACA equations)",
                                 "t": t, "tx": tx, "c": c, "cx": cx,
                                 "xy": [round(float(v), 5) for v in xy.reshape(-1)], "src": "naca-eq"})
        added += 1
    data["source"] = ("UIUC Airfoil Coordinates Database (as bundled with AeroSandbox), plus NACA 4- and "
                      "5-digit airfoils generated from the NACA equations")
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"added {added}, total {len(data['airfoils'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
