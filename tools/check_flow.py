"""Accuracy check for the panel method in flow.py.

1. Against exact solutions: Karman-Trefftz airfoils (conformal map of a circle), lift and surface pressure.
2. Against thin-airfoil theory and NeuralFoil (stored polars) at 2 and 4 degrees, on 400 random airfoils
   6% to 18% thick.

    python tools/check_flow.py
"""
import cmath
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flow  # noqa: E402
from aero_data import AeroData  # noqa: E402
from airfoil_db import AirfoilDB  # noqa: E402


def karman_trefftz(mx, my, te_angle_deg, n=1000):
    mu = complex(-mx, my)
    R = abs(1 - mu)
    beta = math.asin(my / R)
    k = 2 - math.radians(te_angle_deg) / math.pi
    zeta = [mu + R * cmath.exp(2j * math.pi * i / n) for i in range(n)]

    def zmap(z):
        return k * ((z + 1) ** k + (z - 1) ** k) / ((z + 1) ** k - (z - 1) ** k)

    def dz(z):
        return 4 * k * k * (z * z - 1) ** (k - 1) / ((z + 1) ** k - (z - 1) ** k) ** 2

    pts = [(zmap(z).real, zmap(z).imag) for z in zeta]
    return mu, R, beta, zeta, pts, dz


def exact_check():
    print("Karman-Trefftz airfoils (exact potential flow), 160 panels")
    worst_cl, cp_errs = 0.0, []
    for mx, my, te in [(0.1, 0.05, 10), (0.08, 0.06, 5), (0.05, 0.0, 8), (0.12, 0.08, 15)]:
        mu, R, beta, zeta, pts, dz = karman_trefftz(mx, my, te)
        xs = [p[0] for p in pts]
        c = max(xs) - min(xs)
        s = flow.solve(pts, 160)
        for al in (0, 4, 8):
            exact = 2 * 4 * math.pi * R * math.sin(math.radians(al) + beta) / c
            got = s.at(al)["cl"]
            if abs(exact) > 0.05:
                worst_cl = max(worst_cl, abs(got / exact - 1))
            print(f"  circle offset ({mx:.2f}, {my:.2f}), tail {te:2d}°, {al}°: CL {got:.4f}  exact {exact:.4f}")
        al = math.radians(4)
        G = 4 * math.pi * R * math.sin(al + beta)
        for i, (x, y) in enumerate(s.nodes):
            j = min(range(len(pts)), key=lambda q: (pts[q][0] - x) ** 2 + (pts[q][1] - y) ** 2)
            zp = zeta[j] - mu
            dw = cmath.exp(-1j * al) - R * R * cmath.exp(1j * al) / zp ** 2 + 1j * G / (2 * math.pi * zp)
            d = dz(zeta[j])
            if abs(d) > 1e-6:
                v = math.cos(al) * s.vt0[i] + math.sin(al) * s.vt90[i]
                cp_errs.append(abs((1 - v * v) - (1 - abs(dw / d) ** 2)))
    cp_errs.sort()
    print(f"  worst lift error {worst_cl:.2%}; surface Cp error median {cp_errs[len(cp_errs) // 2]:.3f}, "
          f"90% under {cp_errs[int(0.9 * len(cp_errs))]:.3f}")


def database_check():
    db, aero = AirfoilDB(), AeroData()
    random.seed(1)
    pool = [a for a in db.airfoils if aero.has(a.id) and 6 <= a.thickness <= 18]
    thin, nf = [], []
    for a in random.sample(pool, 400):
        s = flow.solve(a.points())
        for al in (2, 4):
            cl = s.at(al)["cl"]
            th = flow.thin_airfoil(a.points(), al)["cl"]
            p = aero.polar(a.id, 5).at(al)          # Re 3 million
            if abs(th) > 0.2:
                thin.append(cl / th)
            if p["conf"] > 0.7 and abs(p["cl"]) > 0.2:
                nf.append(cl / p["cl"])

    def q(v):
        v = sorted(v)
        return " / ".join(f"{v[int(len(v) * f)]:.2f}" for f in (0.1, 0.5, 0.9))

    print("400 random airfoils, 6-18% thick, at 2° and 4° (10th / median / 90th percentile)")
    print(f"  panel lift / thin-airfoil theory: {q(thin)}")
    print(f"  panel lift / NeuralFoil at Re 3 million: {q(nf)}")


if __name__ == "__main__":
    exact_check()
    database_check()
