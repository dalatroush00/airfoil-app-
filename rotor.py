"""Blade element momentum (BEM) for a wind turbine rotor. Standard library only.

Each blade section uses the airfoil's own lift and drag at its own Reynolds number, with Prandtl tip and
hub losses and the Buhl high-thrust correction. The iteration follows A. Ning's robust form
("A simple solution method for the blade element momentum equations", Wind Energy, 2014).

Sections are (radius m, chord m, twist deg, blend t) where t goes 0 at the root airfoil to 1 at the tip airfoil.
aero(t, re, alpha_deg) -> (cl, cd) gives the section data.
"""
from __future__ import annotations

import math

RHO_AIR = 1.225
NU_AIR = 1.5e-5


class PolarSet:
    """Lift and drag at any Reynolds number from polars stored at a few, for a root and an optional tip airfoil."""

    def __init__(self, res, root_polars, tip_polars=None):
        self.res = list(res)
        self.logs = [math.log(r) for r in res]
        self.root, self.tip = root_polars, tip_polars

    def _one(self, polars, re, alpha):
        lr = math.log(max(re, 1.0))
        logs = self.logs
        if lr <= logs[0]:
            v = polars[0].at(alpha)
            return v["cl"], v["cd"]
        if lr >= logs[-1]:
            v = polars[-1].at(alpha)
            return v["cl"], v["cd"]
        i = 0
        while logs[i + 1] < lr:
            i += 1
        w = (lr - logs[i]) / (logs[i + 1] - logs[i])
        a, b = polars[i].at(alpha), polars[i + 1].at(alpha)
        return a["cl"] + w * (b["cl"] - a["cl"]), a["cd"] + w * (b["cd"] - a["cd"])

    def __call__(self, t, re, alpha):
        cl, cd = self._one(self.root, re, alpha)
        if self.tip is not None and t > 0:
            cl2, cd2 = self._one(self.tip, re, alpha)
            cl, cd = cl + t * (cl2 - cl), cd + t * (cd2 - cd)
        return cl, max(cd, 1e-4)


def _section(r, chord, twist, B, r_hub, R, omega, V, aero, t):
    """Thrust and torque per metre of span for all blades, plus the section's angle of attack."""
    sigma = B * chord / (2 * math.pi * r)
    a, ap = 0.3, 0.0
    phi = math.atan2(V, omega * r)
    for _ in range(80):
        sphi, cphi = math.sin(phi), math.cos(phi)
        alpha = math.degrees(phi) - twist
        W = math.hypot((1 - a) * V, (1 + ap) * omega * r)
        cl, cd = aero(t, W * chord / NU_AIR, alpha)
        cn = cl * cphi + cd * sphi
        ct = cl * sphi - cd * cphi
        s = max(abs(sphi), 1e-6)
        f_tip = B / 2 * (R - r) / (r * s)
        f_hub = B / 2 * (r - r_hub) / (max(r_hub, 1e-6) * s)
        F = (2 / math.pi) * math.acos(min(1.0, math.exp(-f_tip))) * \
            ((2 / math.pi) * math.acos(min(1.0, math.exp(-f_hub))) if r_hub > 0 else 1.0)
        F = max(F, 1e-4)
        k = sigma * cn / (4 * F * sphi * sphi) if sphi * sphi > 1e-12 else 0.0
        if phi > 0:
            if k <= 2 / 3:
                a_new = k / (1 + k)
            else:                                              # Buhl correction for heavy loading
                g1 = 2 * F * k - (10 / 9 - F)
                g2 = max(2 * F * k - F * (4 / 3 - F), 0.0)
                g3 = 2 * F * k - (25 / 9 - 2 * F)
                a_new = 1 - 1 / (2 * math.sqrt(g2)) if abs(g3) < 1e-6 else (g1 - math.sqrt(g2)) / g3
        else:                                                  # propeller brake region
            a_new = k / (k - 1) if k > 1 else 0.0
        kp = sigma * ct / (4 * F * sphi * cphi) if abs(sphi * cphi) > 1e-12 else 0.0
        ap_new = kp / (1 - kp) if abs(1 - kp) > 1e-6 else ap
        a_new = min(max(a_new, -0.5), 1.5)
        ap_new = min(max(ap_new, -0.5), 2.0)
        if abs(a_new - a) < 1e-5 and abs(ap_new - ap) < 1e-5:
            a, ap = a_new, ap_new
            break
        a, ap = 0.6 * a + 0.4 * a_new, 0.6 * ap + 0.4 * ap_new
        phi = math.atan2((1 - a) * V, (1 + ap) * omega * r)
    sphi, cphi = math.sin(phi), math.cos(phi)
    alpha = math.degrees(phi) - twist
    W = math.hypot((1 - a) * V, (1 + ap) * omega * r)
    cl, cd = aero(t, W * chord / NU_AIR, alpha)
    q = 0.5 * RHO_AIR * W * W * B * chord
    return q * (cl * cphi + cd * sphi), q * (cl * sphi - cd * cphi) * r, alpha


def operating_point(sections, B, r_hub, R, omega, V, aero):
    """Thrust (N), torque (N m), power (W), Cp, Ct and root flap moment per blade (N m)."""
    rs = [s[0] for s in sections]
    dT, dQ, alphas = [], [], []
    for r, c, tw, t in sections:
        r_ = min(max(r, r_hub + 1e-4), R - 1e-4)
        ti, qi, al = _section(r_, c, tw, B, r_hub, R, omega, V, aero, t)
        dT.append(ti), dQ.append(qi), alphas.append(al)
    # the outermost station sits at the tip, where the loss factor makes the load go to zero
    dT[-1], dQ[-1] = 0.0, 0.0
    T = _trap(rs, dT)
    Q = _trap(rs, dQ)
    m_root = _trap(rs, [d * (r - rs[0]) for d, r in zip(dT, rs)]) / B
    P = Q * omega
    area = math.pi * R * R
    q = 0.5 * RHO_AIR * area * max(V, 1e-6) ** 2
    return {"thrust": T, "torque": Q, "power": P, "cp": P / (q * V) if V > 0 else 0.0, "ct": T / q,
            "root_moment": m_root, "alphas": alphas}


def cp_curve(sections, B, r_hub, R, V, aero, tsrs):
    out = []
    for lam in tsrs:
        out.append(operating_point(sections, B, r_hub, R, lam * V / R, V, aero)["cp"])
    return out


def power_curve(sections, B, r_hub, R, omega, aero, winds):
    return [operating_point(sections, B, r_hub, R, omega, v, aero)["power"] for v in winds]


def _trap(xs, ys):
    return sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2 for i in range(len(xs) - 1))
