"""Project wizard: from a project's numbers to the airfoils that suit it best. Standard library only.

Each project type turns its inputs into an operating point (Reynolds number, and for wings the lift
coefficient the wing needs), then every stored airfoil is scored at that point with lift and drag
interpolated between the stored Reynolds numbers.
"""
from __future__ import annotations

import math

from aero_data import Polar

RHO = 1.225          # kg/m3, sea level
NU = 1.5e-5          # m2/s
G = 9.81

# kind: (title, goal line, fields)   field: (key, label, unit, default)
PROJECTS = {
    "glider": ("Glider or sailplane", "Glide as far as possible at your cruise speed",
               [("mass", "Flying mass", "kg", 2.0), ("span", "Wing span", "m", 2.0),
                ("area", "Wing area", "m²", 0.40), ("speed", "Cruise speed", "m/s", 12.0), ("min_t", "Thickness at least", "%", 8.0)]),
    "plane": ("Drone or RC plane", "Use the least power at your cruise speed",
              [("mass", "Flying mass", "kg", 1.5), ("span", "Wing span", "m", 1.2),
               ("area", "Wing area", "m²", 0.25), ("speed", "Cruise speed", "m/s", 15.0), ("min_t", "Thickness at least", "%", 9.0)]),
    "turbine": ("Wind turbine blade", "Turn the most wind into power",
                [("diameter", "Rotor diameter", "m", 2.0), ("wind", "Design wind speed", "m/s", 8.0),
                 ("tsr", "Tip speed ratio", "", 6.0), ("blades", "Number of blades", "", 3), ("min_t", "Thickness at least", "%", 12.0)]),
    "propeller": ("Propeller", "Push with the least power",
                  [("diameter", "Diameter", "m", 0.25), ("rpm", "Speed", "rpm", 8000.0),
                   ("speed", "Flight speed", "m/s", 15.0), ("chord", "Blade chord at 75% radius", "m", 0.025), ("min_t", "Thickness at least", "%", 8.0)]),
    "fan": ("Fan or blower", "Move air with the least power",
            [("diameter", "Diameter", "m", 0.30), ("rpm", "Speed", "rpm", 1500.0),
             ("chord", "Blade chord", "m", 0.05), ("min_t", "Thickness at least", "%", 6.0)]),
    "racecar": ("Race car wing", "The most downforce for little drag",
                [("speed", "Car speed", "m/s", 30.0), ("chord", "Wing chord", "m", 0.25),
                 ("span", "Wing span", "m", 1.0), ("min_t", "Thickness at least", "%", 8.0)]),
    "duct": ("Duct or diffuser ring", "Turn the flow hard without it breaking away",
             [("speed", "Flow speed", "m/s", 8.0), ("chord", "Ring chord", "m", 0.30), ("min_t", "Thickness at least", "%", 8.0)]),
}


def operating_point(kind: str, v: dict) -> dict:
    """Reynolds number and what the project asks of the airfoil, with a plain description."""
    if kind in ("glider", "plane"):
        chord = v["area"] / v["span"]
        q = 0.5 * RHO * v["speed"] ** 2
        cl = v["mass"] * G / (q * v["area"])
        re = v["speed"] * chord / NU
        return {"re": re, "cl": cl, "chord": chord,
                "text": f"Your wing has a mean chord of {chord * 100:.1f} cm, so it works at a Reynolds number of "
                        f"{re:,.0f} and needs a lift coefficient of {cl:.2f} at {v['speed']:g} m/s."}
    if kind == "turbine":
        R = v["diameter"] / 2
        r = 0.75 * R
        lam_r = v["tsr"] * 0.75
        w = v["wind"] * math.hypot(2 / 3, lam_r)
        phi = 2 / 3 * math.atan(1 / lam_r)
        chord = 8 * math.pi * r * (1 - math.cos(phi)) / (max(int(v["blades"]), 1) * 1.0)
        re = w * chord / NU
        return {"re": re, "chord": chord,
                "text": f"At 75% of the radius the blade meets air at about {w:.0f} m/s with a chord near "
                        f"{chord * 100:.1f} cm, a Reynolds number of {re:,.0f}."}
    if kind in ("propeller", "fan"):
        omega = v["rpm"] * 2 * math.pi / 60
        r = 0.75 * v["diameter"] / 2
        w = math.hypot(v.get("speed", 0.0), omega * r)
        re = w * v["chord"] / NU
        return {"re": re, "chord": v["chord"],
                "text": f"At 75% of the radius the blade moves at about {w:.0f} m/s through the air, "
                        f"a Reynolds number of {re:,.0f}."}
    re = v["speed"] * v["chord"] / NU
    return {"re": re, "chord": v["chord"], "text": f"The wing works at a Reynolds number of {re:,.0f}."}


def polar_at(aero, airfoil_id: str, re: float) -> Polar:
    """Lift and drag at any Reynolds number, in a straight line on log(Re) between stored ones."""
    res = aero.re
    lr = math.log(re)
    if lr <= math.log(res[0]):
        return aero.polar(airfoil_id, 0)
    if lr >= math.log(res[-1]):
        return aero.polar(airfoil_id, len(res) - 1)
    i = max(j for j in range(len(res)) if math.log(res[j]) <= lr)
    w = (lr - math.log(res[i])) / (math.log(res[i + 1]) - math.log(res[i]))
    a, b = aero.polar(airfoil_id, i), aero.polar(airfoil_id, i + 1)

    def mix(x, y):
        return [p + w * (q - p) for p, q in zip(x, y)]

    return Polar(a.alphas, mix(a.cl, b.cl), mix(a.cd, b.cd), mix(a.cm, b.cm), mix(a.conf, b.conf),
                 a.alphas90, mix(a.cl90, b.cl90) if a.cl90 else None, mix(a.cd90, b.cd90) if a.cd90 else None,
                 a.conf_ok)


def at_lift(p: Polar, cl_need: float):
    """(angle, drag, confidence) where the lift curve first reaches cl_need below stall, or None."""
    kv = p.key_values()
    top = kv["stall_alpha"]
    for i in range(len(p.alphas) - 1):
        a0, a1 = p.alphas[i], p.alphas[i + 1]
        if top is not None and a0 >= top:
            break
        c0, c1 = p.cl[i], p.cl[i + 1]
        if c0 <= cl_need <= c1 and a0 >= -5:
            t = (cl_need - c0) / (c1 - c0) if c1 != c0 else 0.0
            return a0 + t * (a1 - a0), p.cd[i] + t * (p.cd[i + 1] - p.cd[i]), p.conf[i] + t * (p.conf[i + 1] - p.conf[i])
    return None


def _nearest(aero, re):
    return min(range(len(aero.re)), key=lambda i: abs(math.log(aero.re[i]) - math.log(re)))


def rank(kind: str, v: dict, db, aero, n: int = 3, shortlist: int = 100000) -> dict:
    """Best n airfoils for the project, each with numbers and a plain reason."""
    op = operating_point(kind, v)
    re = op["re"]
    ri = _nearest(aero, re)
    pool, top_cl = [], 0.0
    for a in db.airfoils:
        if not aero.has(a.id) or a.thickness < v.get("min_t", 0.0):
            continue
        s = aero.summary(a.id, ri)
        if not s or s.get("cl_max") is None or s.get("best_ld") is None:
            continue
        if kind in ("glider", "plane"):
            top_cl = max(top_cl, s["cl_max"])
            if s["cl_max"] < op["cl"] * 1.05:
                continue
            pre = s["best_ld"]
        elif kind in ("racecar", "duct"):
            pre = s["cl_max"] - 5 * (s["min_cd"] or 0.05)
        else:
            pre = s["best_ld"]
        pool.append((pre, a))
    pool.sort(key=lambda q: -q[0])
    results = []
    for _, a in pool[:shortlist]:
        p = polar_at(aero, a.id, re)
        kv = p.key_values()
        if kv["cl_max"] is None or kv["best_ld"] is None:
            continue
        r = _score(kind, v, op, a, p, kv)
        if r is not None:
            results.append(r)
    results.sort(key=lambda r: -r["score"])
    best_possible = top_cl if (not results and kind in ("glider", "plane") and top_cl) else None
    return {"op": op, "results": results[:n], "checked": min(len(pool), shortlist), "considered": len(pool),
            "best_possible_cl": best_possible}


def _score(kind, v, op, a, p, kv):
    t = a.thickness
    base = {"airfoil": a, "thickness": t, "cl_max": kv["cl_max"], "stall_alpha": kv["stall_alpha"],
            "low_confidence": kv.get("low_confidence")}
    if kind in ("glider", "plane"):
        hit = at_lift(p, op["cl"])
        if hit is None:
            return None
        alpha, cd, conf = hit
        if conf < 0.5:
            return None
        ld = op["cl"] / cd
        margin = kv["cl_max"] / op["cl"]
        v_stall = v["speed"] / math.sqrt(margin)
        score = ld * (1.0 if margin >= 1.3 else 0.75)
        what = "glides" if kind == "glider" else "flies"
        reason = (f"At your cruise it {what} at {alpha:.1f}° with an airfoil lift-to-drag of {ld:.0f}, and it "
                  f"stalls near {v_stall:.1f} m/s" + (" (close to your cruise speed)" if margin < 1.3 else "") + ".")
        stats = [("Lift-to-drag at cruise", f"{ld:.0f}"), ("Angle at cruise", f"{alpha:.1f}°"),
                 ("Stall speed", f"{v_stall:.1f} m/s"), ("Thickness", f"{t:.1f}%")]
        return {**base, "score": score, "alpha": alpha, "reason": reason, "stats": stats}
    if kind in ("turbine", "propeller", "fan"):
        a_d = kv["best_ld_alpha"]
        cl_d = p.at(a_d)["cl"]
        score = kv["best_ld"] * (0.9 + 0.1 * min(cl_d, 1.5))
        gap = (kv["stall_alpha"] - a_d) if kv["stall_alpha"] is not None else None
        if gap is not None and gap < 2:
            score *= 0.8
        reason = (f"Its best lift-to-drag, {kv['best_ld']:.0f}, comes at {a_d:g}° with a lift coefficient of "
                  f"{cl_d:.2f}" + (f", {gap:.1f}° before it stalls" if gap is not None else "") + ".")
        stats = [("Best lift-to-drag", f"{kv['best_ld']:.0f}"), ("Design angle", f"{a_d:g}°"),
                 ("Design lift", f"{cl_d:.2f}"), ("Thickness", f"{t:.1f}%")]
        return {**base, "score": score, "alpha": a_d, "reason": reason, "stats": stats}
    # racecar and duct: lift (downforce or turning) with low drag, kept a little below stall
    cl_use = 0.9 * kv["cl_max"]
    hit = at_lift(p, cl_use)
    if hit is None:
        return None
    alpha, cd, conf = hit
    score = cl_use - 4 * cd
    stats = [("Max lift", f"{kv['cl_max']:.2f}"), ("Working angle", f"{alpha:.1f}°"),
             ("Drag there", f"{cd:.4f}"), ("Thickness", f"{t:.1f}%")]
    if kind == "racecar":
        q = 0.5 * RHO * v["speed"] ** 2
        area = v["chord"] * v["span"]
        down, drag = q * area * cl_use, q * area * cd
        reason = (f"Turned upside down at {alpha:.1f}°, it gives about {down:.0f} N ({down / G:.0f} kg) of "
                  f"downforce for {drag:.0f} N of drag at {v['speed']:g} m/s, kept 10% below stall.")
        stats.insert(0, ("Downforce", f"{down:.0f} N"))
        stats = stats[:4]
    else:
        reason = (f"It keeps the flow attached up to a lift coefficient of {kv['cl_max']:.2f}, so the ring can "
                  f"turn the flow hard; at {alpha:.1f}° its drag is {cd:.4f}.")
    return {**base, "score": score, "alpha": alpha, "reason": reason, "stats": stats}
