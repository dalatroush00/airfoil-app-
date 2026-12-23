"""Project wizard: from a project's numbers to the airfoils that suit it best. Standard library only.

Each project type turns its inputs into an operating point (Reynolds number, and for wings the lift
coefficient the wing needs) in the air you fly in, then every stored airfoil that can be built your way
is scored at that point, with lift and drag interpolated between the stored Reynolds numbers.
"""
from __future__ import annotations

import math

import cst
from aero_data import STATIONS, Polar

G = 9.81

# kind: (title, goal line, fields)   field: (key, label, unit, default)
PROJECTS = {
    "glider": ("Glider or sailplane", "Glide as far as possible at your cruise speed",
               [("mass", "Flying mass", "kg", 2.0), ("span", "Wing span", "m", 2.0),
                ("area", "Wing area", "m²", 0.40), ("speed", "Cruise speed", "m/s", 12.0)]),
    "plane": ("Drone or RC plane", "Use the least power at your cruise speed",
              [("mass", "Flying mass", "kg", 1.5), ("span", "Wing span", "m", 1.2),
               ("area", "Wing area", "m²", 0.25), ("speed", "Cruise speed", "m/s", 15.0)]),
    "turbine": ("Wind turbine blade", "Turn the most wind into power",
                [("diameter", "Rotor diameter", "m", 2.0), ("wind", "Design wind speed", "m/s", 8.0),
                 ("tsr", "Tip speed ratio", "", 6.0), ("blades", "Number of blades", "", 3)]),
    "propeller": ("Propeller", "Push with the least power",
                  [("diameter", "Diameter", "m", 0.25), ("rpm", "Speed", "rpm", 8000.0),
                   ("speed", "Flight speed", "m/s", 15.0), ("chord", "Blade chord at 75% radius", "m", 0.025),
                   ("blades", "Number of blades", "", 2)]),
    "fan": ("Fan or blower", "Move air with the least power",
            [("diameter", "Diameter", "m", 0.30), ("rpm", "Speed", "rpm", 1500.0),
             ("chord", "Blade chord", "m", 0.05), ("blades", "Number of blades", "", 5)]),
    "racecar": ("Race car wing", "The most downforce for little drag",
                [("speed", "Car speed", "m/s", 30.0), ("chord", "Wing chord", "m", 0.25),
                 ("span", "Wing span", "m", 1.0)]),
    "duct": ("Duct or diffuser ring", "Turn the flow hard without it breaking away",
             [("speed", "Flow speed", "m/s", 8.0), ("chord", "Ring chord", "m", 0.30),
              ("diameter", "Inlet diameter", "m", 1.0)]),
}
MAX_T = {"turbine": 40.0}          # thickest airfoil considered; 25% for everything else
DEFAULT_MIN_T = {"glider": 8.0, "plane": 9.0, "turbine": 12.0, "propeller": 8.0, "fan": 6.0, "racecar": 8.0,
                 "duct": 8.0}

# How it will be made: (label, min thickness %, min thickness mm, hollow underside allowed, note)
METHODS = {
    "any": ("Any way (no build rules)", 0.0, 0.0, True, ""),
    "print": ("3D printed", 9.0, 6.0, False,
              "3D printing: at least 9% and 6 mm thick, with no hollow underside. Thicken the trailing edge to "
              "about 0.8 mm before printing."),
    "foam": ("Hot-wire cut foam", 8.0, 8.0, False,
             "Hot-wire foam: at least 8% and 8 mm thick, with no hollow underside, so the wire and the sheeting "
             "can follow it."),
    "wood": ("Balsa or wood ribs", 7.0, 5.0, True,
             "Wood ribs: at least 7% and 5 mm thick so a spar fits; a hollow underside is fine with ribs."),
    "composite": ("Moulded composite", 6.0, 3.0, True,
                  "Moulded composite: at least 6% and 3 mm thick; thin and hollow shapes are fine in a mould."),
    "metal": ("Bent metal sheet", 0.0, 0.0, True,
              "Bent sheet: only the camber line matters, so a thin, well-cambered airfoil bent from sheet works."),
}


# ---------------------------------------------------------------- air
def air(altitude_m=0.0, temp_c=None):
    """(density kg/m3, kinematic viscosity m2/s, temperature degC): standard atmosphere pressure at the altitude,
    with your own temperature if given (otherwise the standard one there)."""
    h = max(min(altitude_m, 11000.0), -500.0)
    t_isa = 288.15 - 0.0065 * h
    p = 101325.0 * (t_isa / 288.15) ** 5.25588
    T = (temp_c + 273.15) if temp_c is not None else t_isa
    rho = p / (287.05 * T)
    mu = 1.458e-6 * T ** 1.5 / (T + 110.4)          # Sutherland's law
    return rho, mu / rho, T - 273.15


# ---------------------------------------------------------------- working point
def operating_point(kind: str, v: dict) -> dict:
    """Reynolds number and what the project asks of the airfoil, with a plain description."""
    rho, nu, temp = air(v.get("altitude", 0.0), v.get("temp"))
    out = {"rho": rho, "nu": nu}
    air_txt = (f" The air at {v.get('altitude', 0.0):g} m and {temp:.0f} °C has a density of {rho:.3f} kg/m³."
               if v.get("altitude") or v.get("temp") is not None else "")
    if kind in ("glider", "plane"):
        chord = v["area"] / v["span"]
        q = 0.5 * rho * v["speed"] ** 2
        cl = v["mass"] * G / (q * v["area"])
        re = v["speed"] * chord / nu
        out.update(re=re, cl=cl, chord=chord,
                   text=f"Your wing has a mean chord of {chord * 100:.1f} cm, so it works at a Reynolds number of "
                        f"{re:,.0f} and needs a lift coefficient of {cl:.2f} at {v['speed']:g} m/s." + air_txt)
        return out
    if kind == "turbine":
        R = v["diameter"] / 2
        r = 0.75 * R
        lam_r = v["tsr"] * 0.75
        w = v["wind"] * math.hypot(2 / 3, lam_r)
        phi = 2 / 3 * math.atan(1 / lam_r)
        chord = 8 * math.pi * r * (1 - math.cos(phi)) / (max(int(v["blades"]), 1) * 1.0)
        re = w * chord / nu
        out.update(re=re, chord=chord,
                   text=f"At 75% of the radius the blade meets air at about {w:.0f} m/s with a chord near "
                        f"{chord * 100:.1f} cm, a Reynolds number of {re:,.0f}." + air_txt)
        return out
    if kind in ("propeller", "fan"):
        omega = v["rpm"] * 2 * math.pi / 60
        r = 0.75 * v["diameter"] / 2
        w = math.hypot(v.get("speed", 0.0), omega * r)
        re = w * v["chord"] / nu
        out.update(re=re, chord=v["chord"],
                   text=f"At 75% of the radius the blade moves at about {w:.0f} m/s through the air, "
                        f"a Reynolds number of {re:,.0f}." + air_txt)
        return out
    re = v["speed"] * v["chord"] / nu
    out.update(re=re, chord=v["chord"], text=f"The {'wing' if kind == 'racecar' else 'ring'} works at a "
                                               f"Reynolds number of {re:,.0f}." + air_txt)
    return out


# ---------------------------------------------------------------- lift and drag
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


def at_lift(p: Polar, cl_need: float, kv=None):
    """(angle, drag, confidence) where the lift curve first reaches cl_need below stall, or None."""
    kv = kv or p.key_values()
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


# ---------------------------------------------------------------- build rules
def undercambered(yl) -> bool:
    """True when the lower surface rises above the chord line behind the nose (a hollow underside)."""
    return any(y > 0.003 for x, y in zip(STATIONS, yl) if 0.2 <= x <= 0.95)


def min_thickness(v: dict) -> float:
    m = METHODS.get(v.get("method", "any"), METHODS["any"])
    return max(v.get("min_t", 0.0), m[1])


def fails_rules(v: dict, op: dict, thickness_pct: float, yl=None) -> str | None:
    """Why this shape can't be built the chosen way, or None if it can."""
    m = METHODS.get(v.get("method", "any"), METHODS["any"])
    if thickness_pct < min_thickness(v) - 0.02:
        return "too thin"
    if thickness_pct > max(MAX_T.get(v.get("kind", ""), 25.0), min_thickness(v) + 5):
        return "too thick"
    if m[2] and thickness_pct / 100 * op["chord"] * 1000 < m[2]:
        return "too thin in mm"
    if not m[3] and yl is not None and undercambered(yl):
        return "hollow underside"
    return None


# ---------------------------------------------------------------- scoring
def score_polar(kind: str, v: dict, op: dict, p: Polar, thickness: float):
    """Score and the numbers behind it for one polar at the working point, or None if it can't do the job."""
    kv = p.key_values()
    if kv["cl_max"] is None or kv["best_ld"] is None:
        return None
    base = {"thickness": thickness, "cl_max": kv["cl_max"], "stall_alpha": kv["stall_alpha"],
            "low_confidence": kv.get("low_confidence")}
    if kind in ("glider", "plane"):
        hit = at_lift(p, op["cl"], kv)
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
                 ("Stall speed", f"{v_stall:.1f} m/s"), ("Thickness", f"{thickness:.1f}%")]
        return {**base, "score": score, "alpha": alpha, "reason": reason, "stats": stats, "key": ld,
                "key_label": "lift-to-drag at cruise"}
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
                 ("Design lift", f"{cl_d:.2f}"), ("Thickness", f"{thickness:.1f}%")]
        return {**base, "score": score, "alpha": a_d, "cl_design": cl_d, "reason": reason, "stats": stats,
                "key": kv["best_ld"], "key_label": "best lift-to-drag"}
    # racecar and duct: lift (downforce or turning) with low drag, kept a little below stall
    cl_use = 0.9 * kv["cl_max"]
    hit = at_lift(p, cl_use, kv)
    if hit is None:
        return None
    alpha, cd, conf = hit
    score = cl_use - 4 * cd
    stats = [("Max lift", f"{kv['cl_max']:.2f}"), ("Working angle", f"{alpha:.1f}°"),
             ("Drag there", f"{cd:.4f}"), ("Thickness", f"{thickness:.1f}%")]
    if kind == "racecar":
        q = 0.5 * op["rho"] * v["speed"] ** 2
        area = v["chord"] * v["span"]
        down, drag = q * area * cl_use, q * area * cd
        reason = (f"Turned upside down at {alpha:.1f}°, it gives about {down:.0f} N ({down / G:.0f} kg) of "
                  f"downforce for {drag:.0f} N of drag at {v['speed']:g} m/s, kept 10% below stall.")
        stats = [("Downforce", f"{down:.0f} N")] + stats[:3]
        return {**base, "score": score, "alpha": alpha, "reason": reason, "stats": stats, "key": down,
                "key_label": "downforce (N)"}
    reason = (f"It keeps the flow attached up to a lift coefficient of {kv['cl_max']:.2f}, so the ring can "
              f"turn the flow hard; at {alpha:.1f}° its drag is {cd:.4f}.")
    return {**base, "score": score, "alpha": alpha, "reason": reason, "stats": stats, "key": kv["cl_max"],
            "key_label": "max lift"}


def rank(kind: str, v: dict, db, aero, n: int = 3) -> dict:
    """Best n airfoils for the project, each with numbers and a plain reason."""
    v = {**v, "kind": kind}
    op = operating_point(kind, v)
    re = op["re"]
    m = METHODS.get(v.get("method", "any"), METHODS["any"])
    if m[2]:
        need = m[2] / (op["chord"] * 1000) * 100
        if need > 25:
            return {"op": op, "results": [], "considered": 0, "ruled_out": 0, "best_possible_cl": None,
                    "method_problem": f"{m[0]} needs at least {m[2]:g} mm of thickness, which at a "
                                      f"{op['chord'] * 100:.1f} cm chord means a {need:.0f}% thick airfoil. "
                                      "Pick another way of making it, such as moulded composite."}
    ri = _nearest(aero, re)
    no_hollow = not METHODS.get(v.get("method", "any"), METHODS["any"])[3]
    pool, top_cl, ruled_out = [], 0.0, 0
    for a in db.airfoils:
        if not aero.has(a.id):
            continue
        if fails_rules(v, op, a.thickness):
            ruled_out += 1
            continue
        s = aero.summary(a.id, ri)
        if not s or s.get("cl_max") is None or s.get("best_ld") is None:
            continue
        if kind in ("glider", "plane"):
            top_cl = max(top_cl, s["cl_max"])
            if s["cl_max"] < op["cl"] * 1.05:
                continue
        pool.append(a)
    results = []
    for a in pool:
        if no_hollow and undercambered(aero.shape(a.id)[1]):
            ruled_out += 1
            continue
        r = score_polar(kind, v, op, polar_at(aero, a.id, re), a.thickness)
        if r is not None:
            r["airfoil"] = a
            results.append(r)
    results.sort(key=lambda r: -r["score"])
    best_possible = top_cl if (not results and kind in ("glider", "plane") and top_cl) else None
    return {"op": op, "results": results[:n], "considered": len(results), "ruled_out": ruled_out,
            "best_possible_cl": best_possible, "method_problem": None}


# ---------------------------------------------------------------- fine-tune for the job
def fine_tune(kind: str, v: dict, k: list, polar_fn, budget: int = 300, progress=None):
    """Move the 16 CST weights to raise the project's score at its own working point, keeping the build rules,
    a sane shape and what NeuralFoil is sure about. polar_fn(k, re) -> Polar.
    Returns (k, result before, result after, tries)."""
    v = {**v, "kind": kind}
    op = operating_point(kind, v)
    re = op["re"]

    def evaluate(kk):
        yu, yl = cst.heights(kk)
        t = cst.thickness_camber(yu, yl)[0]
        if min(u - l for u, l in zip(yu[1:-1], yl[1:-1])) < 0 or fails_rules(v, op, t, yl):
            return -1e9, None
        p = polar_fn(kk, re)
        near = [c for a, c in zip(p.alphas, p.conf) if -5 <= a <= 15]
        if not near or sum(near) / len(near) < 0.7:
            return -1e9, None
        r = score_polar(kind, v, op, p, t)
        return (r["score"], r) if r else (-1e9, None)

    best_s, best_r = evaluate(k)
    start_r = best_r
    step, used = 0.02, 1
    while used < budget and step > 0.0015:
        improved = False
        for i in range(16):
            for sign in (1, -1):
                if used >= budget:
                    break
                trial = list(k)
                trial[i] += sign * step
                sc, r = evaluate(trial)
                used += 1
                if sc > best_s + 1e-9:
                    k, best_s, best_r, improved = trial, sc, r, True
                    break
        if progress:
            progress(used, budget, best_r)
        if not improved:
            step /= 2
    return k, start_r, best_r, used


# ---------------------------------------------------------------- ready-made part
def part_settings(kind: str, v: dict, result: dict):
    """(Build kind, field values, note) for the winning airfoil, sized from the project.
    A note of "optimum" asks for the wind turbine optimum chord and twist."""
    if kind in ("glider", "plane"):
        mean = v["area"] / v["span"]
        taper = 0.6
        root = 2 * mean / (1 + taper)
        return "wing", {"span": v["span"] / 2, "root_chord": root, "tip_chord": root * taper, "sweep": 0.0,
                        "dihedral": 3.0 if kind == "glider" else 2.0, "root_twist": 0.0, "tip_twist": -2.0,
                        "speed": v["speed"]}, \
            "A tapered wing (tip 60% of the root) with 2° of washout, set to your span, area and cruise speed."
    if kind == "turbine":
        R = v["diameter"] / 2
        return "blade", {"hub": 0.1 * R, "length": 0.9 * R, "root_chord": 0.15, "tip_chord": 0.05,
                         "root_twist": 20.0, "tip_twist": 2.0, "blades": int(v["blades"]), "wind": v["wind"],
                         "tsr": v["tsr"]}, "optimum"
    if kind in ("propeller", "fan"):
        R = v["diameter"] / 2
        omega = v["rpm"] * 2 * math.pi / 60
        V = v.get("speed", 0.0) or 0.5
        hub = 0.15 * R
        a_d = result.get("alpha", 5.0)
        tw_root = math.degrees(math.atan2(V, omega * hub)) + a_d
        tw_tip = math.degrees(math.atan2(V, omega * R)) + a_d
        return "blade", {"hub": hub, "length": R - hub, "root_chord": v["chord"] * 1.2,
                         "tip_chord": v["chord"] * 0.6, "root_twist": tw_root, "tip_twist": tw_tip,
                         "blades": int(v.get("blades", 2)), "wind": 8.0, "tsr": 6.0}, \
            ("The blade twist follows the flow angle at your rpm and speed, plus the best lift-to-drag angle. "
             "Build's power numbers are for wind turbines, so use this for the shape and the export.")
    if kind == "racecar":
        a = result.get("alpha", 5.0)
        return "wing", {"span": v["span"] / 2, "root_chord": v["chord"], "tip_chord": v["chord"], "sweep": 0.0,
                        "dihedral": 0.0, "root_twist": a, "tip_twist": a, "speed": v["speed"]}, \
            "A straight wing set at the working angle. Mount it upside down; Build's lift is your downforce."
    return "diffuser", {"diameter": v.get("diameter", 1.0), "chord": v["chord"], "angle": 10.0}, \
        "A ring with a 10° opening angle; change the angle in Build to see the exit area."
