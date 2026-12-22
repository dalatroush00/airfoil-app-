"""Build tab: wings, blades and airfoil-shaped diffusers from a 2D airfoil.

Standard library only. All lengths are in metres inside, exported in millimetres.

Coordinates
  wing:     x back along the chord, y out along the span, z up
  blade:    rotor axis is z (wind blows towards -z), blade runs out along y,
            chord lies along x in the rotor plane at zero twist
  diffuser: axis is z (flow goes towards +z), sections revolved around it
"""
from __future__ import annotations

import io
import math
import struct
import zipfile

import cst
import rotor
from aero_data import STATIONS

RHO_AIR = 1.225          # kg/m3, sea level
NU_AIR = 1.5e-5          # m2/s

# name: (density kg/m3, Young's modulus GPa, strength MPa). Typical values only.
MATERIALS = {
    "Aluminium 6061-T6": (2700, 69, 276),
    "Steel S235": (7850, 210, 235),
    "Stainless steel 304": (8000, 193, 215),
    "Carbon fibre / epoxy": (1550, 70, 600),
    "Glass fibre / epoxy": (1900, 25, 300),
    "Birch plywood": (680, 12, 40),
    "Pine": (500, 9, 40),
    "Balsa": (160, 3.5, 12),
    "PLA (3D print)": (1240, 3.5, 50),
    "PETG (3D print)": (1270, 2.1, 50),
    "ABS (3D print)": (1040, 2.2, 40),
    "Nylon PA12": (1010, 1.7, 48),
}

DEFAULTS = {
    "wing": {"span": 0.75, "root_chord": 0.25, "tip_chord": 0.15, "sweep": 0.0, "dihedral": 3.0,
             "root_twist": 0.0, "tip_twist": -2.0, "speed": 15.0},
    "blade": {"hub": 0.10, "length": 0.90, "root_chord": 0.15, "tip_chord": 0.05, "root_twist": 20.0,
              "tip_twist": 2.0, "blades": 3, "wind": 8.0, "tsr": 6.0},
    "diffuser": {"diameter": 1.0, "chord": 0.30, "angle": 10.0},
}


# ---------------------------------------------------------------- section properties
def section_props(yu, yl):
    """Properties of a unit-chord section: area, perimeter, centroid height,
    second moment of area (solid) and of the outline (per unit wall thickness), max distance from centroid."""
    pts = cst.outline(yu, yl)
    n = len(pts)
    a = cx = cy = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        c = x0 * y1 - x1 * y0
        a += c
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    a /= 2
    if abs(a) < 1e-12:
        return {"area": 0, "perimeter": 0, "zc": 0, "i_solid": 1e-12, "i_wall": 1e-12, "zmax": 0}
    zc = cy / (6 * a)
    iy = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        c = x0 * y1 - x1 * y0
        iy += (y0 * y0 + y0 * y1 + y1 * y1) * c
    i_solid = abs(iy / 12) - abs(a) * zc * zc
    per, i_wall = 0.0, 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        ds = math.hypot(x1 - x0, y1 - y0)
        per += ds
        zm = (y0 + y1) / 2 - zc
        i_wall += zm * zm * ds
    zmax = max(abs(y - zc) for _, y in pts)
    return {"area": abs(a), "perimeter": per, "zc": zc, "i_solid": max(i_solid, 1e-12),
            "i_wall": max(i_wall, 1e-12), "zmax": zmax}


# ---------------------------------------------------------------- stations along the part
def _lerp(a, b, t):
    return a + (b - a) * t


def section_shapes(root, tip, n):
    """List of (yu, yl) for n stations, blending root to tip by their CST numbers."""
    if tip is None:
        return [(root["yu"], root["yl"])] * n
    out = []
    for i in range(n):
        t = i / (n - 1)
        k = cst.blend(root["k"], tip["k"], t)
        out.append(cst.heights(k))
    return out


def _place(yu, yl, chord, twist_deg, pivot=0.25):
    """Section points (x, z) scaled by chord and turned nose-up by twist about the pivot point."""
    c, s = math.cos(math.radians(twist_deg)), math.sin(math.radians(twist_deg))
    out = []
    for X, Y in cst.outline(yu, yl):
        dx, dz = (X - pivot) * chord, Y * chord
        out.append((pivot * chord + dx * c + dz * s, -dx * s + dz * c))
    return out


class Part:
    """A built part: its sections (lists of 3D points, all the same length) and its numbers."""

    def __init__(self, kind, sections, closed_ends=True, ring=False, info=None, table=None):
        self.curves = None
        self.kind, self.sections, self.closed_ends, self.ring = kind, sections, closed_ends, ring
        self.info = info or {}
        self.table = table or []          # rows describing each station, for the CSV export


def build_wing(p, root, tip, material, hollow_mm, polar=None, alpha=0.0, n=21, both_halves=True):
    half = p["span"]
    shapes = section_shapes(root, tip, n)
    secs, table, ys, chords, twists, props = [], [], [], [], [], []
    for i in range(n):
        t = i / (n - 1)
        y = half * t
        chord = _lerp(p["root_chord"], p["tip_chord"], t)
        twist = _lerp(p["root_twist"], p["tip_twist"], t)
        x0 = y * math.tan(math.radians(p["sweep"]))
        z0 = y * math.tan(math.radians(p["dihedral"]))
        pts = _place(*shapes[i], chord, twist)
        secs.append([(x0 + x, y, z0 + z) for x, z in pts])
        pr = section_props(*shapes[i])
        ys.append(y), chords.append(chord), twists.append(twist), props.append(pr)
        table.append((y, chord, twist, x0, z0))
    if both_halves:
        mirror = [[(x, -y, z) for x, y, z in s] for s in secs[::-1]]
        secs = mirror[:-1] + secs
    area_half = _trap(ys, chords)
    s_total = area_half * (2 if both_halves else 1)
    b = half * (2 if both_halves else 1)
    ar = b * b / s_total if s_total else 0
    rho, e_gpa, strength = MATERIALS[material]
    vol = _volume(ys, chords, props, hollow_mm) * (2 if both_halves else 1)
    mass = vol * rho
    info = {"Wing span": f"{b:.3f} m", "Wing area": f"{s_total:.4f} m²", "Aspect ratio": f"{ar:.2f}",
            "Mean chord": f"{s_total / b:.3f} m" if b else "–", "Volume": f"{vol * 1e6:.0f} cm³",
            "Mass": _kg(mass)}
    if polar is not None and s_total > 0:
        v = p["speed"]
        re = v * (s_total / b) / NU_AIR
        cl2d = sum(polar.at(alpha + tw)["cl"] * c for tw, c in zip(twists, chords)) / sum(chords)
        cl3d = cl2d * ar / (ar + 2)
        q = 0.5 * RHO_AIR * v * v
        lift = q * s_total * cl3d
        info.update({"Reynolds number": f"{re:,.0f}", "Wing lift coefficient": f"{cl3d:.3f}",
                     "Lift": f"{lift:.1f} N ({lift / 9.81:.2f} kg)", "Wing loading": f"{lift / s_total:.0f} N/m²"})
        half_lift = lift / (2 if both_halves else 1)
        moment = half_lift * 4 * half / (3 * math.pi)       # elliptical lift
        sf = _bending(moment, 0.0, chords[0], props[0], hollow_mm, strength)
        info["Root bending stress"] = sf[0]
        info["Safety factor"] = sf[1]
    return Part("wing", secs, info=info, table=[("span_m", "chord_m", "twist_deg", "x_le_m", "z_m")] + table)


def optimum_blade(p, cl_design, alpha_design, n=21):
    """Betz-optimum chord and twist for a wind turbine blade (no tip loss), per station."""
    r0, R = p["hub"], p["hub"] + p["length"]
    out = []
    for i in range(n):
        r = _lerp(r0, R, i / (n - 1))
        lam_r = p["tsr"] * r / R
        phi = 2 / 3 * math.atan(1 / max(lam_r, 1e-6))
        chord = 8 * math.pi * r * (1 - math.cos(phi)) / (p["blades"] * max(cl_design, 0.1))
        twist = math.degrees(phi) - alpha_design
        out.append((r, chord, twist))
    return out


def build_blade(p, root, tip, material, hollow_mm, polar=None, n=21, optimum=None, whole_rotor=False,
                aero_fn=None, curves=True):
    """aero_fn(t, re, alpha) -> (cl, cd) turns on the blade element power and thrust (see rotor.py);
    without it, power is a rough Cp 0.40 and thrust the Betz-limit value."""
    r0, length = p["hub"], p["length"]
    R = r0 + length
    shapes = section_shapes(root, tip, n)
    secs, table, rs, chords, twists, props = [], [], [], [], [], []
    for i in range(n):
        t = i / (n - 1)
        if optimum:
            r, chord, twist = optimum[i]
        else:
            r, chord, twist = _lerp(r0, R, t), _lerp(p["root_chord"], p["tip_chord"], t), _lerp(p["root_twist"], p["tip_twist"], t)
        pts = _place(*shapes[i], chord, twist)
        secs.append([(x - 0.25 * chord, r, z) for x, z in pts])
        rs.append(r), chords.append(chord), twists.append(twist), props.append(section_props(*shapes[i]))
        table.append((r, chord, twist))
    rho, e_gpa, strength = MATERIALS[material]
    vol = _volume(rs, chords, props, hollow_mm)
    mass = vol * rho
    B = int(p["blades"])
    v, tsr = p["wind"], p["tsr"]
    omega = tsr * v / R
    area = math.pi * R * R
    rpm = omega * 60 / (2 * math.pi)
    curve_data = None
    if aero_fn is not None:
        idx = list(range(0, n, 2)) + ([n - 1] if (n - 1) % 2 else [])
        stations = [(rs[i], chords[i], twists[i], i / (n - 1)) for i in idx]
        op = rotor.operating_point(stations, B, r0, R, omega, v, aero_fn)
        thrust, power, cp_now = op["thrust"], op["power"], op["cp"]
        moment = op["root_moment"]
        if curves:
            tsrs = [x / 2 for x in range(2, 29)]
            winds = [float(w) for w in range(1, 26)]
            cps = rotor.cp_curve(stations, B, r0, R, v, aero_fn, tsrs)
            pws = rotor.power_curve(stations, B, r0, R, omega, aero_fn, winds)
            curve_data = {"tsr": tsrs, "cp": cps, "wind": winds, "power": pws, "rpm": rpm,
                          "design_tsr": tsr, "design_wind": v}
    else:
        thrust = 0.5 * RHO_AIR * area * v * v * 8 / 9                  # at the Betz limit
        power = 0.5 * RHO_AIR * area * v ** 3 * 0.40
        cp_now = None
        moment = thrust / B * (2 / 3 * R - r0)
    r_cg = _trap(rs, [m * r for m, r in zip(_dm(rs, chords, props, hollow_mm), rs)]) / max(vol, 1e-12)
    f_cent = mass * omega * omega * r_cg
    stress_txt, sf_txt = _bending(moment, f_cent, chords[0], props[0], hollow_mm, strength)
    re_tip = math.hypot(v, omega * R) * chords[-1] / NU_AIR
    info = {"Rotor diameter": f"{2 * R:.3f} m", "Blade mass": _kg(mass), "All blades": _kg(mass * B),
            "Speed at this TSR": f"{rpm:.0f} rpm", "Tip speed": f"{omega * R:.1f} m/s"}
    if cp_now is not None:
        info["Power at this wind"] = f"{power:.0f} W"
        info["Power coefficient Cp"] = f"{cp_now:.3f}"
        info["Thrust"] = f"{thrust:.0f} N"
        if curve_data:
            i_best = max(range(len(curve_data["cp"])), key=lambda i: curve_data["cp"][i])
            info["Best Cp"] = f"{curve_data['cp'][i_best]:.3f} at TSR {curve_data['tsr'][i_best]:g}"
            i_pk = max(range(len(curve_data["power"])), key=lambda i: curve_data["power"][i])
            info[f"Peak power at {rpm:.0f} rpm"] = f"{curve_data['power'][i_pk]:.0f} W at {curve_data['wind'][i_pk]:g} m/s"
    else:
        info["Power at Cp 0.40"] = f"{power:.0f} W"
    info.update({"Reynolds number at tip": f"{re_tip:,.0f}", "Root stress (rough)": stress_txt,
                 "Safety factor": sf_txt})
    if whole_rotor:
        allsecs = []
        for k in range(B):
            a = 2 * math.pi * k / B
            c, s = math.cos(a), math.sin(a)
            allsecs.append([[(x * c - y * s, x * s + y * c, z) for x, y, z in sec] for sec in secs])
        part = Part("blade", secs, info=info, table=[("radius_m", "chord_m", "twist_deg")] + table)
        part.copies = allsecs
        part.curves = curve_data
        return part
    part = Part("blade", secs, info=info, table=[("radius_m", "chord_m", "twist_deg")] + table)
    part.curves = curve_data
    return part


def build_diffuser(p, root, material, hollow_mm, upper_out=False, segments=72):
    R, chord, ang = p["diameter"] / 2, p["chord"], math.radians(p["angle"])
    yu, yl = root["yu"], root["yl"]
    sign = 1 if upper_out else -1
    prof = []
    for X, Y in cst.outline(yu, yl):
        zc, rc = X * chord, sign * Y * chord
        prof.append((zc * math.cos(ang) - rc * math.sin(ang), R + zc * math.sin(ang) + rc * math.cos(ang)))
    secs = []
    for k in range(segments):
        phi = 2 * math.pi * k / segments
        c, s = math.cos(phi), math.sin(phi)
        secs.append([(r * c, r * s, z) for z, r in prof])
    pr = section_props(yu, yl)
    rho = MATERIALS[material][0]
    r_c = sum(r for _, r in prof) / len(prof)
    if hollow_mm > 0 and hollow_mm / 1000 < 0.5 * pr["zmax"] * chord:
        area = pr["perimeter"] * chord * hollow_mm / 1000
    else:
        area = pr["area"] * chord * chord
    vol = area * 2 * math.pi * r_c
    r_le, r_te = prof[len(prof) // 2][1], (prof[0][1] + prof[-1][1]) / 2
    r_min = min(r for _, r in prof)
    info = {"Inlet diameter": f"{2 * r_le:.3f} m", "Exit diameter": f"{2 * r_te:.3f} m",
            "Narrowest diameter": f"{2 * r_min:.3f} m", "Exit / narrowest area": f"{(r_te / r_min) ** 2:.2f}",
            "Length": f"{chord * math.cos(ang):.3f} m", "Volume": f"{vol * 1e6:.0f} cm³", "Mass": _kg(vol * rho)}
    table = [("z_m", "radius_m")] + [(z, r) for z, r in prof]
    return Part("diffuser", secs, closed_ends=False, ring=True, info=info, table=table)


# ---------------------------------------------------------------- helpers
def _trap(xs, ys):
    return sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2 for i in range(len(xs) - 1))


def _dm(xs, chords, props, hollow_mm):
    """Cross-section area at each station (m²)."""
    t = hollow_mm / 1000
    out = []
    for c, pr in zip(chords, props):
        if t > 0 and t < 0.5 * pr["zmax"] * c:
            out.append(pr["perimeter"] * c * t)
        else:
            out.append(pr["area"] * c * c)
    return out


def _volume(xs, chords, props, hollow_mm):
    return _trap(xs, _dm(xs, chords, props, hollow_mm))


def _bending(moment, axial, chord, pr, hollow_mm, strength_mpa):
    t = hollow_mm / 1000
    if t > 0 and t < 0.5 * pr["zmax"] * chord:
        inertia, area = pr["i_wall"] * chord ** 3 * t, pr["perimeter"] * chord * t
    else:
        inertia, area = pr["i_solid"] * chord ** 4, pr["area"] * chord * chord
    stress = moment * pr["zmax"] * chord / inertia + (axial / area if area else 0)
    mpa = stress / 1e6
    sf = strength_mpa / mpa if mpa > 0 else float("inf")
    return (f"{mpa:.2f} MPa" if mpa < 10 else f"{mpa:.1f} MPa"), ("–" if sf == float("inf") else f"{sf:.1f}")


def _kg(m):
    return f"{m * 1000:.0f} g" if m < 1 else f"{m:.2f} kg"


# ---------------------------------------------------------------- export
def _triangles(part):
    """Triangles (each three 3D points, metres) covering the whole surface."""
    groups = getattr(part, "copies", None) or [part.sections]
    tris = []
    for secs in groups:
        n_sec, n_pt = len(secs), len(secs[0])
        pairs = list(zip(secs, secs[1:]))
        if part.ring:
            pairs.append((secs[-1], secs[0]))
        for a, b in pairs:
            for j in range(n_pt):
                j2 = (j + 1) % n_pt
                tris.append((a[j], b[j], b[j2]))
                tris.append((a[j], b[j2], a[j2]))
        if part.closed_ends:
            m = n_pt // 2                     # leading-edge index; upper j and lower n-1-j share a station
            for sec, flip in ((secs[0], False), (secs[-1], True)):
                for j in range(m):
                    u0, u1 = sec[j], sec[j + 1]
                    l0, l1 = sec[n_pt - 1 - j], sec[n_pt - 2 - j]
                    t1, t2 = (u0, u1, l1), (u0, l1, l0)
                    if flip:
                        t1, t2 = t1[::-1], t2[::-1]
                    tris += [t1, t2]
    return tris


def to_stl(part, name="airfoil part") -> bytes:
    """Binary STL in millimetres."""
    tris = _triangles(part)
    out = io.BytesIO()
    out.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
    out.write(struct.pack("<I", len(tris)))
    for a, b, c in tris:
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        out.write(struct.pack("<12fH", nx / ln, ny / ln, nz / ln,
                              *(v * 1000 for v in a), *(v * 1000 for v in b), *(v * 1000 for v in c), 0))
    return out.getvalue()


def to_solidworks_zip(part, name="part") -> bytes:
    """One XYZ curve file per section, in millimetres, for SolidWorks 'Curve Through XYZ Points'
    (or any CAD that reads point lists), then loft through them."""
    buf = io.BytesIO()
    secs = part.sections
    step = max(1, len(secs) // 24) if part.ring else 1
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, sec in enumerate(secs[::step]):
            pts = sec + [sec[0]]            # closed curve
            z.writestr(f"{name}_section_{i + 1:02d}.sldcrv",
                       "\n".join(f"{x * 1000:.4f} {y * 1000:.4f} {zz * 1000:.4f}" for x, y, zz in pts) + "\n")
        z.writestr("README.txt",
                   "Each .sldcrv file is one closed section, X Y Z in millimetres.\n"
                   "SolidWorks: Insert > Curve > Curve Through XYZ Points > Browse, one file per curve,\n"
                   "then Insert > Boss/Base > Lofted, picking the curves in order.\n"
                   "Other CAD: the files are plain text with three columns.\n")
    return buf.getvalue()


def to_csv(part) -> bytes:
    rows = [",".join(str(v) if isinstance(v, str) else f"{v:.6f}" for v in row) for row in part.table]
    rows.append("")
    rows += [f"{k},{v}" for k, v in part.info.items()]
    return ("\n".join(rows) + "\n").encode("utf-8")
