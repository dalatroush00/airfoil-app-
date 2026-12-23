"""Airfoil Finder: type an airfoil's name and it appears right away.

    python main.py            desktop window
    python main.py --web      opens in your browser instead
    python main.py --phone    serve to a phone on the same Wi-Fi

The same code builds for Android / iOS with `flet build` (see README.md).

What it shows for each airfoil:
  * the shape, original points or the same 201 fixed points for every airfoil,
  * tilted to any angle of attack,
  * lift, drag and moment curves from NeuralFoil at 7 Reynolds numbers,
    with the stall angle, best lift-to-drag, minimum drag and maximum drag marked,
  * morphing: blend two airfoils, or drag points by hand, with lift and drag worked out live,
  * a flap with any hinge position and angle, pressure along the surface, and a second airfoil to compare,
  * a Build tab for wings, blades and diffusers, with a blade element power curve for wind turbine blades.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import flet as ft
import flet.canvas as cv

import builder
import cst
import designer
import flow_view
import nf_lite
import rotor
from aero_data import STATIONS, AeroData, Polar
from airfoil_db import Airfoil, AirfoilDB

MAX_LISTED = 30        # how many matches to list under the drawing
MAX_WIDTH = 900        # content is centred and never wider than this
PAGE_PAD = 16
CARD_PAD = 12
EXAMPLES = ["NACA 2412", "E387", "Clark Y", "S1223", "NACA 0012"]
ALPHA_MIN, ALPHA_MAX = -10.0, 25.0
DEFAULT_RE = 2         # 250,000

LINE = ft.Colors.BLUE_400
FILL = ft.Colors.with_opacity(0.22, ft.Colors.BLUE_400)
CHORD = ft.Colors.with_opacity(0.6, ft.Colors.GREY_500)
CAMBER = ft.Colors.ORANGE_400
POINT = ft.Colors.RED_400
GHOST = ft.Colors.with_opacity(0.55, ft.Colors.GREY_500)
AIR = ft.Colors.with_opacity(0.5, ft.Colors.LIGHT_BLUE_300)
GRID = ft.Colors.with_opacity(0.14, ft.Colors.ON_SURFACE)
AXIS_TEXT = ft.Colors.with_opacity(0.7, ft.Colors.ON_SURFACE)
STALL = ft.Colors.RED_400
BEST = ft.Colors.GREEN_500
MIN_CD = ft.Colors.PURPLE_300
NOW = ft.Colors.AMBER_600
COMPARE = ft.Colors.TEAL_400
LOWER = ft.Colors.ORANGE_400

SHAPE_P0 = {"thickness": 1.0, "camber": 1.0, "camber_shift": 0.0, "nose": 1.0, "tail": 0.0}
UNITS = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254}   # metres per unit
DEFAULT_CHORD = 0.25   # m, the same as the Build tab's wing root chord
METRICS = [("cl_max", "Max lift", ".2f", ""), ("stall_alpha", "Stall angle", ".1f", "°"),
           ("best_ld", "Best lift-to-drag", ".0f", ""), ("min_cd", "Lowest drag", ".4f", ""),
           ("thickness", "Thickness", ".1f", "%")]
TAB_NAMES = ["project", "matches", "shape", "data", "charts", "flow", "morph", "build"]
CHARTS = [("cl", "Lift vs angle"), ("cd", "Drag vs angle"), ("ld", "Lift-to-drag vs angle"),
          ("cm", "Moment vs angle"), ("polar", "Lift vs drag"), ("cd90", "Drag 0° to 90° (rough)"),
          ("cp", "Pressure along the surface")]
SORTS = [("name", "Best name match"), ("cl_max", "Highest max lift"), ("best_ld", "Best lift-to-drag"),
         ("min_cd", "Lowest drag"), ("stall_alpha", "Latest stall")]

db = AirfoilDB()
aero = AeroData()
ALL_TABS = os.environ.get("AIRFOIL_ALL_TABS") == "1"     # tests: draw every tab on each refresh


def wind_tunnel_note() -> str:
    """One sentence on how the stall angle compared with wind tunnel tests (see docs/wind_tunnel_check.md)."""
    from aero_data import _find
    try:
        w = json.loads(_find("wind_tunnel_check.json").read_text(encoding="utf-8"))
        f = w["families"]
        four = [v for k, v in f.items() if k.startswith("NACA 4-digit")]
        five = [v for k, v in f.items() if k.startswith("NACA 5-digit")]
        s4 = sum(v["stall_mean"] * v["n"] for v in four) / sum(v["n"] for v in four)
        c4 = sum(v["clmax_mean"] * v["n"] for v in four) / sum(v["n"] for v in four)
        s5 = five[0]["stall_mean"]
        return (f"Checked against wind tunnel tests of {w['n']} NACA airfoils at a Reynolds number of "
                f"{w['re'] / 1e6:g} million: on NACA 4-digit sections the stall angle came out about {s4:.0f}° late "
                f"and max lift about {c4:.1f} high, while on 230xx sections it was within about {abs(s5) + 0.5:.0f}°. "
                "Treat the stall angle as an upper limit, above all for thin airfoils with a sharp nose. ")
    except Exception:
        return "Max lift and stall angle tend to read a little high. "


TUNNEL_NOTE = wind_tunnel_note()


def len_text(metres: float, unit: str, digits: int = 4) -> str:
    """A length in the chosen unit, with about `digits` significant figures and no trailing zeros."""
    v = metres / UNITS[unit]
    if v == 0:
        return "0"
    dec = min(4, max(0, digits - 1 - int(math.floor(math.log10(abs(v))))))
    txt = f"{v:.{dec}f}"
    if "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return txt


def scaled_dat(name: str, points, chord_m: float, unit: str) -> str:
    """The outline as .dat text at real size: x from 0 at the nose to the chord length at the tail."""
    f = chord_m / UNITS[unit]
    return "\n".join([f"{name} (chord {len_text(chord_m, unit)} {unit}, coordinates in {unit})"] +
                     [f"  {x * f:.6f}  {y * f:.6f}" for x, y in points]) + "\n"


# ---------------------------------------------------------------- shapes on screen
class Subject:
    """Whatever is on screen: a stored airfoil, a blend, an edited shape or a saved one."""

    def __init__(self, name, description, points, yu=None, yl=None, k=None, airfoil=None, n_points_label=None):
        self.name, self.description, self.pts = name, description, points
        self.yu, self.yl, self.k, self.airfoil = yu, yl, k, airfoil
        self.n_points_label = n_points_label or str(len(points))
        self.flap = None          # {"d_alpha", "chord_ratio", "hinge", "deflection"} for a flapped shape

    @property
    def is_stored(self) -> bool:
        return self.airfoil is not None

    def camber_line(self):
        if self.yu is not None:
            return [(x, (u + l) / 2) for x, u, l in zip(STATIONS, self.yu, self.yl)]
        return self.airfoil.camber_line(60)

    def thickness_span(self):
        if self.yu is not None:
            i = max(range(len(self.yu)), key=lambda j: self.yu[j] - self.yl[j])
            return STATIONS[i], self.yl[i], self.yu[i]
        return self.airfoil.thickness_span()

    def geometry(self):
        """(max thickness %, at %, max camber %, at %)."""
        if self.yu is not None:
            return cst.thickness_camber(self.yu, self.yl)
        a = self.airfoil
        return a.thickness, a.thickness_x, a.camber, a.camber_x

    def to_dat(self) -> str:
        return "\n".join([self.name] + [f"  {x:.6f}  {y:.6f}" for x, y in self.pts]) + "\n"


def stored_subject(a: Airfoil, fixed: bool) -> Subject:
    if fixed and aero.has(a.id):
        yu, yl, k = aero.shape(a.id)
        return Subject(a.name, a.description, cst.outline(yu, yl), yu, yl, k, a,
                       f"201 fixed (from {a.n_points})")
    return Subject(a.name, a.description, a.points(), airfoil=a)


def shape_subject(name: str, yu, yl, k, description="") -> Subject:
    return Subject(name, description, cst.outline(yu, yl), yu, yl, k, None, "201 fixed")


# ---------------------------------------------------------------- drawing
def _path(points, paint) -> cv.Path:
    els = [cv.Path.MoveTo(x=points[0][0], y=points[0][1])]
    els += [cv.Path.LineTo(x=x, y=y) for x, y in points[1:]]
    return cv.Path(elements=els, paint=paint)


def _multi(lines, paint) -> cv.Path:
    """Several separate polylines drawn as one path (one control instead of many)."""
    els = []
    for pts in lines:
        if len(pts) < 2:
            continue
        els.append(cv.Path.MoveTo(x=pts[0][0], y=pts[0][1]))
        els += [cv.Path.LineTo(x=x, y=y) for x, y in pts[1:]]
    return cv.Path(elements=els, paint=paint)


def _stroke(color, width=1.0, dash=None) -> ft.Paint:
    return ft.Paint(color=color, stroke_width=width, style=ft.PaintingStyle.STROKE,
                    stroke_dash_pattern=dash)


def _text(x, y, value, color=AXIS_TEXT, size=10, bold=False) -> cv.Text:
    return cv.Text(x=x, y=y, value=value,
                   style=ft.TextStyle(size=size, color=color,
                                      weight=ft.FontWeight.W_600 if bold else ft.FontWeight.NORMAL))


def rotate(points, alpha):
    """Tilt nose-up by alpha degrees about the quarter-chord point."""
    if not alpha:
        return list(points)
    c, s = math.cos(math.radians(alpha)), math.sin(math.radians(alpha))
    return [(0.25 + (x - 0.25) * c + y * s, -(x - 0.25) * s + y * c) for x, y in points]


def build_drawing(subject: Subject, width: float, alpha: float, show_points: bool, show_details: bool,
                  ghosts=(), big_points=False, max_h=190.0, compare_pts=None, size=None):
    """Return (canvas shapes, canvas height, transform) for the shape, drawn with true proportions.
    size: {"chord": metres, "unit": "mm"} labels the real chord and thickness on the drawing."""
    pad, air_w = 18, 34
    dim_h = 24 if size and not alpha else 0   # room under the shape for the chord dimension line
    main_pts = rotate(subject.pts, alpha)
    ghost_pts = [rotate(g, alpha) for g in ghosts]
    cmp_pts = rotate(compare_pts, alpha) if compare_pts else []
    every = main_pts + [p for g in ghost_pts for p in g] + cmp_pts + rotate([(0, 0), (1, 0)], alpha)
    xs, ys = [p[0] for p in every], [p[1] for p in every]
    x_lo, x_hi, y_lo, y_hi = min(xs), max(xs), min(ys), max(ys)
    span = max(y_hi - y_lo, 1e-6)
    scale = (width - 2 * pad - air_w) / max(x_hi - x_lo, 1e-6)
    if span * scale > max_h - 2 * pad:
        scale = (max_h - 2 * pad) / span
    height = max(110.0, span * scale + 2 * pad)
    x0 = pad + air_w + ((width - 2 * pad - air_w) - (x_hi - x_lo) * scale) / 2 - x_lo * scale
    y_mid, y_c = height / 2, (y_hi + y_lo) / 2
    height += dim_h

    def px(x):
        return x0 + x * scale

    def py(y):
        return y_mid - (y - y_c) * scale

    tf = {"x0": x0, "scale": scale, "y_mid": y_mid, "y_c": y_c, "alpha": alpha}
    shapes: list = []
    # oncoming air
    arrows = []
    for k in (-1, 0, 1):
        yy = y_mid + k * min(28, height / 4)
        xa, xb = pad, pad + air_w - 8
        arrows += [[(xa, yy), (xb, yy)], [(xb - 5, yy - 4), (xb, yy), (xb - 5, yy + 4)]]
    shapes.append(_multi(arrows, _stroke(AIR, 1.5)))
    chord = rotate([(0, 0), (1, 0)], alpha)
    shapes.append(cv.Line(x1=px(chord[0][0]), y1=py(chord[0][1]), x2=px(chord[1][0]), y2=py(chord[1][1]),
                          paint=_stroke(CHORD, 1, [6, 5])))
    for g in ghost_pts:
        sg = [(px(x), py(y)) for x, y in g]
        shapes.append(_path(sg + [sg[0]], _stroke(GHOST, 1.2, [5, 4])))
    if cmp_pts:
        sc_ = [(px(x), py(y)) for x, y in cmp_pts]
        shapes.append(_path(sc_ + [sc_[0]], _stroke(COMPARE, 1.6, [6, 3])))
    screen = [(px(x), py(y)) for x, y in main_pts]
    shapes += [_path(screen + [screen[0]], ft.Paint(color=FILL, style=ft.PaintingStyle.FILL)),
               _path(screen + [screen[0]], _stroke(LINE, 2))]
    if show_details:
        mean_line = [(px(x), py(y)) for x, y in rotate(subject.camber_line(), alpha)]
        shapes.append(_path(mean_line, _stroke(CAMBER, 1.5, [4, 3])))
        x, y_low, y_up = subject.thickness_span()
        (xa, ya), (xb, yb) = rotate([(x, y_up), (x, y_low)], alpha)
        shapes.append(cv.Line(x1=px(xa), y1=py(ya), x2=px(xb), y2=py(yb), paint=_stroke(CAMBER, 2)))
    if show_points or big_points:
        r = 4.0 if big_points else 2.2
        shapes.append(cv.Points(points=[ft.Offset(sx, sy) for sx, sy in screen], point_mode=cv.PointMode.POINTS,
                                paint=ft.Paint(color=POINT, stroke_width=2 * r, stroke_cap=ft.StrokeCap.ROUND)))
    if size:
        chord_m, unit = size["chord"], size["unit"]
        t_pct = subject.geometry()[0]
        c_txt = f"{len_text(chord_m, unit)} {unit}"
        t_txt = f"{len_text(chord_m * t_pct / 100, unit, 3)} {unit}"
        if not alpha:
            # chord dimension line under the shape, with end ticks and the length in the middle
            yd = y_mid + (y_c - y_lo) * scale + 10
            xa, xb = px(0.0), px(1.0)
            shapes.append(_multi([[(xa, yd), (xb, yd)], [(xa, yd - 4), (xa, yd + 4)], [(xb, yd - 4), (xb, yd + 4)]],
                                 _stroke(AXIS_TEXT, 1)))
            label = f"chord {c_txt}"
            shapes.append(_text((xa + xb) / 2 - len(label) * 2.9, yd + 2, label, AXIS_TEXT, 10))
            x_t, y_low, y_up = subject.thickness_span()
            t_lbl = f"thickness {t_txt}"
            shapes.append(_text(px(x_t) - len(t_lbl) * 2.9, max(1.0, py(y_up) - 14), t_lbl, CAMBER, 10, True))
        else:
            shapes.append(_text(pad, 4, f"chord {c_txt} · thickness {t_txt}", AXIS_TEXT, 10))
    if alpha:
        shapes.append(_text(width - 70, 6, f"{alpha:+.1f}°", LINE, 12, True))
    return shapes, height, tf


# ---------------------------------------------------------------- charts
def nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + step * 0.5:
        ticks.append(round(v, 10))
        v += step
    return ticks, step


def _fmt(v, step):
    if step >= 1:
        return f"{v:.0f}"
    d = max(0, -int(math.floor(math.log10(step))))
    return f"{v:.{d}f}"


def build_chart(kind: str, polar: Polar | None, width: float, alpha: float, kv: dict | None,
                compare: Polar | None = None, compare_label: str = "", compare_color=GHOST):
    """Return (shapes, height) for one chart."""
    height = 230.0
    left, right, top, bottom = 46, 12, 12, 30
    W, H = width - left - right, height - top - bottom
    shapes: list = []
    if polar is None:
        shapes.append(_text(left, height / 2 - 8, "No lift and drag data for this shape.", AXIS_TEXT, 12))
        return shapes, height

    def series(p: Polar):
        if kind == "cd90":
            if not p.alphas90:
                return None
            return list(p.alphas90), list(p.cd90), [1.0] * len(p.alphas90)
        a = list(p.alphas)
        if kind == "cl":
            return a, list(p.cl), list(p.conf)
        if kind == "cd":
            return a, list(p.cd), list(p.conf)
        if kind == "cm":
            return a, list(p.cm), list(p.conf)
        if kind == "ld":
            return a, [l / d if d > 0 else 0 for l, d in zip(p.cl, p.cd)], list(p.conf)
        if kind == "polar":
            return list(p.cd), list(p.cl), list(p.conf)
        return None

    main = series(polar)
    if main is None:
        shapes.append(_text(left, height / 2 - 8, "The 0° to 90° curve is only stored for database airfoils.",
                            AXIS_TEXT, 12))
        return shapes, height
    comp = series(compare) if compare is not None else None
    xs = main[0] + (comp[0] if comp else [])
    ys = main[1] + (comp[1] if comp else [])
    if kind in ("cd", "polar"):
        # leave out the unsure post-stall drag so the useful range fills the chart
        good = [v for v, c in zip(main[1] if kind == "cd" else main[0], main[2]) if c >= polar.conf_ok]
        top_v = max(good) * 1.15 if good else max(main[1] if kind == "cd" else main[0])
        if kind == "cd":
            ys = [0, top_v]
        else:
            xs = [0, top_v]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    if kind == "cd90":
        y_lo = 0
    xt, xstep = nice_ticks(x_lo, x_hi, 6)
    yt, ystep = nice_ticks(y_lo, y_hi, 5)
    x_lo, x_hi, y_lo, y_hi = xt[0], xt[-1], yt[0], yt[-1]

    def px(x):
        return left + (x - x_lo) / (x_hi - x_lo) * W

    def py(y):
        return top + H - (y - y_lo) / (y_hi - y_lo) * H

    shapes.append(_multi([[(px(v), top), (px(v), top + H)] for v in xt] +
                         [[(left, py(v)), (left + W, py(v))] for v in yt], _stroke(GRID)))
    for v in xt:
        shapes.append(_text(px(v) - 10, top + H + 4, _fmt(v, xstep)))
    for v in yt:
        shapes.append(_text(2, py(v) - 7, _fmt(v, ystep)))
    if y_lo < 0 < y_hi:
        shapes.append(cv.Line(x1=left, y1=py(0), x2=left + W, y2=py(0), paint=_stroke(AXIS_TEXT, 1)))
    xlabel = {"polar": "drag coefficient CD"}.get(kind, "angle of attack, degrees")
    ylabel = {"cl": "CL", "cd": "CD", "ld": "L/D", "cm": "CM", "polar": "CL", "cd90": "CD"}[kind]
    shapes.append(_text(left + W - 150, top + H + 16, xlabel))
    shapes.append(_text(left + 4, top - 2, ylabel, AXIS_TEXT, 10, True))

    def inside(x, y):
        return x_lo <= x <= x_hi and y_lo <= y <= y_hi

    def draw_series(s, color, width_, faded_ok):
        x_, y_, c_ = s
        runs = {True: [], False: []}
        cur, cur_sure = None, None
        for i in range(len(x_) - 1):
            if not (inside(x_[i], y_[i]) and inside(x_[i + 1], y_[i + 1])):
                cur = None
                continue
            sure = c_[i] >= faded_ok and c_[i + 1] >= faded_ok
            a_, b_ = (px(x_[i]), py(y_[i])), (px(x_[i + 1]), py(y_[i + 1]))
            if cur is None or sure != cur_sure:
                cur, cur_sure = [a_, b_], sure
                runs[sure].append(cur)
            else:
                cur.append(b_)
        if runs[True]:
            shapes.append(_multi(runs[True], _stroke(color, width_)))
        if runs[False]:
            shapes.append(_multi(runs[False], _stroke(ft.Colors.with_opacity(0.35, color), width_, [3, 3])))

    if comp:
        draw_series(comp, compare_color, 1.5, compare.conf_ok)
    draw_series(main, LINE, 2.2, polar.conf_ok if kind != "cd90" else 0)

    def mark(x, y, color, label, dx=6, dy=-14):
        if x is None or y is None or not inside(x, y):
            return
        shapes.append(cv.Circle(x=px(x), y=py(y), radius=4.5, paint=ft.Paint(color=color, style=ft.PaintingStyle.FILL)))
        lx = px(x) + dx
        if lx > left + W - 90:
            lx = px(x) - 96
        shapes.append(_text(max(left, lx), py(y) + dy, label, color, 10, True))

    if kv:
        if kind == "cl":
            if kv.get("stall_alpha") is not None:
                mark(kv["stall_alpha"], kv["cl_max"], STALL, f"stall {kv['stall_alpha']}°")
            if kv.get("zero_lift_alpha") is not None:
                mark(kv["zero_lift_alpha"], 0, MIN_CD, f"zero lift {kv['zero_lift_alpha']:.1f}°", 6, 4)
        elif kind == "ld" and kv.get("best_ld_alpha") is not None:
            mark(kv["best_ld_alpha"], kv["best_ld"], BEST, f"best {kv['best_ld']:.0f} at {kv['best_ld_alpha']}°")
        elif kind == "cd" and kv.get("min_cd_alpha") is not None:
            mark(kv["min_cd_alpha"], kv["min_cd"], MIN_CD, f"min {kv['min_cd']:.4f} at {kv['min_cd_alpha']}°", 6, 4)
        elif kind == "polar" and kv.get("best_ld_alpha") is not None:
            v = polar.at(kv["best_ld_alpha"])
            mark(v["cd"], v["cl"], BEST, f"best L/D at {kv['best_ld_alpha']}°")
            if kv.get("stall_alpha") is not None:
                v = polar.at(kv["stall_alpha"])
                mark(v["cd"], v["cl"], STALL, "stall")
        elif kind == "cd90" and kv.get("max_cd_alpha_0_90") is not None:
            mark(kv["max_cd_alpha_0_90"], kv["max_cd_0_90"], STALL,
                 f"max {kv['max_cd_0_90']:.2f} at {kv['max_cd_alpha_0_90']:.0f}°", -100, 4)
    # where the slider is now
    now = polar.at(alpha)
    if kind == "polar":
        if inside(now["cd"], now["cl"]):
            shapes.append(cv.Circle(x=px(now["cd"]), y=py(now["cl"]), radius=5, paint=_stroke(NOW, 2.5)))
    elif x_lo <= alpha <= x_hi:
        shapes.append(cv.Line(x1=px(alpha), y1=top, x2=px(alpha), y2=top + H, paint=_stroke(NOW, 1, [4, 4])))
        yv = {"cl": now["cl"], "cd": now["cd"], "cm": now["cm"], "cd90": now["cd"],
              "ld": now["cl"] / now["cd"] if now["cd"] else 0}.get(kind)
        if yv is not None and inside(alpha, yv):
            shapes.append(cv.Circle(x=px(alpha), y=py(yv), radius=5, paint=_stroke(NOW, 2.5)))
    if comp and compare_label:
        shapes.append(_text(left + 6, top + H - 14, compare_label, compare_color, 10))
    return shapes, height


def build_xy_chart(series, width: float, xlabel: str, ylabel: str, vline=None, marks=(), legend=(),
                   y_from_zero=False, height=230.0, empty="No data."):
    """A plain line chart. series: dicts with xs, ys, color and optional width, dash.
    marks: (x, y, color, label). legend: (text, color). Returns (shapes, height)."""
    left, right, top, bottom = 46, 12, 12, 30
    W, H = width - left - right, height - top - bottom
    shapes: list = []
    xs = [x for s in series for x in s["xs"]]
    ys = [y for s in series for y in s["ys"]]
    if not xs:
        shapes.append(_text(left, height / 2 - 8, empty, AXIS_TEXT, 12))
        return shapes, height
    y_lo, y_hi = min(ys), max(ys)
    if y_from_zero:
        y_lo = min(0.0, y_lo)
    if y_hi - y_lo < 1e-9:
        y_hi = y_lo + 1
    xt, xstep = nice_ticks(min(xs), max(xs), 6)
    yt, ystep = nice_ticks(y_lo, y_hi, 5)
    x_lo, x_hi, y_lo, y_hi = xt[0], xt[-1], yt[0], yt[-1]

    def px(x):
        return left + (x - x_lo) / (x_hi - x_lo) * W

    def py(y):
        return top + H - (y - y_lo) / (y_hi - y_lo) * H

    shapes.append(_multi([[(px(v), top), (px(v), top + H)] for v in xt] +
                         [[(left, py(v)), (left + W, py(v))] for v in yt], _stroke(GRID)))
    for v in xt:
        shapes.append(_text(px(v) - 10, top + H + 4, _fmt(v, xstep)))
    for v in yt:
        shapes.append(_text(2, py(v) - 7, _fmt(v, ystep)))
    if y_lo < 0 < y_hi:
        shapes.append(cv.Line(x1=left, y1=py(0), x2=left + W, y2=py(0), paint=_stroke(AXIS_TEXT, 1)))
    shapes.append(_text(left + W - 7 * len(xlabel) - 4, top + H + 16, xlabel))
    shapes.append(_text(left + 4, top - 2, ylabel, AXIS_TEXT, 10, True))
    for s in series:
        pts = [(px(x), py(y)) for x, y in zip(s["xs"], s["ys"]) if y_lo <= y <= y_hi]
        if len(pts) > 1:
            shapes.append(_path(pts, _stroke(s["color"], s.get("width", 2.0), s.get("dash"))))
    if vline is not None and x_lo <= vline <= x_hi:
        shapes.append(cv.Line(x1=px(vline), y1=top, x2=px(vline), y2=top + H, paint=_stroke(NOW, 1, [4, 4])))
    for x, y, color, label in marks:
        if x is None or y is None or not (x_lo <= x <= x_hi and y_lo <= y <= y_hi):
            continue
        shapes.append(cv.Circle(x=px(x), y=py(y), radius=4.5, paint=ft.Paint(color=color, style=ft.PaintingStyle.FILL)))
        lx = px(x) + 6
        if lx > left + W - 110:
            lx = px(x) - 116
        shapes.append(_text(max(left, lx), py(y) - 16, label, color, 10, True))
    for i, (text, color) in enumerate(legend):
        shapes.append(_text(left + 8, top + 4 + 14 * i, text, color, 10, True))
    return shapes, height


# ---------------------------------------------------------------- saved shapes
def storage_file() -> Path:
    base = os.getenv("FLET_APP_STORAGE_DATA") or str(Path.home() / ".airfoil_finder")
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p / "saved_airfoils.json"


def load_saved() -> list[dict]:
    try:
        return json.loads(storage_file().read_text(encoding="utf-8"))
    except Exception:
        return []


def write_saved(items: list[dict]) -> None:
    storage_file().write_text(json.dumps(items), encoding="utf-8")


# ---------------------------------------------------------------- similar airfoils
_feature_cache: dict = {}
_similar_cache: dict = {}


def similar_airfoils(a: Airfoil, re_index: int, n: int = 10) -> list[Airfoil]:
    """Closest airfoils by performance at this Reynolds number (max lift, stall angle, best L/D,
    minimum drag and thickness, each scaled by how much it varies across all airfoils)."""
    if re_index not in _feature_cache:
        rows = []
        for af in db.airfoils:
            if not aero.has(af.id):
                continue
            s = aero.summary(af.id, re_index)
            if not s or None in (s["cl_max"], s["stall_alpha"], s["best_ld"], s["min_cd"]) or s["min_cd"] <= 0:
                continue
            rows.append((af, [s["cl_max"], s["stall_alpha"], s["best_ld"], math.log(s["min_cd"]), af.thickness]))
        cols = list(zip(*[r[1] for r in rows]))
        mean = [sum(c) / len(c) for c in cols]
        std = [max(1e-9, (sum((v - m) ** 2 for v in c) / len(c)) ** 0.5) for c, m in zip(cols, mean)]
        _feature_cache[re_index] = [(af, [(v - m) / s for v, m, s in zip(f, mean, std)]) for af, f in rows]
    ck = (a.id, re_index, n)
    if ck in _similar_cache:
        return _similar_cache[ck]
    table = _feature_cache[re_index]
    me = next((f for af, f in table if af is a), None)
    if me is None:
        return []
    ranked = sorted(((sum((p - q) ** 2 for p, q in zip(me, f)), af.id_key, i) for i, (af, f) in enumerate(table)
                     if af is not a))
    out = [table[r[2]][0] for r in ranked[:n]]
    _similar_cache[ck] = out
    return out


# ---------------------------------------------------------------- the page
def stat(label: str, value: str, tone=None) -> ft.Container:
    return ft.Container(
        content=ft.Column(
            [ft.Text(label, size=11, color=ft.Colors.ON_SURFACE_VARIANT),
             ft.Text(value, size=15, weight=ft.FontWeight.W_600, color=tone)],
            spacing=2, tight=True,
        ),
        padding=ft.Padding.symmetric(horizontal=12, vertical=8),
        border_radius=10,
        bgcolor=ft.Colors.with_opacity(0.07, ft.Colors.ON_SURFACE),
    )


CARD_BG = ft.Colors.with_opacity(0.05, ft.Colors.ON_SURFACE)
MUTED = ft.Colors.ON_SURFACE_VARIANT


def card(controls, spacing=8) -> ft.Container:
    """A soft rounded box that groups related controls."""
    return ft.Container(content=ft.Column(controls, spacing=spacing), bgcolor=CARD_BG, border_radius=14,
                        padding=CARD_PAD)


def panel(title, icon, controls, expanded=False, subtitle=None) -> ft.ExpansionTile:
    """A card with a title row that opens and closes, so long tabs stay short."""
    shape = ft.RoundedRectangleBorder(radius=14)
    return ft.ExpansionTile(
        title=ft.Text(title, size=14, weight=ft.FontWeight.W_600),
        subtitle=ft.Text(subtitle, size=11, color=MUTED) if subtitle else None,
        leading=ft.Icon(icon, color=LINE, size=20),
        expanded=expanded, dense=True, shape=shape, collapsed_shape=shape,
        bgcolor=CARD_BG, collapsed_bgcolor=CARD_BG,
        tile_padding=ft.Padding.symmetric(horizontal=12),
        controls_padding=ft.Padding.only(left=CARD_PAD, right=CARD_PAD, bottom=CARD_PAD),
        expanded_cross_axis_alignment=ft.CrossAxisAlignment.START,
        controls=[ft.Column(controls, spacing=8)],
    )


def hint(text) -> ft.Text:
    return ft.Text(text, size=12, color=MUTED)


class StatRow:
    """A wrapping row of stat boxes that are updated in place (fewer new controls means less work per redraw)."""

    def __init__(self):
        self.row = ft.Row(wrap=True, spacing=8, run_spacing=8)
        self.keys = []

    def set(self, items):
        """items: (label, value) or (label, value, colour)."""
        items = [(i[0], i[1], i[2] if len(i) > 2 else None) for i in items]
        keys = [(l, c) for l, _, c in items]
        if keys != self.keys:
            self.row.controls = [stat(l, v, c) for l, v, c in items]
            self.keys = keys
            return
        for box, (_, v, _) in zip(self.row.controls, items):
            box.content.controls[1].value = v


def camber_text(c: float, cx: float) -> str:
    if abs(c) < 0.05:
        return "none (symmetric)"
    return f"{c:.1f}% at {cx:.0f}%"


def _num(v, fmt, suffix=""):
    return "–" if v is None else f"{v:{fmt}}{suffix}"


def main(page: ft.Page):
    page.title = "Airfoil Finder"
    page.theme_mode = ft.ThemeMode.SYSTEM
    page.theme = ft.Theme(color_scheme_seed=ft.Colors.BLUE, visual_density=ft.VisualDensity.COMPACT)
    page.dark_theme = ft.Theme(color_scheme_seed=ft.Colors.BLUE, visual_density=ft.VisualDensity.COMPACT)
    page.padding = PAGE_PAD

    state: dict = {
        "airfoil": None, "matches": [], "points": False, "details": False, "fixed": False,
        "alpha": 0.0, "re": DEFAULT_RE, "chart": "cl", "sort": "name",
        "b": None, "t": 0.0, "cst_blend": True, "edit": False, "edited": None, "edited_name": "",
        "saved": None, "drag": None, "subject": None, "polar": None, "kv": None, "polar_for": None, "tf": None,
        "cmp": None, "flap_on": False, "hinge": 0.75, "flap": 10.0,
        "shape_p": dict(SHAPE_P0), "history": [], "slider_drag": False, "sweep_metric": "cl_max", "tab": "project",
        "chord": DEFAULT_CHORD, "unit": "mm", "show_size": True, "size_set": False, "thick_typing": False,
    }
    polar_cache: dict = {}

    def content_width() -> float:
        return max(260.0, min((page.width or 420) - 2 * PAGE_PAD, MAX_WIDTH))

    def inner_width() -> float:
        return content_width() - 2 * CARD_PAD - 2

    # ---- working out what is on screen ------------------------------------
    def morph_shape():
        """(name, yu, yl, k) of the blend, edited or saved shape; None for a plain stored airfoil."""
        a, b, t = state["airfoil"], state["b"], state["t"]
        if state["edited"] is not None:
            yu, yl = state["edited"]
            return (state["edited_name"], yu, yl, None)
        if state["saved"] is not None:
            s = state["saved"]
            return (s["name"], s["yu"], s["yl"], s["k"])
        if a is None or b is None or t <= 0 or not aero.has(a.id) or not aero.has(b.id):
            return None
        ua, la, ka = aero.shape(a.id)
        ub, lb, kb = aero.shape(b.id)
        if state["cst_blend"]:
            k = cst.blend(ka, kb, t)
            yu, yl = cst.heights(k)
        else:
            yu, yl, k = cst.blend(ua, ub, t), cst.blend(la, lb, t), None
        return (f"{a.name} → {b.name} {t:.0%}", yu, yl, k)

    def base_subject() -> Subject | None:
        a = state["airfoil"]
        m = morph_shape()
        if m is not None:
            name, yu, yl, k = m
            desc = "Edited by hand" if state["edited"] is not None else (
                "Saved shape" if state["saved"] is not None else
                ("Blend of the 18 shape numbers" if state["cst_blend"] else "Blend of the 201 points"))
            return shape_subject(name, yu, yl, k, desc)
        if a is None:
            return None
        return stored_subject(a, state["fixed"] or state["edit"])

    def shape_of(subject: Subject):
        """(yu, yl, k) at the fixed stations, or None when the shape has no fixed points."""
        if subject.yu is not None:
            if subject.k is None:
                subject.k = cst.fit(subject.yu, subject.yl)
            return subject.yu, subject.yl, subject.k
        if subject.airfoil is not None and aero.has(subject.airfoil.id):
            return aero.shape(subject.airfoil.id)
        return None

    def current_subject() -> Subject | None:
        s = base_subject()
        sp = state["shape_p"]
        if s is not None and sp != SHAPE_P0:
            shp = shape_of(s)
            if shp is not None:
                yu, yl = cst.reshape(shp[0], shp[1], **sp)
                s = shape_subject(f"{s.name} (reshaped)", yu, yl, None, "Changed with the shape sliders")
        if s is None or not state["flap_on"] or state["edit"] or not state["flap"]:
            return s
        shp = shape_of(s)
        if shp is None:
            return s
        h, d = state["hinge"], state["flap"]
        f = cst.flap(shp[0], shp[1], h, d)
        word = "down" if d > 0 else "up"
        fs = Subject(f"{s.name} + flap {d:+g}°", f"Flap {abs(d):g}° {word}, hinged at {h:.0%} of the chord",
                     f["points"], f["yu"], f["yl"], None, None, "201 fixed, flap turned")
        fs.flap = {"d_alpha": f["d_alpha"], "chord_ratio": f["chord_ratio"], "hinge": h, "deflection": d}
        return fs

    def polar_for(subject: Subject, re_i: int):
        """Polar at one of the stored Reynolds numbers, or None."""
        if subject.is_stored:
            return aero.polar(subject.airfoil.id, re_i) if aero.has(subject.airfoil.id) else None
        return compute_aero(subject, re_i)[0]

    def compute_aero(subject: Subject, re_i: int | None = None):
        """(polar, key values) for the subject at the chosen (or given) Reynolds number."""
        if re_i is None:
            re_i = state["re"]
        if subject.is_stored:
            if not aero.has(subject.airfoil.id):
                return None, None
            p = aero.polar(subject.airfoil.id, re_i)
            kv = aero.summary(subject.airfoil.id, re_i) or p.key_values()
            return p, kv
        if subject.k is None:
            subject.k = cst.fit(subject.yu, subject.yl)
        fl = subject.flap
        key = (tuple(round(v, 6) for v in subject.k), re_i,
               (round(fl["d_alpha"], 4), round(fl["chord_ratio"], 5)) if fl else None)
        if key not in polar_cache:
            if fl:
                # the flapped shape is worked out along its own chord line, then put back on the original one
                da, cr = fl["d_alpha"], fl["chord_ratio"]
                q = nf_lite.polar(subject.k, aero.re[re_i] * cr, [a + da for a in aero.alphas], aero.conf_ok)
                base = aero.alphas if len(q.alphas) == len(aero.alphas) else aero.alphas[::2]
                p = Polar(list(base), [v * cr for v in q.cl], [v * cr for v in q.cd],
                          [v * cr * cr for v in q.cm], q.conf, None, None, None, aero.conf_ok)
            else:
                p = nf_lite.polar(subject.k, aero.re[re_i], aero.alphas, aero.conf_ok)
            polar_cache[key] = (p, p.key_values())
            if len(polar_cache) > 200:
                polar_cache.pop(next(iter(polar_cache)))
        return polar_cache[key]

    def pressure_of(subject: Subject, alpha: float):
        """(x, cp upper, cp lower) at one angle, or None."""
        shp = shape_of(subject)
        if shp is None:
            return None
        re = aero.re[state["re"]]
        if subject.flap:
            return nf_lite.pressure(shp[2], re * subject.flap["chord_ratio"], alpha + subject.flap["d_alpha"])
        return nf_lite.pressure(shp[2], re, alpha)

    # ---- the airfoil card ---------------------------------------------------
    canvas = cv.Canvas(shapes=[], width=300, height=160)
    chart_canvas = cv.Canvas(shapes=[], width=300, height=230)
    name_text = ft.Text("", size=20, weight=ft.FontWeight.BOLD, selectable=True, max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS)
    desc_text = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT, max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS)
    readout = ft.Text("", size=12, color=ft.Colors.AMBER_700, visible=False)
    pill_text = {k: ft.Text("", size=13, weight=ft.FontWeight.W_600) for k in ("cl", "cd", "ld", "cm")}

    def pill(label, key):
        return ft.Container(
            content=ft.Row([ft.Text(label, size=11, color=MUTED), pill_text[key]], spacing=4, tight=True),
            padding=ft.Padding.symmetric(horizontal=10, vertical=4), border_radius=20, bgcolor=CARD_BG)

    pills = ft.Row([pill("Lift", "cl"), pill("Drag", "cd"), pill("L/D", "ld"), pill("Moment", "cm")],
                   wrap=True, spacing=6, run_spacing=6)
    shape_stats, data_stats = StatRow(), StatRow()
    stats_row, aero_stats = shape_stats.row, data_stats.row
    note = ft.Text("", size=11, color=ft.Colors.ON_SURFACE_VARIANT)

    def on_toggle(e):
        state["points"] = points_switch.value
        state["details"] = details_switch.value
        state["fixed"] = fixed_switch.value
        refresh()

    points_switch = ft.Switch(label="Points", value=False, on_change=on_toggle)
    fixed_switch = ft.Switch(label="Fixed 201 points", value=False, on_change=on_toggle)
    details_switch = ft.Switch(label="Camber line + max thickness", value=False, on_change=on_toggle)

    alpha_label = ft.Text("Angle of attack +0.0°", size=13, weight=ft.FontWeight.W_600)

    def on_alpha(e):
        state["alpha"] = round(float(alpha_slider.value) * 2) / 2
        slide()

    alpha_slider = ft.Slider(min=ALPHA_MIN, max=ALPHA_MAX, divisions=int((ALPHA_MAX - ALPHA_MIN) * 2),
                             value=0.0, label="{value}°", on_change=on_alpha,
                             on_change_end=lambda e: refresh(live=False))

    def on_re(e):
        state["re"] = int(e.control.value)
        re_dd.value = re_dd2.value = e.control.value
        refresh()

    re_dd = ft.Dropdown(label="Reynolds number", value=str(DEFAULT_RE), width=210, dense=True,
                        options=[ft.DropdownOption(key=str(i), text=f"{re:,}") for i, re in enumerate(aero.re)],
                        on_select=on_re)
    re_dd2 = ft.Dropdown(label="Reynolds number", value=str(DEFAULT_RE), width=210, dense=True,
                         options=[ft.DropdownOption(key=str(i), text=f"{re:,}") for i, re in enumerate(aero.re)],
                         on_select=on_re)

    def on_chart(e):
        state["chart"] = chart_dd.value
        refresh(live=False)

    chart_dd = ft.Dropdown(label="Chart", value="cl", width=250, dense=True,
                           options=[ft.DropdownOption(key=k, text=t) for k, t in CHARTS], on_select=on_chart)

    clipboard = ft.Clipboard()
    page.services.append(clipboard)

    async def copy_coordinates(e):
        s = state["subject"]
        if s is None:
            return
        await clipboard.set(s.to_dat())
        page.show_dialog(ft.SnackBar(content=ft.Text(f"{s.name} coordinates copied (.dat format)"),
                                     duration=2500))

    # dragging points by hand
    def screen_to_station(x, y):
        tf, s = state["tf"], state["subject"]
        if tf is None or s is None or s.yu is None:
            return None
        best, best_d = None, 28.0 ** 2
        for surf, ys in (("u", s.yu), ("l", s.yl)):
            for j in range(1, len(ys) - 1):
                sx = tf["x0"] + STATIONS[j] * tf["scale"]
                sy = tf["y_mid"] - (ys[j] - tf["y_c"]) * tf["scale"]
                d = (sx - x) ** 2 + (sy - y) ** 2
                if d < best_d:
                    best, best_d = (surf, j), d
        return best

    def on_pan_start(e):
        if not state["edit"]:
            return
        pos = e.local_position
        hit = screen_to_station(pos.x, pos.y)
        if hit is None:
            return
        s = state["subject"]
        push_history()
        if state["edited"] is None or state["shape_p"] != SHAPE_P0:
            state["edited"] = (list(s.yu), list(s.yl))
            state["edited_name"] = s.name if s.name.endswith("(edited)") else f"{s.name} (edited)"
            state["saved"] = None
            set_shape_p(dict(SHAPE_P0))
        state["drag"] = hit

    def on_pan_update(e):
        if not state["edit"] or state["drag"] is None or state["tf"] is None:
            return
        surf, j = state["drag"]
        dy = -e.local_delta.y / state["tf"]["scale"]
        yu, yl = state["edited"]
        ys = yu if surf == "u" else yl
        reach = 6
        for d in range(-reach + 1, reach):
            jj = j + d
            if 1 <= jj <= len(ys) - 2:
                ys[jj] += dy * math.cos(math.pi / 2 * abs(d) / reach) ** 2
                if yu[jj] < yl[jj]:
                    ys[jj] = yl[jj] if surf == "u" else yu[jj]
        slide()

    def on_pan_end(e):
        if state["drag"] is not None:
            state["drag"] = None
            refresh()

    gestures = ft.GestureDetector(content=canvas, on_pan_start=on_pan_start, on_pan_update=on_pan_update,
                                  on_pan_end=on_pan_end, drag_interval=20)

    # the airfoil stays in view at the top; everything else sits in tabs below it
    pinned = ft.Container(
        visible=False,
        padding=ft.Padding.only(left=CARD_PAD, right=CARD_PAD, top=8, bottom=8),
        border_radius=18,
        bgcolor=CARD_BG,
        border=ft.Border.all(1, ft.Colors.with_opacity(0.10, ft.Colors.ON_SURFACE)),
        content=ft.Column(
            [
                name_text,
                desc_text,
                ft.Container(content=gestures, alignment=ft.Alignment(0, 0)),
                ft.Row([alpha_label, ft.Container(content=alpha_slider, expand=True)], spacing=4,
                       vertical_alignment=ft.CrossAxisAlignment.CENTER),
                pills,
                readout,
            ],
            spacing=4,
        ),
    )

    def tab_page(controls):
        return ft.Container(padding=ft.Padding.only(top=10, bottom=24),
                            content=ft.Column(controls, spacing=10, scroll=ft.ScrollMode.AUTO, expand=True))

    # ---- flow (panel method, see flow.py and flow_view.py) ----------------------
    flow_tab_view = flow_view.FlowView({
        "card": card, "hint": hint, "StatRow": StatRow, "build_xy_chart": build_xy_chart, "path": _path,
        "multi": _multi, "stroke": _stroke, "text": _text, "FILL": FILL, "LINE": LINE, "LOWER": LOWER,
        "NOW": NOW, "AXIS_TEXT": AXIS_TEXT})
    flow_tab_view.on_change = lambda: refresh(live=False)
    flow_tab = tab_page(flow_tab_view.controls)

    # ---- flap ----------------------------------------------------------------
    flap_label = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT)

    def read_flap():
        state["flap_on"] = flap_switch.value
        state["hinge"] = round(float(hinge_slider.value)) / 100
        state["flap"] = round(float(flap_slider.value))
        hinge_text.value = f"Hinge at {state['hinge']:.0%} of the chord"
        flap_text.value = f"Flap angle {state['flap']:+g}° ({'down' if state['flap'] >= 0 else 'up'})"

    def on_flap(e):
        read_flap()
        slide()

    def on_flap_end(e):
        read_flap()
        refresh()

    flap_switch = ft.Switch(label="Add a flap", value=False, on_change=on_flap_end)
    hinge_text = ft.Text("Hinge at 75% of the chord", size=12)
    flap_text = ft.Text("Flap angle +10° (down)", size=12)
    hinge_slider = ft.Slider(min=50, max=90, divisions=40, value=75, label="{value}%",
                             on_change=on_flap, on_change_end=on_flap_end)
    flap_slider = ft.Slider(min=-20, max=30, divisions=50, value=10, label="{value}°",
                            on_change=on_flap, on_change_end=on_flap_end)
    flap_box = ft.Column([
        ft.Text("Flap", size=14, weight=ft.FontWeight.W_600),
        flap_switch, hinge_text, hinge_slider, flap_text, flap_slider, flap_label,
    ], spacing=2)

    # ---- compare with a second airfoil ----------------------------------------
    cmp_results = ft.Row(wrap=True, spacing=6, run_spacing=6)
    cmp_label = ft.Text("Compare with a second airfoil: its shape shows dashed on the drawing and its curve "
                        "on the chart.", size=12, color=ft.Colors.ON_SURFACE_VARIANT)
    cmp_table = ft.Column(spacing=4)

    def set_cmp(a):
        state["cmp"] = a
        cmp_field.value = ""
        cmp_results.controls = []
        refresh(live=False)

    def on_cmp_search(e):
        q = cmp_field.value or ""
        hits = [m for m in db.search(q) if aero.has(m.id)][:8] if q.strip() else []
        cmp_results.controls = [ft.Chip(label=ft.Text(m.name), on_click=lambda e, m=m: set_cmp(m)) for m in hits]
        page.update()

    cmp_field = ft.TextField(hint_text="Compare with… (airfoil name)", prefix_icon=ft.Icons.COMPARE_ARROWS,
                             dense=True, on_change=on_cmp_search)
    cmp_clear = ft.TextButton(content="Stop comparing", on_click=lambda e: set_cmp(None), visible=False)

    def compare_rows(s, p, kv):
        """Side-by-side key values for the shape on screen and the comparison airfoil."""
        c = state["cmp"]
        if c is None:
            return []
        ckv = aero.summary(c.id, state["re"]) or aero.polar(c.id, state["re"]).key_values()
        cs = stored_subject(c, True)

        def f_stall(k):
            return f"{k['stall_alpha']}°" if k and k.get("stall_alpha") is not None else "past 25°"

        def f_num(k, key, fmt):
            return format(k[key], fmt) if k and k.get(key) is not None else "–"

        t1, tx1, c1, cx1 = s.geometry()
        t2, tx2, c2, cx2 = cs.geometry()
        rows = [("", s.name, c.name),
                ("Stall angle", f_stall(kv), f_stall(ckv)),
                ("Max lift", f_num(kv, "cl_max", ".2f"), f_num(ckv, "cl_max", ".2f")),
                ("Best L/D", f_num(kv, "best_ld", ".0f"), f_num(ckv, "best_ld", ".0f")),
                ("Best L/D angle", f_num(kv, "best_ld_alpha", "g") + "°", f_num(ckv, "best_ld_alpha", "g") + "°"),
                ("Min drag", f_num(kv, "min_cd", ".4f"), f_num(ckv, "min_cd", ".4f")),
                ("Max thickness", f"{t1:.1f}%", f"{t2:.1f}%"),
                ("Max camber", f"{c1:.1f}%", f"{c2:.1f}%")]
        out = []
        for i, (a_, b_, c_) in enumerate(rows):
            w = ft.FontWeight.W_600 if i == 0 else None
            out.append(ft.Row([ft.Text(a_, size=12, width=110, color=ft.Colors.ON_SURFACE_VARIANT),
                               ft.Text(b_, size=12, expand=True, weight=w, color=LINE if i == 0 else None,
                                       max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                               ft.Text(c_, size=12, expand=True, weight=w, color=COMPARE if i == 0 else None,
                                       max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)], spacing=6))
        return out

    # ---- real size: chord length and thickness in mm, cm, m or inches ---------------
    size_note = hint("The chord is the straight length from the nose to the tail. A new thickness moves the "
                     "Thickness shape slider, so lift and drag follow it. The Build tab uses this chord as its "
                     "root chord.")

    def parse_len(field):
        try:
            v = float((field.value or "").replace(",", "."))
        except ValueError:
            return None
        return v if v > 0 and math.isfinite(v) else None

    def size_labels():
        u = state["unit"]
        size_chord.label = f"Chord length ({u})"
        size_thick.label = f"Max thickness ({u})"

    def show_size_fields(s):
        """Put the thickness of the shape on screen into its box (unless it is being typed in)."""
        if s is None or state["thick_typing"]:
            return
        size_thick.value = len_text(state["chord"] * s.geometry()[0] / 100, state["unit"], 3)

    def set_chord(m, from_build=False):
        state["chord"] = m
        state["size_set"] = True
        if from_build:
            size_chord.value = len_text(m, state["unit"])
        else:
            push_chord_to_build(build_state["kind"])

    def on_chord_typing(e):
        v = parse_len(size_chord)
        if v is None:
            return
        set_chord(v * UNITS[state["unit"]])
        refresh(live=False)

    def on_chord_done(e):
        v = parse_len(size_chord)
        if v is None:
            size_note.value = "The chord needs a number above 0."
        else:
            set_chord(v * UNITS[state["unit"]])
            size_note.value = (f"Chord {len_text(state['chord'], state['unit'])} {state['unit']}. "
                               "The Build tab's root chord follows it.")
        size_chord.value = len_text(state["chord"], state["unit"])
        refresh(live=False)

    def on_unit(e):
        state["unit"] = size_unit.value
        size_labels()
        size_chord.value = len_text(state["chord"], state["unit"])
        refresh(live=False)

    def on_thick_focus(e):
        state["thick_typing"] = True

    def on_thick_done(e):
        state["thick_typing"] = False
        v = parse_len(size_thick)
        base = base_subject()
        shp = shape_of(base) if base is not None else None
        if v is None:
            size_note.value = "The thickness needs a number above 0."
        elif shp is None:
            size_note.value = "This airfoil has no fixed points, so its thickness can't be changed."
        else:
            target = v * UNITS[state["unit"]] / state["chord"] * 100     # % of the chord
            lo, hi = sp_defs["thickness"][1] / 100, sp_defs["thickness"][2] / 100
            p_ = dict(state["shape_p"])
            f = p_["thickness"]
            for _ in range(5):   # the nose and tail sliders shift the thickest point a little, so home in on it
                now = cst.thickness_camber(*cst.reshape(shp[0], shp[1], **p_))[0]
                if now <= 0:
                    break
                f = min(max(p_["thickness"] * target / now, lo), hi)
                if abs(f - p_["thickness"]) < 1e-5:
                    break
                p_["thickness"] = f
            push_history()
            set_shape_p(p_)
            t0 = cst.thickness_camber(shp[0], shp[1])[0]
            if f in (lo, hi):
                got = cst.thickness_camber(*cst.reshape(shp[0], shp[1], **p_))[0]
                size_note.value = (f"The thickness can go from {lo:.0%} to {hi:.0%} of the original "
                                   f"({t0:.1f}% of the chord), so it stopped at {got:.1f}%: "
                                   f"{len_text(state['chord'] * got / 100, state['unit'], 3)} {state['unit']}.")
            else:
                size_note.value = (f"Thickness {target:.1f}% of the chord, {f:.0%} of the original. "
                                   "Lift and drag are worked out for the new shape.")
        refresh()

    def on_size_switch(e):
        state["show_size"] = size_switch.value
        refresh(live=False)

    async def copy_real_size(e):
        s = state["subject"]
        if s is None:
            return
        await clipboard.set(scaled_dat(s.name, s.pts, state["chord"], state["unit"]))
        page.show_dialog(ft.SnackBar(content=ft.Text(
            f"{s.name} copied at real size: chord {len_text(state['chord'], state['unit'])} {state['unit']}"),
            duration=2500))

    size_chord = ft.TextField(label="Chord length (mm)", value=len_text(DEFAULT_CHORD, "mm"), width=150, dense=True,
                              keyboard_type=ft.KeyboardType.NUMBER, on_change=on_chord_typing,
                              on_blur=on_chord_done, on_submit=on_chord_done)
    size_unit = ft.Dropdown(label="Unit", value="mm", width=100, dense=True, on_select=on_unit,
                            options=[ft.DropdownOption(key=u, text=u) for u in UNITS])
    size_thick = ft.TextField(label="Max thickness (mm)", value="", width=150, dense=True,
                              keyboard_type=ft.KeyboardType.NUMBER, on_focus=on_thick_focus,
                              on_blur=on_thick_done, on_submit=on_thick_done)
    size_switch = ft.Switch(label="Show sizes on the drawing", value=True, on_change=on_size_switch)

    shape_tab = tab_page([
        card([ft.Row([ft.Icon(ft.Icons.STRAIGHTEN, color=LINE, size=20),
                      ft.Text("Size", size=14, weight=ft.FontWeight.W_600)], spacing=8),
              ft.Row([size_chord, size_unit, size_thick], wrap=True, spacing=8, run_spacing=8),
              size_switch, size_note]),
        card([ft.Row([points_switch, fixed_switch, details_switch], wrap=True, spacing=16, run_spacing=0),
              stats_row,
              ft.Row([ft.OutlinedButton(content="Copy coordinates", icon=ft.Icons.CONTENT_COPY,
                                        on_click=copy_coordinates),
                      ft.OutlinedButton(content="Copy at real size", icon=ft.Icons.STRAIGHTEN,
                                        on_click=copy_real_size)], wrap=True, spacing=8, run_spacing=8)]),
        panel("Flap", ft.Icons.FLIGHT_LAND, flap_box.controls[1:], subtitle="Hinge position and angle"),
    ])
    data_tab = tab_page([card([re_dd, aero_stats]), note])
    chart_note = ft.Text("", size=11, color=ft.Colors.ON_SURFACE_VARIANT)
    charts_tab = tab_page([
        card([ft.Row([chart_dd, re_dd2], wrap=True, spacing=10, run_spacing=10),
              ft.Container(content=chart_canvas, alignment=ft.Alignment(0, 0)),
              chart_note]),
        panel("Compare", ft.Icons.COMPARE_ARROWS, [cmp_label, cmp_field, cmp_results, cmp_table, cmp_clear],
              subtitle="A second airfoil on the drawing and the charts"),
    ])

    # ---- morphing ---------------------------------------------------------
    similar_row = ft.Row(wrap=True, spacing=6, run_spacing=6)
    b_results = ft.Row(wrap=True, spacing=6, run_spacing=6)
    blend_label = ft.Text("Pick a second airfoil to blend with.", size=13)
    morph_status = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT)
    saved_row = ft.Row(wrap=True, spacing=6, run_spacing=6)

    def set_b(b: Airfoil):
        push_history()
        state["b"], state["edited"], state["saved"] = b, None, None
        if state["t"] <= 0:
            state["t"] = 0.5
            blend_slider.value = 0.5
        b_field.value = ""
        b_results.controls = []
        refresh()

    def on_b_search(e):
        q = b_field.value or ""
        hits = [m for m in db.search(q) if aero.has(m.id) and m is not state["airfoil"]][:8] if q.strip() else []
        b_results.controls = [ft.Chip(label=ft.Text(m.name), on_click=lambda e, m=m: set_b(m)) for m in hits]
        page.update()

    b_field = ft.TextField(hint_text="Blend with… (airfoil name)", prefix_icon=ft.Icons.SEARCH, dense=True,
                           on_change=on_b_search)

    def on_blend(e):
        state["t"] = round(float(blend_slider.value), 2)
        state["edited"], state["saved"] = None, None
        slide()

    def on_blend_end(e):
        refresh()

    blend_slider = ft.Slider(min=0, max=1, divisions=100, value=0, label="{value}",
                             on_change=on_blend, on_change_end=on_blend_end)

    def on_cst(e):
        state["cst_blend"] = cst_switch.value
        refresh()

    cst_switch = ft.Switch(label="Blend the 18 shape numbers (smoother)", value=True, on_change=on_cst)

    def on_edit(e):
        state["edit"] = edit_switch.value
        if state["edit"]:
            state["alpha"] = 0.0
            alpha_slider.value = 0.0
        refresh()

    edit_switch = ft.Switch(label="Edit points by dragging", value=False, on_change=on_edit)
    # ---- shared helpers for blends and searches --------------------------------
    eval_cache: dict = {}

    def blend_shape(t):
        """(yu, yl, k) of the blend at t between the main and the second airfoil."""
        a, b = state["airfoil"], state["b"]
        ua, la, ka = aero.shape(a.id)
        ub, lb, kb = aero.shape(b.id)
        if state["cst_blend"]:
            k = cst.blend(ka, kb, t)
            yu, yl = cst.heights(k)
        else:
            yu, yl = cst.blend(ua, ub, t), cst.blend(la, lb, t)
            k = cst.fit(yu, yl)
        return yu, yl, k

    def metrics_of(k, yu=None, yl=None):
        """Key values of a CST shape at the chosen Reynolds number, plus thickness (cached)."""
        key = (tuple(round(v, 6) for v in k), state["re"])
        if key not in eval_cache:
            if yu is None:
                yu, yl = cst.heights(k)
            p = nf_lite.polar(k, aero.re[state["re"]], aero.alphas, aero.conf_ok)
            kv = dict(p.key_values())
            kv["thickness"] = cst.thickness_camber(yu, yl)[0]
            near = [c for a_, c in zip(p.alphas, p.conf) if -5 <= a_ <= 15]
            kv["conf"] = sum(near) / len(near) if near else 0.0
            kv["min_gap"] = min(u - l for u, l in zip(yu[1:-1], yl[1:-1]))
            eval_cache[key] = kv
            if len(eval_cache) > 600:
                eval_cache.pop(next(iter(eval_cache)))
        return eval_cache[key]

    def fmt_metric(key, v):
        for k_, label, f_, unit in METRICS:
            if k_ == key:
                return "–" if v is None else f"{v:{f_}}{unit}"
        return str(v)

    # ---- history: undo -----------------------------------------------------------
    def push_history():
        snap = {"edited": None if state["edited"] is None else (list(state["edited"][0]), list(state["edited"][1])),
                "edited_name": state["edited_name"], "saved": state["saved"], "shape_p": dict(state["shape_p"]),
                "t": state["t"]}
        h = state["history"]
        if not h or h[-1] != snap:
            h.append(snap)
            del h[:-30]

    def undo(e):
        h = state["history"]
        if not h:
            morph_status.value = "Nothing to undo."
            page.update()
            return
        snap = h.pop()
        state.update(edited=snap["edited"], edited_name=snap["edited_name"], saved=snap["saved"], t=snap["t"])
        blend_slider.value = state["t"]
        set_shape_p(snap["shape_p"])
        morph_status.value = f"Undone. {len(h)} more step{'s' if len(h) != 1 else ''} to undo."
        refresh()

    def smooth(e):
        s = state["subject"]
        if s is None or s.yu is None:
            morph_status.value = "Turn on Fixed 201 points, or blend or edit a shape, then smooth it."
            page.update()
            return
        push_history()
        yu, yl = cst.smooth(s.yu), cst.smooth(s.yl)
        bump = max(max(abs(a_ - b_) for a_, b_ in zip(yu, s.yu)), max(abs(a_ - b_) for a_, b_ in zip(yl, s.yl)))
        state["edited"] = (yu, yl)
        state["edited_name"] = s.name if s.name.endswith("(edited)") else f"{s.name} (edited)"
        state["saved"] = None
        set_shape_p(dict(SHAPE_P0))
        morph_status.value = (f"Smoothed. The biggest change was {bump * 100:.2f}% of the chord; press Smooth again "
                              "for more, or Undo to go back.")
        refresh()

    # ---- shape sliders ----------------------------------------------------------
    sp_defs = {  # key: (label, min, max, divisions, to-value, from-value)
        "thickness": ("Thickness", 50, 150, 100, lambda v: v / 100, lambda p: p * 100),
        "camber": ("Camber", 0, 200, 100, lambda v: v / 100, lambda p: p * 100),
        "camber_shift": ("Camber position", -20, 20, 40, lambda v: v / 100, lambda p: p * 100),
        "nose": ("Nose roundness", 50, 200, 75, lambda v: v / 100, lambda p: p * 100),
        "tail": ("Trailing edge thickness", 0, 2, 20, lambda v: v / 100, lambda p: p * 100),
    }
    sp_text = {k: ft.Text("", size=12) for k in sp_defs}

    def sp_label():
        base = base_subject()
        shp = shape_of(base) if base is not None else None
        p_ = state["shape_p"]
        t0 = c0 = cx0 = None
        if shp is not None:
            t0, _, c0, cx0 = cst.thickness_camber(shp[0], shp[1])
        for k, (label, *_r) in sp_defs.items():
            v = p_[k]
            if k == "thickness":
                txt = f"{label}: {v:.0%}" + (f" → {t0 * v:.1f}% of the chord" if t0 is not None else "")
            elif k == "camber":
                txt = f"{label}: {v:.0%}" + (f" → {c0 * v:.1f}% of the chord" if c0 is not None else "")
            elif k == "camber_shift":
                txt = f"{label}: {v * 100:+.0f}% of the chord" + (
                    f" → highest point near {min(max(cx0 + v * 100, 5), 95):.0f}%" if cx0 is not None else "")
            elif k == "nose":
                txt = f"{label}: {v:.0%} of the nose radius"
            else:
                txt = f"{label}: +{v * 100:.1f}% of the chord"
            sp_text[k].value = txt

    def on_sp(e, key):
        if not state["slider_drag"]:
            push_history()
            state["slider_drag"] = True
        state["shape_p"][key] = sp_defs[key][4](float(e.control.value))
        sp_label()
        slide()

    def on_sp_end(e, key):
        state["slider_drag"] = False
        state["shape_p"][key] = sp_defs[key][4](float(e.control.value))
        sp_label()
        refresh()

    sp_sliders = {k: ft.Slider(min=d[1], max=d[2], divisions=d[3], value=d[5](SHAPE_P0[k]),
                               on_change=lambda e, k=k: on_sp(e, k), on_change_end=lambda e, k=k: on_sp_end(e, k))
                  for k, d in sp_defs.items()}

    def set_shape_p(p_):
        state["shape_p"] = dict(p_)
        for k, sl in sp_sliders.items():
            sl.value = sp_defs[k][5](p_[k])
        sp_label()

    def reset_sliders(e):
        push_history()
        set_shape_p(dict(SHAPE_P0))
        refresh()

    sliders_box = ft.Column(
        [ft.Text("Shape sliders", size=14, weight=ft.FontWeight.W_600),
         ft.Text("These change whatever shape is on screen: a stored airfoil, a blend or your own edit.", size=12,
                 color=ft.Colors.ON_SURFACE_VARIANT)]
        + [c for k in sp_defs for c in (sp_text[k], sp_sliders[k])]
        + [ft.Row([ft.TextButton(content="Reset the sliders", on_click=reset_sliders)])], spacing=0)

    # ---- blend sweep chart -------------------------------------------------------
    sweep_canvas = cv.Canvas(shapes=[], width=300, height=200)
    sweep_cache: dict = {}
    sweep_state: dict = {"x0": 46, "w": 240}

    def sweep_values():
        a, b = state["airfoil"], state["b"]
        if a is None or b is None or not aero.has(a.id) or not aero.has(b.id):
            return None
        key = (a.id, b.id, state["cst_blend"], state["re"])
        if key not in sweep_cache:
            ts = [i / 10 for i in range(11)]
            vals = []
            for t in ts:
                yu, yl, k = blend_shape(t)
                vals.append(metrics_of(k, yu, yl))
            sweep_cache[key] = (ts, vals)
        return sweep_cache[key]

    def draw_sweep(width):
        data = sweep_values()
        metric = sweep_dd.value
        sweep_box.visible = data is not None
        if data is None:
            return
        ts, vals = data
        pts = [(t * 100, v.get(metric)) for t, v in zip(ts, vals) if v.get(metric) is not None]
        label = {k: l for k, l, *_ in METRICS}[metric]
        marks = []
        if pts:
            best = (min if metric == "min_cd" else max)(pts, key=lambda q: q[1])
            marks.append((best[0], best[1], BEST, f"best {fmt_metric(metric, best[1])} at {best[0]:.0f}%"))
        shapes, h = build_xy_chart([{"xs": [q[0] for q in pts], "ys": [q[1] for q in pts], "color": LINE}], width,
                                   f"% of the way to {state['b'].name}", label, vline=state["t"] * 100,
                                   marks=marks, height=200, empty="No values for these blends.")
        sweep_canvas.shapes, sweep_canvas.width, sweep_canvas.height = shapes, width, h
        sweep_state.update(x0=46, w=width - 58)

    def on_sweep_tap(e):
        pos = getattr(e, "local_position", None)
        if pos is None or state["b"] is None:
            return
        t = min(max((pos.x - sweep_state["x0"]) / max(sweep_state["w"], 1), 0.0), 1.0)
        push_history()
        state["t"], state["edited"], state["saved"] = round(t, 2), None, None
        blend_slider.value = state["t"]
        refresh()

    sweep_dd = ft.Dropdown(label="Sweep chart shows", value="cl_max", width=240, dense=True,
                           options=[ft.DropdownOption(key=k, text=l) for k, l, *_ in METRICS],
                           on_select=lambda e: refresh(live=False))
    sweep_box = ft.Column([
        ft.Text("Blend sweep", size=14, weight=ft.FontWeight.W_600),
        ft.Text("How the blend changes from 0% to 100%, in 10% steps. Tap the chart to jump to that blend.",
                size=12, color=ft.Colors.ON_SURFACE_VARIANT),
        sweep_dd,
        ft.Container(content=ft.GestureDetector(content=sweep_canvas, on_tap_down=on_sweep_tap),
                     alignment=ft.Alignment(0, 0)),
    ], spacing=6, visible=False)

    # ---- find blend: one or more targets -------------------------------------------
    target_fields = {k: ft.TextField(label=f"{l}" + (f" ({u.strip('°') or u})" if u else ""), width=150, dense=True,
                                     keyboard_type=ft.KeyboardType.NUMBER)
                     for k, l, f_, u in METRICS}
    target_fields["stall_alpha"].label = "Stall angle (°)"
    target_fields["thickness"].label = "Thickness (%)"
    SCALES = {"cl_max": 0.05, "stall_alpha": 0.5, "best_ld": 5.0, "min_cd": 0.0005, "thickness": 0.5}

    def find_blend(e):
        a, b = state["airfoil"], state["b"]
        targets = {}
        for k, f in target_fields.items():
            txt = (f.value or "").strip().replace(",", ".")
            if txt:
                try:
                    targets[k] = float(txt)
                except ValueError:
                    morph_status.value = f"{f.label} needs a number."
                    page.update()
                    return
        if not targets:
            morph_status.value = "Type at least one target, for example max lift 1.5."
            page.update()
            return
        if a is None or b is None or not aero.has(a.id) or not aero.has(b.id):
            morph_status.value = "Pick a second airfoil first."
            page.update()
            return
        morph_status.value = "Working it out…"
        page.update()

        def miss(t):
            yu, yl, k = blend_shape(t)
            kv = metrics_of(k, yu, yl)
            total = 0.0
            for key, target in targets.items():
                v = kv.get(key)
                total += 1e6 if v is None else ((v - target) / SCALES[key]) ** 2
            return total, kv

        ts = [i / 20 for i in range(21)]
        scores = [miss(t)[0] for t in ts]
        i = min(range(21), key=lambda j: scores[j])
        lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, 20)]
        g = (5 ** 0.5 - 1) / 2
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        f1, f2 = miss(x1)[0], miss(x2)[0]
        for _ in range(10):
            if f1 < f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - g * (hi - lo)
                f1 = miss(x1)[0]
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + g * (hi - lo)
                f2 = miss(x2)[0]
        best_t = min([(scores[i], ts[i]), (f1, x1), (f2, x2)])[1]
        score, kv = miss(best_t)
        push_history()
        state["t"], state["edited"], state["saved"] = round(best_t, 2), None, None
        blend_slider.value = state["t"]
        got = ", ".join(f"{dict((k_, l_) for k_, l_, *_ in METRICS)[k].lower()} {fmt_metric(k, kv.get(k))} "
                        f"(target {fmt_metric(k, v)})" for k, v in targets.items())
        hit = all(kv.get(k) is not None and abs(kv[k] - v) <= SCALES[k] for k, v in targets.items())
        morph_status.value = (f"{'A' if hit else 'The closest is a'} {state['t']:.0%} blend: {got}."
                              + ("" if hit else " These two airfoils can't reach every target together."))
        refresh()

    # ---- best shape finder ---------------------------------------------------------
    aim_dd = ft.Dropdown(label="Aim for", value="best_ld", width=230, dense=True,
                         options=[ft.DropdownOption(key="best_ld", text="Best lift-to-drag"),
                                  ft.DropdownOption(key="cl_max", text="Highest max lift"),
                                  ft.DropdownOption(key="min_cd", text="Lowest drag")])
    lim_fields = {"t_min": ft.TextField(label="Thickness at least (%)", value="10", width=170, dense=True,
                                        keyboard_type=ft.KeyboardType.NUMBER),
                  "t_max": ft.TextField(label="Thickness at most (%)", value="", width=170, dense=True,
                                        keyboard_type=ft.KeyboardType.NUMBER),
                  "cl_min": ft.TextField(label="Max lift at least", value="", width=170, dense=True,
                                         keyboard_type=ft.KeyboardType.NUMBER),
                  "stall_min": ft.TextField(label="Stall angle at least (°)", value="", width=170, dense=True,
                                            keyboard_type=ft.KeyboardType.NUMBER)}
    finder_results = ft.Row(wrap=True, spacing=6, run_spacing=6)
    finder_status = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT)

    def read_limits():
        out = {}
        for k, f in lim_fields.items():
            txt = (f.value or "").strip().replace(",", ".")
            if txt:
                try:
                    out[k] = float(txt)
                except ValueError:
                    finder_status.value = f"{f.label} needs a number."
                    return None
        return out

    def limit_penalty(kv, lim):
        """0 when every limit is met, otherwise how far off (in rough units)."""
        pen = 0.0
        t = kv.get("thickness") or 0.0
        if "t_min" in lim and t < lim["t_min"] - 0.02:
            pen += (lim["t_min"] - t) / 0.05
        if "t_max" in lim and t > lim["t_max"] + 0.02:
            pen += (t - lim["t_max"]) / 0.05
        if "cl_min" in lim:
            v = kv.get("cl_max")
            pen += 20.0 if v is None else max(0.0, (lim["cl_min"] - v - 0.005) / 0.01)
        if "stall_min" in lim:
            v = kv.get("stall_alpha")
            pen += 20.0 if v is None else max(0.0, (lim["stall_min"] - v) / 0.1)
        return pen

    def aim_score(kv, aim):
        v = kv.get(aim)
        if v is None:
            return -1e6
        return -v * 1000 if aim == "min_cd" else (v if aim == "best_ld" else v * 50)

    def search_database(e):
        lim = read_limits()
        if lim is None:
            page.update()
            return
        aim = aim_dd.value
        found = []
        for a in db.airfoils:
            if not aero.has(a.id):
                continue
            kv = dict(aero.summary(a.id, state["re"]) or {})
            kv["thickness"] = a.thickness
            if kv.get(aim) is None or limit_penalty(kv, lim) > 0:
                continue
            found.append((aim_score(kv, aim), a, kv))
        found.sort(key=lambda q: -q[0])
        top = found[:6]
        finder_results.controls = [ft.Chip(label=ft.Text(f"{a.name}: {fmt_metric(aim, kv[aim])}"),
                                           on_click=lambda e, a=a: select(a)) for _, a, kv in top]
        finder_status.value = (f"{len(found):,} airfoils meet these limits at Reynolds number "
                               f"{aero.re[state['re']]:,}. The best {len(top)} are below; tap one to open it."
                               if found else "No stored airfoil meets these limits. Try looser limits.")
        page.update()

    def improve_shape(e):
        lim = read_limits()
        if lim is None:
            page.update()
            return
        s = state["subject"]
        if s is None:
            return
        if s.flap:
            finder_status.value = "Turn the flap off first; the finder works on the plain shape."
            page.update()
            return
        shp = shape_of(s)
        if shp is None:
            finder_status.value = "This airfoil has no fixed points, so it can't be improved here."
            page.update()
            return
        aim = aim_dd.value
        k = list(shp[2])

        def score(kk):
            yu, yl = cst.heights(kk)
            kv = metrics_of(kk, yu, yl)
            pen = limit_penalty(kv, lim) + (50.0 if kv["min_gap"] < 0 else 0.0) + \
                max(0.0, 0.7 - kv["conf"]) * 100
            return aim_score(kv, aim) - 10 * pen, kv, pen

        best_s, best_kv, best_pen = score(k)
        start_kv, start_pen = best_kv, best_pen
        budget = 400 if nf_lite.available_fast() else 60
        step, used = 0.02, 1
        order = list(range(16))
        while used < budget and step > 0.0015:
            improved = False
            for i in order:
                for sign in (1, -1):
                    if used >= budget:
                        break
                    trial = list(k)
                    trial[i] += sign * step
                    sc, kv, pen = score(trial)
                    used += 1
                    if sc > best_s + 1e-9:
                        k, best_s, best_kv, best_pen, improved = trial, sc, kv, pen, True
                        break
            finder_status.value = (f"Working… {used} of {budget} tries, "
                                   f"{dict((a_, l_) for a_, l_, *_ in METRICS)[aim].lower()} now "
                                   f"{fmt_metric(aim, best_kv.get(aim))}.")
            page.update()
            if not improved:
                step /= 2
        if best_kv.get(aim) is None:
            finder_status.value = ("NeuralFoil isn't sure about this shape, so the finder can't score it. Try Smooth "
                                   "first, or start from a stored airfoil.")
            page.update()
            return
        yu, yl = cst.heights(k)
        push_history()
        state["edited"] = (yu, yl)
        base = s.name.replace(" (optimised)", "")
        state["edited_name"] = f"{base} (optimised)"
        state["saved"] = None
        set_shape_p(dict(SHAPE_P0))
        label = dict((a_, l_) for a_, l_, *_ in METRICS)[aim].lower()
        finder_status.value = (
            f"{label.capitalize()} went from {fmt_metric(aim, start_kv.get(aim))} to {fmt_metric(aim, best_kv.get(aim))} "
            f"in {used} tries, thickness {best_kv['thickness']:.1f}%. "
            + ("Every limit is met." if best_pen == 0 else "Some limits still aren't met; try again or loosen them.")
            + " Press Improve again to keep going, or Undo to go back.")
        refresh()

    finder_box = ft.Column([
        ft.Text("Best shape finder", size=14, weight=ft.FontWeight.W_600),
        ft.Text("Set limits, then search every stored airfoil, or let the app reshape the airfoil on screen "
                "(it moves the 18 shape numbers and keeps what NeuralFoil is sure about).", size=12,
                color=ft.Colors.ON_SURFACE_VARIANT),
        aim_dd,
        ft.Row(list(lim_fields.values()), wrap=True, spacing=8, run_spacing=8),
        ft.Row([ft.OutlinedButton(content="Search all airfoils", icon=ft.Icons.MANAGE_SEARCH, on_click=search_database),
                ft.OutlinedButton(content="Improve the shape on screen", icon=ft.Icons.AUTO_FIX_HIGH,
                                  on_click=improve_shape)], wrap=True, spacing=8, run_spacing=8),
        finder_status,
        finder_results,
    ], spacing=6)

    name_field = ft.TextField(hint_text="Name for this shape", width=220, dense=True)

    def save_shape(e):
        s = state["subject"]
        name = (name_field.value or "").strip()
        if s is None or s.is_stored or s.yu is None:
            morph_status.value = "Blend or edit a shape first, then save it."
        elif not name:
            morph_status.value = "Type a name first."
        else:
            items = [i for i in load_saved() if i["name"] != name]
            items.append({"name": name, "yu": list(s.yu), "yl": list(s.yl),
                          "k": list(s.k) if s.k is not None else cst.fit(s.yu, s.yl)})
            try:
                write_saved(items)
                morph_status.value = f"Saved {name}."
            except OSError as err:
                morph_status.value = f"Couldn't save: {err}"
            render_saved()
        page.update()

    def load_saved_shape(item):
        push_history()
        state["saved"], state["edited"] = item, None
        set_shape_p(dict(SHAPE_P0))
        refresh()

    def render_saved():
        items = load_saved()
        saved_row.controls = [ft.Chip(label=ft.Text(i["name"]), on_click=lambda e, i=i: load_saved_shape(i))
                              for i in items] or [ft.Text("None yet.", size=12, color=ft.Colors.ON_SURFACE_VARIANT)]

    def reset_morph(e):
        push_history()
        state.update(b=None, t=0.0, edited=None, saved=None)
        blend_slider.value = 0
        set_shape_p(dict(SHAPE_P0))
        morph_status.value = "Reset. Undo brings it back."
        refresh()

    def section(title):
        return ft.Text(title, size=14, weight=ft.FontWeight.W_600)

    morph_tab = tab_page([
        panel("Blend two airfoils", ft.Icons.MERGE_TYPE, [
            hint("Similar airfoils at this Reynolds number (tap one to blend with it):"),
            similar_row, b_field, b_results, blend_label, blend_slider, cst_switch, sweep_box,
        ], expanded=True),
        panel("Find a blend", ft.Icons.TRACK_CHANGES, [
            hint("Fill in one target or several; the app finds the blend that comes closest."),
            ft.Row(list(target_fields.values()), wrap=True, spacing=8, run_spacing=8),
            ft.Row([ft.FilledTonalButton(content="Find blend", icon=ft.Icons.TRACK_CHANGES, on_click=find_blend)]),
        ], subtitle="Hit a max lift, stall angle, lift-to-drag, drag or thickness"),
        panel("Shape sliders", ft.Icons.TUNE, sliders_box.controls[1:],
              subtitle="Thickness, camber, nose and tail"),
        panel("Edit by hand", ft.Icons.PAN_TOOL_ALT, [
            edit_switch,
            ft.Row([ft.OutlinedButton(content="Undo", icon=ft.Icons.UNDO, on_click=undo),
                    ft.OutlinedButton(content="Smooth", icon=ft.Icons.AUTO_GRAPH, on_click=smooth)],
                   wrap=True, spacing=8),
        ], subtitle="Drag points on the drawing, smooth, undo"),
        morph_status,
        panel("Best shape finder", ft.Icons.AUTO_AWESOME, finder_box.controls[1:],
              subtitle="Search every airfoil, or reshape this one"),
        panel("Save and load", ft.Icons.SAVE, [
            ft.Row([name_field, ft.FilledTonalButton(content="Save", icon=ft.Icons.SAVE, on_click=save_shape),
                    ft.TextButton(content="Reset", on_click=reset_morph)], wrap=True),
            hint("Saved shapes:"),
            saved_row,
        ]),
    ])

    # ---- build: wings, blades, diffusers ------------------------------------
    build_state: dict = {"kind": "wing", "tip": None, "optimum": None, "part": None, "blade_key": None}
    build_status = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT)
    build_source = ft.Text("", size=13, weight=ft.FontWeight.W_600)
    part_stats = StatRow()
    build_stats = part_stats.row
    build_canvas = cv.Canvas(shapes=[], width=300, height=240)
    tip_results = ft.Row(wrap=True, spacing=6, run_spacing=6)
    tip_label = ft.Text("Tip airfoil: same as the root", size=12, color=ft.Colors.ON_SURFACE_VARIANT)

    def num_field(label, value, unit):
        return ft.TextField(label=f"{label} ({unit})" if unit else label, value=f"{value:g}", width=150, dense=True,
                            keyboard_type=ft.KeyboardType.NUMBER, on_change=lambda e: update_build(quick=True),
                            on_blur=lambda e: update_build(), on_submit=lambda e: update_build())

    fields = {
        "wing": {k: num_field(*v) for k, v in {
            "span": ("Half span", 0.75, "m"), "root_chord": ("Root chord", 0.25, "m"),
            "tip_chord": ("Tip chord", 0.15, "m"), "sweep": ("Sweep", 0.0, "°"), "dihedral": ("Dihedral", 3.0, "°"),
            "root_twist": ("Root twist", 0.0, "°"), "tip_twist": ("Tip twist", -2.0, "°"),
            "speed": ("Flight speed", 15.0, "m/s")}.items()},
        "blade": {k: num_field(*v) for k, v in {
            "hub": ("Hub radius", 0.10, "m"), "length": ("Blade length", 0.90, "m"),
            "root_chord": ("Root chord", 0.15, "m"), "tip_chord": ("Tip chord", 0.05, "m"),
            "root_twist": ("Root twist", 20.0, "°"), "tip_twist": ("Tip twist", 2.0, "°"),
            "blades": ("Number of blades", 3, ""), "wind": ("Wind speed", 8.0, "m/s"),
            "tsr": ("Tip speed ratio", 6.0, "")}.items()},
        "diffuser": {k: num_field(*v) for k, v in {
            "diameter": ("Inlet diameter", 1.0, "m"), "chord": ("Chord", 0.30, "m"),
            "angle": ("Opening angle", 10.0, "°")}.items()},
    }
    both_switch = ft.Switch(label="Both wing halves", value=True, on_change=lambda e: update_build())
    rotor_switch = ft.Switch(label="Export the whole rotor", value=False, on_change=lambda e: update_build())
    out_switch = ft.Switch(label="Upper surface faces outward", value=False, on_change=lambda e: update_build())

    def use_optimum(e):
        kv, p = state["kv"], state["polar"]
        if not kv or p is None or kv.get("best_ld_alpha") is None:
            build_status.value = "This shape has no lift data, so the optimum can't be worked out."
            page.update()
            return
        vals = read_fields("blade")
        if vals is None:
            return
        a_d = kv["best_ld_alpha"]
        build_state["optimum"] = builder.optimum_blade(vals, p.at(a_d)["cl"], a_d)
        opt = build_state["optimum"]
        build_status.value = (f"Optimum for a wind turbine at tip speed ratio {vals['tsr']:g}: each section works at "
                              f"the best lift-to-drag angle, {a_d}°. Chord {opt[0][1]:.3f} m to {opt[-1][1]:.3f} m, "
                              f"twist {opt[0][2]:.1f}° to {opt[-1][2]:.1f}°. Change any field to go back to straight lines.")
        update_build(keep_optimum=True)

    optimum_btn = ft.OutlinedButton(content="Optimum chord and twist (wind turbine)", icon=ft.Icons.AUTO_FIX_HIGH,
                                    on_click=use_optimum)
    groups = {
        "wing": ft.Column([ft.Row(list(fields["wing"].values()), wrap=True, spacing=8, run_spacing=8), both_switch],
                          spacing=6),
        "blade": ft.Column([ft.Row(list(fields["blade"].values()), wrap=True, spacing=8, run_spacing=8),
                            optimum_btn, rotor_switch], spacing=6, visible=False),
        "diffuser": ft.Column([ft.Row(list(fields["diffuser"].values()), wrap=True, spacing=8, run_spacing=8),
                               out_switch], spacing=6, visible=False),
    }

    def on_kind(e):
        build_state["kind"] = kind_dd.value
        build_state["optimum"] = None
        for k, g in groups.items():
            g.visible = k == build_state["kind"]
        tip_box.visible = build_state["kind"] != "diffuser"
        if state["size_set"]:
            push_chord_to_build(build_state["kind"])
        update_build()

    kind_dd = ft.Dropdown(label="Build", value="wing", width=200, dense=True, on_select=on_kind,
                          options=[ft.DropdownOption(key="wing", text="Wing"),
                                   ft.DropdownOption(key="blade", text="Blade or rotor"),
                                   ft.DropdownOption(key="diffuser", text="Diffuser (ring)")])
    material_dd = ft.Dropdown(label="Material", value="Balsa", width=230, dense=True,
                              options=[ft.DropdownOption(key=m, text=m) for m in builder.MATERIALS],
                              on_select=lambda e: update_build())
    fill_dd = ft.Dropdown(label="Inside", value="solid", width=150, dense=True,
                          options=[ft.DropdownOption(key="solid", text="Solid"),
                                   ft.DropdownOption(key="hollow", text="Hollow skin")],
                          on_select=lambda e: update_build())
    skin_field = num_field("Skin", 1.5, "mm")

    def set_tip(t):
        build_state["tip"] = t
        tip_field.value = ""
        tip_results.controls = []
        tip_label.value = f"Tip airfoil: {t.name}, blended from the root along the length" if t else \
            "Tip airfoil: same as the root"
        update_build()

    def on_tip_search(e):
        q = tip_field.value or ""
        hits = [m for m in db.search(q) if aero.has(m.id)][:8] if q.strip() else []
        tip_results.controls = [ft.Chip(label=ft.Text(m.name), on_click=lambda e, m=m: set_tip(m)) for m in hits]
        page.update()

    tip_field = ft.TextField(hint_text="Different tip airfoil… (name)", prefix_icon=ft.Icons.SEARCH, dense=True,
                             on_change=on_tip_search)
    tip_box = ft.Column([tip_label, tip_field, tip_results,
                         ft.TextButton(content="Same as the root", on_click=lambda e: set_tip(None))], spacing=4)

    def read_fields(kind):
        vals = {}
        for k, f in fields[kind].items():
            try:
                vals[k] = float((f.value or "").replace(",", "."))
            except ValueError:
                build_status.value = f"{f.label} needs a number."
                return None
        bad = [k for k in ("span", "root_chord", "tip_chord", "length", "chord", "diameter", "blades", "speed",
                           "wind", "tsr") if k in vals and vals[k] <= 0]
        if bad:
            build_status.value = f"{fields[kind][bad[0]].label} must be more than 0."
            return None
        if "blades" in vals:
            vals["blades"] = max(1, int(round(vals["blades"])))
        return vals

    def chord_key(kind):
        return "chord" if kind == "diffuser" else "root_chord"

    def push_chord_to_build(kind):
        """Put the Shape tab's chord into the Build tab's root chord, keeping the taper."""
        f, m = fields[kind], state["chord"]
        old = parse_len(f[chord_key(kind)])
        if old and "tip_chord" in f:
            tip = parse_len(f["tip_chord"])
            if tip:
                f["tip_chord"].value = f"{tip * m / old:.6g}"
        f[chord_key(kind)].value = f"{m:.6g}"

    def pull_chord_from_build(kind):
        """A root chord typed in the Build tab (or set by Make it) becomes the Shape tab's chord."""
        v = parse_len(fields[kind][chord_key(kind)])
        if v and abs(v - state["chord"]) > 1e-6 * max(v, state["chord"]):
            set_chord(v, from_build=True)

    def section_of(subject):
        if subject is None:
            return None
        if subject.yu is not None:
            k = subject.k if subject.k is not None else cst.fit(subject.yu, subject.yl)
            return {"yu": list(subject.yu), "yl": list(subject.yl), "k": list(k)}
        if aero.has(subject.airfoil.id):
            yu, yl, k = aero.shape(subject.airfoil.id)
            return {"yu": yu, "yl": yl, "k": k}
        return None

    def update_build(keep_optimum=False, update=True, quick=False):
        """quick=True (while typing): skip the blade's power curves, which are the slow part."""
        kind = build_state["kind"]
        if not keep_optimum and kind == "blade":
            build_state["optimum"] = None
        pull_chord_from_build(kind)
        s = state["subject"]
        root = section_of(s)
        build_source.value = f"Section: {s.name}" if s is not None else "Pick an airfoil first."
        if root is None:
            build_state["part"] = None
            part_stats.set([])
            build_canvas.shapes = []
            if update:
                page.update()
            return
        tip = None
        if build_state["tip"] is not None and kind != "diffuser":
            yu, yl, k = aero.shape(build_state["tip"].id)
            tip = {"yu": yu, "yl": yl, "k": k}
        vals = read_fields(kind)
        if vals is None:
            if update:
                page.update()
            return
        hollow = 0.0
        if fill_dd.value == "hollow":
            try:
                hollow = float((skin_field.value or "").replace(",", "."))
            except ValueError:
                hollow = 0.0
        mat = material_dd.value
        if kind == "wing":
            part = builder.build_wing(vals, root, tip, mat, hollow, state["polar"], state["alpha"],
                                      both_halves=both_switch.value)
        elif kind == "blade":
            tip_id = build_state["tip"].id if build_state["tip"] is not None else None
            key = (tuple(sorted(vals.items())), tuple(round(v, 6) for v in root["k"]), tip_id, mat, hollow,
                   tuple(build_state["optimum"] or ()), rotor_switch.value, quick)
            if build_state["blade_key"] == key and build_state["part"] is not None:
                part = build_state["part"]
            else:
                part = builder.build_blade(vals, root, tip, mat, hollow, state["polar"],
                                           optimum=build_state["optimum"], whole_rotor=rotor_switch.value,
                                           aero_fn=blade_aero(s), curves=not quick)
                build_state["blade_key"] = key
        else:
            part = builder.build_diffuser(vals, root, mat, hollow, upper_out=out_switch.value)
        build_state["part"] = part
        if kind != "blade":
            build_state["blade_key"] = None
        part_stats.set(list(part.info.items()))
        if not keep_optimum and build_status.value and not build_status.value.startswith(("Saved", "Shared")):
            build_status.value = ""
        w = inner_width()
        build_canvas.shapes, build_canvas.width, build_canvas.height = draw_part(part, w), w, 240
        if not (quick and kind == "blade"):
            draw_blade_chart(part, w)
        if update:
            page.update()

    def blade_aero(s):
        """Lift and drag at any Reynolds number along the blade, or None without data."""
        root_p = [polar_for(s, i) for i in range(len(aero.re))]
        if any(p_ is None for p_ in root_p):
            return None
        tip_p = None
        t = build_state["tip"]
        if t is not None and aero.has(t.id):
            tip_p = [aero.polar(t.id, i) for i in range(len(aero.re))]
        return rotor.PolarSet(aero.re, root_p, tip_p)

    def draw_blade_chart(part, w):
        cur = getattr(part, "curves", None) if part is not None and part.kind == "blade" else None
        blade_chart_box.visible = build_state["kind"] == "blade"
        if cur is None:
            blade_canvas.shapes, blade_canvas.width = build_xy_chart(
                [], w, "", "", empty="No lift and drag data for this shape, so no power curve.")[0], w
            return
        if blade_chart_dd.value == "cp":
            i = max(range(len(cur["cp"])), key=lambda j: cur["cp"][j])
            shapes, h = build_xy_chart([{"xs": cur["tsr"], "ys": cur["cp"], "color": LINE}], w,
                                       "tip speed ratio", "Cp", vline=cur["design_tsr"], y_from_zero=True,
                                       marks=[(cur["tsr"][i], cur["cp"][i], BEST,
                                               f"best {cur['cp'][i]:.3f} at {cur['tsr'][i]:g}")],
                                       legend=[(f"at {cur['design_wind']:g} m/s wind; Betz limit 0.593", AXIS_TEXT)])
        else:
            pw = cur["power"]
            i = max(range(len(pw)), key=lambda j: pw[j])
            shapes, h = build_xy_chart([{"xs": cur["wind"], "ys": pw, "color": LINE}], w, "wind speed, m/s",
                                       "power, W", vline=cur["design_wind"], y_from_zero=True,
                                       marks=[(cur["wind"][i], pw[i], BEST, f"peak {pw[i]:.0f} W at {cur['wind'][i]:g} m/s")],
                                       legend=[(f"rotor held at {cur['rpm']:.0f} rpm", AXIS_TEXT)])
        blade_canvas.shapes, blade_canvas.width, blade_canvas.height = shapes, w, h

    def draw_part(part, width, height=240):
        groups_ = getattr(part, "copies", None) or [part.sections]
        yaw, pitch = math.radians(-35), math.radians(28)
        if part.kind == "diffuser":
            yaw, pitch = math.radians(-30), math.radians(60)
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)

        def proj(p):
            x, y, z = p
            if part.kind == "wing":
                x, y, z = y, -x, z               # look at the wing from the front and above
            xr, yr = x * cy - y * sy, x * sy + y * cy
            return xr, z * cp - yr * sp

        lines = []
        for secs in groups_:
            step_s = 1 if len(secs) <= 24 else max(1, len(secs) // 24)
            for sec in secs[::step_s]:
                lines.append([proj(p) for p in sec[::4] + [sec[0]]])
            n = len(secs[0])
            for idx in (0, n // 2):              # trailing and leading edges
                lines.append([proj(sec[idx]) for sec in secs] + ([proj(secs[0][idx])] if part.ring else []))
        xs = [p[0] for l in lines for p in l]
        ys = [p[1] for l in lines for p in l]
        span_x, span_y = max(xs) - min(xs) or 1, max(ys) - min(ys) or 1
        sc = min((width - 20) / span_x, (height - 20) / span_y)
        ox = (width - span_x * sc) / 2 - min(xs) * sc
        oy = (height - span_y * sc) / 2 + max(ys) * sc
        screen = [[(ox + x * sc, oy - y * sc) for x, y in l] for l in lines]
        return [_multi(screen[0::2], _stroke(LINE, 1)),
                _multi(screen[1::2], _stroke(ft.Colors.with_opacity(0.6, LINE), 1))]

    file_picker = ft.FilePicker()
    sharer = ft.Share()
    page.services.append(file_picker)
    page.services.append(sharer)

    def export_bytes():
        part, fmt = build_state["part"], export_dd.value
        if part is None:
            return None, None, None
        base = (state["subject"].name if state["subject"] else "airfoil").replace(" ", "_").replace("→", "to")
        base = "".join(ch for ch in base if ch.isalnum() or ch in "_-.%") + f"_{part.kind}"
        if fmt == "stl":
            return builder.to_stl(part, base), base + ".stl", "model/stl"
        if fmt == "sw":
            return builder.to_solidworks_zip(part, base), base + "_solidworks.zip", "application/zip"
        return builder.to_csv(part), base + ".csv", "text/csv"

    async def save_export(e):
        data, name, mime = export_bytes()
        if data is None:
            return
        try:
            path = await file_picker.save_file(dialog_title="Save the part", file_name=name, src_bytes=data)
            if path and not os.path.exists(path):
                Path(path).write_bytes(data)
            build_status.value = f"Saved {name}." if path else "Not saved."
        except Exception as err:
            build_status.value = f"Couldn't save here ({err}). Try Share instead."
        page.update()

    async def share_export(e):
        data, name, mime = export_bytes()
        if data is None:
            return
        try:
            await sharer.share_files([ft.ShareFile.from_bytes(data, mime_type=mime, name=name)], subject=name)
            build_status.value = f"Shared {name}."
        except Exception as err:
            build_status.value = f"Couldn't share ({err})."
        page.update()

    blade_canvas = cv.Canvas(shapes=[], width=300, height=230)
    blade_chart_dd = ft.Dropdown(label="Blade chart", value="power", width=300, dense=True,
                                 options=[ft.DropdownOption(key="power", text="Power vs wind speed (fixed rpm)"),
                                          ft.DropdownOption(key="cp", text="Power coefficient vs tip speed ratio")],
                                 on_select=lambda e: update_build(keep_optimum=True))
    blade_chart_box = ft.Column([
        blade_chart_dd,
        ft.Container(content=blade_canvas, alignment=ft.Alignment(0, 0)),
        ft.Text("Worked out with the blade element method: each section of the blade uses this airfoil's own lift "
                "and drag at its own Reynolds number, with tip and hub losses. The power curve keeps the rotor at "
                "the speed set by the wind speed and tip speed ratio above. Past stall the lift and drag are rough, "
                "so treat high-wind power as a guide.", size=11, color=ft.Colors.ON_SURFACE_VARIANT),
    ], spacing=6, visible=False)
    blade_chart_box.visible = True
    blade_chart_box = ft.Container(content=blade_chart_box, bgcolor=CARD_BG, border_radius=14, padding=CARD_PAD,
                                   visible=False)

    export_dd = ft.Dropdown(label="Export as", value="stl", width=260, dense=True,
                            options=[ft.DropdownOption(key="stl", text="STL mesh (3D print, CAD)"),
                                     ft.DropdownOption(key="sw", text="SolidWorks XYZ curves (zip)"),
                                     ft.DropdownOption(key="csv", text="Station table (CSV)")])

    build_tab = tab_page([
        card([ft.Row([kind_dd, material_dd], wrap=True, spacing=8, run_spacing=8),
              build_source,
              ft.Row([fill_dd, skin_field], wrap=True, spacing=8, run_spacing=8)]),
        panel("Sizes and angles", ft.Icons.STRAIGHTEN,
              [groups["wing"], groups["blade"], groups["diffuser"]], expanded=True),
        panel("Tip airfoil", ft.Icons.SWAP_HORIZ, [tip_box], subtitle="Blend to another airfoil along the length"),
        card([ft.Container(content=build_canvas, alignment=ft.Alignment(0, 0)), build_stats]),
        blade_chart_box,
        ft.Text("Wing lift and all the strength numbers are rough checks from simple formulas (elliptical lift, "
                "a beam at the root) with typical material values. Check a real design properly before building.",
                size=11, color=MUTED),
        card([ft.Row([export_dd,
                      ft.FilledTonalButton(content="Save", icon=ft.Icons.SAVE_ALT, on_click=save_export),
                      ft.OutlinedButton(content="Share", icon=ft.Icons.SHARE, on_click=share_export)],
                     wrap=True, spacing=8, run_spacing=8),
              build_status]),
    ])

    # ---- empty / not-found message ---------------------------------------
    def set_query(text: str):
        search.value = text
        run_search(text)

    empty_text = ft.Text("", size=15, color=ft.Colors.ON_SURFACE_VARIANT)
    empty = ft.Container(
        padding=ft.Padding.symmetric(vertical=24),
        content=ft.Column(
            [
                ft.Icon(ft.Icons.FLIGHT, size=40, color=ft.Colors.with_opacity(0.4, ft.Colors.ON_SURFACE)),
                empty_text,
                ft.Row([ft.Chip(label=ft.Text(t), on_click=lambda e, t=t: set_query(t)) for t in EXAMPLES],
                       wrap=True, spacing=8, run_spacing=8, alignment=ft.MainAxisAlignment.CENTER),
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=12,
        ),
    )

    # ---- list of matches ---------------------------------------------------
    results_label = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT)
    results_col = ft.Column(spacing=0)
    results_box = ft.Column([results_label, results_col], visible=False, spacing=4)

    def sort_value(a: Airfoil):
        s = aero.summary(a.id, state["re"]) if aero.has(a.id) else None
        return None if s is None else s.get(state["sort"])

    def make_tile(a: Airfoil) -> ft.ListTile:
        bits = [a.description, f"{a.thickness:.1f}% thick"]
        if state["sort"] != "name":
            v = sort_value(a)
            if v is not None:
                bits.insert(0, f"{dict(SORTS)[state['sort']].lower()}: {v}")
        return ft.ListTile(
            title=ft.Text(a.name, weight=ft.FontWeight.W_600),
            subtitle=ft.Text("  ·  ".join(b for b in bits if b), size=12, max_lines=1,
                             overflow=ft.TextOverflow.ELLIPSIS),
            dense=True,
            selected=a is state["airfoil"],
            on_click=lambda e, a=a: select(a),
        )

    def render_results():
        matches = state["matches"]
        results_col.controls = [make_tile(a) for a in matches[:MAX_LISTED]]
        if len(matches) > MAX_LISTED:
            results_label.value = f"Showing {MAX_LISTED} of {len(matches)} matches. Type more to narrow it down."
        else:
            results_label.value = f"{len(matches)} matches"
        results_box.visible = len(matches) > 0

    def pressure_chart(s, width, p):
        alpha = state["alpha"]
        data = pressure_of(s, alpha)
        series, legend = [], []
        if data is not None:
            x, cu, cl = data
            series += [{"xs": x, "ys": [-v for v in cu], "color": LINE, "width": 2.2},
                       {"xs": x, "ys": [-v for v in cl], "color": LOWER, "width": 2.2}]
            legend += [("upper surface", LINE), ("lower surface", LOWER)]
        c = state["cmp"]
        if c is not None and aero.has(c.id):
            cd = nf_lite.pressure(aero.shape(c.id)[2], aero.re[state["re"]], alpha)
            if cd is not None:
                series += [{"xs": cd[0], "ys": [-v for v in cd[1]], "color": COMPARE, "width": 1.4, "dash": [5, 3]},
                           {"xs": cd[0], "ys": [-v for v in cd[2]], "color": COMPARE, "width": 1.4, "dash": [2, 3]}]
                legend.append((f"teal: {c.name}", COMPARE))
        unsure = p is not None and p.at(alpha)["conf"] < p.conf_ok
        chart_note.value = (f"Pressure at {alpha:+.1f}° from NeuralFoil's surface speeds: −Cp = (speed / free-stream "
                            "speed)² − 1, so up means suction. The first 1.5% of the chord at the nose isn't covered, and past stall "
                            "it is only a rough guide." + ("  NeuralFoil is unsure at this angle." if unsure else ""))
        return build_xy_chart(series, width, "x / chord", "−Cp", legend=legend,
                              empty="This airfoil has no fixed points, so there is no pressure chart.")

    # ---- behaviour ---------------------------------------------------------
    slide_clock = {"t": 0.0}

    def slide():
        """Redraw while a slider or a finger moves: only what's in view, at most about 25 times a second."""
        now = time.monotonic()
        if now - slide_clock["t"] < 0.04:
            return
        slide_clock["t"] = now
        refresh(live=False, sliding=True)

    def on_tab(e):
        state["tab"] = TAB_NAMES[int(e.control.selected_index)]
        pinned.visible = state["airfoil"] is not None and state["tab"] != "project"
        if state["airfoil"] is None:
            page.update()
            return
        refresh(live=False)

    def go_tab(name):
        tabs.selected_index = TAB_NAMES.index(name)
        state["tab"] = name
        pinned.visible = state["airfoil"] is not None and name != "project"

    def refresh(live: bool = True, sliding: bool = False):
        """Redraw from state. live=False skips new lift/drag work; sliding=True redraws only the airfoil,
        its readout and the chart (if the Charts tab is open), for smooth sliders."""
        s = current_subject()
        state["subject"] = s
        if s is None:
            page.update()
            return
        inner = inner_width()
        tab = state.get("tab", "project")
        ghosts = []
        if state["b"] is not None and not s.is_stored and state["edited"] is None and state["saved"] is None:
            ghosts = [stored_subject(state["airfoil"], True).pts, stored_subject(state["b"], True).pts]
        cmp_pts = stored_subject(state["cmp"], True).pts if state["cmp"] is not None else None
        shapes, height, tf = build_drawing(s, inner, state["alpha"], state["points"], state["details"],
                                           ghosts, big_points=state["edit"], compare_pts=cmp_pts,
                                           size={"chord": state["chord"], "unit": state["unit"]}
                                           if state["show_size"] else None)
        state["tf"] = tf
        canvas.shapes, canvas.width, canvas.height = shapes, inner, height

        name_text.value = s.name
        desc_text.value = s.description
        desc_text.visible = bool(s.description)

        if live or state["polar_for"] != (s.name, state["re"]) or (s.is_stored and state["polar"] is None):
            if live or s.is_stored:
                state["polar"], state["kv"] = compute_aero(s)
                state["polar_for"] = (s.name, state["re"])
        p, kv = state["polar"], state["kv"]
        alpha_label.value = f"Angle of attack {state['alpha']:+.1f}°"
        show_readout(s, p)
        if tab == "charts" or ALL_TABS:
            draw_chart(s, p, kv, inner)
        if tab == "flow" or ALL_TABS:
            flow_tab_view.draw(s, state["alpha"], inner, p, kv, aero.re[state["re"]],
                               lambda a, s=s: pressure_of(s, a), sliding=sliding)
        if sliding and tab == "flow":
            page.update(pinned, *flow_tab_view.live_controls)
            return
        if sliding:
            page.update(pinned, chart_canvas) if tab == "charts" or ALL_TABS else page.update(pinned)
            return

        if tab == "shape" or ALL_TABS:
            t, tx, c, cx = s.geometry()
            u = state["unit"]
            shape_stats.set([("Chord", f"{len_text(state['chord'], u)} {u}"),
                             ("Max thickness", f"{t:.1f}% at {tx:.0f}% · {len_text(state['chord'] * t / 100, u, 3)} {u}"),
                             ("Max camber", camber_text(c, cx)), ("Points", s.n_points_label)])
            show_size_fields(s)
            if state["edit"] and state["flap_on"]:
                flap_label.value = "The flap is left off while you move points by hand."
            elif state["flap_on"] and s.flap:
                flap_label.value = (f"The flapped shape is worked out along its own chord line (turned "
                                    f"{s.flap['d_alpha']:+.1f}°) and the results are given back on the original "
                                    f"chord, so the angle slider still means the angle of the original chord.")
            elif state["flap_on"] and shape_of(s) is None:
                flap_label.value = "This airfoil has no fixed points, so it can't take a flap."
            else:
                flap_label.value = ""
        if tab == "data" or ALL_TABS:
            show_data_stats(s, p, kv)
        if tab == "charts" or ALL_TABS:
            cmp_table.controls = compare_rows(s, p, kv) if p is not None else []
            cmp_clear.visible = state["cmp"] is not None
        if tab == "morph" or ALL_TABS:
            a, b = state["airfoil"], state["b"]
            if a is not None and aero.has(a.id):
                sims = similar_airfoils(a, state["re"])
                key = (a.id, b.id if b else None, state["re"])
                if similar_state.get("key") != key:
                    similar_row.controls = [ft.Chip(label=ft.Text(m.name), on_click=lambda e, m=m: set_b(m),
                                                    selected=m is b) for m in sims]
                    similar_state["key"] = key
            blend_label.value = ("Pick a second airfoil to blend with." if b is None or a is None else
                                 f"Blend: {state['t']:.0%} of the way from {a.name} to {b.name}")
            sp_label()
            draw_sweep(inner)
        if tab == "build" or ALL_TABS:
            update_build(keep_optimum=True, update=False)
        page.update()

    similar_state: dict = {}

    def show_readout(s, p):
        if p is None:
            pills.visible = False
            readout.value, readout.visible = "No lift and drag data for this airfoil.", True
            return
        v = p.at(state["alpha"])
        ld = v["cl"] / v["cd"] if v["cd"] else 0
        pills.visible = True
        pill_text["cl"].value = f"{v['cl']:.3f}"
        pill_text["cd"].value = f"{v['cd']:.4f}"
        pill_text["ld"].value = f"{ld:.0f}"
        pill_text["cm"].value = f"{v['cm']:+.3f}" if v["cm"] is not None else "–"
        notes = []
        if v["conf"] < p.conf_ok:
            notes.append("NeuralFoil is unsure at this angle")
        if state["polar_for"] != (s.name, state["re"]):
            notes.append("updating when you let go…")
        readout.value = " · ".join(notes)
        readout.visible = bool(notes)

    def show_data_stats(s, p, kv):
        if p is None:
            data_stats.set([])
        else:
            low = kv.get("low_confidence")
            stall_val = (f"{kv['stall_alpha']}°" + (" ?" if low else "")) if kv.get("stall_alpha") is not None \
                else "past 25°"
            data_stats.set([
                ("Stall angle", stall_val, STALL),
                ("Max lift", _num(kv.get("cl_max"), ".2f")),
                ("Best L/D", f"{kv['best_ld']:.0f} at {kv['best_ld_alpha']}°" if kv.get("best_ld") else "–", BEST),
                ("Min drag", f"{kv['min_cd']:.4f} at {kv['min_cd_alpha']}°" if kv.get("min_cd") else "–", MIN_CD),
                ("Zero-lift angle", _num(kv.get("zero_lift_alpha"), ".1f", "°")),
                ("Lift slope", _num(kv.get("lift_slope_per_deg"), ".3f", " /°")),
                ("Max drag 0–90° (rough)",
                 f"{kv['max_cd_0_90']:.2f} at {kv['max_cd_alpha_0_90']:.0f}°" if kv.get("max_cd_0_90") else "–"),
            ])
        slow = "" if nf_lite.available_fast() or s.is_stored else \
            " This phone has no NumPy, so morphed shapes use every second angle."
        note.value = ("Lift and drag are NeuralFoil estimates (trained on XFOIL), smooth air (Ncrit 9). "
                      + TUNNEL_NOTE + "Faded, dashed parts: NeuralFoil is unsure. "
                      "A ? after the stall angle means it is less certain. Past stall, the 0–90° curve is a rough "
                      "flat-plate estimate." + slow)

    def draw_chart(s, p, kv, inner):
        compare, compare_label, compare_color = None, "", GHOST
        if state["cmp"] is not None:
            compare = aero.polar(state["cmp"].id, state["re"])
            compare_label, compare_color = f"teal: {state['cmp'].name}", COMPARE
        elif not s.is_stored and state["airfoil"] is not None and aero.has(state["airfoil"].id):
            compare = aero.polar(state["airfoil"].id, state["re"])
            compare_label = f"grey: {state['airfoil'].name}"
        chart_note.value = ""
        if state["chart"] == "cp":
            cshapes, cheight = pressure_chart(s, inner, p)
        else:
            cshapes, cheight = build_chart(state["chart"], p, inner, state["alpha"], kv, compare, compare_label,
                                           compare_color)
        chart_canvas.shapes, chart_canvas.width, chart_canvas.height = cshapes, inner, cheight

    def select(a: Airfoil):
        if state["airfoil"] is not None and state["airfoil"] is not a:
            push_history()
        state["airfoil"] = a
        state.update(b=None, t=0.0, edited=None, saved=None)
        set_shape_p(dict(SHAPE_P0))
        blend_slider.value = 0
        morph_status.value = ""
        pinned.visible = state["tab"] != "project"
        empty.visible = False
        render_results()
        refresh()

    def run_search(text: str):
        if text.strip():
            matches = db.search(text)
        elif state["sort"] != "name":
            matches = list(db.airfoils)
        else:
            matches = []
        if state["sort"] != "name":
            matches = [m for m in matches if sort_value(m) is not None]
            matches.sort(key=sort_value, reverse=state["sort"] != "min_cd")
        state["matches"] = matches
        if matches:
            select(matches[0])           # best match appears as you type
            return
        state["airfoil"] = None
        pinned.visible = False
        results_box.visible = False
        empty.visible = True
        empty_text.value = (f"No airfoil found for “{text.strip()}”. Try another spelling."
                            if text.strip() else "Type an airfoil name to see it.")
        page.update()

    def on_search(e):
        if state["tab"] == "project" and (search.value or "").strip():
            go_tab("matches")
        run_search(search.value or "")

    def clear(e):
        search.value = ""
        run_search("")

    def on_sort(e):
        state["sort"] = sort_dd.value
        run_search(search.value or "")

    search = ft.TextField(
        hint_text="Airfoil name, e.g. NACA 2412, E387, Clark Y",
        prefix_icon=ft.Icons.SEARCH,
        suffix=ft.IconButton(icon=ft.Icons.CLEAR, on_click=clear, tooltip="Clear"),
        autofocus=True,
        filled=True,
        border_radius=14,
        on_change=on_search,
        on_submit=on_search,
    )
    sort_dd = ft.Dropdown(label="Sort matches", value="name", width=230, dense=True,
                          options=[ft.DropdownOption(key=k, text=t) for k, t in SORTS], on_select=on_sort)

    def on_resize(e):
        root.width = content_width()
        refresh(live=False)

    page.on_resize = on_resize

    modes = [ft.ThemeMode.SYSTEM, ft.ThemeMode.LIGHT, ft.ThemeMode.DARK]
    mode_icons = {ft.ThemeMode.SYSTEM: ft.Icons.BRIGHTNESS_AUTO, ft.ThemeMode.LIGHT: ft.Icons.LIGHT_MODE,
                  ft.ThemeMode.DARK: ft.Icons.DARK_MODE}

    def toggle_mode(e):
        page.theme_mode = modes[(modes.index(page.theme_mode) + 1) % 3]
        mode_btn.icon = mode_icons[page.theme_mode]
        page.update()

    mode_btn = ft.IconButton(icon=ft.Icons.BRIGHTNESS_AUTO, tooltip="Light or dark", on_click=toggle_mode)
    header = ft.Row([
        ft.Container(content=ft.Icon(ft.Icons.FLIGHT, color=ft.Colors.WHITE, size=18), bgcolor=LINE,
                     border_radius=10, padding=6),
        ft.Column([ft.Text("Airfoil Finder", size=17, weight=ft.FontWeight.BOLD),
                   ft.Text(f"{len(db):,} airfoils", size=11, color=MUTED)], spacing=0, tight=True),
        ft.Container(expand=True),
        mode_btn,
    ], spacing=10, vertical_alignment=ft.CrossAxisAlignment.CENTER)
    matches_tab = tab_page([sort_dd, empty, results_box])

    # ---- project wizard ---------------------------------------------------------
    wiz: dict = {"kind": "glider", "re": None, "last": None,
                 "values": {k: {**{f[0]: f[3] for f in d[2]}, "min_t": designer.DEFAULT_MIN_T[k]}
                            for k, d in designer.PROJECTS.items()},
                 "common": {"altitude": 0.0, "temp": ""}, "method": "any"}
    wiz_goal = hint("")
    wiz_fields = ft.Row(wrap=True, spacing=8, run_spacing=8)
    wiz_op = ft.Text("", size=13)
    wiz_status = hint("")
    wiz_method_note = hint("")
    wiz_results = ft.Column(spacing=10)

    def num_text(v):
        return f"{v:g}" if isinstance(v, (int, float)) else str(v)

    def wiz_build_fields():
        kind = wiz["kind"]
        title, goal, fields = designer.PROJECTS[kind]
        wiz_goal.value = f"Goal: {goal.lower()}."
        vals = wiz["values"][kind]

        def on_field(e, key):
            wiz["values"][kind][key] = e.control.value

        wiz_fields.controls = [
            ft.TextField(label=f"{label} ({unit})" if unit else label, value=num_text(vals[key]),
                         width=160, dense=True, keyboard_type=ft.KeyboardType.NUMBER,
                         on_change=lambda e, key=key: on_field(e, key), on_submit=lambda e: find_design(e))
            for key, label, unit, _ in fields + [("min_t", "Min thickness", "%", 0)]]

    def on_wiz_kind(e):
        wiz["kind"] = wiz_kind.value
        wiz_build_fields()
        wiz_results.controls, wiz_op.value, wiz_status.value = [], "", ""
        page.update()

    wiz_kind = ft.Dropdown(label="What are you making?", value="glider", width=280, dense=True,
                           options=[ft.DropdownOption(key=k, text=d[0]) for k, d in designer.PROJECTS.items()],
                           on_select=on_wiz_kind)

    def on_method(e):
        wiz["method"] = wiz_method.value
        wiz_method_note.value = designer.METHODS[wiz["method"]][4]
        page.update()

    wiz_method = ft.Dropdown(label="How will you make it?", value="any", width=280, dense=True,
                             options=[ft.DropdownOption(key=k, text=m[0]) for k, m in designer.METHODS.items()],
                             on_select=on_method)

    def on_common(e, key):
        wiz["common"][key] = e.control.value

    wiz_alt = ft.TextField(label="Altitude (m)", value="0", width=160, dense=True,
                           keyboard_type=ft.KeyboardType.NUMBER, on_change=lambda e: on_common(e, "altitude"))
    wiz_temp = ft.TextField(label="Air temperature (°C)", hint_text="standard", value="", width=160, dense=True,
                            keyboard_type=ft.KeyboardType.NUMBER, on_change=lambda e: on_common(e, "temp"))

    def read_project():
        """(kind, values) from the wizard, or None after showing what's wrong."""
        kind = wiz["kind"]
        vals = {}
        fields = designer.PROJECTS[kind][2] + [("min_t", "Min thickness", "%", 0)]
        for key, label, unit, _ in fields:
            raw = str(wiz["values"][kind][key]).strip().replace(",", ".")
            try:
                vals[key] = float(raw)
            except ValueError:
                wiz_status.value = f"{label} needs a number."
                return None
            if vals[key] < 0 or (vals[key] == 0 and key not in ("min_t", "speed")):
                wiz_status.value = f"{label} must be more than 0."
                return None
        try:
            vals["altitude"] = float(str(wiz["common"]["altitude"] or "0").replace(",", "."))
            t = str(wiz["common"]["temp"]).strip().replace(",", ".")
            vals["temp"] = float(t) if t else None
        except ValueError:
            wiz_status.value = "Altitude and temperature need numbers (leave the temperature empty for standard air)."
            return None
        vals["method"] = wiz["method"]
        return kind, vals

    def open_design(r, tab="data"):
        a = r["airfoil"]
        state["re"] = designer._nearest(aero, wiz["re"])
        re_dd.value = re_dd2.value = str(state["re"])
        state["alpha"] = max(ALPHA_MIN, min(ALPHA_MAX, round(r["alpha"] * 2) / 2))
        alpha_slider.value = state["alpha"]
        search.value = a.name
        state["matches"] = [a]
        go_tab(tab)
        select(a)

    def compare_design(r):
        state["cmp"] = r["airfoil"]
        go_tab("charts")
        refresh(live=False)

    def make_part(r):
        kind, vals = wiz["last"]
        bkind, fvals, note = designer.part_settings(kind, vals, r)
        open_design(r, tab="build")
        kind_dd.value = bkind
        on_kind(None)
        for k, v in fvals.items():
            if k in fields[bkind]:
                fields[bkind][k].value = f"{v:.4g}"
        both_switch.value = True
        if note == "optimum":
            use_optimum(None)
            build_status.value = ("The blade has the optimum chord and twist for your rotor at its tip speed ratio. "
                                  + build_status.value)
        else:
            update_build()
            build_status.value = note
        page.update()

    def tune_design(r):
        kind, vals = wiz["last"]
        a = r["airfoil"]
        k = list(aero.shape(a.id)[2])
        budget = 300 if nf_lite.available_fast() else 60

        def progress(used, total, best):
            if best:
                wiz_status.value = f"Fine-tuning {a.name}… {used} of {total} tries, {best['key_label']} {best['key']:.0f}."
                page.update()

        wiz_status.value = f"Fine-tuning {a.name}…"
        page.update()
        k2, before, after, used = designer.fine_tune(
            kind, vals, k, lambda kk, re: nf_lite.polar(kk, re, aero.alphas, aero.conf_ok), budget, progress)
        if after is None or before is None:
            wiz_status.value = "NeuralFoil isn't sure enough about this airfoil to fine-tune it. Try another one."
            page.update()
            return
        yu, yl = cst.heights(k2)
        open_design(after | {"airfoil": a}, tab="data")
        push_history()
        state["edited"] = (yu, yl)
        state["edited_name"] = f"{a.name} (tuned for your {designer.PROJECTS[kind][0].lower()})"
        state["saved"] = None
        morph_status.value = ""
        gain = after["key"] - before["key"]
        wiz_status.value = (f"Fine-tuned {a.name}: {before['key_label']} went from {before['key']:.0f} to "
                            f"{after['key']:.0f} in {used} tries, keeping your build rules. It's open now; save it "
                            f"in Morph > Save and load, or press Undo there to go back."
                            if gain > 0.05 else
                            f"{a.name} is already about as good as this search can make it for your project.")
        refresh()

    def result_card(i, r):
        a = r["airfoil"]
        w = inner_width() - 2 * CARD_PAD
        sub = stored_subject(a, True)
        shapes, h, _ = build_drawing(sub, w, 0.0, False, False, max_h=80)
        mini = cv.Canvas(shapes=shapes, width=w, height=h)
        badge = ft.Container(content=ft.Text(str(i + 1), size=13, weight=ft.FontWeight.BOLD, color=ft.Colors.WHITE),
                             bgcolor=BEST if i == 0 else LINE, border_radius=12, width=24, height=24,
                             alignment=ft.Alignment(0, 0))
        st = StatRow()
        st.set(r["stats"])
        extra = "  NeuralFoil is less sure of this one's stall." if r.get("low_confidence") else ""
        buttons = [ft.FilledTonalButton(content="Open", icon=ft.Icons.OPEN_IN_NEW, on_click=lambda e, r=r: open_design(r)),
                   ft.OutlinedButton(content="Make it", icon=ft.Icons.CONSTRUCTION, on_click=lambda e, r=r: make_part(r)),
                   ft.OutlinedButton(content="Fine-tune", icon=ft.Icons.AUTO_FIX_HIGH,
                                     on_click=lambda e, r=r: tune_design(r))]
        if i > 0:
            buttons.append(ft.TextButton(content="Compare", icon=ft.Icons.COMPARE_ARROWS,
                                         on_click=lambda e, r=r: compare_design(r)))
        return card([
            ft.Row([badge, ft.Text(a.name, size=16, weight=ft.FontWeight.BOLD, expand=True, max_lines=1,
                                   overflow=ft.TextOverflow.ELLIPSIS)], spacing=8),
            hint(a.description) if a.description else ft.Container(height=0),
            mini,
            ft.Text(r["reason"] + extra, size=13),
            st.row,
            ft.Row(buttons, spacing=8, wrap=True, run_spacing=6),
        ])

    def find_design(e):
        got = read_project()
        if got is None:
            page.update()
            return
        kind, vals = got
        wiz_status.value = "Checking every airfoil…"
        wiz_results.controls = []
        page.update()
        out = designer.rank(kind, vals, db, aero)
        wiz["re"], wiz["last"] = out["op"]["re"], (kind, vals)
        wiz["top"] = [r["airfoil"].name for r in out["results"]]
        wiz_op.value = out["op"]["text"]
        res = out["results"]
        rules = f" {out['ruled_out']:,} were left out by your build rules." if out["ruled_out"] else ""
        if not res:
            if out.get("method_problem"):
                wiz_status.value = out["method_problem"]
            elif out.get("best_possible_cl"):
                wiz_status.value = (f"No airfoil can give that much lift: your wing needs a lift coefficient of "
                                    f"{out['op']['cl']:.2f}, and the best one that can be built your way reaches "
                                    f"about {out['best_possible_cl']:.2f}. A bigger wing, a lighter build or more "
                                    "speed would fix it.")
            else:
                wiz_status.value = "No airfoil fits. Try a lower minimum thickness or another way of making it." + rules
        else:
            wiz_status.value = (f"Checked {out['considered']:,} airfoils at your Reynolds number.{rules} The best "
                                f"{len(res)} are below.")
        wiz_method_note.value = designer.METHODS[vals["method"]][4]
        wiz_results.controls = [result_card(i, r) for i, r in enumerate(res)]
        wiz_save_box.visible = bool(res)
        page.update()

    # ---- saved projects ---------------------------------------------------------
    def projects_file() -> Path:
        return storage_file().with_name("saved_projects.json")

    def load_projects() -> list:
        try:
            return json.loads(projects_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def write_projects(items):
        f = projects_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(items), encoding="utf-8")

    wiz_name = ft.TextField(hint_text="Name for this project", width=220, dense=True)
    saved_projects_row = ft.Row(wrap=True, spacing=6, run_spacing=6)

    def save_project(e):
        if not wiz["last"]:
            return
        kind, vals = wiz["last"]
        name = (wiz_name.value or "").strip() or f"{designer.PROJECTS[kind][0]} {time.strftime('%d %b %H:%M')}"
        top = wiz.get("top", [])
        items = [p_ for p_ in load_projects() if p_["name"] != name]
        items.append({"name": name, "kind": kind, "values": {k: v for k, v in vals.items()}, "top": top})
        try:
            write_projects(items)
            wiz_status.value = f"Saved {name}."
        except OSError as err:
            wiz_status.value = f"Couldn't save: {err}"
        render_projects()
        page.update()

    def load_project(item):
        kind = item["kind"]
        wiz["kind"] = kind
        wiz_kind.value = kind
        vals = item["values"]
        for key in wiz["values"][kind]:
            if key in vals:
                wiz["values"][kind][key] = vals[key]
        wiz["method"] = vals.get("method", "any")
        wiz_method.value = wiz["method"]
        wiz["common"] = {"altitude": vals.get("altitude", 0.0),
                         "temp": "" if vals.get("temp") is None else vals["temp"]}
        wiz_alt.value, wiz_temp.value = num_text(wiz["common"]["altitude"]), num_text(wiz["common"]["temp"])
        wiz_name.value = item["name"]
        wiz_build_fields()
        find_design(None)

    def delete_project(item):
        write_projects([p_ for p_ in load_projects() if p_["name"] != item["name"]])
        render_projects()
        page.update()

    def render_projects():
        items = load_projects()
        saved_projects_row.controls = [
            ft.Chip(label=ft.Text(f"{p_['name']}: {p_['top'][0]}" if p_.get("top") else p_["name"]),
                    on_click=lambda e, p_=p_: load_project(p_), on_delete=lambda e, p_=p_: delete_project(p_))
            for p_ in items] or [hint("None yet.")]

    wiz_save_box = ft.Row([wiz_name, ft.FilledTonalButton(content="Save project", icon=ft.Icons.BOOKMARK_ADD,
                                                          on_click=save_project)], wrap=True, visible=False)
    wiz_build_fields()
    render_projects()
    project_tab = tab_page([
        card([
            ft.Text("Find the airfoil for your project", size=16, weight=ft.FontWeight.BOLD),
            hint("Pick what you're making, type a few numbers, and the app checks every stored airfoil at "
                 "your own speed and size."),
            wiz_kind, wiz_goal, wiz_fields,
            ft.Row([ft.FilledButton(content="Find my airfoil", icon=ft.Icons.AUTO_AWESOME, on_click=find_design)]),
        ]),
        panel("Build rules and air", ft.Icons.TUNE, [
            wiz_method,
            ft.Row([wiz_alt, wiz_temp], wrap=True, spacing=8, run_spacing=8),
            hint("Higher, hotter air is thinner, so the wing needs more lift and works at a lower Reynolds number. "
                 "Leave the temperature empty for the standard value at that altitude."),
        ], subtitle="How you'll make it, altitude and temperature"),
        wiz_op,
        wiz_status,
        wiz_method_note,
        wiz_results,
        wiz_save_box,
        panel("Saved projects", ft.Icons.BOOKMARKS, [hint("Tap one to open it again; the cross deletes it."),
                                                     saved_projects_row]),
        ft.Text("Scores use NeuralFoil's lift and drag for the airfoil alone. A real wing adds drag from its tips, "
                "and NeuralFoil tends to put the stall a little late, so check the winner before you build.",
                size=11, color=MUTED),
    ])

    tabs = ft.Tabs(
        length=8,
        selected_index=0,
        expand=True,
        on_change=on_tab,
        content=ft.Column(
            expand=True,
            spacing=0,
            controls=[
                ft.TabBar(scrollable=True, tabs=[
                    ft.Tab(label="Project", icon=ft.Icons.AUTO_AWESOME),
                    ft.Tab(label="Matches", icon=ft.Icons.LIST),
                    ft.Tab(label="Shape", icon=ft.Icons.SQUARE_FOOT),
                    ft.Tab(label="Lift & drag", icon=ft.Icons.AIR),
                    ft.Tab(label="Charts", icon=ft.Icons.SHOW_CHART),
                    ft.Tab(label="Flow", icon=ft.Icons.WAVES),
                    ft.Tab(label="Morph", icon=ft.Icons.TUNE),
                    ft.Tab(label="Build", icon=ft.Icons.CONSTRUCTION),
                ]),
                ft.TabBarView(expand=True,
                              controls=[project_tab, matches_tab, shape_tab, data_tab, charts_tab, flow_tab, morph_tab,
                                        build_tab]),
            ],
        ),
    )

    root = ft.Container(
        width=content_width(),
        content=ft.Column([header, search, pinned, tabs], spacing=8, expand=True,
                          horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
    )
    page.add(ft.SafeArea(expand=True, content=ft.Row([root], alignment=ft.MainAxisAlignment.CENTER,
                                                     vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                                                     expand=True)))
    render_saved()
    run_search("")


def lan_address() -> str:
    """This computer's address on the local network (what a phone on the same Wi-Fi uses)."""
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))   # nothing is sent; it just picks the right interface
        return s.getsockname()[0]
    except OSError:
        return "your-computer-ip"
    finally:
        s.close()


if __name__ == "__main__":
    if "--phone" in sys.argv:
        port = 8550
        print("\nAirfoil Finder is running.")
        print(f"  On this computer : http://localhost:{port}")
        print(f"  On your phone    : http://{lan_address()}:{port}   (same Wi-Fi as this computer)")
        print("Press Ctrl+C here to stop.\n")
        ft.run(main, view=None, host="0.0.0.0", port=port)
    elif "--web" in sys.argv:
        ft.run(main, view=ft.AppView.WEB_BROWSER)
    else:
        ft.run(main)
