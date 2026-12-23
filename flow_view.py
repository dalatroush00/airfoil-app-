"""The Flow tab: streamlines and surface pressure from the panel method in flow.py.

main.py hands over its drawing helpers, so this file doesn't import main (that would load the app twice).
"""
from __future__ import annotations

import math
import time

import flet as ft
import flet.canvas as cv

import flow

# streamline colour by local speed / free-stream speed
SPEED_BANDS = [
    (0.80, ft.Colors.BLUE_400),
    (0.95, ft.Colors.LIGHT_BLUE_300),
    (1.05, ft.Colors.with_opacity(0.75, ft.Colors.GREY_500)),
    (1.25, ft.Colors.AMBER_400),
    (1.50, ft.Colors.ORANGE_400),
    (1e9, ft.Colors.RED_400),
]
STAG = ft.Colors.GREEN_500
X_LO, X_HI, Y_HALF = -0.45, 1.45, 0.42      # picture window, in chords, measured from the quarter chord


def _band(speed):
    for i, (top, _) in enumerate(SPEED_BANDS):
        if speed < top:
            return i
    return len(SPEED_BANDS) - 1


class FlowView:
    def __init__(self, h: dict):
        """h: helpers from main.py (card, hint, StatRow, build_xy_chart, rotate, path, stroke, text, colours)."""
        self.h = h
        self.canvas = cv.Canvas(shapes=[], width=300, height=200)
        self.cp_canvas = cv.Canvas(shapes=[], width=300, height=230)
        self.stats = h["StatRow"]()
        self.nf_switch = ft.Switch(label="Show NeuralFoil's pressure too (with friction)", value=True,
                                   on_change=lambda e: self.on_change and self.on_change())
        self.warn = ft.Text("", size=12, color=ft.Colors.AMBER_700, visible=False)
        self.cp_note = h["hint"]("")
        self.on_change = None
        self._sol_key = None
        self._sol = None
        self._lines_key = None
        self._lines = None
        self.last_ms = 0.0
        hint, card = h["hint"], h["card"]
        self.controls = [
            card([
                ft.Text("Flow around the airfoil", size=16, weight=ft.FontWeight.BOLD),
                hint("Streamlines at the angle you set, worked out on this phone with a panel method (the same "
                     "idea as XFOIL). Colour shows the local air speed: blue is slower than the oncoming air, "
                     "orange and red are faster. The green dot is where the air splits at the nose."),
                ft.Container(content=self.canvas, alignment=ft.Alignment(0, 0)),
                self.warn,
            ]),
            card([
                ft.Text("Pressure along the surface", size=14, weight=ft.FontWeight.W_600),
                ft.Container(content=self.cp_canvas, alignment=ft.Alignment(0, 0)),
                self.nf_switch,
                self.cp_note,
            ]),
            card([self.stats.row]),
            ft.Text("This view treats the air as frictionless, so it has no drag and never stalls: lift just "
                    "keeps rising with angle. Below stall its pressure and lift are a good guide (checked against "
                    "exact solutions, lift within 0.1%). Real air, with friction, gives a little less lift; "
                    "for drag, stall and max lift use the Lift & drag tab (NeuralFoil).",
                    size=11, color=ft.Colors.ON_SURFACE_VARIANT),
        ]

    @property
    def live_controls(self):
        """What changes while the angle slider moves."""
        return [self.canvas, self.cp_canvas, self.stats.row, self.warn, self.cp_note]

    # ---- working it out ----------------------------------------------------
    def solution(self, pts):
        key = hash(tuple((round(x, 6), round(y, 6)) for x, y in pts))
        if key != self._sol_key:
            self._sol = flow.solve(pts)
            self._sol_key = key
            self._lines_key = None
        return self._sol

    def lines(self, sol, alpha, quick):
        key = (self._sol_key, round(alpha, 2), quick)
        if key != self._lines_key:
            n = (9 if flow.available_fast() else 5) if quick else None
            self._lines = sol.streamlines(alpha, n_lines=n, window=(X_LO - 0.05, X_HI + 0.05, Y_HALF))
            self._lines_key = key
        return self._lines

    # ---- drawing -------------------------------------------------------------
    def draw(self, subject, alpha, width, polar=None, kv=None, re=None, nf_pressure=None, sliding=False):
        h = self.h
        t0 = time.monotonic()
        try:
            sol = self.solution(subject.pts)
        except Exception as ex:          # a shape the solver can't take; say so rather than crash
            self.canvas.shapes, self.canvas.width = [h["text"](10, 10, f"Couldn't work out the flow: {ex}")], width
            self.cp_canvas.shapes = []
            self.stats.set([])
            return
        r = sol.at(alpha)
        # a quick, coarser set of streamlines while the slider moves, if the full set is slow here
        quick = sliding and self.last_ms > 60
        lines = self.lines(sol, alpha, quick)
        self._picture(subject, sol, r, lines, alpha, width)
        self._pressure(r, alpha, width, polar, nf_pressure)
        self._stats(sol, r, alpha, polar, re)
        stall = kv.get("stall_alpha") if kv else None
        if stall is not None and alpha > stall:
            self.warn.value = (f"Past NeuralFoil's stall angle ({stall:g}°) real air leaves the top surface, so this "
                               "picture shows more lift and smoother flow than you'd really get.")
            self.warn.visible = True
        elif alpha < -6:
            self.warn.value = "At a big negative angle the air may leave the lower surface, which this view can't show."
            self.warn.visible = True
        else:
            self.warn.visible = False
        if not sliding:
            self.last_ms = (time.monotonic() - t0) * 1000

    def _picture(self, subject, sol, r, lines, alpha, width):
        h = self.h
        pad = 8
        height = max(150.0, min(320.0, width * 2 * Y_HALF / (X_HI - X_LO)))
        scale = min((width - 2 * pad) / (X_HI - X_LO), (height - 2 * pad) / (2 * Y_HALF))
        x_mid = pad + (width - 2 * pad) / 2
        cx_w = (X_LO + X_HI) / 2
        qx = sol.x_le + 0.25 * sol.chord
        ca, sa = math.cos(math.radians(alpha)), math.sin(math.radians(alpha))

        def to_screen(x, y):
            # airfoil frame -> wind frame (nose tilted up by alpha) -> screen
            dx, dy = x - qx, y
            wx, wy = dx * ca + dy * sa, -dx * sa + dy * ca
            return x_mid + (wx - cx_w) * scale, height / 2 - wy * scale

        def visible(sx, sy):
            return -2 <= sx <= width + 2 and -2 <= sy <= height + 2

        runs = [[] for _ in SPEED_BANDS]
        for ln in lines:
            cur, band = [], None
            for x, y, sp in ln:
                p = to_screen(x, y)
                if not visible(*p):
                    if len(cur) > 1:
                        runs[band].append(cur)
                    cur, band = [], None
                    continue
                b = _band(sp)
                if band is None:
                    cur, band = [p], b
                elif b != band:
                    cur.append(p)
                    runs[band].append(cur)
                    cur, band = [p], b
                else:
                    cur.append(p)
            if len(cur) > 1:
                runs[band].append(cur)
        shapes = []
        for (_, color), rs in zip(SPEED_BANDS, runs):
            if rs:
                shapes.append(h["multi"](rs, h["stroke"](color, 1.6)))
        outline = [to_screen(x, y) for x, y in subject.pts]
        shapes += [h["path"](outline + [outline[0]], ft.Paint(color=h["FILL"], style=ft.PaintingStyle.FILL)),
                   h["path"](outline + [outline[0]], h["stroke"](h["LINE"], 2))]
        if r["stag"] is not None:
            sx, sy = to_screen(*r["stag"])
            shapes.append(cv.Circle(x=sx, y=sy, radius=4, paint=ft.Paint(color=STAG, style=ft.PaintingStyle.FILL)))
        shapes.append(h["text"](6, height - 16, "slower", SPEED_BANDS[0][1], 10, True))
        shapes.append(h["text"](50, height - 16, "faster", SPEED_BANDS[-1][1], 10, True))
        shapes.append(h["text"](width - 58, 6, f"{alpha:+.1f}°", h["LINE"], 12, True))
        self.canvas.shapes, self.canvas.width, self.canvas.height = shapes, width, height

    def _pressure(self, r, alpha, width, polar, nf_pressure):
        h = self.h
        series = [{"xs": r["x_upper"], "ys": [-v for v in r["cp_upper"]], "color": h["LINE"], "width": 2.2},
                  {"xs": r["x_lower"], "ys": [-v for v in r["cp_lower"]], "color": h["LOWER"], "width": 2.2}]
        legend = [("upper surface", h["LINE"]), ("lower surface", h["LOWER"])]
        nf_shown = False
        if self.nf_switch.value and nf_pressure is not None:
            try:
                d = nf_pressure(alpha)
            except Exception:
                d = None
            if d is not None:
                x, cu, cl = d
                series += [{"xs": x, "ys": [-v for v in cu], "color": h["LINE"], "width": 1.2, "dash": [4, 3]},
                           {"xs": x, "ys": [-v for v in cl], "color": h["LOWER"], "width": 1.2, "dash": [4, 3]}]
                legend.append(("dashed: NeuralFoil", h["AXIS_TEXT"]))
                nf_shown = True
        i = min(range(len(r["cp_upper"])), key=lambda k: r["cp_upper"][k])
        marks = [(r["x_upper"][i], -r["cp_upper"][i], h["NOW"], "")]          # the dot is the peak suction
        shapes, height = h["build_xy_chart"](series, width, "x / chord", "−Cp", marks=marks, legend=legend)
        self.cp_canvas.shapes, self.cp_canvas.width, self.cp_canvas.height = shapes, width, height
        unsure = polar is not None and polar.at(alpha)["conf"] < polar.conf_ok
        self.cp_note.value = (
            "Up means suction: −Cp = (local speed / oncoming speed)² − 1. The amber dot is the peak suction. "
            "Solid lines: frictionless panel method."
            + (" Dashed: NeuralFoil, with the boundary layer, which smooths the peak and loses some suction "
               "near the tail." if nf_shown else "")
            + (" NeuralFoil is unsure at this angle." if nf_shown and unsure else ""))

    def _stats(self, sol, r, alpha, polar, re):
        items = [("Lift, frictionless", f"{r['cl']:.3f}")]
        if polar is not None:
            v = polar.at(alpha)
            items.append((f"Lift, NeuralFoil{f' at Re {re:,}' if re else ''}", f"{v['cl']:.3f}"))
        a0 = sol.zero_lift_alpha()
        thin = 2 * math.pi * math.radians(alpha - flow.thin_airfoil_alpha0(sol))
        items += [
            ("Thin-airfoil theory", f"{thin:.3f}"),
            ("Zero-lift angle", f"{a0:+.2f}°"),
            ("Lift slope", f"{sol.lift_slope():.4f} /°"),
            ("Moment about ¼ chord", f"{r['cm']:+.3f}"),
            ("Lowest Cp (peak suction)", f"{r['cp_min']:.2f}"),
        ]
        if r["stag"] is not None:
            xs = (r["stag"][0] - sol.x_le) / sol.chord * 100
            side = "below" if r["stag"][1] < 0 else "above"
            items.append(("Air splits at", f"{xs:.1f}% chord, {side}" if xs >= 0.05 else "the nose"))
        self.stats.set(items)
