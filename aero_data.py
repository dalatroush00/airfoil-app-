"""Fixed-point shapes, CST numbers and lift/drag data for every airfoil.

Reads aero_index.json (small, loaded once) and aero.bin (read one airfoil at a time).
Both are made by tools/build_aero_data.py. Standard library only.
"""
from __future__ import annotations

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

N_ST = 101
SHAPE_VALUES = N_ST * 2 + 18
POLAR_VALUES = 71 * 4 + 46 * 2
STATIONS = [(1 - math.cos(math.pi * i / (N_ST - 1))) / 2 for i in range(N_ST)]


def _find(name: str) -> Path:
    here = Path(__file__).resolve().parent
    for p in (here / name, here / "data" / name, Path.cwd() / name, Path.cwd() / "data" / name):
        if p.exists():
            return p
    return here / name


class Polar:
    """Lift, drag, moment and confidence against angle of attack."""

    def __init__(self, alphas, cl, cd, cm, conf, alphas90=None, cl90=None, cd90=None, conf_ok=0.3):
        self.alphas, self.cl, self.cd, self.cm, self.conf = list(alphas), list(cl), list(cd), list(cm), list(conf)
        self.alphas90, self.cl90, self.cd90 = alphas90, cl90, cd90
        self.conf_ok = conf_ok

    def at(self, alpha: float) -> dict:
        """Values at any angle (straight-line between stored angles). Past +25 deg uses the 0-90 curve."""
        a = self.alphas
        if alpha > a[-1] and self.alphas90:
            return {"cl": _lerp(self.alphas90, self.cl90, alpha), "cd": _lerp(self.alphas90, self.cd90, alpha),
                    "cm": None, "conf": 0.0, "rough": True}
        cl, cd = _lerp(a, self.cl, alpha), _lerp(a, self.cd, alpha)
        return {"cl": cl, "cd": cd, "cm": _lerp(a, self.cm, alpha), "conf": _lerp(a, self.conf, alpha), "rough": False}

    def key_values(self) -> dict:
        return key_values(self.alphas, self.cl, self.cd, self.conf, self.alphas90, self.cd90, self.conf_ok)


def _lerp(xs, ys, x):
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


def key_values(alphas, cl, cd, conf, alphas90=None, cd90=None, conf_ok=0.3) -> dict:
    """Same rules as tools/build_aero_data.py, so stored and morphed shapes are judged alike."""
    n = len(alphas)
    i0 = min(range(n), key=lambda i: abs(alphas[i]))
    stall, sure = None, False
    for i in range(i0, n):
        if conf[i] < conf_ok:
            break
        if stall is None or cl[i] > cl[stall]:
            stall = i
        elif cl[i] < cl[stall] - 0.02:
            sure = True
            break
    if not sure:
        stall = None
        for i in range(i0, n):
            if stall is None or cl[i] > cl[stall]:
                stall = i
            elif cl[i] < cl[stall] - 0.02:
                break
        if stall == n - 1:
            stall = None
    ok = [conf[i] >= conf_ok and cd[i] > 0 for i in range(n)]
    i_ld = max((i for i in range(n) if ok[i]), key=lambda i: cl[i] / cd[i], default=None)
    i_cd = min((i for i in range(n) if ok[i]), key=lambda i: cd[i], default=None)
    a0 = None
    for i in range(n - 1):
        if cl[i] <= 0 < cl[i + 1]:
            a0 = alphas[i] + (0 - cl[i]) * (alphas[i + 1] - alphas[i]) / (cl[i + 1] - cl[i])
            break
    slope = None
    if a0 is not None:
        pts = [(alphas[i], cl[i]) for i in range(n) if a0 - 2 <= alphas[i] <= a0 + 5]
        if len(pts) >= 4:
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            sxx = sum((p[0] - mx) ** 2 for p in pts)
            slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx else None
    out = {
        "stall_alpha": alphas[stall] if stall is not None else None,
        "cl_max": cl[stall] if stall is not None else None,
        "best_ld_alpha": alphas[i_ld] if i_ld is not None else None,
        "best_ld": cl[i_ld] / cd[i_ld] if i_ld is not None else None,
        "min_cd_alpha": alphas[i_cd] if i_cd is not None else None,
        "min_cd": cd[i_cd] if i_cd is not None else None,
        "zero_lift_alpha": a0, "lift_slope_per_deg": slope,
        "max_cd_alpha_0_90": None, "max_cd_0_90": None, "low_confidence": not sure,
    }
    if alphas90 and cd90:
        j = max(range(len(cd90)), key=lambda j: cd90[j])
        out["max_cd_alpha_0_90"], out["max_cd_0_90"] = alphas90[j], cd90[j]
    return out


class AeroData:
    def __init__(self):
        idx = json.loads(_find("aero_index.json").read_text(encoding="utf-8"))
        self.re: list[int] = idx["re"]
        self.alphas: list[float] = idx["alphas"]
        self.alphas90: list[float] = idx["alphas90"]
        self.conf_ok: float = idx.get("conf_ok", 0.3)
        self.about: str = idx.get("about", "")
        self.quality: list[int] = idx["quality"]
        self.deviation: list = idx.get("deviation", [])
        self.fields: list[str] = idx["summary_fields"]
        self._summary: list = idx["summary"]
        self._pos = {aid: i for i, aid in enumerate(idx["ids"])}
        self._bin = _find("aero.bin")
        self._record = (SHAPE_VALUES + POLAR_VALUES * len(self.re)) * 2

    def has(self, airfoil_id: str) -> bool:
        i = self._pos.get(airfoil_id)
        return i is not None and self.quality[i] != 2

    def _read(self, i: int, start: int, count: int) -> tuple:
        with open(self._bin, "rb") as f:
            f.seek(i * self._record + start * 2)
            return struct.unpack(f"<{count}e", f.read(count * 2))

    @lru_cache(maxsize=64)
    def shape(self, airfoil_id: str):
        """(upper heights, lower heights, 18 CST numbers) at the 101 fixed stations."""
        v = self._read(self._pos[airfoil_id], 0, SHAPE_VALUES)
        return list(v[:N_ST]), list(v[N_ST:2 * N_ST]), list(v[2 * N_ST:])

    @lru_cache(maxsize=128)
    def polar(self, airfoil_id: str, re_index: int) -> Polar:
        v = self._read(self._pos[airfoil_id], SHAPE_VALUES + POLAR_VALUES * re_index, POLAR_VALUES)
        a = 71
        return Polar(self.alphas, v[:a], v[a:2 * a], v[2 * a:3 * a], v[3 * a:4 * a],
                     self.alphas90, list(v[4 * a:4 * a + 46]), list(v[4 * a + 46:]), self.conf_ok)

    def summary(self, airfoil_id: str, re_index: int) -> dict | None:
        row = self._summary[self._pos[airfoil_id]][re_index]
        if row is None:
            return None
        d = dict(zip(self.fields, row))
        d["low_confidence"] = bool(d.get("low_confidence"))
        return d

    def ids(self):
        return [aid for aid, i in self._pos.items() if self.quality[i] != 2]
