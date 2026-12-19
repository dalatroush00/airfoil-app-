"""Build aero.bin and aero_index.json from airfoils.json.

Run on a computer (not on the phone):
    pip install numpy aerosandbox neuralfoil
    python tools/build_aero_data.py

For every airfoil this stores:
  * the shape at 101 fixed stations per surface (cosine spacing, chord 0..1),
  * 18 Kulfan (CST) shape numbers (8 upper, 8 lower, leading-edge weight, TE thickness),
  * NeuralFoil lift / drag / moment / confidence from -10 to +25 deg (0.5 deg steps),
  * a 0..90 deg lift and drag curve (NeuralFoil blended with flat-plate physics, a rough estimate),
at 7 Reynolds numbers, plus the key angles (stall, best L/D, minimum drag, zero lift, max drag).

Binary layout (little-endian float16, one record per airfoil, same order as airfoils.json):
    yu[101] yl[101] kulfan[18]                         (shape block, 220 values)
    then for each Reynolds number:
        CL[71] CD[71] CM[71] CONF[71] CL90[46] CD90[46]   (polar block, 376 values)
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import aerosandbox as asb
import neuralfoil as nf

ROOT = Path(__file__).resolve().parent.parent
N_STATIONS = 101
RE_LIST = [50_000, 100_000, 250_000, 500_000, 1_000_000, 3_000_000, 10_000_000]
ALPHAS = np.round(np.arange(-10, 25.001, 0.5), 2)          # 71 angles
ALPHAS_90 = np.round(np.arange(0, 90.001, 2), 2)           # 46 angles
MODEL = "large"
N_CRIT = 9.0
CONF_OK = 0.3          # below this NeuralFoil is unsure; such points are drawn faded

STATIONS = (1 - np.cos(np.pi * np.arange(N_STATIONS) / (N_STATIONS - 1))) / 2


def r(v, nd=3):
    return None if v is None or not math.isfinite(float(v)) else round(float(v), nd)


def key_values(cl, cd, cf, cd90):
    """Key angles from one polar. Returns (values, flags) with flags marking low-confidence picks."""
    i0 = int(np.argmin(np.abs(ALPHAS)))
    # Stall: walk up from 0 deg while NeuralFoil is confident; stall = last peak before lift drops.
    stall, sure = None, False
    for i in range(i0, len(ALPHAS)):
        if cf[i] < CONF_OK:
            break
        if stall is None or cl[i] > cl[stall]:
            stall = i
        elif cl[i] < cl[stall] - 0.02:
            sure = True
            break
    if not sure:                       # fall back: first peak ignoring confidence
        stall = None
        for i in range(i0, len(ALPHAS)):
            if stall is None or cl[i] > cl[stall]:
                stall = i
            elif cl[i] < cl[stall] - 0.02:
                break
        if stall == len(ALPHAS) - 1:
            stall = None
    ok = cf >= CONF_OK
    ld = np.where(ok & (cd > 0), cl / np.maximum(cd, 1e-6), -np.inf)
    i_ld = int(np.argmax(ld)) if np.isfinite(ld.max()) else None
    cdm = np.where(ok, cd, np.inf)
    i_cd = int(np.argmin(cdm)) if np.isfinite(cdm.min()) else None
    # zero-lift angle: first sign change of CL going up from -10 deg, interpolated
    a0 = None
    for i in range(len(ALPHAS) - 1):
        if cl[i] <= 0 < cl[i + 1]:
            a0 = ALPHAS[i] + (0 - cl[i]) * (ALPHAS[i + 1] - ALPHAS[i]) / (cl[i + 1] - cl[i])
            break
    slope = None
    if a0 is not None:
        m = (ALPHAS >= a0 - 2) & (ALPHAS <= a0 + 5)
        if m.sum() >= 4:
            slope = float(np.polyfit(ALPHAS[m], cl[m], 1)[0])
    j = int(np.argmax(cd90))
    vals = [
        r(ALPHAS[stall], 1) if stall is not None else None, r(cl[stall]) if stall is not None else None,
        r(ALPHAS[i_ld], 1) if i_ld is not None else None, r(ld[i_ld], 1) if i_ld is not None else None,
        r(ALPHAS[i_cd], 1) if i_cd is not None else None, r(cd[i_cd], 5) if i_cd is not None else None,
        r(a0, 2), r(slope, 4),
        r(ALPHAS_90[j], 0), r(cd90[j], 3),
    ]
    return vals, (0 if sure else 1)


def main() -> int:
    data = json.loads((ROOT / "airfoils.json").read_text(encoding="utf-8"))
    airfoils = data["airfoils"]
    out = bytearray()
    ids, quality, dev, summary = [], [], [], []
    t0 = time.time()
    n_bad = 0
    for n, a in enumerate(airfoils):
        ids.append(a["id"])
        q = 0
        try:
            xy = np.array(a["xy"], dtype=float).reshape(-1, 2)
            af = asb.Airfoil(name=a["id"], coordinates=xy).normalize()
            camber = af.local_camber(x_over_c=STATIONS)
            thick = af.local_thickness(x_over_c=STATIONS)
            yu, yl = camber + thick / 2, camber - thick / 2
            yu[0] = yl[0] = 0.0
            if not (np.all(np.isfinite(yu)) and np.all(np.isfinite(yl))) or np.any(yu < yl - 1e-6):
                raise ValueError("bad surfaces")
            # how far the 101-station shape strays from the original points (chord fractions)
            pts = af.coordinates
            ile = int(np.argmin(pts[:, 0]))
            up, lo = pts[: ile + 1][::-1], pts[ile:]
            e = max(
                float(np.max(np.abs(np.interp(up[:, 0], STATIONS, yu) - up[:, 1]))),
                float(np.max(np.abs(np.interp(lo[:, 0], STATIONS, yl) - lo[:, 1]))),
            )
            if e > 0.001:
                q = 1
            k = af.to_kulfan_airfoil(n_weights_per_side=8).kulfan_parameters
            kul = np.concatenate([k["upper_weights"], k["lower_weights"],
                                  [k["leading_edge_weight"], k["TE_thickness"]]])
        except Exception:
            q, e = 2, None
            yu = yl = np.zeros(N_STATIONS)
            kul = np.zeros(18)
        quality.append(q)
        dev.append(r(e, 5) if e is not None else None)
        out += struct.pack(f"<{N_STATIONS * 2 + 18}e", *yu, *yl, *kul)

        per_re = []
        for re in RE_LIST:
            if q == 2:
                block = np.zeros(376)
                per_re.append(None)
            else:
                kp = {"upper_weights": kul[:8], "lower_weights": kul[8:16],
                      "leading_edge_weight": kul[16], "TE_thickness": kul[17]}
                o = nf.get_aero_from_kulfan_parameters(kp, ALPHAS, re, n_crit=N_CRIT, model_size=MODEL)
                kaf = asb.KulfanAirfoil(name=a["id"], **kp)
                o90 = kaf.get_aero_from_neuralfoil(alpha=ALPHAS_90, Re=re, n_crit=N_CRIT,
                                                   model_size=MODEL, include_360_deg_effects=True)
                cl, cd, cm, cf = (np.asarray(o[k_], float) for k_ in ("CL", "CD", "CM", "analysis_confidence"))
                cl90, cd90 = np.asarray(o90["CL"], float), np.asarray(o90["CD"], float)
                vals, flag = key_values(cl, cd, cf, cd90)
                per_re.append(vals + [flag])
                block = np.concatenate([cl, cd, cm, cf, cl90, cd90])
            out += struct.pack("<376e", *np.clip(block, -60000, 60000))
        summary.append(per_re)
        n_bad += q == 2
        if n % 200 == 0:
            print(f"{n}/{len(airfoils)}  {time.time() - t0:.0f}s", flush=True)

    (ROOT / "aero.bin").write_bytes(bytes(out))
    index = {
        "format": 1,
        "about": "Shapes resampled to 101 cosine-spaced stations per surface; Kulfan CST fit; "
                 "polars from NeuralFoil " + nf.__version__ + " (model '" + MODEL + "', Ncrit 9). "
                 "0-90 deg curves blend NeuralFoil with flat-plate physics and are rough estimates.",
        "stations": N_STATIONS, "re": RE_LIST, "alphas": ALPHAS.tolist(), "alphas90": ALPHAS_90.tolist(),
        "conf_ok": CONF_OK,
        "summary_fields": ["stall_alpha", "cl_max", "best_ld_alpha", "best_ld", "min_cd_alpha", "min_cd",
                           "zero_lift_alpha", "lift_slope_per_deg", "max_cd_alpha_0_90", "max_cd_0_90",
                           "low_confidence"],
        "ids": ids, "quality": quality, "deviation": dev, "summary": summary,
    }
    (ROOT / "aero_index.json").write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    print(f"done: {len(airfoils)} airfoils, {n_bad} left out, {len(out) / 1e6:.1f} MB, {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
