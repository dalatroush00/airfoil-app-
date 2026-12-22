"""Check NeuralFoil's stall angle and max lift against wind tunnel tests.

Reference: Abbott & von Doenhoff, "Theory of Wing Sections" (1949), smooth NACA 4- and 5-digit sections
at a Reynolds number of 6 million, as digitised against thickness in D. Ciliberti's
"Airfoil experimental database" (https://github.com/dciliberti/experimentalAirfoilDatabase, GPL-3.0).
That file is downloaded when this runs and is not shipped with the app; only the comparison is kept.

Run with NeuralFoil and h5py installed:  python tools/check_wind_tunnel.py
Writes docs/wind_tunnel_check.md and the summary in wind_tunnel_check.json.
"""
import io
import json
import sys
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import neuralfoil as nf

here = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(here))
from aero_data import AeroData, key_values      # noqa: E402
from airfoil_db import AirfoilDB                  # noqa: E402

URL = ("https://raw.githubusercontent.com/dciliberti/experimentalAirfoilDatabase/master/src/Database/"
       "AerodinamicParameters_vs_t_vs_FamilyOfWingSection.h5")
RE = 6e6
FAMILIES = {4.0: ("NACA 4-digit, symmetric", ["NACA 0006", "NACA 0008", "NACA 0009", "NACA 0010", "NACA 0012"]),
            4.1: ("NACA 4-digit, cambered (24xx)", ["NACA 2408", "NACA 2410", "NACA 2412", "NACA 2415", "NACA 2418",
                                                    "NACA 2421", "NACA 2424"]),
            5.0: ("NACA 5-digit (230xx)", ["NACA 23012", "NACA 23015", "NACA 23018", "NACA 23021", "NACA 23024"])}


def curve(f, name, family):
    fams = list(np.ravel(f[name]["var_0"][()]))
    j = fams.index(family)
    return np.ravel(f[name]["var_1"][()][:, j]), np.ravel(f[name]["data"][()][:, j])


def main():
    raw = urllib.request.urlopen(URL, timeout=60).read()
    f = h5py.File(io.BytesIO(raw), "r")
    ad, db = AeroData(), AirfoilDB()
    alphas = [a / 2 for a in range(-20, 51)]
    rows, d_stall, d_clmax = [], [], []
    for fam, (label, names) in FAMILIES.items():
        ts, st = curve(f, "alpha_stall", fam)
        tc, cm = curve(f, "Cl_max", fam)
        for name in names:
            hits = [a for a in db.search(name) if a.name.upper().replace(" ", "") == name.replace(" ", "")]
            if not hits or not ad.has(hits[0].id):
                continue
            a = hits[0]
            t = a.thickness
            if not (ts[0] <= t <= ts[-1]):
                continue
            yu, yl, k = ad.shape(a.id)
            kp = {"upper_weights": np.array(k[:8]), "lower_weights": np.array(k[8:16]),
                  "leading_edge_weight": k[16], "TE_thickness": k[17]}
            r = nf.get_aero_from_kulfan_parameters(kp, np.array(alphas), RE, model_size="large")
            kv = key_values(alphas, list(r["CL"]), list(r["CD"]), list(r["analysis_confidence"]))
            exp_st, exp_cl = float(np.interp(t, ts, st)), float(np.interp(t, tc, cm))
            if kv["stall_alpha"] is None:
                continue
            d_stall.append(kv["stall_alpha"] - exp_st)
            d_clmax.append(kv["cl_max"] - exp_cl)
            rows.append((label, a.name, t, exp_st, kv["stall_alpha"], exp_cl, kv["cl_max"]))
    fam_sum = {}
    for label, *_ in rows:
        sel = [(r[4] - r[3], r[6] - r[5]) for r in rows if r[0] == label]
        fam_sum[label] = {"n": len(sel), "stall_mean": float(np.mean([x for x, _ in sel])),
                          "clmax_mean": float(np.mean([y for _, y in sel]))}
    summary = {"re": RE, "n": len(rows), "families": fam_sum,
               "stall_mean": float(np.mean(d_stall)), "stall_abs": float(np.mean(np.abs(d_stall))),
               "clmax_mean": float(np.mean(d_clmax)), "clmax_abs": float(np.mean(np.abs(d_clmax)))}
    lines = ["# Stall angle and max lift: NeuralFoil against wind tunnel tests", "",
             "Smooth NACA sections at a Reynolds number of 6 million. Tunnel values: Abbott & von Doenhoff, "
             "*Theory of Wing Sections* (1949), read from D. Ciliberti's digitised family curves "
             "(GPL-3.0, not shipped with the app). App values: NeuralFoil 'large', Ncrit 9, on the app's "
             "fixed-point shapes, with the app's own stall rule.", "",
             "| Family | Airfoil | Thickness | Tunnel stall | App stall | Tunnel max lift | App max lift |",
             "|---|---|---|---|---|---|---|"]
    for label, name, t, es, ns, ec, nc in rows:
        lines.append(f"| {label} | {name} | {t:.0f}% | {es:.1f}° | {ns:.1f}° | {ec:.2f} | {nc:.2f} |")
    lines += ["", f"Over {summary['n']} airfoils the app's stall angle is {summary['stall_mean']:+.1f}° off on "
              f"average ({summary['stall_abs']:.1f}° typical size), and max lift {summary['clmax_mean']:+.2f} "
              f"({summary['clmax_abs']:.2f} typical size).", ""] + [
              f"- {k}: stall {v['stall_mean']:+.1f}°, max lift {v['clmax_mean']:+.2f} over {v['n']} airfoils"
              for k, v in fam_sum.items()] + [
              "", "The tunnel values are family curves read off printed charts, so each one carries its own "
              "reading error of a few tenths of a degree."]
    (here / "docs").mkdir(exist_ok=True)
    (here / "docs" / "wind_tunnel_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (here / "wind_tunnel_check.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
