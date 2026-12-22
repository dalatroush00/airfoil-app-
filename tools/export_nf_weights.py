"""Add NeuralFoil's surface-speed outputs to nf_large.json (for the pressure chart).

nf_large.json already holds the 'large' network with only its first 4 outputs (confidence, CL, CD, CM).
This adds the rows of the last layer that give the edge speed ue/V at 32 points on each surface,
and the x positions of those points. Run with NeuralFoil installed:  python tools/export_nf_weights.py
"""
import json
from pathlib import Path

import numpy as np
import neuralfoil as nf

here = Path(__file__).resolve().parent.parent
path = here / "nf_large.json"
d = json.loads(path.read_text(encoding="utf-8"))
z = np.load(Path(nf.__file__).parent / "nn_weights_and_biases" / "nn-large.npz")
w, b = z["net.8.weight"], z["net.8.bias"]
assert np.allclose(np.array(d["layers"][-1]["w"]), w[:4]), "nf_large.json is from another network"
N = len(nf.bl_x_points)
up = list(range(6 + 2 * N, 6 + 3 * N))
lo = list(range(6 + 5 * N, 6 + 6 * N))
d["surface_speed"] = {"x": [float(v) for v in nf.bl_x_points],
                      "upper_w": w[up].astype(float).tolist(), "upper_b": b[up].astype(float).tolist(),
                      "lower_w": w[lo].astype(float).tolist(), "lower_b": b[lo].astype(float).tolist()}
d["about"] = ("NeuralFoil 0.3.3 'large' network (MIT licence, Peter Sharpe). Keeps the first 4 outputs "
              "(confidence, CL, CD, CM) and, under surface_speed, the edge speed ue/V at 32 points per surface.")
path.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
print("wrote", path, path.stat().st_size, "bytes")
