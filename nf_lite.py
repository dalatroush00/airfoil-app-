"""NeuralFoil's 'large' network, run on the phone for morphed or edited shapes.

Gives lift, drag, moment and confidence from 18 CST numbers, an angle and a Reynolds number.
Uses NumPy when it is there; otherwise plain Python (slower, so fewer angles are worked out).
NeuralFoil is MIT licensed, (c) Peter Sharpe; see NEURALFOIL_LICENSE.txt.
"""
from __future__ import annotations

import json
import math

from aero_data import Polar, _find

try:
    import numpy as _np
except Exception:          # no NumPy on this device
    _np = None

_W = None


def _weights():
    global _W
    if _W is None:
        raw = json.loads(_find("nf_large.json").read_text(encoding="utf-8"))
        if _np is not None:
            raw["layers"] = [{"w": _np.array(L["w"]), "b": _np.array(L["b"])} for L in raw["layers"]]
            raw["mean"], raw["inv_cov"] = _np.array(raw["mean"]), _np.array(raw["inv_cov"])
            ss = raw.get("surface_speed")
            if ss:
                for key in ("upper_w", "upper_b", "lower_w", "lower_b"):
                    ss[key] = _np.array(ss[key])
        _W = raw
    return _W


def _inputs(k, alpha, re, n_crit=9.0):
    a = math.radians(alpha)
    return [*k[:8], *k[8:16], k[16], k[17] * 50, math.sin(2 * a), math.cos(a), 1 - math.cos(a) ** 2,
            (math.log(re) - 12.5) / 3.5, (n_crit - 9) / 4.5, 1.0, 1.0]


def _flip(x):
    f = list(x)
    f[:8] = [-v for v in x[8:16]]
    f[8:16] = [-v for v in x[:8]]
    f[16] = -x[16]
    f[18] = -x[18]
    f[23], f[24] = x[24], x[23]
    return f


def _run_numpy(X):
    W = _weights()
    def net(x):
        h = x.T
        for i, L in enumerate(W["layers"]):
            h = L["w"] @ h + L["b"][:, None]
            if i < len(W["layers"]) - 1:
                h = h / (1 + _np.exp(-h))          # swish
        return h.T
    def maha(x):
        d = x - W["mean"]
        return _np.sum(d @ W["inv_cov"] * d, axis=1)
    X = _np.array(X)
    Xf = _np.array([_flip(list(r)) for r in X])
    y, yf = net(X), net(Xf)
    y[:, 0] -= maha(X) / 50
    yf[:, 0] -= maha(Xf) / 50
    yf[:, 1] *= -1
    yf[:, 3] *= -1
    yy = (y + yf) / 2
    conf = 1 / (1 + _np.exp(-_np.clip(yy[:, 0], -700, 700)))
    return conf.tolist(), (yy[:, 1] / 2).tolist(), _np.exp((yy[:, 2] - 2) * 2).tolist(), (yy[:, 3] / 20).tolist()


def _run_python(X):
    W = _weights()
    def net(x):
        h = x
        for i, L in enumerate(W["layers"]):
            h = [sum(wv * hv for wv, hv in zip(row, h)) + b for row, b in zip(L["w"], L["b"])]
            if i < len(W["layers"]) - 1:
                h = [v / (1 + math.exp(-max(min(v, 60), -60))) for v in h]
        return h
    def maha(x):
        d = [a - b for a, b in zip(x, W["mean"])]
        return sum(d[i] * sum(d[j] * W["inv_cov"][j][i] for j in range(25)) for i in range(25))
    out = ([], [], [], [])
    for x in X:
        xf = _flip(x)
        y, yf = net(x), net(xf)
        y[0] -= maha(x) / 50
        yf[0] -= maha(xf) / 50
        c0 = (y[0] + yf[0]) / 2
        out[0].append(1 / (1 + math.exp(-max(min(c0, 700), -700))))
        out[1].append((y[1] - yf[1]) / 4)
        out[2].append(math.exp(((y[2] + yf[2]) / 2 - 2) * 2))
        out[3].append((y[3] - yf[3]) / 40)
    return out


def available_fast() -> bool:
    return _np is not None


def polar(k: list[float], re: float, alphas: list[float], conf_ok: float = 0.3) -> Polar:
    """Lift and drag curves for a CST shape. Without NumPy only every 2nd angle is worked out."""
    use = alphas if _np is not None else alphas[::2]
    X = [_inputs(k, a, re) for a in use]
    conf, cl, cd, cm = (_run_numpy if _np is not None else _run_python)(X)
    return Polar(use, cl, cd, cm, conf, None, None, None, conf_ok)


def _hidden_python(x):
    W = _weights()
    h = x
    for L in W["layers"][:-1]:
        h = [sum(wv * hv for wv, hv in zip(row, h)) + b for row, b in zip(L["w"], L["b"])]
        h = [v / (1 + math.exp(-max(min(v, 60), -60))) for v in h]
    return h


def pressure(k: list[float], re: float, alpha: float):
    """Surface pressure at one angle, from NeuralFoil's edge speeds.

    Returns (x, cp_upper, cp_lower) with x the 32 chord positions, or None if the weights lack them.
    Cp = 1 - (ue/V)^2. Values are rough near the nose and past stall.
    """
    W = _weights()
    ss = W.get("surface_speed")
    if not ss:
        return None
    x = _inputs(k, alpha, re)
    xf = _flip(x)
    if _np is not None:
        def hid(v):
            h = _np.array(v)
            for L in W["layers"][:-1]:
                h = L["w"] @ h + L["b"]
                h = h / (1 + _np.exp(-h))
            return h
        h, hf = hid(x), hid(xf)
        up = (ss["upper_w"] @ h + ss["upper_b"] - (ss["lower_w"] @ hf + ss["lower_b"])) / 2
        lo = (ss["lower_w"] @ h + ss["lower_b"] - (ss["upper_w"] @ hf + ss["upper_b"])) / 2
        up, lo = up.tolist(), lo.tolist()
    else:
        h, hf = _hidden_python(x), _hidden_python(xf)
        def lin(w, b, v):
            return [sum(a * c for a, c in zip(row, v)) + bb for row, bb in zip(w, b)]
        uh, lh = lin(ss["upper_w"], ss["upper_b"], h), lin(ss["lower_w"], ss["lower_b"], h)
        uf, lf = lin(ss["upper_w"], ss["upper_b"], hf), lin(ss["lower_w"], ss["lower_b"], hf)
        up = [(a - b) / 2 for a, b in zip(uh, lf)]
        lo = [(a - b) / 2 for a, b in zip(lh, uf)]
    return list(ss["x"]), [1 - u * u for u in up], [1 - u * u for u in lo]
