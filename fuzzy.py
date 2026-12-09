"""Fuzzy Inference System Mamdani — salinan persis dari notebook (sel 9).

Input : p_closed (probabilitas LSTM) dan closed_ratio (rasio prediksi closed ±1 detik terakhir)
Output: skor 0–100 -> Awake / Transition / Drowsiness Indication
"""
import numpy as np

U = np.linspace(0, 100, 501)
OUT_NAMES = ["Awake", "Transition", "Drowsiness Indication"]


def trap(x, a, b, c, d):
    x = np.asarray(x, float)
    l = np.where(b > a, (x - a) / max(b - a, 1e-9), (x >= a).astype(float))
    r = np.where(d > c, (d - x) / max(d - c, 1e-9), (x <= d).astype(float))
    return np.clip(np.minimum(l, r), 0, 1)


def tri(x, a, b, c):
    return trap(x, a, b, b, c)


IN_MF = {
    "Low": lambda x: trap(x, 0, 0, .3, .5),
    "Medium": lambda x: tri(x, .3, .5, .7),
    "High": lambda x: trap(x, .5, .7, 1, 1),
}
OUT_MF = {
    "Awake": trap(U, 0, 0, 20, 40),
    "Transition": tri(U, 30, 50, 70),
    "Drowsiness Indication": trap(U, 60, 80, 100, 100),
}
RULES = [
    ("Low", "Low", "Awake"), ("Low", "Medium", "Awake"), ("Low", "High", "Transition"),
    ("Medium", "Low", "Awake"), ("Medium", "Medium", "Transition"), ("Medium", "High", "Drowsiness Indication"),
    ("High", "Low", "Transition"), ("High", "Medium", "Drowsiness Indication"), ("High", "High", "Drowsiness Indication"),
]


def fuzzy_infer(p_closed, closed_ratio, return_details=False):
    p = np.atleast_1d(np.asarray(p_closed, float))
    r = np.atleast_1d(np.asarray(closed_ratio, float))
    st = {k: np.zeros_like(p) for k in OUT_NAMES}
    fire = []
    for a, b, o in RULES:
        w = np.minimum(IN_MF[a](p), IN_MF[b](r))            # AND = min
        fire.append(w)
        st[o] = np.maximum(st[o], w)                         # agregasi = max
    agg = np.zeros((len(p), len(U)))
    for k in OUT_NAMES:
        agg = np.maximum(agg, np.minimum(st[k][:, None], OUT_MF[k][None, :]))  # implikasi = min
    area = agg.sum(1)
    score = np.where(area > 1e-9, (agg * U).sum(1) / np.maximum(area, 1e-9), 50.0)  # centroid
    mu = np.stack([np.interp(score, U, OUT_MF[k]) for k in OUT_NAMES], 1)
    label = np.array(OUT_NAMES)[mu.argmax(1)]
    if return_details:
        return score, label, {"rule_strength": np.stack(fire, 1), "aggregated": agg}
    return score, label


def rolling_ratio(pred, window=128):
    s = np.cumsum(np.insert(np.asarray(pred, float), 0, 0))
    o = np.empty(len(pred))
    for i in range(len(o)):
        lo = max(0, i + 1 - window)
        o[i] = (s[i + 1] - s[lo]) / (i + 1 - lo)
    return o
