"""Preprocessing + inferensi, identik dengan notebook (clip IQR -> standardisasi -> window -> LSTM)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
TARGET = "eyeDetection"
FS = 128  # sampling rate dataset (≈14980 sampel / 117 detik)


def load_json(path):
    p = Path(path)
    return json.load(open(p)) if p.exists() else None


def split_segments(df, mode="kronologis", n_blocks=10, ratios=(0.70, 0.15, 0.15)):
    """Sama dengan notebook. Hasil: {'train': [df,...], 'val': [...], 'test': [...]}.
    kronologis: 1 segmen per split. blok: data dipotong n_blocks blok berurutan,
    tiap blok dibagi 70/15/15 secara kronologis (tanpa shuffle)."""
    edges = [0, len(df)] if mode == "kronologis" else np.linspace(0, len(df), n_blocks + 1).astype(int)
    blocks = [df.iloc[a:b] for a, b in zip(edges[:-1], edges[1:])]
    out = {"train": [], "val": [], "test": []}
    for b in blocks:
        n = len(b)
        i1, i2 = int(n * ratios[0]), int(n * (ratios[0] + ratios[1]))
        out["train"].append(b.iloc[:i1]); out["val"].append(b.iloc[i1:i2]); out["test"].append(b.iloc[i2:])
    return out


def preprocess(df, prep):
    """Clip berdasarkan batas IQR train lalu standardisasi dengan mean/std train (dari preprocessor.json)."""
    X = df[FEATURES].astype(float)
    ix = prep["features_all"]
    lo, hi = pd.Series(prep["lo"], index=ix), pd.Series(prep["hi"], index=ix)
    mean, std = pd.Series(prep["mean"], index=ix), pd.Series(prep["std"], index=ix).replace(0, 1.0)
    return ((X.clip(lo, hi, axis=1) - mean) / std).values.astype("float32")


def make_windows(X, L):
    idx = np.arange(L - 1, len(X))
    if len(idx) == 0:
        return np.zeros((0, L, X.shape[1]), "float32"), idx
    return np.stack([X[i - L + 1:i + 1] for i in idx]).astype("float32"), idx


def predict(model, segments, prep, cfg):
    """segments: list DataFrame berurutan (window tidak melintasi batas segmen).
    Hasil: DataFrame per time step dengan p_closed, pred, (y bila ada label)."""
    if isinstance(segments, pd.DataFrame):
        segments = [segments]
    L = int(cfg["seq_len"])
    parts = []
    for seg in segments:
        seg = seg.reset_index(drop=True)
        Xw, idx = make_windows(preprocess(seg, prep)[:, cfg["feat_idx"]], L)
        if len(idx) == 0:
            continue
        prob = model.predict(Xw, verbose=0, batch_size=256).ravel()
        p = pd.DataFrame({"p_closed": prob, "pred": (prob >= 0.5).astype(int)})
        if TARGET in seg.columns:
            p["y"] = seg[TARGET].values[idx].astype(int)
        parts.append(p)
    if not parts:
        raise ValueError(f"Data minimal {L} baris berurutan (seq_len model).")
    return pd.concat(parts, ignore_index=True)
