"""
meal_estimator_nn_paper.py
--------------------------
Exact implementation of the 32 input features from Supplementary Table 1 and
the multi-output neural network from Supplementary Fig. 1 of:
  Mosquera-Lopez et al., npj Digital Medicine (2023) 6:39
  "Enabling fully automated insulin delivery through meal detection and size
   estimation using Artificial Intelligence"

Kept alongside `meal_estimator_nn.py` (`meal_estimator_nn.pt`) so both feature
sets can be benchmarked side by side without modifying the existing model.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from meal_estimator_nn import (
    CLASS_MIDPOINTS_G,
    DEFAULT_P_TH,
    MealDetectionNet,
    carbs_to_class,
    compute_iob_series,
    load_meal_estimator,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_CHECKPOINT_PAPER_PATH = REPO_ROOT / "models" / "meal_estimator" / "meal_estimator_nn_paper.pt"
PAPER_HISTORY_STEPS = 25  # k-24 .. k (h in {0, 1, ..., 24}, full 2 hours prior)
GROC_THRESHOLDS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 6.0)


def extract_32_features_paper(
    cgm: np.ndarray,
    insulin_u_hr: np.ndarray,
    hours: np.ndarray,
    dt_min: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized extraction of the exact 32 features in Supplementary Table 1
    from a causal 2-hour window [k-24 .. k] (25 steps at 5-min resolution).

    Feature mapping (1-based Table 1 -> 0-based index):
      f1      [0]     : CGM_k
      f2-13   [1..12] : CGM_{k-1} .. CGM_{k-12}
      f14     [13]    : (CGM_k - CGM_{k-1}) / dt_min
      f15     [14]    : mean(GROC_{k-h}, h=0..12)
      f16-23  [15..22]: count(GROC_{k-h} > th, h=0..12) for 8 thresholds
      f24     [23]    : mean(CGM_{k-h}, h=0..12)
      f25     [24]    : mean(CGM_{k-h}, h=13..24)
      f26     [25]    : (1/6)*sum_{h=7..12} CGM_{k-h} - (1/7)*sum_{h=0..6} CGM_{k-h}
      f27     [26]    : (1/6)*sum_{h=0..5} (CGM_{k-h} - CGM_{k-6})
      f28     [27]    : 1 if GROC_k > 5 else 0
      f29     [28]    : 1 if GROC_k > 7 else 0  (Table 1 description)
      f30     [29]    : I_{k-12} (IOB 60 min prior to k)
      f31     [30]    : cos(2*pi*hour/24)
      f32     [31]    : sin(2*pi*hour/24)
    """
    cgm = np.asarray(cgm, dtype=np.float64)
    ins = np.nan_to_num(np.asarray(insulin_u_hr, dtype=np.float64), nan=0.0)
    hours = np.asarray(hours, dtype=np.float64)
    n = len(cgm)

    feats = np.zeros((n, 32), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    if n < PAPER_HISTORY_STEPS:
        return feats, valid

    iob = compute_iob_series(ins, dt_min=dt_min)

    from numpy.lib.stride_tricks import sliding_window_view

    # Sliding 25-step causal windows: win[i] = [k-24 .. k], index 24 is k, index 12 is k-12
    g_win = sliding_window_view(cgm, PAPER_HISTORY_STEPS)
    iob_win = sliding_window_view(iob, PAPER_HISTORY_STEPS)

    win_valid = ~np.isnan(g_win).any(axis=1)
    idx_out = np.arange(PAPER_HISTORY_STEPS - 1, n)[win_valid]
    if len(idx_out) == 0:
        return feats, valid

    gw = g_win[win_valid]       # (M, 25): col 0=k-24 .. col 24=k
    iobw = iob_win[win_valid]   # (M, 25)
    hw = hours[idx_out]

    # Footnote 1: 2nd-order central differences in interior, 1st-order at boundaries.
    # Evaluating causally inside [k-24..k] means col 24 (k) uses backward diff
    # (CGM_k - CGM_{k-1}) / dt_min = f_14, with zero future CGM leakage.
    groc_win = np.gradient(gw, dt_min, axis=1, edge_order=1)
    groc_1h = groc_win[:, 12:]  # h=12..0 (13 points)

    f = np.empty((len(idx_out), 32), dtype=np.float64)

    # f1: CGM_k
    f[:, 0] = gw[:, 24]

    # f2-f13: CGM_{k-1} .. CGM_{k-12}
    f[:, 1:13] = gw[:, 23:11:-1]

    # f14: (CGM_k - CGM_{k-1}) / dt
    f[:, 13] = (gw[:, 24] - gw[:, 23]) / dt_min

    # f15: average GROC over h=0..12
    f[:, 14] = np.mean(groc_1h, axis=1)

    # f16-f23 (8 features): count of GROC_{k-h} > th over h=0..12
    for j, th in enumerate(GROC_THRESHOLDS):
        f[:, 15 + j] = np.sum(groc_1h > th, axis=1)

    # f24: average glucose over 1h prior (h=0..12)
    f[:, 23] = np.mean(gw[:, 12:], axis=1)

    # f25: average glucose from 2h to 1h prior (h=13..24)
    f[:, 24] = np.mean(gw[:, :12], axis=1)

    # f26: (1/6)*sum_{h=7..12} CGM_{k-h} - (1/7)*sum_{h=0..6} CGM_{k-h}
    f[:, 25] = np.mean(gw[:, 12:18], axis=1) - np.mean(gw[:, 18:], axis=1)

    # f27: (1/6)*sum_{h=0..5} (CGM_{k-h} - CGM_{k-6})
    f[:, 26] = np.mean(gw[:, 19:] - gw[:, 18:19], axis=1)

    # f28, f29: binary spike flags GROC_k > 5 and GROC_k > 7 mg/dL/min
    groc_k = groc_win[:, 24]
    f[:, 27] = (groc_k > 5.0).astype(np.float64)
    f[:, 28] = (groc_k > 7.0).astype(np.float64)

    # f30: insulin availability 60 min prior to prediction time (I_{k-12})
    f[:, 29] = iobw[:, 12]

    # f31, f32: cos/sin(2*pi*hour/24)
    angle = 2.0 * np.pi * (hw / 24.0)
    f[:, 30] = np.cos(angle)
    f[:, 31] = np.sin(angle)

    feats[idx_out] = f.astype(np.float32)
    valid[idx_out] = True
    return feats, valid


def detect_and_estimate_meals_paper(
    timestamps: pd.Series,
    cgm: np.ndarray,
    insulin_u_hr: np.ndarray,
    p_th: float = None,
    nms_window_min: int = 60,
    checkpoint_path=MODEL_CHECKPOINT_PAPER_PATH,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Run the Paper-exact MealDetectionNet with Non-Maximum Suppression."""
    model, mean, std, ckpt_pth = load_meal_estimator(checkpoint_path)
    if p_th is None:
        p_th = ckpt_pth

    ts = pd.to_datetime(timestamps)
    hours = (ts.dt.hour + ts.dt.minute / 60.0).values
    feats, valid = extract_32_features_paper(cgm, insulin_u_hr, hours)

    n = len(ts)
    probs = np.zeros(n, dtype=np.float64)
    est_g = np.zeros(n, dtype=np.float64)
    pred_cls = np.zeros(n, dtype=int)

    if valid.any():
        x_norm = (feats[valid] - mean) / np.where(std < 1e-6, 1.0, std)
        with torch.no_grad():
            det_logit, cls_logits = model(torch.tensor(x_norm, dtype=torch.float32))
            p = torch.sigmoid(det_logit).numpy()
            c = torch.argmax(cls_logits, dim=-1).numpy()
        probs[valid] = p
        pred_cls[valid] = c
        est_g[valid] = CLASS_MIDPOINTS_G[c]

    cand_idx = np.where(probs >= p_th)[0]
    order = cand_idx[np.argsort(-probs[cand_idx])]
    min_sep = pd.Timedelta(minutes=nms_window_min)

    kept = []
    for i in order:
        t_i = ts.iloc[i]
        if all(abs(t_i - ts.iloc[k]) >= min_sep for k in kept):
            kept.append(i)
    kept.sort()

    if not kept:
        df_det = pd.DataFrame({
            "FADTC": pd.to_datetime([]),
            "FASTRESN": pd.Series([], dtype=float),
            "prob": pd.Series([], dtype=float),
            "meal_class": pd.Series([], dtype=int),
        })
    else:
        df_det = pd.DataFrame({
            "FADTC": ts.iloc[kept].values,
            "FASTRESN": est_g[kept],
            "prob": probs[kept],
            "meal_class": pred_cls[kept],
        })
    return df_det, probs, est_g
