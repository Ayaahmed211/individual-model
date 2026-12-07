"""
meal_estimator_nn.py
--------------------
PyTorch implementation of the Meal Detection & Carbohydrate Size Estimation
neural network from Mosquera-Lopez et al., npj Digital Medicine (2023) 6:39:
  "Enabling fully automated insulin delivery through meal detection and size
   estimation using Artificial Intelligence"

Architecture (Paper Section "Methods", p. 4):
  - Input: 32 features derived from 2-hour history of CGM and insulin
           measurements + cyclical time-of-day (sin/cos).
  - Shared trunk: 32 -> 512 (ReLU) -> 32 (ReLU) -> 16 (ReLU)
  - Branch 1 (Detection):       16 -> 16 (ReLU) -> 1  (binary probability, P_TH=0.86)
  - Branch 2 (Size estimation): 16 -> 16 (ReLU) -> 5  (5 classes):
        0: [0, 20) g   -> 10 g
        1: [20, 40) g  -> 30 g
        2: [40, 60) g  -> 50 g
        3: [60, 80) g  -> 70 g
        4: 80+ g       -> 90 g
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_CHECKPOINT_PATH = REPO_ROOT / "models" / "meal_estimator" / "meal_estimator_nn.pt"

CLASS_EDGES_G = [20.0, 40.0, 60.0, 80.0]
CLASS_MIDPOINTS_G = np.array([10.0, 30.0, 50.0, 70.0, 90.0], dtype=np.float64)
DEFAULT_P_TH = 0.86
HISTORY_STEPS = 24  # 2 hours at 5-minute resolution (24 x 5 min = 120 min)


def carbs_to_class(grams: float) -> int:
    """Map continuous carb intake (g) to the 5 paper meal classes (0..4)."""
    if grams < 20.0:
        return 0
    if grams < 40.0:
        return 1
    if grams < 60.0:
        return 2
    if grams < 80.0:
        return 3
    return 4


def _iob_kernel(dia_min: float = 240.0, peak_min: float = 55.0, dt_min: float = 5.0) -> np.ndarray:
    """
    Standard rapid-acting insulin-on-board (IOB) activity remaining curve
    over DIA = 240 min (exponential/bilinear Walsh-style curve at 5-min steps).
    kernel[k] = fraction of a bolus given k*5 minutes ago still active.
    """
    n_steps = int(dia_min / dt_min)
    t = np.arange(n_steps, dtype=np.float64) * dt_min
    tau = peak_min * (1.0 - peak_min / dia_min) / (1.0 - 2.0 * peak_min / dia_min)
    a = 2.0 * tau / dia_min
    s = 1.0 / (1.0 - a + (1.0 + a) * np.exp(-dia_min / tau))
    frac = 1.0 - s * (1.0 - a) * (
        (np.power(t, 2) / (tau * dia_min * (1.0 - a)) - t / tau - 1.0) * np.exp(-t / tau) + 1.0
    )
    return np.clip(frac, 0.0, 1.0)


_IOB_KERNEL = _iob_kernel()


def compute_iob_series(insulin_u_hr: np.ndarray, dt_min: float = 5.0) -> np.ndarray:
    """Compute active IOB (Units) at every 5-min step from U/hr rate series."""
    ins = np.nan_to_num(np.asarray(insulin_u_hr, dtype=np.float64), nan=0.0)
    ins_units = np.maximum(ins, 0.0) * (dt_min / 60.0)
    conv = np.convolve(ins_units, _IOB_KERNEL, mode="full")[: len(ins_units)]
    return conv


def extract_32_features(
    cgm: np.ndarray,
    insulin_u_hr: np.ndarray,
    hours: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized extraction of 32 features from 2-hour (24-step) history of CGM
    and insulin rate (U/hr), plus cyclical hour-of-day.

    Returns
    -------
    feats : (N, 32) float32 array (rows with < 24 steps or NaN CGM are zeroed
            and flagged False in `valid`).
    valid : (N,) bool array indicating rows with complete 2-hour history.
    """
    cgm = np.asarray(cgm, dtype=np.float64)
    ins = np.nan_to_num(np.asarray(insulin_u_hr, dtype=np.float64), nan=0.0)
    hours = np.asarray(hours, dtype=np.float64)
    n = len(cgm)

    feats = np.zeros((n, 32), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    if n < HISTORY_STEPS:
        return feats, valid

    iob = compute_iob_series(ins)

    # Sliding 24-step windows: win[i] = [i - 23 .. i]
    from numpy.lib.stride_tricks import sliding_window_view

    g_win = sliding_window_view(cgm, HISTORY_STEPS)        # (n - 23, 24)
    ins_win = sliding_window_view(ins, HISTORY_STEPS)      # (n - 23, 24)
    iob_win = sliding_window_view(iob, HISTORY_STEPS)      # (n - 23, 24)

    win_valid = ~np.isnan(g_win).any(axis=1)
    idx_out = np.arange(HISTORY_STEPS - 1, n)[win_valid]
    if len(idx_out) == 0:
        return feats, valid

    gw = g_win[win_valid]       # (M, 24)
    iw = ins_win[win_valid]     # (M, 24)
    iobw = iob_win[win_valid]   # (M, 24)
    hw = hours[idx_out]

    # Pre-compute 5-min step diffs across the 2h window: (M, 23)
    dg = np.diff(gw, axis=1)

    f = np.empty((len(idx_out), 32), dtype=np.float64)

    # --- CGM levels & summaries (8) ---
    f[:, 0] = gw[:, -1]                                  # current CGM
    f[:, 1] = np.mean(gw, axis=1)                        # 2h mean
    f[:, 2] = np.std(gw, axis=1)                         # 2h std
    f[:, 3] = np.min(gw, axis=1)                         # 2h min
    f[:, 4] = np.max(gw, axis=1)                         # 2h max
    f[:, 5] = np.mean(gw[:, -12:], axis=1)               # last 1h mean
    f[:, 6] = np.mean(gw[:, :12], axis=1)                # prior 1h mean
    f[:, 7] = f[:, 4] - f[:, 3]                          # 2h range

    # --- CGM rates of change & acceleration (10) ---
    f[:, 8] = (gw[:, -1] - gw[:, -2]) / 5.0              # 5m ROC
    f[:, 9] = (gw[:, -1] - gw[:, -4]) / 15.0             # 15m ROC
    f[:, 10] = (gw[:, -1] - gw[:, -7]) / 30.0            # 30m ROC
    f[:, 11] = (gw[:, -1] - gw[:, -10]) / 45.0           # 45m ROC
    f[:, 12] = (gw[:, -1] - gw[:, -13]) / 60.0           # 60m ROC
    f[:, 13] = (gw[:, -1] - gw[:, -19]) / 90.0           # 90m ROC
    f[:, 14] = (gw[:, -1] - gw[:, 0]) / 115.0            # 115m ROC
    f[:, 15] = np.max(dg[:, -12:], axis=1) / 5.0         # max 5m ROC in last 1h
    f[:, 16] = np.min(dg[:, -12:], axis=1) / 5.0         # min 5m ROC in last 1h
    roc_15_prev = (gw[:, -4] - gw[:, -7]) / 15.0
    f[:, 17] = f[:, 9] - roc_15_prev                     # 15m acceleration

    # --- CGM curve shape / rise features (4) ---
    f[:, 18] = gw[:, -1] - np.min(gw[:, -12:], axis=1)   # rise above 1h min
    f[:, 19] = gw[:, -1] - f[:, 3]                       # rise above 2h min
    f[:, 20] = np.mean(dg[:, -12:] > 0.0, axis=1)        # fraction rising steps (1h)
    f[:, 21] = f[:, 5] - f[:, 6]                         # last 1h mean - prior 1h mean

    # --- Insulin & IOB features (8) ---
    f[:, 22] = iobw[:, -1]                               # IOB now
    f[:, 23] = iobw[:, 11]                               # IOB 1h ago
    f[:, 24] = iobw[:, -1] - iobw[:, 11]                 # IOB change over 1h
    f[:, 25] = np.sum(iw[:, -6:], axis=1) / 12.0         # insulin Units in last 30m
    f[:, 26] = np.sum(iw[:, -12:], axis=1) / 12.0        # insulin Units in last 1h
    f[:, 27] = np.sum(iw, axis=1) / 12.0                 # insulin Units in last 2h
    f[:, 28] = np.max(iw[:, -12:], axis=1)               # peak U/hr in last 1h (bolus)
    f[:, 29] = np.mean(iw[:, :12], axis=1)               # mean U/hr in prior 1h

    # --- Cyclical time-of-day (2) ---
    angle = 2.0 * np.pi * (hw / 24.0)
    f[:, 30] = np.sin(angle)
    f[:, 31] = np.cos(angle)

    feats[idx_out] = f.astype(np.float32)
    valid[idx_out] = True
    return feats, valid


class MealDetectionNet(nn.Module):
    """
    Multi-output NN from Mosquera-Lopez et al. (npj Digit Med 2023):
      Shared trunk:    32 -> 512 (ReLU) -> 32 (ReLU) -> 16 (ReLU)
      Detection head:  16 -> 16  (ReLU) -> 1  (binary logit)
      Size class head: 16 -> 16  (ReLU) -> 5  (class logits: [0,20)..80+)
    """

    def __init__(self, in_dim: int = 32, n_classes: int = 5):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.det_head = nn.Sequential(
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, n_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor):
        h = self.shared(x)
        det_logit = self.det_head(h).squeeze(-1)
        cls_logits = self.cls_head(h)
        return det_logit, cls_logits


def load_meal_estimator(checkpoint_path=MODEL_CHECKPOINT_PATH):
    """Load trained MealDetectionNet and its feature scaler."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MealDetectionNet(in_dim=32, n_classes=5)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["scaler_mean"], ckpt["scaler_std"], float(ckpt.get("p_th", DEFAULT_P_TH))


def detect_and_estimate_meals(
    timestamps: pd.Series,
    cgm: np.ndarray,
    insulin_u_hr: np.ndarray,
    p_th: float = None,
    nms_window_min: int = 60,
    checkpoint_path=MODEL_CHECKPOINT_PATH,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Run MealDetectionNet over a 5-min time series and extract discrete meal
    detections with Non-Maximum Suppression (merging detections within
    `nms_window_min`, keeping the highest-probability peak).

    Returns
    -------
    df_det : DataFrame[FADTC, FASTRESN, prob, meal_class]
    probs  : (N,) array of per-step detection probabilities
    est_g  : (N,) array of per-step predicted carb amounts (class midpoint g)
    """
    model, mean, std, ckpt_pth = load_meal_estimator(checkpoint_path)
    if p_th is None:
        p_th = ckpt_pth

    ts = pd.to_datetime(timestamps)
    hours = (ts.dt.hour + ts.dt.minute / 60.0).values
    feats, valid = extract_32_features(cgm, insulin_u_hr, hours)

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

    # Non-Maximum Suppression over candidate peaks >= p_th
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
