"""
train_meal_estimator_paper.py
-----------------------------
Trains `MealDetectionNet` using the exact 32 input features from Supplementary
Table 1 (Mosquera-Lopez et al., npj Digital Medicine 2023) on the same in-silico
data generator as `train_meal_estimator.py`, and saves to:
  meal_estimator_nn_paper.pt

Then evaluates BOTH `meal_estimator_nn.pt` (current 32 features) and
`meal_estimator_nn_paper.pt` (paper-exact 32 features) on a fresh unseen
in-silico test cohort (zero leakage for both models), printing per-class
sensitivity to compare directly with Supplementary Fig. 2.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from meal_estimator_nn import (
    CLASS_MIDPOINTS_G,
    DEFAULT_P_TH,
    MODEL_CHECKPOINT_PATH,
    MealDetectionNet,
    carbs_to_class,
    detect_and_estimate_meals,
)
from meal_estimator_nn_paper import (
    MODEL_CHECKPOINT_PAPER_PATH,
    detect_and_estimate_meals_paper,
    extract_32_features_paper,
)
from train_meal_estimator import (
    NEG_GUARD_AFTER_STEPS,
    NEG_GUARD_BEFORE_STEPS,
    POS_OFFSET_MAX_STEPS,
    POS_OFFSET_MIN_STEPS,
    SEED,
    STEP_MIN,
    _simulate_popmodel_batch,
    _simulate_simglucose_patient,
)


def extract_labeled_samples_paper(trajectories, rng: np.random.Generator):
    """Build (X, y_detect, y_class, traj_id) using Supplementary Table 1 features."""
    X_list, yd_list, yc_list, tid_list = [], [], [], []

    for tid, (_name, cgm, ins, hours, events) in enumerate(trajectories):
        feats, valid = extract_32_features_paper(cgm, ins, hours)
        n = len(cgm)

        meal_mask = np.zeros(n, dtype=bool)
        pos_idx, pos_cls = [], []

        for step, grams in events:
            lo_g = max(0, step - NEG_GUARD_BEFORE_STEPS)
            hi_g = min(n, step + NEG_GUARD_AFTER_STEPS + 1)
            meal_mask[lo_g:hi_g] = True

            c = carbs_to_class(grams)
            for t in range(step + POS_OFFSET_MIN_STEPS, min(n, step + POS_OFFSET_MAX_STEPS + 1)):
                if valid[t]:
                    pos_idx.append(t)
                    pos_cls.append(c)

        if not pos_idx:
            continue

        neg_candidates = np.where(valid & (~meal_mask))[0]
        n_neg = min(len(neg_candidates), 3 * len(pos_idx))
        neg_idx = rng.choice(neg_candidates, size=n_neg, replace=False)

        idx_all = np.concatenate([np.array(pos_idx, dtype=int), neg_idx])
        yd_all = np.concatenate([np.ones(len(pos_idx), dtype=np.float32), np.zeros(n_neg, dtype=np.float32)])
        yc_all = np.concatenate([np.array(pos_cls, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])

        X_list.append(feats[idx_all])
        yd_list.append(yd_all)
        yc_list.append(yc_all)
        tid_list.append(np.full(len(idx_all), tid, dtype=int))

    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(yd_list, axis=0),
        np.concatenate(yc_list, axis=0),
        np.concatenate(tid_list, axis=0),
    )


def evaluate_event_level(trajectories, detect_fn, ckpt_path, label: str):
    """
    Event-level evaluation with NMS across full trajectories (mirrors Paper
    Supplementary Fig. 2 & real deployment). A predicted meal matches a true meal
    if it falls within [meal_step, meal_step + 90 min] (0..18 steps, 1:1 greedy).
    """
    base_ts = pd.Timestamp("2023-01-01 00:00:00")
    total_meals_cls = np.zeros(5, dtype=int)
    hit_meals_cls = np.zeros(5, dtype=int)
    delays_min = []
    abs_errs_g = []
    cls_correct = 0
    total_tp = 0
    total_fp = 0

    for _name, cgm, ins, _hours, events in trajectories:
        ts = pd.Series(pd.date_range(base_ts, periods=len(cgm), freq="5min"))
        df_det, _, _ = detect_fn(ts, cgm, ins, checkpoint_path=ckpt_path)

        det_steps = (
            ((pd.to_datetime(df_det["FADTC"]) - base_ts).dt.total_seconds() / 300.0).round().astype(int).values
            if len(df_det) else np.array([], dtype=int)
        )
        det_g = df_det["FASTRESN"].values if len(df_det) else np.array([], dtype=float)
        det_cls = df_det["meal_class"].values if len(df_det) else np.array([], dtype=int)

        used_det = set()
        for m_step, m_grams in events:
            m_cls = carbs_to_class(m_grams)
            total_meals_cls[m_cls] += 1
            best_j = None
            best_dt = 999
            for j, d_step in enumerate(det_steps):
                if j in used_det:
                    continue
                dt = int(d_step - m_step)
                if 0 <= dt <= 18 and dt < best_dt:
                    best_dt = dt
                    best_j = j
            if best_j is not None:
                used_det.add(best_j)
                hit_meals_cls[m_cls] += 1
                total_tp += 1
                delays_min.append(best_dt * STEP_MIN)
                abs_errs_g.append(abs(float(det_g[best_j]) - m_grams))
                if int(det_cls[best_j]) == m_cls:
                    cls_correct += 1

        total_fp += len(det_steps) - len(used_det)

    total_meals = int(total_meals_cls.sum())
    sens_all = total_tp / max(1, total_meals)
    fdr_all = total_fp / max(1, total_tp + total_fp)
    cls_acc = cls_correct / max(1, total_tp)
    mae_g = float(np.mean(abs_errs_g)) if abs_errs_g else 0.0
    delay_mean = float(np.mean(delays_min)) if delays_min else 0.0
    per_cls_sens = hit_meals_cls / np.maximum(1, total_meals_cls)

    return {
        "model": label,
        "meals": total_meals,
        "tp": total_tp,
        "fp": total_fp,
        "sens_pct": round(100.0 * sens_all, 1),
        "fdr_pct": round(100.0 * fdr_all, 1),
        "delay_min": round(delay_mean, 1),
        "cls_acc_pct": round(100.0 * cls_acc, 1),
        "mae_g": round(mae_g, 1),
        "sens_0_20": round(100.0 * per_cls_sens[0], 1),
        "sens_20_40": round(100.0 * per_cls_sens[1], 1),
        "sens_40_60": round(100.0 * per_cls_sens[2], 1),
        "sens_60_80": round(100.0 * per_cls_sens[3], 1),
        "sens_80p": round(100.0 * per_cls_sens[4], 1),
    }


def main():
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    n_workers = min(8, os.cpu_count() or 1)
    sg_patients = [f"adult#{i:03d}" for i in range(1, 11)] + [
        f"adolescent#{i:03d}" for i in range(1, 11)
    ]

    print("=" * 72)
    print(" Generating In-Silico Training Dataset (for Paper-Exact 32 Features)")
    print("=" * 72)
    t0 = time.time()
    sg_trajs = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_simulate_simglucose_patient, (name, SEED + i)) for i, name in enumerate(sg_patients)]
        for fut in as_completed(futs):
            sg_trajs.append(fut.result())
    sg_trajs.sort(key=lambda r: r[0])
    print(f"[1/5] simglucose 20 patients done in {time.time() - t0:.1f}s")

    t0 = time.time()
    pop_trajs = _simulate_popmodel_batch(n_trajectories=100, seed=SEED + 500)
    print(f"[2/5] PopulationModel 100 trajectories done in {time.time() - t0:.1f}s")

    all_trajs = sg_trajs + pop_trajs
    print(f"\n[3/5] Extracting Paper-Exact 32 features across {len(all_trajs)} trajectories...")
    X, y_det, y_cls, tids = extract_labeled_samples_paper(all_trajs, rng)
    print(f"      Total samples: {len(X):,} (Positives: {int(y_det.sum()):,}, Negatives: {int((y_det == 0).sum()):,})")

    unique_tids = np.unique(tids)
    rng.shuffle(unique_tids)
    n_val = max(1, int(0.2 * len(unique_tids)))
    val_tids = set(unique_tids[:n_val].tolist())
    val_mask = np.isin(tids, list(val_tids))
    train_mask = ~val_mask

    X_tr, yd_tr, yc_tr = X[train_mask], y_det[train_mask], y_cls[train_mask]
    X_va, yd_va, yc_va = X[val_mask], y_det[val_mask], y_cls[val_mask]

    mean = X_tr.mean(axis=0)
    std = np.where(X_tr.std(axis=0) < 1e-6, 1.0, X_tr.std(axis=0))
    X_tr_n = (X_tr - mean) / std
    X_va_n = (X_va - mean) / std

    pos_cls_tr = yc_tr[yd_tr == 1]
    counts = np.bincount(pos_cls_tr, minlength=5).astype(np.float64)
    cls_weights = counts.sum() / (5.0 * np.maximum(counts, 1.0))
    cls_weights_t = torch.tensor(cls_weights, dtype=torch.float32)

    print("\n[4/5] Training Paper-Exact MealDetectionNet...")
    train_ds = TensorDataset(
        torch.tensor(X_tr_n, dtype=torch.float32),
        torch.tensor(yd_tr, dtype=torch.float32),
        torch.tensor(yc_tr, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

    X_va_t = torch.tensor(X_va_n, dtype=torch.float32)
    yd_va_t = torch.tensor(yd_va, dtype=torch.float32)
    yc_va_t = torch.tensor(yc_va, dtype=torch.long)

    model = MealDetectionNet(in_dim=32, n_classes=5)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss(weight=cls_weights_t)

    best_val_loss = float("inf")
    best_state = None
    patience = 12
    no_improve = 0
    l1_lambda = 1e-6

    for epoch in range(1, 101):
        model.train()
        tr_loss_sum = 0.0
        for bx, byd, byc in train_loader:
            opt.zero_grad()
            det_logit, cls_logits = model(bx)
            loss_det = bce(det_logit, byd)

            pos_m = byd > 0.5
            if pos_m.any():
                c_logits_pos = cls_logits[pos_m]
                c_true_pos = byc[pos_m]
                loss_cls = ce(c_logits_pos, c_true_pos)
                probs_cls = F.softmax(c_logits_pos, dim=-1)
                idx_grid = torch.arange(5, dtype=torch.float32).unsqueeze(0)
                over_dist = torch.clamp(idx_grid - c_true_pos.float().unsqueeze(1), min=0.0)
                loss_cls = loss_cls + (probs_cls * over_dist).sum(dim=-1).mean() * 0.25
            else:
                loss_cls = torch.tensor(0.0)

            l1_reg = sum(p.abs().sum() for name, p in model.named_parameters() if "weight" in name)
            loss = loss_det + loss_cls + l1_lambda * l1_reg
            loss.backward()
            opt.step()
            tr_loss_sum += loss.item() * len(bx)

        model.eval()
        with torch.no_grad():
            v_det, v_cls = model(X_va_t)
            v_loss_det = bce(v_det, yd_va_t)
            v_pos = yd_va_t > 0.5
            v_loss_cls = ce(v_cls[v_pos], yc_va_t[v_pos]) if v_pos.any() else torch.tensor(0.0)
            val_loss = float((v_loss_det + v_loss_cls).item())

            probs_va = torch.sigmoid(v_det).numpy()
            pred_pos = probs_va >= DEFAULT_P_TH
            true_pos = yd_va > 0.5
            tp = int((pred_pos & true_pos).sum())
            fp = int((pred_pos & (~true_pos)).sum())
            fn = int(((~pred_pos) & true_pos).sum())
            sens = tp / max(1, tp + fn)
            fdr = fp / max(1, tp + fp)
            cls_acc = float((torch.argmax(v_cls[v_pos], dim=-1) == yc_va_t[v_pos]).float().mean().item())

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d} | train_loss={tr_loss_sum/len(X_tr):.4f} "
                f"| val_loss={val_loss:.4f} | val_sens@0.86={sens:.3f} "
                f"| val_fdr@0.86={fdr:.3f} | val_cls_acc={cls_acc:.3f}"
            )
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f}).")
            break

    model.load_state_dict(best_state)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scaler_mean": mean,
            "scaler_std": std,
            "p_th": DEFAULT_P_TH,
            "class_midpoints_g": CLASS_MIDPOINTS_G,
            "best_val_loss": best_val_loss,
            "feature_spec": "Mosquera-Lopez-2023-SuppTable1-32",
        },
        MODEL_CHECKPOINT_PAPER_PATH,
    )
    print(f"\nSaved Paper-Exact checkpoint -> {MODEL_CHECKPOINT_PAPER_PATH}")

    # [5/5] Unseen held-out in-silico test set (zero leakage for BOTH models)
    print("\n[5/5] Generating unseen 40-trajectory in-silico test set (seed=9999) for fair comparison...")
    TEST_SEED = 9999
    test_sg = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_simulate_simglucose_patient, (name, TEST_SEED + i)) for i, name in enumerate(sg_patients)]
        for fut in as_completed(futs):
            test_sg.append(fut.result())
    test_pop = _simulate_popmodel_batch(n_trajectories=20, seed=TEST_SEED + 500)
    test_trajs = test_sg + test_pop

    res_cur = evaluate_event_level(test_trajs, detect_and_estimate_meals, MODEL_CHECKPOINT_PATH, "Current_32feat")
    res_pap = evaluate_event_level(test_trajs, detect_and_estimate_meals_paper, MODEL_CHECKPOINT_PAPER_PATH, "Paper_Table1_32feat")

    df_cmp = pd.DataFrame([res_cur, res_pap])
    out_csv = Path(__file__).resolve().parents[2] / "reports" / "comparisons" / "meal_comparison_insilico.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_cmp.to_csv(out_csv, index=False)
    print("\n" + "=" * 72)
    print(" IN-SILICO UNSEEN TEST COMPARISON (40 x 14-day trajectories, NMS event-level)")
    print("=" * 72)
    print(df_cmp.to_string(index=False))
    print(f"\nTotal elapsed: {(time.time() - t_start)/60:.2f} min")


if __name__ == "__main__":
    main()
