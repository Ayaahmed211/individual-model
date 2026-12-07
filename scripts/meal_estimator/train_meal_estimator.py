"""
train_meal_estimator.py
-----------------------
Generates an in-silico T1D meal dataset using BOTH:
  1. UVA-Padova simulator via `simglucose` (20 virtual adult & adolescent
     subjects x 14 days at 5-min GuardianRT sampling)
  2. OHSU-aligned `T1DSim_NN^P` Population Model (100 x 14-day trajectories)

Extracts the 32 2-hour history features and trains `MealDetectionNet`
following Mosquera-Lopez et al. (npj Digital Medicine, 2023):
  - Shared trunk: 32 -> 512 -> 32 -> 16 (ReLU)
  - Detection branch (binary) + 5-class Meal Size branch ([0,20)..80+ g)
  - L1 penalty = 1e-6, Xavier uniform init, Adam lr=1e-4, batch_size=128
  - Class-balanced weights + overestimation penalty on size classes
  - Saves checkpoint to meal_estimator_nn.pt
"""

import os
import time
import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from meal_estimator_nn import (
    MealDetectionNet,
    MODEL_CHECKPOINT_PATH,
    CLASS_MIDPOINTS_G,
    DEFAULT_P_TH,
    carbs_to_class,
    extract_32_features,
)


SEED = 42
SIM_DAYS = 14
STEP_MIN = 5
STEPS_PER_DAY = 288
TOTAL_STEPS = SIM_DAYS * STEPS_PER_DAY  # 4032 steps

# Positive label window after meal onset (matches ~26 min mean detection delay)
POS_OFFSET_MIN_STEPS = 3   # +15 min
POS_OFFSET_MAX_STEPS = 10  # +50 min
NEG_GUARD_BEFORE_STEPS = 3 # -15 min before meal
NEG_GUARD_AFTER_STEPS = 18 # +90 min after meal


def _sample_meal_schedule(rng: np.random.Generator, n_days: int = SIM_DAYS):
    """
    Generate realistic meal times & carb amounts across all 5 classes:
      [5, 20), [20, 40), [40, 60), [60, 80), [80, 115] g
    Returns list of (step_idx, grams, has_bolus, delay_steps, bolus_mult).
    """
    class_ranges = [(5, 20), (20, 40), (40, 60), (60, 80), (80, 115)]
    events = []
    for day in range(n_days):
        base = day * STEPS_PER_DAY
        # 3 main meals + optional 0-2 snacks
        meal_hours = [
            rng.uniform(6.5, 9.5),
            rng.uniform(11.5, 14.5),
            rng.uniform(17.5, 21.0),
        ]
        n_snacks = rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2])
        for _ in range(n_snacks):
            meal_hours.append(rng.uniform(9.5, 22.5))
        meal_hours.sort()

        # Ensure >= 120 min (24 steps) separation between generated meal events
        last_step = -100
        for h in meal_hours:
            step = base + int(round(h * 12.0))
            if step - last_step < 24 or step >= TOTAL_STEPS - 24:
                continue
            cls_idx = int(rng.integers(0, 5))
            lo, hi = class_ranges[cls_idx]
            grams = float(rng.uniform(lo, hi))
            has_bolus = bool(rng.random() >= 0.33)  # 33% unbolused (Paper 1 p.4)
            delay_steps = int(rng.choice([0, 0, 1, 2, 3, 4, 6])) if has_bolus else 0
            bolus_mult = float(rng.uniform(0.75, 1.25)) if has_bolus else 0.0
            events.append((step, grams, has_bolus, delay_steps, bolus_mult))
            last_step = step
    return events


def _simulate_simglucose_patient(args):
    """Worker function: simulate one simglucose virtual patient for 14 days."""
    patient_name, seed = args
    rng = np.random.default_rng(seed)

    from simglucose.patient.t1dpatient import T1DPatient
    from simglucose.sensor.cgm import CGMSensor
    from simglucose.actuator.pump import InsulinPump
    from simglucose.simulation.scenario import CustomScenario
    from simglucose.simulation.env import T1DSimEnv
    from simglucose.controller.basal_bolus_ctrller import BBController
    from simglucose.controller.base import Action

    events = _sample_meal_schedule(rng, SIM_DAYS)
    start_time = datetime.datetime(2023, 1, 1, 0, 0, 0)
    # CustomScenario takes (timedelta_or_hours_from_start, meal_grams)
    scen_list = [(s * STEP_MIN / 60.0, g) for (s, g, _, _, _) in events]
    scen = CustomScenario(start_time=start_time, scenario=scen_list)

    patient = T1DPatient.withName(patient_name)
    sensor = CGMSensor.withName("GuardianRT", seed=seed)
    pump = InsulinPump.withName("Insulet")
    env = T1DSimEnv(patient, sensor, pump, scen)

    bb = BBController()
    quest_df = bb.quest
    params_df = bb.patient_params
    q_row = quest_df[quest_df.Name == patient_name].iloc[0]
    p_row = params_df[params_df.Name == patient_name].iloc[0]
    cr = float(q_row["CR"])
    cf = float(q_row["CF"])
    basal_u_min = float(p_row["u2ss"]) * float(p_row["BW"]) / 6000.0

    # Map delayed boluses to exact step indices
    bolus_at_step = {}
    for step, grams, has_bolus, delay_steps, bolus_mult in events:
        if has_bolus:
            b_step = min(TOTAL_STEPS - 1, step + delay_steps)
            bolus_at_step[b_step] = bolus_at_step.get(b_step, 0.0) + (grams / cr) * bolus_mult

    obs, reward, done, info = env.reset()
    cgm_arr = np.zeros(TOTAL_STEPS, dtype=np.float64)
    ins_arr = np.zeros(TOTAL_STEPS, dtype=np.float64)
    hours_arr = (np.arange(TOTAL_STEPS, dtype=np.float64) % STEPS_PER_DAY) / 12.0

    for t in range(TOTAL_STEPS):
        cgm_val = float(obs.CGM)
        cgm_arr[t] = cgm_val

        # Basal with realistic low-glucose suspend
        basal_rate = 0.0 if cgm_val < 70.0 else basal_u_min
        bolus_u = bolus_at_step.get(t, 0.0)
        if bolus_u > 0 and cgm_val > 150.0:
            bolus_u += max(0.0, (cgm_val - 140.0) / cf) * 0.5
        bolus_rate = bolus_u / STEP_MIN  # U/min

        ins_arr[t] = (basal_rate + bolus_rate) * 60.0  # U/hr
        obs, reward, done, info = env.step(Action(basal=basal_rate, bolus=bolus_rate))
        if done and t < TOTAL_STEPS - 1:
            # Reset if patient hit extreme sim bounds and pad rest safely
            obs, reward, done, info = env.reset()

    return patient_name, cgm_arr, ins_arr, hours_arr, [(s, g) for (s, g, _, _, _) in events]


def _simulate_popmodel_batch(n_trajectories: int = 100, seed: int = 1000):
    """Fast vectorized generation of virtual 14-day trajectories using T1DSim_NN^P."""
    import t1dsim_ai
    from t1dsim_ai.population_model import CGMOHSUSimStateSpaceModel_V2
    from t1dsim_ai.individual_model import ForwardEulerSimulator
    from t1dsim_ai.options import n_neurons_pop, states
    from t1dsim_ai.utils.preprocess import scaler as scaler_pop, scale_inverse_Q1

    pkg_dir = Path(t1dsim_ai.__file__).parent
    pop_dir = pkg_dir / "models/PopulationModel"
    pop_dir_str = str(pop_dir) + "/"
    ss_pop = CGMOHSUSimStateSpaceModel_V2(n_feat=n_neurons_pop)
    ss_pop.load_state_dict(
        torch.load(pop_dir / "population_model_05022024_epoch_15.pt", map_location="cpu")
    )
    ss_pop.eval()
    for p in ss_pop.parameters():
        p.requires_grad = False

    sim = ForwardEulerSimulator(ss_pop, None, pop_dir_str, ts=5.0)
    df_init = pd.read_csv(pkg_dir / "models/initSteadyStates.csv").set_index("initCGM")

    rng = np.random.default_rng(seed)
    all_events = []
    u_raw = np.zeros((TOTAL_STEPS, n_trajectories, 2), dtype=np.float32)
    x0_list = []

    for k in range(n_trajectories):
        cgm0 = int(np.clip(round(rng.normal(135.0, 25.0)), 70, 220))
        x0_list.append(df_init.loc[cgm0, states].values.astype(np.float32))

        basal_u_hr = float(rng.uniform(0.5, 1.5))
        icr = float(rng.uniform(8.0, 22.0))
        u_raw[:, k, 0] = basal_u_hr

        events = _sample_meal_schedule(rng, SIM_DAYS)
        traj_events = []
        for step, grams, has_bolus, delay_steps, bolus_mult in events:
            u_raw[step, k, 1] += grams
            traj_events.append((step, grams))
            if has_bolus:
                b_step = min(TOTAL_STEPS - 1, step + delay_steps)
                bolus_u = (grams / icr) * bolus_mult
                u_raw[b_step, k, 0] += bolus_u * 12.0
        all_events.append(traj_events)

    x0 = torch.tensor(np.array(x0_list), dtype=torch.float32)
    _, u_sc = scaler_pop(
        np.zeros((TOTAL_STEPS * n_trajectories, len(states))),
        u_raw.reshape(-1, 2),
        pop_dir_str,
        False,
    )
    u_sc = torch.tensor(u_sc.reshape(TOTAL_STEPS, n_trajectories, 2), dtype=torch.float32)

    with torch.no_grad():
        x_sim = sim(x0, u_sc, None, is_pers=False)
        cgm_sim = scale_inverse_Q1(x_sim[:, :, 0].numpy(), pop_dir_str)  # (T, B)

    # Add realistic CGM sensor noise (~3.5 mg/dL)
    cgm_sim = np.clip(cgm_sim + rng.normal(0.0, 3.5, size=cgm_sim.shape), 40.0, 400.0)
    hours_arr = (np.arange(TOTAL_STEPS, dtype=np.float64) % STEPS_PER_DAY) / 12.0

    trajs = []
    for k in range(n_trajectories):
        trajs.append((f"pop_sim_{k:03d}", cgm_sim[:, k], u_raw[:, k, 0].astype(np.float64), hours_arr, all_events[k]))
    return trajs


def _extract_labeled_samples(trajectories, rng: np.random.Generator):
    """Build (X, y_detect, y_class, traj_id) from simulated trajectories."""
    X_list, yd_list, yc_list, tid_list = [], [], [], []

    for tid, (name, cgm, ins, hours, events) in enumerate(trajectories):
        feats, valid = extract_32_features(cgm, ins, hours)
        n = len(cgm)

        meal_mask = np.zeros(n, dtype=bool)
        pos_idx = []
        pos_cls = []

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
        # Subsample negatives to 3x positives per trajectory for stable training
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


def main():
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 72)
    print(" Generating In-Silico Dataset (UVA-Padova simglucose + OHSU PopModel)")
    print("=" * 72)

    # 1. simglucose virtual patients (adult#001..010 + adolescent#001..010)
    sg_patients = [f"adult#{i:03d}" for i in range(1, 11)] + [
        f"adolescent#{i:03d}" for i in range(1, 11)
    ]
    sg_args = [(name, SEED + i) for i, name in enumerate(sg_patients)]
    sg_trajs = []

    n_workers = min(4, os.cpu_count() or 1)
    print(f"[1/4] Simulating {len(sg_patients)} simglucose patients (14 days each, {n_workers} workers)...")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_simulate_simglucose_patient, a) for a in sg_args]
        for fut in as_completed(futs):
            res = fut.result()
            sg_trajs.append(res)
            print(f"      Completed {res[0]} ({len(res[4])} meals)")
    print(f"      simglucose done in {time.time() - t0:.1f}s")

    # 2. PopulationModel trajectories
    print("\n[2/4] Simulating 100 PopulationModel 14-day trajectories...")
    t0 = time.time()
    pop_trajs = _simulate_popmodel_batch(n_trajectories=100, seed=SEED + 500)
    print(f"      PopulationModel batch done in {time.time() - t0:.1f}s")

    all_trajs = sg_trajs + pop_trajs
    print(f"\n[3/4] Extracting 32 features across {len(all_trajs)} 14-day trajectories...")
    X, y_det, y_cls, tids = _extract_labeled_samples(all_trajs, rng)
    print(f"      Total samples: {len(X):,} (Positives: {int(y_det.sum()):,}, Negatives: {int((y_det == 0).sum()):,})")

    # Split strictly by trajectory ID (80% train / 20% val)
    unique_tids = np.unique(tids)
    rng.shuffle(unique_tids)
    n_val = max(1, int(0.2 * len(unique_tids)))
    val_tids = set(unique_tids[:n_val].tolist())
    val_mask = np.isin(tids, list(val_tids))
    train_mask = ~val_mask

    X_tr, yd_tr, yc_tr = X[train_mask], y_det[train_mask], y_cls[train_mask]
    X_va, yd_va, yc_va = X[val_mask], y_det[val_mask], y_cls[val_mask]

    # Fit feature standardization on train split only
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    X_tr_n = (X_tr - mean) / std
    X_va_n = (X_va - mean) / std

    # Class weights for balanced 5-class classification
    pos_cls_tr = yc_tr[yd_tr == 1]
    counts = np.bincount(pos_cls_tr, minlength=5).astype(np.float64)
    cls_weights = counts.sum() / (5.0 * np.maximum(counts, 1.0))
    # Slightly downweight top class / penalize overestimation per Paper 1 p.4
    cls_weights_t = torch.tensor(cls_weights, dtype=torch.float32)
    print("      Train class counts [0-20, 20-40, 40-60, 60-80, 80+]:", counts.astype(int).tolist())

    # 4. Train MealDetectionNet (Paper 1 hyperparams: batch=128, lr=1e-4, L1=1e-6)
    print("\n[4/4] Training MealDetectionNet [32 -> 512 -> 32 -> 16 -> (1, 5)]...")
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
                # Asymmetric overestimation penalty (Paper 1 p.4)
                probs_cls = F.softmax(c_logits_pos, dim=-1)
                idx_grid = torch.arange(5, dtype=torch.float32).unsqueeze(0)
                over_dist = torch.clamp(idx_grid - c_true_pos.float().unsqueeze(1), min=0.0)
                loss_over = (probs_cls * over_dist).sum(dim=-1).mean() * 0.25
                loss_cls = loss_cls + loss_over
            else:
                loss_cls = torch.tensor(0.0)

            l1_reg = sum(
                p.abs().sum()
                for name, p in model.named_parameters()
                if "weight" in name
            )
            loss = loss_det + loss_cls + l1_lambda * l1_reg
            loss.backward()
            opt.step()
            tr_loss_sum += loss.item() * len(bx)

        # Validation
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
            print(f"Early stopping triggered at epoch {epoch} (best val_loss={best_val_loss:.4f}).")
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
        },
        MODEL_CHECKPOINT_PATH,
    )
    print("=" * 72)
    print(f" Saved Meal Detection & Size NN -> {MODEL_CHECKPOINT_PATH}")
    print(f" Total elapsed time: {(time.time() - t_start)/60:.2f} min")
    print("=" * 72)


if __name__ == "__main__":
    main()
