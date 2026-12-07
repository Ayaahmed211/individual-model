"""
meal_reconciliation.py
----------------------
Implements the meal-event reconciliation logic from the T1DSim_AI paper
(Roquemen-Echeverri et al., 2025, Sec. 2.4.1), using our trained
Mosquera-Lopez et al. (npj Digit Med 2023) Meal Detection & Size Estimation
neural network (`meal_estimator_nn.pt`):

  Paper Sec. 2.4.1 rules (with 1:1 matching, no double counting):
    1. Predicted meal + bolus within 90 min:
         -> bolus timestamp + NN-estimated carbohydrate amount (10/30/50/70/90 g)
    2. Predicted meal + reported meal within 90 min (no bolus):
         -> NN-detected timestamp + reported carbohydrate amount (capped at MAX_MEAL_G)
    3. Remaining bolus + remaining reported meal within 90 min:
         -> bolus timestamp + reported carbohydrate amount (capped at MAX_MEAL_G)
    4. All remaining unmatched reported meals or unmatched predictions:
         -> discarded as unreliable.

Falls back to the rule-based heuristic if `meal_estimator_nn.pt` is absent.
"""

import numpy as np
import pandas as pd

from meal_estimator_nn import (
    MODEL_CHECKPOINT_PATH,
    detect_and_estimate_meals,
)

WINDOW_MIN = 90            # paper: 90-minute matching window
MERGE_GAP_MIN = 15         # merge per-food-item records into one meal
DEFAULT_ICR = 10.0         # g/U, fallback only
ICR_RANGE = (3.0, 60.0)
MIN_PAIRS_FOR_ICR = 10
MAX_MEAL_G = 90.0          # consistent with Paper 2 Fig. 4 (max 90 g) & Paper 1 (80+ class)
MIN_MEAL_G = 5.0
MIN_BOLUS_U = 0.5          # ignore tiny AID micro-boluses (< 0.5 U) when pairing meals
HYBRID_RATIO = 2.0
MIN_RISE_MGDL = 20.0
RISE_HORIZON_MIN = 90


def _empty():
    return pd.DataFrame({
        "FADTC": pd.to_datetime([]),
        "FASTRESN": pd.Series([], dtype=float),
        "source": pd.Series([], dtype=object),
    })


def merge_close_records(meals, gap_min=MERGE_GAP_MIN):
    """Chain records closer than gap_min into one meal (sum carbs, first time)."""
    if len(meals) == 0:
        return meals
    m = meals.sort_values("FADTC").reset_index(drop=True)
    gid = m["FADTC"].diff().gt(pd.Timedelta(minutes=gap_min)).cumsum()
    return (
        m.groupby(gid)
        .agg(FADTC=("FADTC", "first"), FASTRESN=("FASTRESN", "sum"))
        .reset_index(drop=True)
    )


def _pair_one_to_one(t_a, t_b, window_min, skip_a=None, skip_b=None):
    """Greedy closest-first 1:1 matching. Returns {idx_a: idx_b}."""
    skip_a = skip_a or set()
    skip_b = skip_b or set()
    cand = []
    for i, ti in enumerate(t_a):
        if i in skip_a:
            continue
        d = np.abs((t_b - ti) / np.timedelta64(1, "m"))
        for j in np.where(d <= window_min)[0]:
            if int(j) in skip_b:
                continue
            cand.append((float(d[j]), i, int(j)))
    cand.sort()
    used_a, used_b, out = set(skip_a), set(skip_b), {}
    for _, i, j in cand:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out[i] = j
    return out


def _cgm_rise(cgm_t, cgm_v, t, horizon_min=RISE_HORIZON_MIN):
    i0 = np.searchsorted(cgm_t, np.datetime64(t), side="left")
    i1 = np.searchsorted(
        cgm_t, np.datetime64(t + pd.Timedelta(minutes=horizon_min)), side="right"
    )
    if i0 >= len(cgm_t) or i1 - i0 < 3:
        return np.nan
    seg = cgm_v[i0:i1]
    return float(np.nanmax(seg) - seg[0])


def reconcile_meals_nn(
    df_carbs,
    df_bolus,
    grid_timestamps,
    cgm_grid,
    insulin_grid,
    window_min=WINDOW_MIN,
    checkpoint_path=MODEL_CHECKPOINT_PATH,
):
    """
    Reconcile meal events using the trained MealDetectionNet (Paper 1) and the
    exact Sec. 2.4.1 event-reconciliation pipeline (Paper 2).
    """
    has_c = df_carbs is not None and len(df_carbs) > 0
    has_b = df_bolus is not None and len(df_bolus) > 0

    meals = (
        df_carbs[["FADTC", "FASTRESN"]].dropna().copy()
        if has_c
        else _empty()[["FADTC", "FASTRESN"]]
    )
    bolus = (
        df_bolus[["FADTC", "FASTRESN"]].dropna().copy()
        if has_b
        else _empty()[["FADTC", "FASTRESN"]]
    )
    n_reported_raw = len(meals)
    meals = merge_close_records(meals)
    meals = meals[meals["FASTRESN"] > 0].reset_index(drop=True)
    bolus = bolus[bolus["FASTRESN"] >= MIN_BOLUS_U].sort_values("FADTC").reset_index(drop=True)

    # Run MealDetectionNet on the 5-min CGM + insulin grid
    df_pred, _, _ = detect_and_estimate_meals(
        grid_timestamps, cgm_grid, insulin_grid, checkpoint_path=checkpoint_path
    )

    t_pred = df_pred["FADTC"].values.astype("datetime64[ns]") if len(df_pred) else np.array([], dtype="datetime64[ns]")
    t_rep = meals["FADTC"].values.astype("datetime64[ns]") if len(meals) else np.array([], dtype="datetime64[ns]")
    t_bol = bolus["FADTC"].values.astype("datetime64[ns]") if len(bolus) else np.array([], dtype="datetime64[ns]")

    used_pred, used_rep, used_bol = set(), set(), set()
    rows = []

    # Rule (1): Predicted meals with a bolus within 90 min
    # -> NN-estimated carb amount + bolus timestamp
    if len(t_pred) and len(t_bol):
        p_b_pairs = _pair_one_to_one(t_pred, t_bol, window_min)
        for pi, bj in p_b_pairs.items():
            used_pred.add(pi)
            used_bol.add(bj)
            t_b = bolus.at[bj, "FADTC"]
            c_est = float(df_pred.at[pi, "FASTRESN"])
            rows.append((t_b, c_est, "nn_pred_bolus"))

        # Mark corresponding reported meals within 90 min of those boluses as consumed
        if len(t_rep):
            b_r_consume = _pair_one_to_one(
                t_bol, t_rep, window_min,
                skip_a=set(range(len(t_bol))) - used_bol,
            )
            used_rep.update(b_r_consume.values())

    n_pred_bolus = len(rows)

    # Rule (2): Remaining predicted meals with a reported meal within 90 min (no bolus)
    # -> reported carb amount (capped) + NN-detected timestamp
    n_pred_rep = 0
    if len(t_pred) and len(t_rep):
        p_r_pairs = _pair_one_to_one(t_pred, t_rep, window_min, skip_a=used_pred, skip_b=used_rep)
        for pi, ri in p_r_pairs.items():
            used_pred.add(pi)
            used_rep.add(ri)
            t_p = df_pred.at[pi, "FADTC"]
            c_rep = float(np.clip(meals.at[ri, "FASTRESN"], MIN_MEAL_G, MAX_MEAL_G))
            rows.append((t_p, c_rep, "nn_pred_reported"))
            n_pred_rep += 1

    # Rule (3): Remaining bolus events with remaining reported meals within 90 min
    # -> bolus timestamp + reported carb amount (capped)
    n_bol_rep = 0
    if len(t_bol) and len(t_rep):
        b_r_pairs = _pair_one_to_one(t_bol, t_rep, window_min, skip_a=used_bol, skip_b=used_rep)
        for bj, ri in b_r_pairs.items():
            used_bol.add(bj)
            used_rep.add(ri)
            t_b = bolus.at[bj, "FADTC"]
            c_rep = float(np.clip(meals.at[ri, "FASTRESN"], MIN_MEAL_G, MAX_MEAL_G))
            rows.append((t_b, c_rep, "bolus_reported"))
            n_bol_rep += 1

    n_discarded_rep = len(meals) - len(used_rep)
    n_discarded_pred = len(df_pred) - len(used_pred)

    out = pd.DataFrame(rows, columns=["FADTC", "FASTRESN", "source"]) if rows else _empty()
    if len(out):
        out["FASTRESN"] = out["FASTRESN"].clip(MIN_MEAL_G, MAX_MEAL_G)
        out = out.sort_values("FADTC").reset_index(drop=True)

    stats = {
        "mode": "meal_detector_nn",
        "n_reported": n_reported_raw,
        "n_after_merge": len(meals),
        "n_nn_detected": len(df_pred),
        "n_paired": n_pred_bolus,
        "n_reported_only": n_pred_rep,
        "n_bolus_only_added": n_bol_rep,
        "n_discarded_reported": n_discarded_rep,
        "n_discarded_nn": n_discarded_pred,
        "mean_meal_g": round(float(out["FASTRESN"].mean()), 1) if len(out) else 0.0,
    }
    return out, stats


def reconcile_meals(df_carbs, df_bolus, df_cgm=None, train_cutoff=None,
                    window_min=WINDOW_MIN, size_source="hybrid"):
    """Rule-based fallback reconciliation if NN checkpoint is not used."""
    stats = dict(mode="rule_fallback", n_reported=0, n_after_merge=0, n_paired=0,
                 n_reported_only=0, n_bolus_only_added=0, n_bolus_only_dropped=0,
                 n_size_overridden=0, n_capped=0, icr=np.nan, icr_source="")

    has_c = df_carbs is not None and len(df_carbs) > 0
    has_b = df_bolus is not None and len(df_bolus) > 0
    meals = df_carbs[["FADTC", "FASTRESN"]].dropna().copy() if has_c else _empty()[["FADTC", "FASTRESN"]]
    bolus = df_bolus[["FADTC", "FASTRESN"]].dropna().copy() if has_b else _empty()[["FADTC", "FASTRESN"]]
    stats["n_reported"] = len(meals)

    meals = merge_close_records(meals)
    meals = meals[meals["FASTRESN"] > 0].reset_index(drop=True)
    bolus = bolus[bolus["FASTRESN"] > 0].sort_values("FADTC").reset_index(drop=True)
    stats["n_after_merge"] = len(meals)

    pairs = {}
    if len(meals) and len(bolus):
        pairs = _pair_one_to_one(
            meals["FADTC"].values.astype("datetime64[ns]"),
            bolus["FADTC"].values.astype("datetime64[ns]"),
            window_min,
        )

    ratios = []
    for i, j in pairs.items():
        u = float(bolus.at[j, "FASTRESN"])
        if u >= 1.0 and (train_cutoff is None or meals.at[i, "FADTC"] < train_cutoff):
            ratios.append(float(meals.at[i, "FASTRESN"]) / u)
    if len(ratios) >= MIN_PAIRS_FOR_ICR:
        icr = float(np.clip(np.median(ratios), *ICR_RANGE))
        stats["icr_source"] = f"median of {len(ratios)} meal-bolus pairs"
    else:
        icr = DEFAULT_ICR
        stats["icr_source"] = f"default (only {len(ratios)} pairs)"
    stats["icr"] = icr

    rows = []
    paired_bolus = set(pairs.values())

    cgm_t = cgm_v = None
    if df_cgm is not None and len(df_cgm):
        c = df_cgm.sort_values("datetime")
        cgm_t = c["datetime"].values.astype("datetime64[ns]")
        cgm_v = c["cgm"].values.astype(float)

    for i in range(len(meals)):
        carbs = float(meals.at[i, "FASTRESN"])
        if i in pairs:
            j = pairs[i]
            u = float(bolus.at[j, "FASTRESN"])
            t = bolus.at[j, "FADTC"]
            est = u * icr
            if u >= 1.0 and size_source != "reported":
                if size_source == "bolus_icr":
                    carbs, stats["n_size_overridden"] = est, stats["n_size_overridden"] + 1
                elif carbs > HYBRID_RATIO * est or carbs < est / HYBRID_RATIO:
                    carbs, stats["n_size_overridden"] = est, stats["n_size_overridden"] + 1
            rows.append((t, carbs, "paired"))
            stats["n_paired"] += 1
        else:
            # Discard reported-only if CGM did not rise >= 20 mg/dL
            t_m = meals.at[i, "FADTC"]
            if cgm_t is not None:
                rise = _cgm_rise(cgm_t, cgm_v, t_m)
                if not (np.isfinite(rise) and rise >= MIN_RISE_MGDL):
                    continue
            rows.append((t_m, carbs, "reported_only"))
            stats["n_reported_only"] += 1

    for j in range(len(bolus)):
        if j in paired_bolus:
            continue
        u = float(bolus.at[j, "FASTRESN"])
        t = bolus.at[j, "FADTC"]
        ok = u >= 1.0 and cgm_t is not None
        if ok:
            rise = _cgm_rise(cgm_t, cgm_v, t)
            ok = np.isfinite(rise) and rise >= MIN_RISE_MGDL
        if ok:
            rows.append((t, u * icr, "bolus_only"))
            stats["n_bolus_only_added"] += 1
        else:
            stats["n_bolus_only_dropped"] += 1

    out = pd.DataFrame(rows, columns=["FADTC", "FASTRESN", "source"]) if rows else _empty()
    if len(out):
        capped = out["FASTRESN"] > MAX_MEAL_G
        stats["n_capped"] = int(capped.sum())
        out["FASTRESN"] = out["FASTRESN"].clip(MIN_MEAL_G, MAX_MEAL_G)
        out = out.sort_values("FADTC").reset_index(drop=True)
    return out, stats


def print_stats(s):
    if s.get("mode") == "meal_detector_nn":
        print(
            f"      Meal reconciliation (NN): {s['n_reported']} reported -> {s['n_after_merge']} merged | "
            f"NN-detected={s['n_nn_detected']} | "
            f"pred+bolus={s['n_paired']}, pred+rep={s['n_reported_only']}, bolus+rep={s['n_bolus_only_added']} | "
            f"discarded (rep={s['n_discarded_reported']}, nn={s['n_discarded_nn']}) | "
            f"mean={s['mean_meal_g']:.1f} g"
        )
    else:
        print(
            f"      Meal reconciliation: {s['n_reported']} reported -> "
            f"{s['n_after_merge']} after merging records <= {MERGE_GAP_MIN} min | "
            f"paired={s['n_paired']}, reported-only={s['n_reported_only']}, "
            f"bolus-only added={s['n_bolus_only_added']} "
            f"(dropped {s['n_bolus_only_dropped']}) | "
            f"size overridden={s['n_size_overridden']}, capped={s['n_capped']} | "
            f"ICR={s['icr']:.1f} g/U ({s['icr_source']})"
        )
