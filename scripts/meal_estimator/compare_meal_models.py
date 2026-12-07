"""
compare_meal_models.py
----------------------
Non-destructive side-by-side comparison on real T1DEXI patients between:
  - Current Model (`meal_estimator_nn.pt` / `extract_32_features`)
  - Paper-Exact Model (`meal_estimator_nn_paper.pt` / Supplementary Table 1)

Reads `D:\\data_processed\\{sid}.csv` for the aligned CGM + insulin grid and
raw `FACM.xpt` / `FAMLPM.xpt` for boluses and self-reported meals, without
modifying any existing CSVs or model directories.
Saves results to `meal_comparison_t1dexi.csv`.
"""

import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

from meal_estimator_nn import MODEL_CHECKPOINT_PATH, detect_and_estimate_meals
from meal_estimator_nn_paper import MODEL_CHECKPOINT_PAPER_PATH, detect_and_estimate_meals_paper
from meal_reconciliation import (
    MAX_MEAL_G,
    MIN_BOLUS_U,
    MIN_MEAL_G,
    WINDOW_MIN,
    _pair_one_to_one,
    merge_close_records,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBJECTS = ["T1DEXI-01-0011", "T1DEXI-01-0043", "T1DEXI-01-0629", "T1DEXI-01-0781"]
DATA_DIR = Path(r"D:\data_processed")


def _load_preproc_module():
    preproc_path = REPO_ROOT / "scripts" / "pipeline" / "1_preprocess_raw_data.py"
    spec = importlib.util.spec_from_file_location("preproc_mod", str(preproc_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_bolus_and_carbs(preproc, clean_target: str):
    sub_facm = preproc.read_full_for_subject(
        "FACM.xpt", clean_target,
        keep_cols=["USUBJID", "FATESTCD", "FADTC", "FASTRESN"],
    )
    df_bolus = pd.DataFrame()
    if len(sub_facm):
        sub_facm["FATESTCD"] = sub_facm["FATESTCD"].apply(preproc.decode)
        sub_facm["FADTC"] = pd.to_datetime(sub_facm["FADTC"], unit="s", errors="coerce")
        sub_facm["FASTRESN"] = pd.to_numeric(sub_facm["FASTRESN"], errors="coerce")
        df_bolus = sub_facm[sub_facm["FATESTCD"] == "INSBOLUS"].dropna(subset=["FADTC", "FASTRESN"]).copy()

    sub_famlpm = preproc.read_full_for_subject(
        "FAMLPM.xpt", clean_target,
        keep_cols=["USUBJID", "FATESTCD", "FAMETHOD", "FACAT", "FADTC", "FASTRESN"],
    )
    df_carbs = pd.DataFrame()
    if len(sub_famlpm):
        for col in ("FATESTCD", "FAMETHOD", "FACAT"):
            sub_famlpm[col] = sub_famlpm[col].apply(preproc.decode)
        dcarb = sub_famlpm[sub_famlpm["FATESTCD"] == "DCARBT"].copy()
        dcarb["FADTC"] = pd.to_datetime(dcarb["FADTC"], unit="s", errors="coerce")
        dcarb["FASTRESN"] = pd.to_numeric(dcarb["FASTRESN"], errors="coerce")
        dcarb = dcarb.dropna(subset=["FADTC", "FASTRESN"])
        sr = dcarb[dcarb["FAMETHOD"] == "SELF-REPORT"].drop_duplicates(subset=["FADTC"])
        rfpm = dcarb[(dcarb["FAMETHOD"] == "RFPM") & (dcarb["FACAT"] == "CONSUMED")]
        rfpm_fb = rfpm[~rfpm["FADTC"].isin(sr["FADTC"])].drop_duplicates(subset=["FADTC"])
        df_carbs = pd.concat([sr, rfpm_fb], ignore_index=True).sort_values("FADTC")
    return df_carbs, df_bolus


def _eval_reconcile(df_pred, df_carbs, df_bolus):
    meals = merge_close_records(df_carbs[["FADTC", "FASTRESN"]].dropna().copy())
    meals = meals[meals["FASTRESN"] > 0].reset_index(drop=True)
    bolus = df_bolus[["FADTC", "FASTRESN"]].dropna().copy()
    bolus = bolus[bolus["FASTRESN"] >= MIN_BOLUS_U].sort_values("FADTC").reset_index(drop=True)

    t_pred = df_pred["FADTC"].values.astype("datetime64[ns]") if len(df_pred) else np.array([], dtype="datetime64[ns]")
    t_rep = meals["FADTC"].values.astype("datetime64[ns]") if len(meals) else np.array([], dtype="datetime64[ns]")
    t_bol = bolus["FADTC"].values.astype("datetime64[ns]") if len(bolus) else np.array([], dtype="datetime64[ns]")

    used_pred, used_rep, used_bol = set(), set(), set()
    rows = []
    pb_rep_errs = []

    if len(t_pred) and len(t_bol):
        p_b = _pair_one_to_one(t_pred, t_bol, WINDOW_MIN)
        b_r = _pair_one_to_one(t_bol, t_rep, WINDOW_MIN) if len(t_rep) else {}
        for pi, bj in p_b.items():
            used_pred.add(pi)
            used_bol.add(bj)
            c_est = float(df_pred.at[pi, "FASTRESN"])
            rows.append((bolus.at[bj, "FADTC"], c_est, "pred_bolus"))
            if bj in b_r:
                used_rep.add(b_r[bj])
                c_rep = float(np.clip(meals.at[b_r[bj], "FASTRESN"], MIN_MEAL_G, MAX_MEAL_G))
                pb_rep_errs.append(abs(c_est - c_rep))

    n_pred_bolus = len(rows)
    n_pred_rep = 0
    if len(t_pred) and len(t_rep):
        p_r = _pair_one_to_one(t_pred, t_rep, WINDOW_MIN, skip_a=used_pred, skip_b=used_rep)
        for pi, ri in p_r.items():
            used_pred.add(pi)
            used_rep.add(ri)
            rows.append((df_pred.at[pi, "FADTC"], float(np.clip(meals.at[ri, "FASTRESN"], MIN_MEAL_G, MAX_MEAL_G)), "pred_rep"))
            n_pred_rep += 1

    n_bol_rep = 0
    if len(t_bol) and len(t_rep):
        b_r2 = _pair_one_to_one(t_bol, t_rep, WINDOW_MIN, skip_a=used_bol, skip_b=used_rep)
        for bj, ri in b_r2.items():
            used_bol.add(bj)
            used_rep.add(ri)
            rows.append((bolus.at[bj, "FADTC"], float(np.clip(meals.at[ri, "FASTRESN"], MIN_MEAL_G, MAX_MEAL_G)), "bolus_rep"))
            n_bol_rep += 1

    out_g = np.array([r[1] for r in rows], dtype=float)
    cls_counts = np.bincount(df_pred["meal_class"].values, minlength=5).tolist() if len(df_pred) else [0]*5
    return {
        "n_rep_merged": len(meals),
        "rep_mean_g": round(float(np.clip(meals["FASTRESN"], MIN_MEAL_G, MAX_MEAL_G).mean()), 1) if len(meals) else 0.0,
        "nn_det": len(df_pred),
        "nn_mean_g": round(float(df_pred["FASTRESN"].mean()), 1) if len(df_pred) else 0.0,
        "nn_cls_[10,30,50,70,90]": str(cls_counts),
        "pred+bolus": n_pred_bolus,
        "pred+rep": n_pred_rep,
        "bolus+rep": n_bol_rep,
        "total_merged": len(rows),
        "disc_rep": len(meals) - len(used_rep),
        "disc_nn": len(df_pred) - len(used_pred),
        "final_mean_g": round(float(out_g.mean()), 1) if len(out_g) else 0.0,
        "mae_vs_rep_on_pb_g": round(float(np.mean(pb_rep_errs)), 1) if pb_rep_errs else np.nan,
    }


def main():
    if not MODEL_CHECKPOINT_PAPER_PATH.exists():
        raise FileNotFoundError(f"Train paper model first: {MODEL_CHECKPOINT_PAPER_PATH}")

    preproc = _load_preproc_module()
    rows = []

    for sid in SUBJECTS:
        csv_path = DATA_DIR / f"{sid}.csv"
        if not csv_path.exists():
            print(f"[SKIP] Missing {csv_path}")
            continue

        df_grid = pd.read_csv(csv_path)
        ts = pd.to_datetime(df_grid["time"])
        cgm = df_grid["output_cgm"].values.astype(float)
        ins = df_grid["input_insulin"].values.astype(float)

        clean_id = preproc.clean_id_from_subject_id(sid)
        df_carbs, df_bolus = _load_bolus_and_carbs(preproc, clean_id)

        pred_cur, _, _ = detect_and_estimate_meals(ts, cgm, ins, checkpoint_path=MODEL_CHECKPOINT_PATH)
        pred_pap, _, _ = detect_and_estimate_meals_paper(ts, cgm, ins, checkpoint_path=MODEL_CHECKPOINT_PAPER_PATH)

        for label, pred_df in [("Current_32feat", pred_cur), ("Paper_Table1_32feat", pred_pap)]:
            stats = _eval_reconcile(pred_df, df_carbs, df_bolus)
            rows.append({"subject": sid, "model": label, **stats})

    df_out = pd.DataFrame(rows)
    out_csv = REPO_ROOT / "reports" / "comparisons" / "meal_comparison_t1dexi.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print("\n" + "=" * 90)
    print(" REAL T1DEXI COMPARISON (Current vs Paper-Exact Supplementary Table 1)")
    print("=" * 90)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
