"""
run_paper_0043_0781_experiment.py
---------------------------------
End-to-end experiments on T1DEXI-01-0043 and T1DEXI-01-0781 using the
Paper-Exact meal detector (`meal_estimator_nn_paper.pt` / Supplementary Table 1),
saving ALL outputs in separate directories so existing Current-model results
remain untouched:
  - Preprocessed CSVs     : D:\data_processed_paper\T1DEXI-01-{0043,0781}.csv
  - Trained Digital Twins : output_models_paper\T1DEXI-01-{0043,0781}\
  - Simulation Plots      : SIM-Paper\simulation_T1DEXI-01-{0043,0781}.png
  - Comparison CSVs       : comparison_{0043,0781}_current_vs_paper.csv
"""

import importlib.util
import os
import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
MEAL_ESTIMATOR_DIR = REPO_ROOT / "scripts" / "meal_estimator"
if str(MEAL_ESTIMATOR_DIR) not in sys.path:
    sys.path.insert(0, str(MEAL_ESTIMATOR_DIR))

import meal_reconciliation
from meal_estimator_nn_paper import (
    MODEL_CHECKPOINT_PAPER_PATH,
    detect_and_estimate_meals_paper,
)


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_paper_csv(preproc, target_code: str, out_csv: str):
    """
    Recompute ONLY `input_meal_carbs` using `meal_estimator_nn_paper.pt` on the
    exact same 5-min grid (LB.xpt + FACM.xpt + FAMLPM.xpt) while reusing the
    already-extracted HR/sleep/time columns from D:\\data_processed\\T1DEXI-01-{target_code}.csv
    (avoids re-scanning multi-GB VS.xpt).
    """
    clean_target = target_code.lstrip("0") or target_code
    sid = f"T1DEXI-01-{target_code.zfill(4)}"
    base_csv = rf"D:\data_processed\{sid}.csv"
    df_base = pd.read_csv(base_csv)

    # Load CGM, insulin, and reported carbs from .xpt exactly as 1_preprocess_raw_data.py does
    sub_lb = preproc.read_full_for_subject(
        "LB.xpt", clean_target, keep_cols=["USUBJID", "LBTESTCD", "LBDTC", "LBSTRESN"]
    )
    sub_lb = sub_lb[sub_lb["LBTESTCD"] == "GLUC"].copy()
    sub_lb["datetime"] = pd.to_datetime(sub_lb["LBDTC"], unit="s", errors="coerce")
    sub_lb["cgm"] = pd.to_numeric(sub_lb["LBSTRESN"], errors="coerce")
    sub_lb = sub_lb.sort_values("datetime").dropna(subset=["datetime", "cgm"])

    sub_facm = preproc.read_full_for_subject(
        "FACM.xpt",
        clean_target,
        keep_cols=["USUBJID", "FATESTCD", "FADTC", "FASTRESN", "INSSTYPE", "INSNMBOL", "INSEXBOL", "FADUR"],
    )
    sub_facm["FADTC"] = pd.to_datetime(sub_facm["FADTC"], unit="s", errors="coerce")
    sub_facm["FASTRESN"] = pd.to_numeric(sub_facm["FASTRESN"], errors="coerce")
    if "INSSTYPE" in sub_facm.columns:
        sub_facm["INSSTYPE"] = sub_facm["INSSTYPE"].apply(preproc.decode)
    df_basal = sub_facm[sub_facm["FATESTCD"] == "BASFLRT"].copy()
    if "INSSTYPE" in df_basal.columns:
        df_basal.loc[df_basal["INSSTYPE"] == "suspend", "FASTRESN"] = 0.0
    df_basal = df_basal.dropna(subset=["FADTC", "FASTRESN"])

    df_bolus = sub_facm[sub_facm["FATESTCD"] == "INSBOLUS"].dropna(subset=["FADTC", "FASTRESN"]).copy()
    if "INSEXBOL" in df_bolus.columns:
        df_bolus["INSEXBOL"] = pd.to_numeric(df_bolus["INSEXBOL"], errors="coerce").fillna(0.0)
    if "INSNMBOL" in df_bolus.columns:
        df_bolus["INSNMBOL"] = pd.to_numeric(df_bolus["INSNMBOL"], errors="coerce")
    if "FADUR" in df_bolus.columns:
        df_bolus["FADUR"] = df_bolus["FADUR"].apply(preproc.decode)

    sub_famlpm = preproc.read_full_for_subject(
        "FAMLPM.xpt",
        clean_target,
        keep_cols=["USUBJID", "FATESTCD", "FAMETHOD", "FACAT", "FADTC", "FASTRESN"],
    )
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

    grid = preproc.build_time_grid(sub_lb["datetime"].min(), sub_lb["datetime"].max())
    df_grid = pd.DataFrame({"datetime_local": grid})
    df_grid = pd.merge_asof(
        df_grid.sort_values("datetime_local"),
        sub_lb[["datetime", "cgm"]].sort_values("datetime"),
        left_on="datetime_local",
        right_on="datetime",
        direction="nearest",
        tolerance=pd.Timedelta("2.5min"),
    ).drop(columns=["datetime"])
    df_grid["output_cgm"] = df_grid["cgm"].interpolate(method="linear", limit=3)

    basal_series = preproc.build_basal_dose_series(df_basal, grid)
    bolus_series = preproc.build_bolus_dose_series(df_bolus, grid)
    df_grid["input_insulin"] = basal_series.values + bolus_series.values * 12.0

    # Reconcile meals using Paper-Exact NN
    meal_reconciliation.detect_and_estimate_meals = detect_and_estimate_meals_paper
    df_meals, meal_stats = meal_reconciliation.reconcile_meals_nn(
        df_carbs,
        df_bolus,
        grid_timestamps=df_grid["datetime_local"],
        cgm_grid=df_grid["output_cgm"].values,
        insulin_grid=df_grid["input_insulin"].values,
        checkpoint_path=MODEL_CHECKPOINT_PAPER_PATH,
    )
    meal_reconciliation.print_stats(meal_stats)
    carbs_series = preproc.bucketize_point_events(df_meals, "FADTC", "FASTRESN", grid)
    df_grid["input_meal_carbs_paper"] = carbs_series.values

    # Align onto exact rows of df_base and update ONLY input_meal_carbs
    df_grid["time"] = df_grid["datetime_local"].dt.strftime("%Y-%m-%d %H:%M:%S")
    carb_map = dict(zip(df_grid["time"], df_grid["input_meal_carbs_paper"]))
    df_out = df_base.copy()
    df_out["input_meal_carbs"] = df_out["time"].map(carb_map).fillna(0.0)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved Paper-NN CSV -> {out_csv} (rows={len(df_out)}, total carbs={df_out['input_meal_carbs'].sum():.1f} g)")


def run_for_subject(preproc, target_code: str, current_info_path: str):
    code_padded = target_code.zfill(4)
    sid = f"T1DEXI-01-{code_padded}"
    paper_dir = r"D:\data_processed_paper"
    paper_csv = os.path.join(paper_dir, f"{sid}.csv")

    print("\n" + "#" * 70)
    print(f" SUBJECT {sid}")
    print("#" * 70)

    print("=" * 70)
    print(f" [1/3] Building Paper-NN preprocessed CSV for {sid}...")
    print("=" * 70)
    build_paper_csv(preproc, code_padded, paper_csv)

    print("\n" + "=" * 70)
    print(f" [2/3] Training Individual Digital Twin for {sid} -> models/individual_paper/...")
    print("=" * 70)
    train_mod = _load_mod(f"train_paper_{code_padded}", str(REPO_ROOT / "scripts" / "pipeline" / "2_train_individual_model.py"))
    train_mod.DATA_PROCESSED_DIR = paper_dir
    train_mod.OUTPUT_MODEL_DIR = str(REPO_ROOT / "models" / "individual_paper") + os.sep
    os.makedirs(train_mod.OUTPUT_MODEL_DIR, exist_ok=True)
    res = train_mod.train_subject(sid)
    print("Train status:", res.get("status"), "| final_rmse:", res.get("final_rmse"))

    print("\n" + "=" * 70)
    print(f" [3/3] Running Simulation for {sid} -> results/paper/...")
    print("=" * 70)
    orig_argv = sys.argv[:]
    sys.argv = ["3_run_simulation.py", code_padded]
    try:
        sim_mod = _load_mod(f"sim_paper_{code_padded}", str(REPO_ROOT / "scripts" / "pipeline" / "3_run_simulation.py"))
    finally:
        sys.argv = orig_argv

    sim_mod.DATA_PROCESSED_DIR = paper_dir
    sim_mod.CSV_PATH = paper_csv
    sim_mod.YOUR_TRAINED_MODEL_DIR = str(REPO_ROOT / "models" / "individual_paper" / sid) + os.sep
    sim_mod.OUTPUT_DIR = str(REPO_ROOT / "results" / "paper")
    os.makedirs(sim_mod.OUTPUT_DIR, exist_ok=True)
    sim_mod.OUTPUT_FIG = os.path.join(sim_mod.OUTPUT_DIR, f"simulation_{sid}.png")
    sim_mod.run_simulation()

    cur_info = pd.read_csv(current_info_path, index_col=0).iloc[:, 0]
    pap_info = pd.read_csv(REPO_ROOT / "models" / "individual_paper" / sid / "info.csv", index_col=0).iloc[:, 0]

    metrics = [
        "TIR", "TAR", "TBR", "GlucoseVariability",
        "RMSE_AIPop_train", "RMSE_AIPop_test",
        "RMSE_AIDT_train", "RMSE_AIDT_test",
        "TIR_test", "TIR_AIPop_test", "TIR_AIDT_test",
        "TAR_test", "TAR_AIPop_test", "TAR_AIDT_test",
        "TBR_test", "TBR_AIPop_test", "TBR_AIDT_test",
    ]
    rows = []
    for m in metrics:
        v_cur = float(cur_info[m])
        v_pap = float(pap_info[m])
        rows.append({
            "metric": m,
            "Current_NN": round(v_cur, 2),
            "Paper_NN": round(v_pap, 2),
            "Diff (Paper-Current)": round(v_pap - v_cur, 2),
        })
    df_cmp = pd.DataFrame(rows)
    out_cmp = REPO_ROOT / "reports" / "comparisons" / f"comparison_{code_padded}_current_vs_paper.csv"
    out_cmp.parent.mkdir(parents=True, exist_ok=True)
    df_cmp.to_csv(out_cmp, index=False)
    print("\n" + "=" * 70)
    print(f" {sid} DIGITAL TWIN COMPARISON (Current vs Paper-Exact)")
    print(f" Current baseline: {current_info_path}")
    print("=" * 70)
    print(df_cmp.to_string(index=False))


def main():
    preproc = _load_mod("preproc_paper", str(REPO_ROOT / "scripts" / "pipeline" / "1_preprocess_raw_data.py"))
    subjects = [
        ("0043", str(REPO_ROOT / "models" / "individual_withai" / "T1DEXI-01-0043" / "info.csv")),
        ("0781", str(REPO_ROOT / "models" / "individual" / "T1DEXI-01-0781" / "info.csv")),
    ]
    for code, cur_info in subjects:
        run_for_subject(preproc, code, cur_info)


if __name__ == "__main__":
    main()
