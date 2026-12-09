"""
evaluate.py – Comprehensive Evaluation & Comparative Benchmarking
==================================================================
Evaluates three models on the strictly held-out biological replicate test set:
  1. Modified Gompertz Mathematical Baseline:
     B(t) = B_max * exp( -exp( (R_max * e / B_max) * (lambda - t) + 1 ) )
  2. Conventional ANN Baseline:
     Multi-Layer Perceptron trained purely on empirical data loss (MSE).
  3. Physics-Informed Neural Network (PINN):
     PINN regularized with Gompertz ODE residual, monotonicity penalty, and IC constraint.

Computes:
  - MAE (Mean Absolute Error)
  - RMSE (Root Mean Squared Error)
  - R² (Coefficient of Determination)
  - Initial Condition Error at t=0 (|B(0)|)
  - Monotonicity Violations (% of steps with dB/dt < 0 across continuous time)
  - Saves actual vs predicted response curves to figures/actual_vs_predicted.png
  - Exports JSON evaluation metrics to reports/evaluation_metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import torch

from baseline_model import BiogasBaselineANN
from pinn_model import BiogasPINN

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "combined_ad_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "figures"
REPORTS_DIR = BASE_DIR / "reports"


def modified_gompertz(t: np.ndarray | float, b_max: float, r_max: float, lam: float) -> np.ndarray:
    """Modified Gompertz model for S-shaped cumulative biogas/methane production."""
    e = float(np.e)
    arg = (r_max * e / (b_max + 1e-8)) * (lam - t) + 1.0
    arg = np.clip(arg, -50.0, 50.0)
    return b_max * np.exp(-np.exp(arg))


def extract_waste_category(row: pd.Series) -> str:
    """Extract standard granular waste category from experiment_id and substrate_type."""
    exp = str(row["experiment_id"]).lower()
    sub = str(row["substrate_type"]).lower()

    if "pdf180" in exp or "pdf180" in sub:
        return "pdf_180"
    elif "pdf120" in exp or "pdf120" in sub:
        return "pdf_120"
    elif "pdf70" in exp or "pdf70" in sub:
        return "pdf_70"
    elif "pdf" in exp or "pdf" in sub:
        return "pdf_untreated"
    return sub


def compute_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and R2."""
    actual_flat = actual.flatten()
    pred_flat = pred.flatten()
    mae = float(np.mean(np.abs(actual_flat - pred_flat)))
    rmse = float(np.sqrt(np.mean((actual_flat - pred_flat) ** 2)))
    ss_tot = float(np.sum((actual_flat - np.mean(actual_flat)) ** 2))
    ss_res = float(np.sum((actual_flat - pred_flat) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-8))
    return {"mae": round(mae, 3), "rmse": round(rmse, 3), "r2": round(r2, 4)}


def run_evaluation():
    """Execute complete model evaluation and figure generation."""
    print("=" * 65)
    print("STEP 1: Loading Dataset, Metadata, and Trained Checkpoints")
    print("=" * 65)

    with open(MODELS_DIR / "data_metadata.json") as f:
        meta = json.load(f)

    df = pd.read_csv(DATA_PATH)
    bmp_df = df[
        (df["source_id"] == "ds6")
        & df["time_days"].notna()
        & df["biogas_daily"].notna()
    ].copy()
    bmp_df = bmp_df.sort_values(["experiment_id", "time_days"]).reset_index(drop=True)
    bmp_df["biogas_cum"] = bmp_df["biogas_daily"]
    bmp_df["waste_category"] = bmp_df.apply(extract_waste_category, axis=1)

    train_df = bmp_df[bmp_df["experiment_id"].isin(meta["train_exps"])].copy()
    test_df = bmp_df[bmp_df["experiment_id"].isin(meta["test_exps"])].copy()

    cat2idx = meta["cat2idx"]
    categories = meta["categories"]
    n_cats = len(categories)
    t_max = meta["t_max"]
    b_max = meta["b_max"]
    target_unit = meta.get("target_unit", "mL CH4 / g VS")

    def build_features(df_sub):
        t = df_sub["time_days"].values.astype(np.float32)
        temp_known = df_sub["temperature"].notna().values.astype(np.float32)
        temp_val = df_sub["temperature"].fillna(37.0).values.astype(np.float32)
        temp_norm = (temp_val - 37.0) / 10.0

        cat_indices = df_sub["waste_category"].map(cat2idx).values
        cat_onehot = np.zeros((len(df_sub), n_cats), dtype=np.float32)
        for i, c_idx in enumerate(cat_indices):
            cat_onehot[i, c_idx] = 1.0

        t_norm = (t / t_max).reshape(-1, 1)
        temp_feat = np.column_stack([temp_norm, temp_known])
        X = np.hstack([t_norm, temp_feat, cat_onehot])
        y = (df_sub["biogas_cum"].values.astype(np.float32) / b_max).reshape(-1, 1)
        return X, y, t, cat_indices

    X_test, y_test, t_test, _ = build_features(test_df)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_actual = y_test * b_max

    # -------------------------------------------------------------
    # 1. Fit Modified Gompertz Mathematical Model strictly on Train
    # -------------------------------------------------------------
    print("\nFitting Modified Gompertz Equation strictly on Training Split:")
    print("  B(t) = B_max * exp( -exp( (R_max * e / B_max) * (lambda - t) + 1 ) )")
    math_params = {}
    for c in categories:
        sub_mask = train_df["waste_category"] == c
        t_c = train_df.loc[sub_mask, "time_days"].values
        b_c = train_df.loc[sub_mask, "biogas_cum"].values
        try:
            popt, _ = curve_fit(
                modified_gompertz,
                t_c,
                b_c,
                p0=[b_c.max(), 10.0, 1.0],
                bounds=([0.0, 0.001, 0.0], [1000.0, 100.0, 30.0]),
            )
            math_params[c] = (float(popt[0]), float(popt[1]), float(popt[2]))
        except Exception:
            math_params[c] = (float(b_c.max()), 10.0, 0.5)

    print("Fitted Physical Parameters (Train):")
    for c, (bmax_fit, rmax_fit, lam_fit) in math_params.items():
        print(f"  {c:15s} : B_max = {bmax_fit:6.1f} {target_unit}, R_max = {rmax_fit:5.2f}/d, lambda = {lam_fit:4.2f} d")

    # Mathematical baseline predictions on Test
    math_preds = []
    for _, row in test_df.iterrows():
        c = row["waste_category"]
        t_val = row["time_days"]
        bmax_fit, rmax_fit, lam_fit = math_params.get(c, (b_max, 10.0, 1.0))
        math_preds.append(modified_gompertz(t_val, bmax_fit, rmax_fit, lam_fit))
    pred_math = np.array(math_preds).reshape(-1, 1)

    # -------------------------------------------------------------
    # 2. Load Trained ANN Baseline and PINN Checkpoints
    # -------------------------------------------------------------
    in_features = X_test.shape[1]

    ann = BiogasBaselineANN(in_features=in_features, hidden_dim=64)
    ann.load_state_dict(torch.load(MODELS_DIR / "baseline_model.pt", weights_only=True))
    ann.eval()

    pinn = BiogasPINN(in_features=in_features, num_categories=n_cats, hidden_dim=64)
    pinn.load_state_dict(torch.load(MODELS_DIR / "pinn_model.pt", weights_only=True))
    pinn.eval()

    # Physical parameters learned by PINN
    p_bmax, p_rmax, p_lam = pinn.get_physical_params(t_max=t_max, b_max=b_max)
    print("\nLearned Physical Parameters from PINN:")
    for ci, c in enumerate(categories):
        print(f"  {c:15s} : B_max = {p_bmax[ci].item():6.1f} {target_unit}, R_max = {p_rmax[ci].item():5.2f}/d, lambda = {p_lam[ci].item():4.2f} d")

    with torch.no_grad():
        pred_ann = ann(X_test_t).numpy() * b_max
        pred_pinn = pinn(X_test_t).numpy() * b_max

    # -------------------------------------------------------------
    # 3. Overall Metric Computation
    # -------------------------------------------------------------
    metrics_math = compute_metrics(y_test_actual, pred_math)
    metrics_ann = compute_metrics(y_test_actual, pred_ann)
    metrics_pinn = compute_metrics(y_test_actual, pred_pinn)

    print("\n" + "=" * 65)
    print("OVERALL PERFORMANCE ON HELD-OUT BIOLOGICAL TEST SPLIT")
    print("=" * 65)
    print(f"{'Model':<35s} | {'MAE':<10s} | {'RMSE':<10s} | {'R²':<8s}")
    print("-" * 70)
    print(f"{'Modified Gompertz Mathematical Model':<35s} | {metrics_math['mae']:<10.2f} | {metrics_math['rmse']:<10.2f} | {metrics_math['r2']:<8.4f}")
    print(f"{'Conventional ANN Baseline':<35s} | {metrics_ann['mae']:<10.2f} | {metrics_ann['rmse']:<10.2f} | {metrics_ann['r2']:<8.4f}")
    print(f"{'Physics-Informed NN (PINN)':<35s} | {metrics_pinn['mae']:<10.2f} | {metrics_pinn['rmse']:<10.2f} | {metrics_pinn['r2']:<8.4f}")
    print("-" * 70)

    # -------------------------------------------------------------
    # 4. Physical Consistency Verification
    # -------------------------------------------------------------
    # 1. Initial Condition Error at t=0
    t0_mat = np.zeros((n_cats, 1), dtype=np.float32)
    temp0_mat = np.zeros((n_cats, 2), dtype=np.float32)
    cat0_mat = np.eye(n_cats, dtype=np.float32)
    X0_eval = torch.tensor(np.hstack([t0_mat, temp0_mat, cat0_mat]), dtype=torch.float32)

    with torch.no_grad():
        ann_t0 = ann(X0_eval).numpy() * b_max
        pinn_t0 = pinn(X0_eval).numpy() * b_max

    # Modified Gompertz initial value at t=0
    math_t0_vals = [modified_gompertz(0.0, *math_params[c]) for c in categories]
    math_ic_err = float(np.mean(np.abs(math_t0_vals)))
    ann_ic_err = float(np.mean(np.abs(ann_t0)))
    pinn_ic_err = float(np.mean(np.abs(pinn_t0)))

    # 2. Monotonicity Violations across fine continuous grid [0, t_max]
    t_grid = np.linspace(0, 1.0, 100, dtype=np.float32).reshape(-1, 1)
    ann_mono_violations = 0
    pinn_mono_violations = 0
    math_mono_violations = 0
    total_grid_steps = n_cats * (len(t_grid) - 1)

    for c_i, c_name in enumerate(categories):
        c_vec = np.zeros((len(t_grid), n_cats), dtype=np.float32)
        c_vec[:, c_i] = 1.0
        temp_vec = np.zeros((len(t_grid), 2), dtype=np.float32)
        X_grid = torch.tensor(np.hstack([t_grid, temp_vec, c_vec]), dtype=torch.float32)
        with torch.no_grad():
            b_ann_grid = ann(X_grid).numpy().flatten()
            b_pinn_grid = pinn(X_grid).numpy().flatten()

        t_days_grid = t_grid.flatten() * t_max
        b_math_grid = modified_gompertz(t_days_grid, *math_params[c_name])

        ann_diff = np.diff(b_ann_grid)
        pinn_diff = np.diff(b_pinn_grid)
        math_diff = np.diff(b_math_grid)

        ann_mono_violations += int(np.sum(ann_diff < -1e-4))
        pinn_mono_violations += int(np.sum(pinn_diff < -1e-4))
        math_mono_violations += int(np.sum(math_diff < -1e-4))

    math_mono_rate = float(math_mono_violations / total_grid_steps * 100)
    ann_mono_rate = float(ann_mono_violations / total_grid_steps * 100)
    pinn_mono_rate = float(pinn_mono_violations / total_grid_steps * 100)

    print("\n" + "=" * 65)
    print("PHYSICAL CONSISTENCY VERIFICATION")
    print("=" * 65)
    print(f"Initial Condition Error at t=0 (|B(0)|):")
    print(f"  Modified Gompertz Model:     {math_ic_err:.3f} {target_unit}")
    print(f"  Conventional ANN Baseline:   {ann_ic_err:.3f} {target_unit}")
    print(f"  Physics-Informed NN (PINN):  {pinn_ic_err:.3f} {target_unit}")
    print(f"Monotonicity Violation Rate (dB/dt < 0 across continuous time):")
    print(f"  Modified Gompertz Model:     {math_mono_rate:.2f}% (strictly monotonic by formulation)")
    print(f"  Conventional ANN Baseline:   {ann_mono_rate:.2f}%")
    print(f"  Physics-Informed NN (PINN):  {pinn_mono_rate:.2f}%")

    # -------------------------------------------------------------
    # 5. Breakdown by Test Experiment
    # -------------------------------------------------------------
    test_breakdown = {}
    print("\n" + "=" * 65)
    print("PER-EXPERIMENT TEST BREAKDOWN (Biological Replicate 3)")
    print("=" * 65)
    print(f"{'Experiment':<18s} | {'Pts':<4s} | {'Math MAE':<9s} | {'ANN MAE':<9s} | {'PINN MAE':<9s} | {'Math R²':<8s} | {'ANN R²':<8s} | {'PINN R²':<8s}")
    print("-" * 85)

    for exp_id in meta["test_exps"]:
        mask = (test_df["experiment_id"] == exp_id).values
        act = y_test_actual[mask]
        pm = pred_math[mask]
        pa = pred_ann[mask]
        pp = pred_pinn[mask]

        m_m = compute_metrics(act, pm)
        m_a = compute_metrics(act, pa)
        m_p = compute_metrics(act, pp)

        test_breakdown[exp_id] = {
            "n_points": int(len(act)),
            "math": m_m,
            "ann": m_a,
            "pinn": m_p,
        }

        print(
            f"{exp_id:<18s} | {len(act):<4d} | "
            f"{m_m['mae']:<9.2f} | {m_a['mae']:<9.2f} | {m_p['mae']:<9.2f} | "
            f"{m_m['r2']:<8.4f} | {m_a['r2']:<8.4f} | {m_p['r2']:<8.4f}"
        )

    # Export full metrics JSON
    full_report = {
        "target_info": {
            "unit": target_unit,
            "description": meta.get("target_description", "Specific cumulative biomethane yield"),
            "t_max_days": t_max,
            "b_max": b_max,
        },
        "overall": {
            "modified_gompertz": metrics_math,
            "ann_baseline": metrics_ann,
            "pinn_model": metrics_pinn,
        },
        "physical_consistency": {
            "ic_error": {
                "unit": target_unit,
                "math": round(math_ic_err, 4),
                "ann": round(ann_ic_err, 4),
                "pinn": round(pinn_ic_err, 4),
            },
            "monotonicity_violation_percent": {
                "math": round(math_mono_rate, 2),
                "ann": round(ann_mono_rate, 2),
                "pinn": round(pinn_mono_rate, 2),
            },
        },
        "experiments": test_breakdown,
        "gompertz_parameters_train": {
            c: {
                "B_max": round(math_params[c][0], 2),
                "R_max": round(math_params[c][1], 2),
                "lambda_days": round(math_params[c][2], 2),
            }
            for c in categories
        },
        "pinn_learned_parameters": {
            c: {
                "B_max": round(p_bmax[ci].item(), 2),
                "R_max": round(p_rmax[ci].item(), 2),
                "lambda_days": round(p_lam[ci].item(), 2),
            }
            for ci, c in enumerate(categories)
        },
    }

    with open(REPORTS_DIR / "evaluation_metrics.json", "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nDetailed metrics written to {REPORTS_DIR / 'evaluation_metrics.json'}")

    # -------------------------------------------------------------
    # 6. Actual vs Predicted Figure Generation
    # -------------------------------------------------------------
    print("\n" + "=" * 65)
    print("STEP 6: Generating Actual vs Predicted Curves (figures/actual_vs_predicted.png)")
    print("=" * 65)

    viz_exps = meta["test_exps"]
    n_viz = len(viz_exps)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    pretty_names = {
        "pdf_untreated": "Untreated Digestate Pulp (PDF)",
        "pdf_70": "Thermal Treatment 70°C (PDF70)",
        "pdf_120": "Thermal Treatment 120°C (PDF120)",
        "pdf_180": "Thermal Treatment 180°C (PDF180)",
    }

    for idx, exp_id in enumerate(viz_exps):
        ax = axes[idx]
        mask = (test_df["experiment_id"] == exp_id).values
        sub_df = test_df[mask].sort_values("time_days")

        t_days = sub_df["time_days"].values
        y_act = sub_df["biogas_cum"].values
        c_name = sub_df["waste_category"].iloc[0]
        c_idx = cat2idx[c_name]

        # Generate smooth continuous prediction line across [0, 90]
        t_dense = np.linspace(0, t_max, 150, dtype=np.float32)
        t_dense_norm = (t_dense / t_max).reshape(-1, 1)
        temp_dense = np.zeros((len(t_dense), 2), dtype=np.float32)
        c_dense = np.zeros((len(t_dense), n_cats), dtype=np.float32)
        c_dense[:, c_idx] = 1.0
        X_dense_t = torch.tensor(np.hstack([t_dense_norm, temp_dense, c_dense]), dtype=torch.float32)

        with torch.no_grad():
            y_ann_dense = ann(X_dense_t).numpy() * b_max
            y_pinn_dense = pinn(X_dense_t).numpy() * b_max

        bmax_fit, rmax_fit, lam_fit = math_params.get(c_name, (b_max, 10.0, 1.0))
        y_math_dense = modified_gompertz(t_dense, bmax_fit, rmax_fit, lam_fit)

        # Plot actual scatter vs smooth prediction lines
        ax.scatter(t_days, y_act, color="#000000", s=40, label="Experimental Actual (R3)", zorder=5)
        ax.plot(
            t_dense, y_math_dense,
            label=f"Modified Gompertz (R²={test_breakdown[exp_id]['math']['r2']:.3f})",
            color="#ff7f0e", linestyle="--", lw=2.0
        )
        ax.plot(
            t_dense, y_ann_dense,
            label=f"Conventional ANN (R²={test_breakdown[exp_id]['ann']['r2']:.3f})",
            color="#1f77b4", linestyle="-.", lw=2.0
        )
        ax.plot(
            t_dense, y_pinn_dense,
            label=f"PINN (R²={test_breakdown[exp_id]['pinn']['r2']:.3f})",
            color="#2ca02c", linestyle="-", lw=2.4
        )

        display_name = pretty_names.get(c_name, c_name)
        ax.set_title(f"{display_name} — Test Replicate R3", fontsize=12, fontweight="bold")
        ax.set_xlabel("Digestion Time (days)", fontsize=10)
        ax.set_ylabel(f"Cumulative Biomethane ({target_unit})", fontsize=10)
        ax.set_xlim(-2, t_max + 2)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=9, loc="lower right")

    plt.suptitle(
        "Anaerobic Digestion: Actual vs Predicted S-Shaped Cumulative Biomethane Production",
        fontsize=14, fontweight="bold", y=0.995
    )
    plt.tight_layout()
    out_fig = FIGURES_DIR / "actual_vs_predicted.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved actual vs predicted figure to {out_fig}")


if __name__ == "__main__":
    run_evaluation()
