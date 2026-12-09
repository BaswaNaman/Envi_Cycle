"""
train.py – Training Pipeline for Modified Gompertz PINN and Baseline ANN Models
=================================================================================
Executes experiment-level split training for both the Conventional ANN Baseline
and the Physics-Informed Neural Network (PINN).

Fixes and Key Features:
  - Unit comparability: Filters to the standardized, unit-consistent experimental
    cohort (ds6) measuring specific cumulative methane yield (mL CH4 / g VS).
  - Explicit target distinction: Prevents conflating raw bottle gas with specific yield.
  - Training-only normalization: b_max and t_max are derived strictly from the
    training split to prevent data leakage.
  - Deepcopy checkpointing: Replaces shallow state_dict().copy() with copy.deepcopy.
  - Preserves missing values: Missing temperature is represented by temp_known=0.
  - Multi-objective PINN training: Embeds Modified Gompertz ODE residual, monotonicity
    penalty, and initial condition constraint via automatic differentiation.
  - Generates training loss progression graphs (figures/training_loss.png).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from baseline_model import BiogasBaselineANN
from pinn_model import BiogasPINN

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "combined_ad_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "figures"
REPORTS_DIR = BASE_DIR / "reports"

for d in (MODELS_DIR, FIGURES_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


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


def load_and_preprocess_data():
    """Load and preprocess the experimental dataset with strict physical integrity.

    Returns
    -------
    tuple
        (bmp_df, train_df, val_df, test_df, meta)
    """
    df = pd.read_csv(DATA_PATH)

    # Unit comparability check & target selection:
    # ds6 represents the standardized, continuous BMP time-series experiments
    # measuring specific cumulative biomethane production in mL CH4 / g VS.
    # ds2 measures raw bottle volume in mL without initial VS (cannot be normalized to
    # specific yield without inventing initial VS, which is strictly prohibited).
    # ds5 has no time-series (all time_days are NaN).
    bmp_df = df[
        (df["source_id"] == "ds6")
        & df["time_days"].notna()
        & df["biogas_daily"].notna()
    ].copy()

    bmp_df = bmp_df.sort_values(["experiment_id", "time_days"]).reset_index(drop=True)
    bmp_df["biogas_cum"] = bmp_df["biogas_daily"]  # ds6 values are already cumulative
    bmp_df["waste_category"] = bmp_df.apply(extract_waste_category, axis=1)

    categories = sorted(bmp_df["waste_category"].unique())
    cat2idx = {c: i for i, c in enumerate(categories)}

    # Experiment-level biological replicate split:
    # Replicate 1 for Training, Replicate 2 for Validation, Replicate 3 for Testing.
    # Completely prevents temporal leakage and ensures generalization across biological replicates.
    train_exps = ["ds6_PDF_R1", "ds6_PDF70_R1", "ds6_PDF120_R1", "ds6_PDF180_R1"]
    val_exps = ["ds6_PDF_R2", "ds6_PDF70_R2", "ds6_PDF120_R2", "ds6_PDF180_R2"]
    test_exps = ["ds6_PDF_R3", "ds6_PDF70_R3", "ds6_PDF120_R3", "ds6_PDF180_R3"]

    train_df = bmp_df[bmp_df["experiment_id"].isin(train_exps)].copy()
    val_df = bmp_df[bmp_df["experiment_id"].isin(val_exps)].copy()
    test_df = bmp_df[bmp_df["experiment_id"].isin(test_exps)].copy()

    # FIX: Normalization factors computed strictly from the TRAINING SPLIT ONLY
    t_max = float(train_df["time_days"].max())
    b_max = float(train_df["biogas_cum"].max())

    # Compute empirical B_max prior from training data
    train_bmaxs = []
    for c in categories:
        sub_g = train_df[train_df["waste_category"] == c]
        val = sub_g["biogas_cum"].max() if len(sub_g) > 0 else b_max
        train_bmaxs.append(val / b_max)
    train_bmaxs = np.array(train_bmaxs, dtype=np.float32)

    meta = {
        "categories": categories,
        "cat2idx": cat2idx,
        "t_max": t_max,
        "b_max": b_max,
        "train_bmaxs": train_bmaxs.tolist(),
        "train_exps": train_exps,
        "val_exps": val_exps,
        "test_exps": test_exps,
        "target_unit": "mL CH4 / g VS",
        "target_description": "Specific cumulative biomethane yield",
    }

    with open(MODELS_DIR / "data_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    return bmp_df, train_df, val_df, test_df, meta


def build_feature_arrays(df_subset: pd.DataFrame, meta: dict):
    """Transform DataFrame rows into normalized feature matrices."""
    t_max = meta["t_max"]
    b_max = meta["b_max"]
    cat2idx = meta["cat2idx"]
    n_cats = len(meta["categories"])

    t = df_subset["time_days"].values.astype(np.float32)
    # Temperature: preserve missingness without assuming zero (mesophilic 37°C reference)
    temp_known = df_subset["temperature"].notna().values.astype(np.float32)
    temp_val = df_subset["temperature"].fillna(37.0).values.astype(np.float32)
    temp_norm = (temp_val - 37.0) / 10.0

    cat_indices = df_subset["waste_category"].map(cat2idx).values
    cat_onehot = np.zeros((len(df_subset), n_cats), dtype=np.float32)
    for i, c_idx in enumerate(cat_indices):
        cat_onehot[i, c_idx] = 1.0

    t_norm = (t / t_max).reshape(-1, 1)
    temp_feat = np.column_stack([temp_norm, temp_known])

    X = np.hstack([t_norm, temp_feat, cat_onehot])
    y = (df_subset["biogas_cum"].values.astype(np.float32) / b_max).reshape(-1, 1)

    return X, y, t, cat_indices


def train_models():
    """Execute training for both ANN and PINN, logging curves and saving models."""
    print("=" * 65)
    print("STEP 1: Loading and Preprocessing Experimental Dataset")
    print("=" * 65)
    bmp_df, train_df, val_df, test_df, meta = load_and_preprocess_data()

    print(f"Target: {meta['target_description']} ({meta['target_unit']})")
    print(f"Total records: {len(bmp_df)} across {bmp_df['experiment_id'].nunique()} experiments")
    print(f"Train split: {len(train_df)} rows ({len(meta['train_exps'])} biological replicates)")
    print(f"Val split:   {len(val_df)} rows ({len(meta['val_exps'])} biological replicates)")
    print(f"Test split:  {len(test_df)} rows ({len(meta['test_exps'])} biological replicates)")
    print(f"Normalization constants (Train only): t_max = {meta['t_max']:.1f} days, b_max = {meta['b_max']:.2f} {meta['target_unit']}")

    X_train, y_train, _, _ = build_feature_arrays(train_df, meta)
    X_val, y_val, _, _ = build_feature_arrays(val_df, meta)
    X_test, y_test, _, _ = build_feature_arrays(test_df, meta)

    in_features = X_train.shape[1]
    num_categories = len(meta["categories"])
    train_bmaxs = np.array(meta["train_bmaxs"], dtype=np.float32)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    # Set seeds for exact reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # -------------------------------------------------------------
    # 1. Train Conventional ANN Baseline
    # -------------------------------------------------------------
    print("\n" + "=" * 65)
    print("STEP 2: Training Conventional ANN Baseline")
    print("=" * 65)
    ann_model = BiogasBaselineANN(in_features=in_features, hidden_dim=64)
    optimizer_ann = optim.Adam(ann_model.parameters(), lr=0.005)
    criterion = nn.MSELoss()

    ann_train_losses = []
    ann_val_losses = []

    best_val_loss = float("inf")
    best_ann_state = None

    epochs = 1200
    for epoch in range(1, epochs + 1):
        ann_model.train()
        optimizer_ann.zero_grad()
        pred = ann_model(X_train_t)
        loss = criterion(pred, y_train_t)
        loss.backward()
        optimizer_ann.step()

        ann_train_losses.append(loss.item())

        if epoch % 10 == 0 or epoch == epochs:
            ann_model.eval()
            with torch.no_grad():
                val_pred = ann_model(X_val_t)
                val_loss = criterion(val_pred, y_val_t).item()
                ann_val_losses.append((epoch, val_loss))
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    # FIX: Deepcopy state dict to prevent in-place tensor modification
                    best_ann_state = copy.deepcopy(ann_model.state_dict())

            if epoch % 200 == 0 or epoch == epochs:
                print(f"Epoch {epoch:4d}/{epochs} | ANN Train MSE: {loss.item():.6f} | Val MSE: {val_loss:.6f}")

    if best_ann_state is not None:
        torch.save(best_ann_state, MODELS_DIR / "baseline_model.pt")
    else:
        torch.save(ann_model.state_dict(), MODELS_DIR / "baseline_model.pt")
    print(f"Baseline ANN saved to {MODELS_DIR / 'baseline_model.pt'} (Best Val MSE: {best_val_loss:.6f})")

    # -------------------------------------------------------------
    # 2. Train Physics-Informed Neural Network (PINN)
    # -------------------------------------------------------------
    print("\n" + "=" * 65)
    print("STEP 3: Training Physics-Informed Neural Network (PINN)")
    print("=" * 65)
    pinn_model = BiogasPINN(
        in_features=in_features,
        num_categories=num_categories,
        init_bmax=train_bmaxs,
        hidden_dim=64,
    )
    optimizer_pinn = optim.Adam(pinn_model.parameters(), lr=0.003)

    pinn_train_total = []
    pinn_data_losses = []
    pinn_ode_losses = []
    pinn_mono_losses = []
    pinn_ic_losses = []
    pinn_val_losses = []

    best_pinn_val = float("inf")
    best_pinn_state = None

    epochs_pinn = 1500
    for epoch in range(1, epochs_pinn + 1):
        pinn_model.train()
        optimizer_pinn.zero_grad()

        # 1. Supervised Data Loss
        pred_data = pinn_model(X_train_t)
        loss_data = criterion(pred_data, y_train_t)

        # 2. Physics Losses (Modified Gompertz ODE + Monotonicity + Initial Condition)
        loss_ode, loss_mono, loss_ic = pinn_model.compute_physics_loss(
            n_colloc=128,
            t_max=meta["t_max"],
            b_max=meta["b_max"],
        )

        # Multi-objective PINN Loss
        loss_total = loss_data + 0.05 * loss_ode + 0.10 * loss_mono + 0.15 * loss_ic
        loss_total.backward()
        optimizer_pinn.step()

        pinn_train_total.append(loss_total.item())
        pinn_data_losses.append(loss_data.item())
        pinn_ode_losses.append(loss_ode.item())
        pinn_mono_losses.append(loss_mono.item())
        pinn_ic_losses.append(loss_ic.item())

        if epoch % 10 == 0 or epoch == epochs_pinn:
            pinn_model.eval()
            with torch.no_grad():
                val_pred = pinn_model(X_val_t)
                val_loss = criterion(val_pred, y_val_t).item()
                pinn_val_losses.append((epoch, val_loss))
                if val_loss < best_pinn_val:
                    best_pinn_val = val_loss
                    # FIX: Deepcopy state dict to prevent in-place tensor modification
                    best_pinn_state = copy.deepcopy(pinn_model.state_dict())

            if epoch % 250 == 0 or epoch == epochs_pinn:
                print(
                    f"Epoch {epoch:4d}/{epochs_pinn} | Total: {loss_total.item():.6f} | "
                    f"Data: {loss_data.item():.6f} | ODE: {loss_ode.item():.6f} | "
                    f"Mono: {loss_mono.item():.6f} | Val MSE: {val_loss:.6f}"
                )

    if best_pinn_state is not None:
        torch.save(best_pinn_state, MODELS_DIR / "pinn_model.pt")
    else:
        torch.save(pinn_model.state_dict(), MODELS_DIR / "pinn_model.pt")
    print(f"PINN model saved to {MODELS_DIR / 'pinn_model.pt'} (Best Val MSE: {best_pinn_val:.6f})")

    # -------------------------------------------------------------
    # 3. Generate Training Loss Figure
    # -------------------------------------------------------------
    print("\n" + "=" * 65)
    print("STEP 4: Generating Training Loss Graphs")
    print("=" * 65)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: ANN vs PINN Data Loss Progression
    epochs_range_ann = range(1, epochs + 1)
    epochs_range_pinn = range(1, epochs_pinn + 1)
    val_epochs_ann, val_mse_ann = zip(*ann_val_losses)
    val_epochs_pinn, val_mse_pinn = zip(*pinn_val_losses)

    axes[0].plot(epochs_range_ann, ann_train_losses, label="ANN Train Data Loss", color="#1f77b4", alpha=0.8)
    axes[0].plot(val_epochs_ann, val_mse_ann, label="ANN Val MSE", color="#1f77b4", linestyle="--")
    axes[0].plot(epochs_range_pinn, pinn_data_losses, label="PINN Train Data Loss", color="#2ca02c", alpha=0.8)
    axes[0].plot(val_epochs_pinn, val_mse_pinn, label="PINN Val MSE", color="#2ca02c", linestyle="--")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Mean Squared Error (log scale)", fontsize=11)
    axes[0].set_title("Data Loss & Generalization: ANN vs PINN", fontsize=12, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    # Panel 2: PINN Multi-Loss Decomposition
    axes[1].plot(epochs_range_pinn, pinn_train_total, label="PINN Total Loss", color="#d62728", lw=1.5)
    axes[1].plot(epochs_range_pinn, pinn_data_losses, label="Data Loss (MSE)", color="#2ca02c", lw=1.2)
    axes[1].plot(epochs_range_pinn, pinn_ode_losses, label="Gompertz ODE Residual", color="#ff7f0e", lw=1.2)
    axes[1].plot(epochs_range_pinn, pinn_mono_losses, label="Monotonicity Penalty", color="#9467bd", lw=1.2)
    axes[1].plot(epochs_range_pinn, pinn_ic_losses, label="Initial Condition Penalty", color="#8c564b", lw=1.2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Loss Component (log scale)", fontsize=11)
    axes[1].set_title("PINN Physics & Data Decomposition", fontsize=12, fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    out_fig = FIGURES_DIR / "training_loss.png"
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print(f"Saved training loss graph to {out_fig}")


if __name__ == "__main__":
    train_models()
