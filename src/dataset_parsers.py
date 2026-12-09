"""
dataset_parsers.py – Dataset-Specific Parsing Logic
=====================================================
Each real-world dataset has its own quirks: headers embedded in data rows,
Spanish column names, multi-level headers in Excel, Excel row padding, etc.

This module provides custom parsers for each known dataset that extract
data into the common schema:
  - experiment_id
  - time_days
  - temperature
  - substrate_type
  - initial_vs
  - biogas_daily
  - methane_fraction

Missing values are preserved as NaN, never filled with zeros.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COMMON_COLUMNS = [
    "experiment_id",
    "time_days",
    "temperature",
    "substrate_type",
    "initial_vs",
    "biogas_daily",
    "methane_fraction",
]


def _ensure_common_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all 7 common columns exist, filling unmapped with NaN."""
    for col in COMMON_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    # Place COMMON_COLUMNS first, followed by provenance metadata
    meta_cols = [c for c in df.columns if c not in COMMON_COLUMNS]
    return df[COMMON_COLUMNS + meta_cols]


# ===================================================================
# DATASET 2: Ghana Food Waste BMP / Pilot (Zenodo 14921811)
# ===================================================================

def parse_ds2_bmp(path: Path) -> pd.DataFrame | None:
    """Parse bmp_data.csv – high-frequency cumulative gas from AMPTS-II.

    AMPTS-II export was saved from Excel with formula rows extending to 1,048,575.
    The actual experiment runs up to ~503 hours (~21 days BMP period).
    The 'Hour' column values (0.04167 = 1 hr) represent time in days (1/24 day).
    """
    df = pd.read_csv(path, encoding="utf-8-sig", sep=";", on_bad_lines="skip", low_memory=False)
    if "Hour" not in df.columns:
        return None

    # Parse Hour as float
    hour_s = pd.to_numeric(df["Hour"].astype(str).str.replace(",", "."), errors="coerce")
    valid_len = 503
    df_valid = df.iloc[:valid_len].copy()
    hour_valid = hour_s.iloc[:valid_len]

    # Convert comma decimals to float for all columns
    for col in df_valid.columns:
        df_valid[col] = pd.to_numeric(
            df_valid[col].astype(str).str.replace(",", ".").str.strip(), errors="coerce"
        )

    time_days = hour_valid  # 0.0416667 to 20.9583 days (21-day test)

    reactor_cols = [c for c in df_valid.columns if c != "Hour"]
    rows = []
    for reactor in reactor_cols:
        series_cum = df_valid[reactor].dropna()
        if len(series_cum) < 2:
            continue
        daily = series_cum.diff().clip(lower=0)
        daily.iloc[0] = series_cum.iloc[0]

        sub = pd.DataFrame({
            "experiment_id": f"ds2_{reactor.strip().replace(' ', '_')}",
            "time_days": time_days.loc[series_cum.index],
            "biogas_daily": daily,
            "substrate_type": "food_residues_ghana",
            "source_id": "ds2",
            "source_file": path.name,
        })
        rows.append(sub)

    if not rows:
        return None

    result = pd.concat(rows, ignore_index=True)
    return _ensure_common_columns(result)


def parse_ds2_gas(path: Path) -> pd.DataFrame | None:
    """Parse gas_data.csv – weekly gas composition and AD rates.

    Row 2 contains the header. Data starts at row 3.
    """
    df = pd.read_csv(path, encoding="latin-1", sep=";", header=None, on_bad_lines="skip", low_memory=False)
    if df.shape[0] < 4:
        return None

    data = df.iloc[3:].copy().reset_index(drop=True)

    day_s = pd.to_numeric(data.iloc[:, 1].astype(str).str.replace(",", "."), errors="coerce")
    gas_s = pd.to_numeric(data.iloc[:, 3].astype(str).str.replace(",", "."), errors="coerce")

    raw_ch4 = data.iloc[:, 19].astype(str).str.replace("%", "").str.replace(",", ".").str.strip()
    ch4_s = pd.to_numeric(raw_ch4, errors="coerce")

    valid_mask = day_s.notna()
    if not valid_mask.any():
        return None

    result = pd.DataFrame({
        "experiment_id": "ds2_pilot_reactor",
        "time_days": day_s[valid_mask],
        "biogas_daily": gas_s[valid_mask],
        "methane_fraction": ch4_s[valid_mask],
        "substrate_type": "food_residues_ghana",
        "source_id": "ds2",
        "source_file": path.name,
    })
    return _ensure_common_columns(result)


def parse_ds2_pilot(path: Path) -> pd.DataFrame | None:
    """Parse pilot_data.csv – pilot reactor chemical analyses.

    Contains two sections: OUTLET (row 0 to ~55) and INLET (row 56+).
    Headers are on row 2 (for OUTLET) and row 58 (for INLET).
    Col 1 = Day, Col 16 = VS volatil solids (mg/L).
    """
    df = pd.read_csv(path, encoding="latin-1", sep=";", header=None, on_bad_lines="skip", low_memory=False)
    if df.shape[0] < 4:
        return None

    # Detect inlet split row
    inlet_split = None
    for i in range(len(df)):
        if "inlet" in str(df.iloc[i, 0]).lower():
            inlet_split = i
            break

    frames = []

    # Section 1: OUTLET
    end_idx = inlet_split if inlet_split is not None else len(df)
    outlet_data = df.iloc[3:end_idx].copy().reset_index(drop=True)
    day_s = pd.to_numeric(outlet_data.iloc[:, 1].astype(str).str.replace(",", "."), errors="coerce")
    vs_s = pd.to_numeric(outlet_data.iloc[:, 16].astype(str).str.replace(",", "."), errors="coerce")
    vmask = day_s.notna()
    if vmask.any():
        frames.append(pd.DataFrame({
            "experiment_id": "ds2_pilot_outlet",
            "time_days": day_s[vmask],
            "initial_vs": vs_s[vmask],
            "substrate_type": "food_residues_ghana",
            "source_id": "ds2",
            "source_file": path.name,
        }))

    # Section 2: INLET
    if inlet_split is not None and inlet_split + 3 < len(df):
        inlet_data = df.iloc[inlet_split + 3:].copy().reset_index(drop=True)
        day_in = pd.to_numeric(inlet_data.iloc[:, 1].astype(str).str.replace(",", "."), errors="coerce")
        vs_in = pd.to_numeric(inlet_data.iloc[:, 16].astype(str).str.replace(",", "."), errors="coerce")
        vmask_in = day_in.notna()
        if vmask_in.any():
            frames.append(pd.DataFrame({
                "experiment_id": "ds2_pilot_inlet",
                "time_days": day_in[vmask_in],
                "initial_vs": vs_in[vmask_in],
                "substrate_type": "food_residues_ghana",
                "source_id": "ds2",
                "source_file": path.name,
            }))

    if not frames:
        return None

    result = pd.concat(frames, ignore_index=True)
    return _ensure_common_columns(result)


def parse_ds2_almemo(path: Path) -> pd.DataFrame | None:
    """Parse almemo_data.csv – lab reactor temperature logger.

    Row 2 contains: Date, Day, Temp. (Cº), pH.
    Data starts at row 3. Day -1 is pre-incubation; filter to Day >= 0.
    Since the logger takes multiple readings per day, we aggregate to daily
    mean temperature to align with the daily-scale schema.
    """
    df = pd.read_csv(path, encoding="latin-1", sep=";", header=None, on_bad_lines="skip", low_memory=False)
    if df.shape[0] < 4:
        return None

    data = df.iloc[3:].copy().reset_index(drop=True)
    day_s = pd.to_numeric(data.iloc[:, 1].astype(str).str.replace(",", "."), errors="coerce")
    temp_s = pd.to_numeric(data.iloc[:, 2].astype(str).str.replace(",", "."), errors="coerce")

    valid_mask = day_s.notna() & (day_s >= 0) & temp_s.notna()
    if not valid_mask.any():
        return None

    sub = pd.DataFrame({"time_days": day_s[valid_mask], "temperature": temp_s[valid_mask]})
    daily = sub.groupby("time_days")["temperature"].mean().round(2).reset_index()

    result = pd.DataFrame({
        "experiment_id": "ds2_lab_reactor",
        "time_days": daily["time_days"],
        "temperature": daily["temperature"],
        "substrate_type": "food_residues_ghana",
        "source_id": "ds2",
        "source_file": path.name,
    })
    return _ensure_common_columns(result)


# ===================================================================
# DATASET 5: Fishery Industrial Wastewater (Zenodo 12805035)
# ===================================================================

def parse_ds5_combined(folder: Path) -> pd.DataFrame | None:
    """Combine Av_batch_biogas.csv and CH4.csv into a unified batch record."""
    biogas_f = folder / "Av_batch_biogas.csv"
    ch4_f = folder / "CH4.csv"

    if not biogas_f.exists() and not ch4_f.exists():
        return None

    df_biogas = pd.read_csv(biogas_f, encoding="utf-8-sig", on_bad_lines="skip") if biogas_f.exists() else None
    df_ch4 = pd.read_csv(ch4_f, encoding="utf-8-sig", on_bad_lines="skip") if ch4_f.exists() else None

    n_rows = len(df_biogas) if df_biogas is not None else len(df_ch4)
    exp_ids = [f"ds5_batch_{i+1:02d}" for i in range(n_rows)]

    result = pd.DataFrame({
        "experiment_id": exp_ids,
        "substrate_type": "fishery_wastewater",
        "source_id": "ds5",
        "source_file": "Av_batch_biogas.csv + CH4.csv",
    })

    if df_biogas is not None and df_biogas.shape[1] >= 1:
        result["biogas_daily"] = pd.to_numeric(df_biogas.iloc[:, 0], errors="coerce")
    if df_ch4 is not None and df_ch4.shape[1] >= 1:
        ch4_vals = pd.to_numeric(df_ch4.iloc[:, 0], errors="coerce")
        if ch4_vals.dropna().median() < 1.0:
            ch4_vals = ch4_vals * 100.0
        result["methane_fraction"] = ch4_vals

    return _ensure_common_columns(result)


def parse_ds5_single(path: Path) -> pd.DataFrame | None:
    """Fallback single-file parser for dataset 5."""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
    except Exception:
        return None

    fname = path.name.lower()
    result = pd.DataFrame({
        "experiment_id": [f"ds5_batch_{i+1:02d}" for i in range(len(df))],
        "substrate_type": "fishery_wastewater",
        "source_id": "ds5",
        "source_file": path.name,
    })

    if "biogas" in fname:
        result["biogas_daily"] = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    elif "ch4" in fname:
        vals = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        if vals.dropna().median() < 1.0:
            vals = vals * 100.0
        result["methane_fraction"] = vals

    return _ensure_common_columns(result)


# ===================================================================
# DATASET 6: Two-step AD with Thermal Feedstock (Zenodo 14049870)
# ===================================================================

def parse_ds6_methane(path: Path) -> pd.DataFrame | None:
    """Parse 'Methane production' sheet from Dataset 6 XLSX.

    Row 1: Treatment groups (PDF, PDF70, PDF120, PDF180).
    Row 2: Replicates (R1, R2, R3).
    Row 3: Units (mL per g VS).
    Row 4+: Data (Col 0 = Measurement day).
    """
    try:
        xls = pd.ExcelFile(path)
    except Exception:
        return None

    if "Methane production" not in xls.sheet_names:
        return None

    df = xls.parse("Methane production", header=None)
    if df.shape[0] < 5:
        return None

    treatments = df.iloc[1, 1:].ffill().values
    replicates = df.iloc[2, 1:].values
    day_col = df.iloc[4:, 0]

    days_num = pd.to_numeric(day_col.astype(str).str.replace(",", "."), errors="coerce").values

    rows = []
    for i, (treatment, replicate) in enumerate(zip(treatments, replicates)):
        col_idx = i + 1
        if col_idx >= df.shape[1]:
            break
        treat_str = str(treatment).strip() if pd.notna(treatment) else "untreated"
        rep_str = str(replicate).strip() if pd.notna(replicate) else f"R{i+1}"

        gas_vals = pd.to_numeric(
            df.iloc[4:, col_idx].astype(str).str.replace(",", "."), errors="coerce"
        ).values

        sub = pd.DataFrame({
            "experiment_id": f"ds6_{treat_str}_{rep_str}",
            "time_days": days_num,
            "biogas_daily": gas_vals,
            "substrate_type": f"thermal_treated_{treat_str}",
            "source_id": "ds6",
            "source_file": path.name,
            "source_sheet": "Methane production",
        })
        rows.append(sub.dropna(subset=["time_days"]))

    if not rows:
        return None

    result = pd.concat(rows, ignore_index=True)
    return _ensure_common_columns(result)


# ===================================================================
# Dispatcher
# ===================================================================

DATASET_FILE_PARSERS: list[tuple[str, str, Any]] = [
    ("dataset_2_", "bmp_data.csv", parse_ds2_bmp),
    ("dataset_2_", "gas_data.csv", parse_ds2_gas),
    ("dataset_2_", "pilot_data.csv", parse_ds2_pilot),
    ("dataset_2_", "almemo_data.csv", parse_ds2_almemo),
    ("dataset_5_", "Av_batch_biogas.csv", parse_ds5_single),
    ("dataset_5_", "CH4.csv", parse_ds5_single),
    ("dataset_6_", ".xlsx", parse_ds6_methane),
]


def try_custom_parser(folder_name: str, file_path: Path) -> pd.DataFrame | None:
    """Find and execute a custom parser for the given file."""
    fname = file_path.name.lower()
    for prefix, pattern, parser_fn in DATASET_FILE_PARSERS:
        if folder_name.startswith(prefix) and pattern.lower() in fname:
            try:
                res = parser_fn(file_path)
                if res is not None and not res.empty:
                    return res
            except Exception as exc:
                print(f"  ⚠  Custom parser error for {file_path.name}: {exc}")
    return None
