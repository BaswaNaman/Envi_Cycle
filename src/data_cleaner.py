"""
data_cleaner.py – Standardise & Map Raw Datasets to the Common Schema
======================================================================
Reads every file in ``data/raw/`` (CSV / XLSX), applies dataset-specific
column mappings, standardises units, and writes one cleaned Parquet + CSV
per source into ``data/processed/``.

Finally, it concatenates all processed files into a single
``data/processed/combined_ad_dataset.csv`` master table.

Common Schema
~~~~~~~~~~~~~
=================  ==================================
Column             Meaning
=================  ==================================
experiment_id      Unique experiment identifier
time_days          Digestion time (days)
temperature        Digestion temperature (°C)
substrate_type     Waste / substrate type
initial_vs         Initial volatile solids (g or g/L)
biogas_daily       Daily biogas production (mL or L)
methane_fraction   Methane percentage (0–100)
=================  ==================================

**Missing values remain NaN – they are NEVER replaced with zero.**

Usage
-----
    python -m src.data_cleaner              # clean all
    python -m src.data_cleaner --ids 2 3    # clean only ranks 2 & 3
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
METADATA_DIR = ROOT_DIR / "data" / "metadata"

for _d in (PROCESSED_DIR, METADATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Common schema target columns
# ---------------------------------------------------------------------------
COMMON_COLUMNS = [
    "experiment_id",
    "time_days",
    "temperature",
    "substrate_type",
    "initial_vs",
    "biogas_daily",
    "methane_fraction",
]

# ---------------------------------------------------------------------------
# Column-mapping registry
# ---------------------------------------------------------------------------
# Each key is a regex that is matched against the *lowercase* column name
# found in raw data.  The value is the target common-schema column.
# Order matters: first match wins.

COLUMN_MAP_PATTERNS: list[tuple[str, str]] = [
    # ---- experiment / reactor identifiers ----
    (r"experiment.?id", "experiment_id"),
    (r"reactor.?(id|name|code|no)", "experiment_id"),
    (r"run.?(id|name|no)", "experiment_id"),
    (r"sample.?(id|name|code)", "experiment_id"),
    (r"batch.?(id|name|no)", "experiment_id"),
    (r"digester.?(id|name|no)", "experiment_id"),
    (r"^id$", "experiment_id"),
    (r"^reactor$", "experiment_id"),

    # ---- time ----
    (r"time.*day", "time_days"),
    (r"^day$", "time_days"),
    (r"^days$", "time_days"),
    (r"^time.*\(d\)", "time_days"),
    (r"^time$", "time_days"),
    (r"^t\s*\(d\)", "time_days"),
    (r"experimental.?day", "time_days"),
    (r"digestion.?time", "time_days"),
    (r"elapsed", "time_days"),
    (r"^d$", "time_days"),
    (r"^hrt", "__hrt"),

    # ---- temperature ----
    (r"temp.*\(?\s*[°ºc]", "temperature"),
    (r"^temperature$", "temperature"),
    (r"^temp$", "temperature"),
    (r"digester.?temp", "temperature"),
    (r"operating.?temp", "temperature"),
    (r"^t\s*\(°?c\)", "temperature"),

    # ---- substrate type ----
    (r"substrate.?type", "substrate_type"),
    (r"waste.?type", "substrate_type"),
    (r"feedstock", "substrate_type"),
    (r"^substrate$", "substrate_type"),
    (r"^inoculum$", "__inoculum"),
    (r"co.?substrate", "substrate_type"),

    # ---- volatile solids ----
    (r"initial.?vs", "initial_vs"),
    (r"^vs\s*\(", "initial_vs"),
    (r"^vs$", "initial_vs"),
    (r"volatile.?solid", "initial_vs"),
    (r"vs.*initial", "initial_vs"),
    (r"vs.*%", "initial_vs"),
    (r"^vs.*added", "initial_vs"),
    (r"^ts$", "__ts"),
    (r"total.?solid", "__ts"),

    # ---- biogas production ----
    (r"biogas.*daily", "biogas_daily"),
    (r"daily.*biogas", "biogas_daily"),
    (r"biogas.*prod", "biogas_daily"),
    (r"biogas.*volume", "biogas_daily"),
    (r"biogas.*rate", "biogas_daily"),
    (r"^biogas\s*\(", "biogas_daily"),
    (r"^biogas$", "biogas_daily"),
    (r"gas.*prod", "biogas_daily"),
    (r"cumul.*biogas", "__biogas_cumulative"),

    # ---- methane ----
    (r"methane.*frac", "methane_fraction"),
    (r"methane.*%", "methane_fraction"),
    (r"methane.*content", "methane_fraction"),
    (r"^ch4\s*%", "methane_fraction"),
    (r"^ch4\s*\(", "methane_fraction"),
    (r"^ch4$", "methane_fraction"),
    (r"ch4.*content", "methane_fraction"),
    (r"ch4.*frac", "methane_fraction"),
    (r"ch4.*percent", "methane_fraction"),
    (r"methane.*conc", "methane_fraction"),
    (r"methane.*comp", "methane_fraction"),
    (r"methane.*yield", "__methane_yield"),
]


def _map_column(raw_col: str) -> str | None:
    """Return the common-schema name for *raw_col*, or ``None``."""
    low = raw_col.strip().lower()
    for pattern, target in COLUMN_MAP_PATTERNS:
        if re.search(pattern, low):
            return target
    return None


# ---------------------------------------------------------------------------
# Unit standardisation helpers
# ---------------------------------------------------------------------------

def _standardise_methane_fraction(series: pd.Series) -> pd.Series:
    """Ensure methane fraction is in 0–100 percentage range.

    If median < 1 → assume fraction 0–1 and multiply by 100.
    """
    s = pd.to_numeric(series, errors="coerce")
    if s.median() < 1.0:
        s = s * 100.0
    return s


def _standardise_temperature(series: pd.Series) -> pd.Series:
    """Convert temperature to °C if it appears to be in Kelvin."""
    s = pd.to_numeric(series, errors="coerce")
    if s.median() > 200:
        s = s - 273.15
    return s


def _convert_cumulative_to_daily(series: pd.Series) -> pd.Series:
    """Differentiate cumulative gas production into daily values."""
    s = pd.to_numeric(series, errors="coerce")
    daily = s.diff()
    daily.iloc[0] = s.iloc[0]  # first day = first cumulative
    daily = daily.clip(lower=0)  # guard against negative noise
    return daily


# ---------------------------------------------------------------------------
# File readers
# ---------------------------------------------------------------------------

def _read_tabular(path: Path) -> list[tuple[str, pd.DataFrame]]:
    """Read a CSV or Excel file and return a list of (sheet_name, DataFrame).

    For CSV files the list contains a single entry with sheet='sheet0'.
    """
    suffix = path.suffix.lower()
    frames: list[tuple[str, pd.DataFrame]] = []

    if suffix == ".csv":
        # Try common encodings and separators
        for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
            for sep in (",", ";", "\t"):
                try:
                    df = pd.read_csv(path, encoding=enc, sep=sep,
                                     low_memory=False, on_bad_lines="skip")
                    if len(df.columns) > 1:
                        frames.append(("sheet0", df))
                        return frames
                except Exception:
                    continue
        # Last resort
        try:
            df = pd.read_csv(path, encoding="latin-1", low_memory=False,
                             on_bad_lines="skip")
            frames.append(("sheet0", df))
        except Exception as exc:
            print(f"  ⚠  Could not read {path.name}: {exc}")
    elif suffix in (".xlsx", ".xls"):
        try:
            xls = pd.ExcelFile(path)
            for sheet in xls.sheet_names:
                df = xls.parse(sheet)
                if not df.empty:
                    frames.append((sheet, df))
        except Exception as exc:
            print(f"  ⚠  Could not read {path.name}: {exc}")
    else:
        print(f"  ⏭  Skipping unsupported format: {path.name}")

    return frames


# ---------------------------------------------------------------------------
# Core cleaning pipeline
# ---------------------------------------------------------------------------

def clean_dataframe(
    df: pd.DataFrame,
    source_id: str,
    source_label: str,
    sheet_name: str = "",
) -> pd.DataFrame | None:
    """Map raw columns → common schema, standardise units, return cleaned df.

    Returns ``None`` if the dataframe has no mappable columns.
    """
    # Build the mapping for this dataframe
    mapped: dict[str, str] = {}
    for col in df.columns:
        target = _map_column(str(col))
        if target and not target.startswith("__"):
            if target not in mapped.values():
                mapped[col] = target

    if not mapped:
        return None

    # Build the output frame
    out = pd.DataFrame()
    for raw_col, target_col in mapped.items():
        out[target_col] = df[raw_col]

    # ---- Handle cumulative biogas → daily conversion ----
    if "biogas_daily" not in out.columns:
        for col in df.columns:
            target = _map_column(str(col))
            if target == "__biogas_cumulative":
                out["biogas_daily"] = _convert_cumulative_to_daily(df[col])
                break

    # ---- Ensure all common columns exist (as NaN where unmapped) ----
    for col in COMMON_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    # ---- Standardise units ----
    if "methane_fraction" in out.columns:
        out["methane_fraction"] = _standardise_methane_fraction(out["methane_fraction"])

    if "temperature" in out.columns:
        out["temperature"] = _standardise_temperature(out["temperature"])

    # Coerce numeric columns
    for num_col in ("time_days", "temperature", "initial_vs", "biogas_daily", "methane_fraction"):
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    # ---- Provenance columns ----
    out["source_id"] = source_id
    out["source_file"] = source_label
    if sheet_name:
        out["source_sheet"] = sheet_name

    # ---- Build experiment_id if still empty ----
    if out["experiment_id"].isna().all():
        out["experiment_id"] = f"{source_id}_{sheet_name}"

    # ---- Reorder ----
    extra_cols = [c for c in out.columns if c not in COMMON_COLUMNS]
    out = out[COMMON_COLUMNS + extra_cols]

    return out


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def clean_dataset_folder(folder: Path) -> list[pd.DataFrame]:
    """Clean every tabular file in a raw dataset folder."""
    from src.dataset_parsers import try_custom_parser, parse_ds5_combined

    frames: list[pd.DataFrame] = []
    files = sorted(folder.glob("*"))
    tabular_files = [f for f in files if f.suffix.lower() in (".csv", ".xlsx", ".xls")]

    if not tabular_files:
        print(f"  ⏭  No tabular files in {folder.name}")
        return frames

    # Determine source_id from folder name  (e.g. "dataset_2_Assessment…")
    source_id = folder.name.split("_", 2)
    source_id_str = f"ds{source_id[1]}" if len(source_id) > 1 else folder.name

    # Check for multi-file dataset 5 combination
    if folder.name.startswith("dataset_5_"):
        combined_ds5 = parse_ds5_combined(folder)
        if combined_ds5 is not None and not combined_ds5.empty:
            out_name = f"{source_id_str}_batches"
            out_csv = PROCESSED_DIR / f"{out_name}.csv"
            combined_ds5.to_csv(out_csv, index=False)
            print(f"  ✓ → {out_csv.name}  ({combined_ds5.shape[0]} rows × {combined_ds5.shape[1]} cols)  [combined batch parser]")
            return [combined_ds5]

    for fpath in tabular_files:
        # ---- Try dataset-specific parser first ----
        custom_result = try_custom_parser(folder.name, fpath)
        if custom_result is not None and not custom_result.empty:
            out_name = f"{source_id_str}_{fpath.stem}"
            out_csv = PROCESSED_DIR / f"{out_name}.csv"
            custom_result.to_csv(out_csv, index=False)
            print(f"  ✓ → {out_csv.name}  ({custom_result.shape[0]} rows × {custom_result.shape[1]} cols)  [custom parser]")
            frames.append(custom_result)
            continue

        # ---- Fall back to auto-mapping ----
        sheets = _read_tabular(fpath)
        for sheet_name, df in sheets:
            if df.shape[0] < 2 or df.shape[1] < 2:
                continue

            cleaned = clean_dataframe(
                df,
                source_id=source_id_str,
                source_label=fpath.name,
                sheet_name=sheet_name,
            )
            if cleaned is not None and not cleaned.empty:
                # Save individual processed file
                out_name = f"{source_id_str}_{fpath.stem}"
                if sheet_name and sheet_name != "sheet0":
                    out_name += f"_{sheet_name}"
                out_csv = PROCESSED_DIR / f"{out_name}.csv"
                cleaned.to_csv(out_csv, index=False)
                print(f"  ✓ → {out_csv.name}  ({cleaned.shape[0]} rows × {cleaned.shape[1]} cols)")
                frames.append(cleaned)
            else:
                print(f"  ⚠  No mappable columns in {fpath.name} / {sheet_name}")

    return frames


def clean_all(ids: list[int] | None = None) -> pd.DataFrame:
    """Clean every raw dataset folder and produce the combined master table.

    Returns the combined DataFrame.
    """
    all_frames: list[pd.DataFrame] = []

    for folder in sorted(RAW_DIR.iterdir()):
        if not folder.is_dir():
            continue
        # Filter by rank if requested
        if ids:
            parts = folder.name.split("_")
            if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) not in ids:
                continue

        print(f"\n── Cleaning: {folder.name} ──")
        frames = clean_dataset_folder(folder)
        all_frames.extend(frames)

    if all_frames:
        combined = pd.concat(all_frames, ignore_index=True)
        combined_path = PROCESSED_DIR / "combined_ad_dataset.csv"
        combined.to_csv(combined_path, index=False)
        print(f"\n✅  Combined dataset → {combined_path}")
        print(f"   {combined.shape[0]:,} rows × {combined.shape[1]} columns")
        print(f"   Columns: {list(combined.columns)}")

        # ---- Write cleaning metadata ----
        cleaning_meta = {
            "cleaning_timestamp": pd.Timestamp.utcnow().isoformat(),
            "total_rows": int(combined.shape[0]),
            "total_columns": int(combined.shape[1]),
            "columns": list(combined.columns),
            "sources": combined["source_id"].unique().tolist() if "source_id" in combined.columns else [],
            "missing_summary": {
                col: int(combined[col].isna().sum()) for col in COMMON_COLUMNS
            },
        }
        meta_path = METADATA_DIR / "cleaning_summary.json"
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(cleaning_meta, fh, indent=2)

        return combined

    print("\n⚠  No data was cleaned – raw folders may be empty.")
    return pd.DataFrame(columns=COMMON_COLUMNS)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and map raw AD datasets")
    parser.add_argument("--ids", nargs="*", type=int, help="Catalog rank numbers to clean")
    args = parser.parse_args()
    clean_all(ids=args.ids)


if __name__ == "__main__":
    main()
