"""
data_validator.py – Quality Assurance & Validation for the Combined Dataset
============================================================================
Runs a battery of checks on the processed data and generates a human-readable
validation report plus a machine-readable JSON summary.

Checks performed
~~~~~~~~~~~~~~~~
1. **Schema check** – every common-schema column exists.
2. **Missing-value census** – per-column counts and percentages.
3. **Duplicate detection** – exact duplicate rows.
4. **Range / domain validation** – plausibility bounds for numeric columns.
5. **Source completeness** – which sources contributed which columns.
6. **Data-type verification** – expected dtypes.

Usage
-----
    python -m src.data_validator
    python -m src.data_validator --input data/processed/combined_ad_dataset.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
METADATA_DIR = ROOT_DIR / "data" / "metadata"
DEFAULT_INPUT = PROCESSED_DIR / "combined_ad_dataset.csv"
REPORT_PATH = METADATA_DIR / "validation_report.txt"
REPORT_JSON = METADATA_DIR / "validation_report.json"

# ---------------------------------------------------------------------------
# Common schema & expected types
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

NUMERIC_COLUMNS = [
    "time_days",
    "temperature",
    "initial_vs",
    "biogas_daily",
    "methane_fraction",
]

# Plausibility bounds  (min_value, max_value)  – values outside trigger warnings
PLAUSIBILITY_BOUNDS: dict[str, tuple[float, float]] = {
    "time_days":        (0, 365),
    "temperature":      (5, 70),
    "initial_vs":       (0, 300_000),    # g, g/L, or mg/L – wide range accommodating total solids
    "biogas_daily":     (0, 500_000),    # mL or L
    "methane_fraction": (0, 100),        # percentage
}


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

class ValidationResult:
    """Stores the outcome of one validation check."""

    def __init__(self, name: str, passed: bool, details: str, data: dict | None = None):
        self.name = name
        self.passed = passed
        self.details = details
        self.data = data or {}

    def to_dict(self) -> dict:
        return {
            "check": self.name,
            "passed": self.passed,
            "details": self.details,
            **self.data,
        }

    def __str__(self) -> str:
        icon = "✅" if self.passed else "❌"
        return f"  {icon}  {self.name}: {self.details}"


def check_schema(df: pd.DataFrame) -> ValidationResult:
    """Verify that every common-schema column exists."""
    present = set(df.columns)
    missing = [c for c in COMMON_COLUMNS if c not in present]
    if missing:
        return ValidationResult(
            "Schema completeness",
            passed=False,
            details=f"Missing columns: {missing}",
            data={"missing_columns": missing},
        )
    return ValidationResult("Schema completeness", True, "All 7 common columns present")


def check_missing_values(df: pd.DataFrame) -> ValidationResult:
    """Census of missing values per column."""
    report: dict[str, dict] = {}
    for col in COMMON_COLUMNS:
        if col not in df.columns:
            continue
        total = len(df)
        n_missing = int(df[col].isna().sum())
        pct = round(100 * n_missing / total, 2) if total > 0 else 0.0
        report[col] = {"missing": n_missing, "total": total, "pct_missing": pct}

    # Check that missing values are genuinely NaN and not zero-filled
    zero_filled_warnings: list[str] = []
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            zeros = int((df[col] == 0).sum())
            if zeros > 0:
                zero_filled_warnings.append(f"{col}: {zeros} zeros")

    summary = "; ".join(
        f"{col}: {info['pct_missing']}% missing" for col, info in report.items()
    )
    return ValidationResult(
        "Missing-value census",
        passed=True,  # informational – always passes
        details=summary,
        data={"per_column": report, "zero_warnings": zero_filled_warnings},
    )


def check_duplicates(df: pd.DataFrame) -> ValidationResult:
    """Detect exact duplicate rows."""
    n_dupes = int(df.duplicated().sum())
    total = len(df)
    if n_dupes > 0:
        return ValidationResult(
            "Duplicate rows",
            passed=False,
            details=f"{n_dupes:,} duplicate rows out of {total:,}",
            data={"duplicate_count": n_dupes},
        )
    return ValidationResult("Duplicate rows", True, "No exact duplicate rows")


def check_ranges(df: pd.DataFrame) -> ValidationResult:
    """Check numeric columns against plausibility bounds."""
    warnings: list[str] = []
    details_data: dict[str, dict] = {}

    for col, (lo, hi) in PLAUSIBILITY_BOUNDS.items():
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        below = int((s < lo).sum())
        above = int((s > hi).sum())
        if below > 0 or above > 0:
            msg = f"{col}: {below} below {lo}, {above} above {hi}"
            warnings.append(msg)
            details_data[col] = {"below_min": below, "above_max": above, "min": lo, "max": hi}

    if warnings:
        return ValidationResult(
            "Plausibility ranges",
            passed=False,
            details="; ".join(warnings),
            data={"out_of_range": details_data},
        )
    return ValidationResult("Plausibility ranges", True, "All values within plausible bounds")


def check_dtypes(df: pd.DataFrame) -> ValidationResult:
    """Verify that numeric columns are indeed numeric."""
    issues: list[str] = []
    for col in NUMERIC_COLUMNS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            issues.append(f"{col} is {df[col].dtype}")
    if issues:
        return ValidationResult(
            "Data types",
            passed=False,
            details=f"Non-numeric: {'; '.join(issues)}",
        )
    return ValidationResult("Data types", True, "All numeric columns have correct dtypes")


def check_source_coverage(df: pd.DataFrame) -> ValidationResult:
    """Report which sources contributed which common-schema columns."""
    if "source_id" not in df.columns:
        return ValidationResult("Source coverage", True, "No source_id column – single source")

    coverage: dict[str, dict[str, int]] = {}
    for src in df["source_id"].unique():
        sub = df[df["source_id"] == src]
        cov: dict[str, int] = {}
        for col in COMMON_COLUMNS:
            if col in sub.columns:
                cov[col] = int(sub[col].notna().sum())
        coverage[str(src)] = cov

    summary_parts = [f"{src}: {sum(1 for v in cov.values() if v > 0)}/7 columns"
                     for src, cov in coverage.items()]
    return ValidationResult(
        "Source coverage",
        passed=True,
        details="; ".join(summary_parts),
        data={"coverage": coverage},
    )


def check_experiment_ids(df: pd.DataFrame) -> ValidationResult:
    """Verify experiment_id uniqueness per time-step."""
    if "experiment_id" not in df.columns or "time_days" not in df.columns:
        return ValidationResult("Experiment ID integrity", True, "Cannot check – columns missing")

    # Check if (experiment_id, time_days) pairs are unique
    subset = df[["experiment_id", "time_days"]].dropna()
    n_dupes = int(subset.duplicated().sum())
    if n_dupes > 0:
        return ValidationResult(
            "Experiment ID integrity",
            passed=False,
            details=f"{n_dupes:,} duplicate (experiment_id, time_days) pairs",
            data={"duplicate_pairs": n_dupes},
        )
    return ValidationResult(
        "Experiment ID integrity", True,
        f"All {len(subset):,} (experiment_id, time_days) pairs are unique"
    )


# ---------------------------------------------------------------------------
# Full validation suite
# ---------------------------------------------------------------------------

def validate(input_path: Path = DEFAULT_INPUT) -> list[ValidationResult]:
    """Run all validation checks and return results."""
    print(f"\n{'='*60}")
    print(f"  DATA VALIDATION REPORT")
    print(f"  Input: {input_path}")
    print(f"  Timestamp: {datetime.now(timezone.utc).isoformat()}")
    print(f"{'='*60}\n")

    if not input_path.exists():
        print(f"❌  File not found: {input_path}")
        return [ValidationResult("File exists", False, f"Not found: {input_path}")]

    df = pd.read_csv(input_path, low_memory=False)
    print(f"  Loaded {df.shape[0]:,} rows × {df.shape[1]} columns\n")

    checks = [
        check_schema(df),
        check_dtypes(df),
        check_missing_values(df),
        check_duplicates(df),
        check_ranges(df),
        check_source_coverage(df),
        check_experiment_ids(df),
    ]

    # Print results
    passed = sum(1 for c in checks if c.passed)
    failed = len(checks) - passed

    for c in checks:
        print(c)

    print(f"\n{'─'*60}")
    print(f"  {passed} passed  |  {failed} warnings/failures")
    print(f"{'─'*60}\n")

    # ---- Summary statistics ----
    print("  📊 Summary statistics for numeric columns:")
    for col in NUMERIC_COLUMNS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            desc = df[col].describe()
            print(f"     {col:20s}  min={desc['min']:>10.2f}  "
                  f"median={desc['50%']:>10.2f}  max={desc['max']:>10.2f}  "
                  f"non-null={int(desc['count']):>6,}")

    # ---- Write reports ----
    _write_text_report(checks, df, input_path)
    _write_json_report(checks, df, input_path)

    return checks


def _write_text_report(
    checks: list[ValidationResult],
    df: pd.DataFrame,
    input_path: Path,
) -> None:
    """Write a human-readable text report."""
    lines = [
        "DATA VALIDATION REPORT",
        "=" * 60,
        f"Input:     {input_path}",
        f"Timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"Rows:      {df.shape[0]:,}",
        f"Columns:   {df.shape[1]}",
        "",
        "CHECKS",
        "-" * 40,
    ]
    for c in checks:
        icon = "PASS" if c.passed else "FAIL"
        lines.append(f"  [{icon}] {c.name}: {c.details}")

    # Missing value detail
    mv_check = next((c for c in checks if c.name == "Missing-value census"), None)
    if mv_check and mv_check.data.get("per_column"):
        lines.append("")
        lines.append("MISSING VALUES (per column)")
        lines.append("-" * 40)
        for col, info in mv_check.data["per_column"].items():
            lines.append(f"  {col:20s}  {info['missing']:>6,} / {info['total']:>6,}  "
                         f"({info['pct_missing']:.1f}%)")

    if mv_check and mv_check.data.get("zero_warnings"):
        lines.append("")
        lines.append("⚠  ZERO-VALUE WARNINGS (may indicate incorrect imputation):")
        for w in mv_check.data["zero_warnings"]:
            lines.append(f"  {w}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  📝 Text report → {REPORT_PATH}")


def _write_json_report(
    checks: list[ValidationResult],
    df: pd.DataFrame,
    input_path: Path,
) -> None:
    """Write a machine-readable JSON report."""
    report = {
        "input": str(input_path),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "checks": [c.to_dict() for c in checks],
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"  📄 JSON report → {REPORT_JSON}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the processed AD dataset")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Path to the combined CSV")
    args = parser.parse_args()
    validate(args.input)


if __name__ == "__main__":
    main()
