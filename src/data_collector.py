"""
data_collector.py – Automated Dataset Collection Pipeline
==========================================================
Downloads datasets identified in the Agent-1 catalog, extracts CSV / Excel
files, and stores them under  data/raw/  with provenance metadata.

Usage
-----
    python -m src.data_collector            # download everything
    python -m src.data_collector --ids 2 3  # download only ranks 2 & 3

Design decisions
~~~~~~~~~~~~~~~~
* Downloads are idempotent – existing files are skipped (use --force to
  re-download).
* Zenodo direct-download links are preferred where available.
* Mendeley datasets expose a "Download All" ZIP; we unpack it into a
  per-dataset subfolder.
* Each download writes a JSON sidecar into data/metadata/ recording
  source URL, timestamp, SHA-256, and license.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Optional heavy imports – fail gracefully so the rest of the codebase can
# still be imported for testing even if requests is missing.
# ---------------------------------------------------------------------------
try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]

try:
    import openpyxl  # noqa: F401 – used by pandas
except ImportError:
    openpyxl = None

import pandas as pd

# ---------------------------------------------------------------------------
# Project paths (relative to repo root)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
CATALOG_PATH = DATA_DIR / "dataset_catalog.csv"
if not CATALOG_PATH.exists():
    CATALOG_PATH = ROOT_DIR / "dataset_catalog.csv"


# ---------------------------------------------------------------------------
# Catalog loader
# ---------------------------------------------------------------------------

def load_catalog(path: Path | None = None) -> list[dict[str, str]]:
    """Load the Agent-1 dataset catalog into a list of dicts."""
    if path is None:
        path = DATA_DIR / "dataset_catalog.csv" if (DATA_DIR / "dataset_catalog.csv").exists() else ROOT_DIR / "dataset_catalog.csv"
    rows: list[dict[str, str]] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_dirname(name: str) -> str:
    """Turn a dataset title into a safe directory name."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name)
    slug = slug.strip("_")[:80]
    return slug


def _extract_zenodo_file_urls(download_field: str) -> list[str]:
    """Parse the catalog 'Download link' column for individual Zenodo file
    URLs (ending with ``?download=1``)."""
    urls = re.findall(r"https://zenodo\.org/records/\S+?download=1", download_field)
    return urls


def _extract_zenodo_archive_url(download_field: str) -> str | None:
    """Return the ``files-archive`` URL for a Zenodo record if present."""
    m = re.search(r"https://zenodo\.org/api/records/\d+/files-archive", download_field)
    return m.group(0) if m else None


def _extract_mendeley_url(download_field: str) -> str | None:
    """Return the first Mendeley Data URL."""
    m = re.search(r"https://data\.mendeley\.com/datasets/\S+", download_field)
    return m.group(0).rstrip(";,) ") if m else None


def _download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    """Download *url* to *dest*.  Returns *dest*."""
    if requests is None:
        raise RuntimeError("The 'requests' library is required.  pip install requests")
    print(f"  ↓ {url}")
    resp = requests.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()

    # Determine filename from Content-Disposition or URL
    cd = resp.headers.get("Content-Disposition", "")
    fname_match = re.search(r'filename="?([^";]+)"?', cd)
    if fname_match:
        fname = fname_match.group(1)
    else:
        fname = url.split("/")[-1].split("?")[0]

    # Truncate overly long filenames (Windows MAX_PATH guard)
    stem, ext = os.path.splitext(fname)
    max_stem = 80
    if len(stem) > max_stem:
        stem = stem[:max_stem]
    fname = stem + ext
    out_path = dest / fname
    with open(out_path, "wb") as fh:
        for chunk in resp.iter_content(1 << 16):
            fh.write(chunk)

    print(f"    → saved {out_path.name}  ({out_path.stat().st_size:,} bytes)")
    return out_path


def _unzip(archive: Path, dest: Path) -> list[Path]:
    """Extract a ZIP archive and return the list of extracted paths."""
    extracted: list[Path] = []
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            out = dest / Path(info.filename).name  # flatten into dest
            with zf.open(info) as src, open(out, "wb") as dst:
                dst.write(src.read())
            extracted.append(out)
    return extracted


# ---------------------------------------------------------------------------
# Per-dataset download strategies
# ---------------------------------------------------------------------------

def download_zenodo_files(entry: dict, dest: Path, force: bool = False) -> list[Path]:
    """Download individual CSV / XLSX files from a Zenodo record."""
    urls = _extract_zenodo_file_urls(entry.get("Download link", ""))
    if not urls:
        archive_url = _extract_zenodo_archive_url(entry.get("Download link", ""))
        if archive_url:
            urls = [archive_url]
    if not urls:
        print(f"  ⚠  No direct Zenodo file URLs found for rank {entry.get('Rank')}")
        return []

    downloaded: list[Path] = []
    for url in urls:
        # For archive URLs, download and unzip
        if "files-archive" in url:
            archive_path = dest / "archive.zip"
            if not archive_path.exists() or force:
                _download_file(url, dest)
                if archive_path.exists():
                    downloaded.extend(_unzip(archive_path, dest))
                    archive_path.unlink()
        else:
            fname = url.split("/")[-1].split("?")[0]
            target = dest / fname
            if target.exists() and not force:
                print(f"  ✓ already exists: {target.name}")
                downloaded.append(target)
                continue
            downloaded.append(_download_file(url, dest))
    return downloaded


def download_mendeley(entry: dict, dest: Path, force: bool = False) -> list[Path]:
    """Download a Mendeley dataset as a ZIP and extract."""
    base_url = _extract_mendeley_url(entry.get("Download link", ""))
    if not base_url:
        print(f"  ⚠  No Mendeley URL found for rank {entry.get('Rank')}")
        return []

    # Mendeley "Download All" constructs a ZIP at /api/datasets/<id>/zip
    doi_part = base_url.rstrip("/").split("/datasets/")[-1]
    zip_url = f"https://data.mendeley.com/public-files/datasets/{doi_part}/files/archive.zip"

    archive_path = dest / "mendeley_archive.zip"
    if archive_path.exists() and not force:
        print(f"  ✓ archive already downloaded")
        return list(dest.glob("*"))

    try:
        _download_file(zip_url, dest)
        if archive_path.exists():
            files = _unzip(archive_path, dest)
            archive_path.unlink()
            return files
    except Exception as exc:
        print(f"  ⚠  Mendeley bulk download failed ({exc}); try manual download")
    return []


def download_direct_url(entry: dict, dest: Path, force: bool = False) -> list[Path]:
    """Download a single direct-link file (e.g. an XLSX from Zenodo)."""
    link = entry.get("Download link", "")
    urls = re.findall(r"https://\S+\.xlsx\S*", link, re.IGNORECASE)
    if not urls:
        urls = re.findall(r"https://\S+\.csv\S*", link, re.IGNORECASE)
    downloaded: list[Path] = []
    for url in urls:
        url = url.rstrip(";,) ")
        fname = url.split("/")[-1].split("?")[0]
        target = dest / fname
        if target.exists() and not force:
            print(f"  ✓ already exists: {target.name}")
            downloaded.append(target)
            continue
        try:
            downloaded.append(_download_file(url, dest))
        except Exception as exc:
            print(f"  ⚠  Failed: {exc}")
    return downloaded


# ---------------------------------------------------------------------------
# Main collection orchestrator
# ---------------------------------------------------------------------------

def collect_dataset(entry: dict, force: bool = False) -> dict[str, Any]:
    """Download a single catalog entry and return metadata."""
    rank = entry.get("Rank", "unknown")
    title = entry.get("Dataset", "untitled")
    repo = entry.get("Repository", "").lower()
    suitability = entry.get("Suitability", "")

    dest = RAW_DIR / f"dataset_{rank}_{_safe_dirname(title)}"
    dest.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[{rank}] {title[:70]}…")
    print(f"    Repository : {repo}")
    print(f"    Suitability: {suitability[:60]}")
    print(f"{'='*60}")

    files: list[Path] = []
    status = "downloaded"

    # Skip embargoed / manual-only entries
    if "embargoed" in entry.get("Download link", "").lower():
        print("  ⏳ Embargoed – skipping")
        status = "embargoed"
    elif "pmc" in repo or "pubmed" in repo or "figshare" in repo:
        print("  ⏭  Manual extraction required – skipping automated download")
        status = "manual_required"
    elif "zenodo" in repo:
        files = download_zenodo_files(entry, dest, force)
        if not files:
            files = download_direct_url(entry, dest, force)
    elif "mendeley" in repo:
        files = download_mendeley(entry, dest, force)
        if not files:
            files = download_direct_url(entry, dest, force)
    else:
        files = download_direct_url(entry, dest, force)

    if not files and status == "downloaded":
        status = "no_files"

    # Build metadata sidecar
    metadata: dict[str, Any] = {
        "rank": rank,
        "title": title,
        "repository": entry.get("Repository", ""),
        "license": entry.get("License", ""),
        "download_link": entry.get("Download link", ""),
        "original_paper": entry.get("Original paper / DOI", ""),
        "suitability": suitability,
        "download_status": status,
        "download_timestamp": datetime.now(timezone.utc).isoformat(),
        "files": [],
    }

    for fp in files:
        metadata["files"].append({
            "filename": fp.name,
            "size_bytes": fp.stat().st_size,
            "sha256": _sha256(fp),
        })

    # Save sidecar
    sidecar = METADATA_DIR / f"dataset_{rank}_meta.json"
    with open(sidecar, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    return metadata


def collect_all(ids: list[int] | None = None, force: bool = False) -> list[dict]:
    """Download all (or selected) datasets from the catalog."""
    catalog = load_catalog()
    results: list[dict] = []

    for entry in catalog:
        rank_raw = entry.get("Rank", "")
        if not rank_raw.strip().isdigit():
            continue
        rank = int(rank_raw.strip())
        if ids and rank not in ids:
            continue
        meta = collect_dataset(entry, force)
        results.append(meta)

    # Write a summary
    summary_path = METADATA_DIR / "collection_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump({
            "collection_timestamp": datetime.now(timezone.utc).isoformat(),
            "datasets_attempted": len(results),
            "datasets_downloaded": sum(1 for r in results if r["download_status"] == "downloaded" and r["files"]),
            "datasets_skipped": sum(1 for r in results if r["download_status"] in ("embargoed", "manual_required")),
            "datasets": results,
        }, fh, indent=2, ensure_ascii=False)

    print(f"\n✅  Collection complete.  Summary → {summary_path}")
    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Download anaerobic-digestion datasets")
    parser.add_argument("--ids", nargs="*", type=int, help="Catalog rank numbers to download")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()
    collect_all(ids=args.ids, force=args.force)


if __name__ == "__main__":
    main()
