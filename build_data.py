"""Build static/data.json for the 3D frontend from the repo's real files."""
import ast, csv, json, re
from pathlib import Path

R = Path(__file__).parent

# waste_list lives in app.py; read it without running Streamlit.
tree = ast.parse((R / "app.py").read_text())
waste = next(ast.literal_eval(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and n.targets[0].id == "waste_list")
consts = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
          if isinstance(n, ast.Assign) and n.targets[0].id.isupper()}

metrics = json.loads((R / "reports/evaluation_metrics.json").read_text())

# measured ds6 points (mean over replicates is NOT taken: keep every replicate)
pts = {}
with open(R / "data/processed/combined_ad_dataset.csv", newline="") as f:
    for r in csv.DictReader(f):
        if r["source_id"] != "ds6" or not r["biogas_daily"] or not r["time_days"]:
            continue
        m = re.match(r"ds6_PDF(\d*)_R(\d)", r["experiment_id"])
        cat = "pdf_" + (m.group(1) or "untreated")
        pts.setdefault(cat, []).append(
            [float(r["time_days"]), round(float(r["biogas_daily"]), 2), "R" + m.group(2)])

catalog = []
with open(R / "dataset_catalog.csv", newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        catalog.append({"rank": r["Rank"], "title": r["Dataset"][:90], "repo": r["Repository"],
                        "suit": r["Suitability"].split(" - ")[0]})
rows = {"ds2": 5391, "ds5": 64, "ds6": 156}

checks = []
for line in (R / "data/metadata/validation_report.txt").read_text().splitlines():
    m = re.match(r"\s*\[(PASS|FAIL)\]\s+([^:]+):", line)
    if m:
        checks.append([m.group(1), m.group(2)])

out = {"waste": waste, "consts": consts, "metrics": metrics, "points": pts,
       "catalog": catalog, "rows": rows, "checks": checks}
(R / "static/data.json").write_text(json.dumps(out))
print("ok", len(waste), consts, {k: len(v) for k, v in pts.items()}, len(catalog), checks[:2])
