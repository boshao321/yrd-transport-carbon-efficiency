"""Reproduce the efficiency scores, spatial models, sensitivity analysis, and tables from the
processed data in data/, without the raw source files.

    python run_from_processed.py            # uses the cached GSA outputs in data/gsa_runs.csv
    python run_from_processed.py --force    # recomputes all 1296 GSA specifications

The raw files needed by steps 01, 03, and 04 and by the maps of step 06 (compiled yearbook data,
the city level emission inventory, administrative boundaries, and third party databases) are not
redistributed; see README.md. Without the boundary files, step 06 draws the nonmap figures and
writes the spatiotemporal tables from the stored city centroids.
"""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
force = "--force" in sys.argv
steps = [["02_efficiency.py"], ["05_models.py"], ["06_figures.py"], ["08_sensitivity.py"] + (["--force"] if force else []),
         ["tests/k_2018_check.py"], ["07_paper_tables.py"],
         ["tests/check_stage_uniqueness.py"], ["tests/check_co2_slack_uniqueness.py"],
         ["tests/check_super_sbm.py"], ["tests/check_gsa.py"], ["tests/derived_numbers.py"],
         ["09_supplementary.py"], ["tests/validate_estimator.py"]]
(HERE / "output").mkdir(exist_ok=True)
t0 = time.time()
for s in steps:
    print(f"== {s[0]}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / s[0])] + s[1:], cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"stopped at {s[0]}")
print(f"done in {time.time() - t0:.0f}s")
