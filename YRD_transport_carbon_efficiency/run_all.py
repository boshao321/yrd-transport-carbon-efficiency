"""Run the whole pipeline from the raw files to the tables:  python run_all.py"""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
steps = ["01_build_dea_data.py", "02_efficiency.py", "03_weights.py", "04_build_panel.py",
         "05_models.py", "06_figures.py", "08_sensitivity.py", "tests/k_splice_audit.py", "tests/k_2018_check.py", "07_paper_tables.py",
         "tests/check_stage_uniqueness.py", "tests/check_co2_slack_uniqueness.py", "tests/check_super_sbm.py", "tests/check_gsa.py", "tests/derived_numbers.py", "09_supplementary.py",
         "tests/validate_estimator.py"]
(HERE / "data").mkdir(exist_ok=True); (HERE / "output").mkdir(exist_ok=True)
t0 = time.time()
for s in steps:
    r = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"stopped at {s}")
print(f"done in {time.time() - t0:.0f}s")
