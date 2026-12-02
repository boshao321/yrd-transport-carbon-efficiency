"""Validate src/spatial.py against PySAL spreg (Panel_FE_Lag and Panel_FE_Error with city fixed
effects) on the regression panel. A Stata cross check of the SDM is in stata/crosscheck.do.
Run from the repository root:  python tests/validate_estimator.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import config as C
from src import spatial as S

ok = True
p = pd.read_csv(C.DATA / "panel.csv")
W = pd.read_csv(C.DATA / "W_contiguity.csv", index_col=0).to_numpy(float)
N, T = 26, p["year"].nunique()
X = np.log(p[C.COVARIATES].to_numpy(float))
y = np.log(p["TCEE"].to_numpy(float))

try:
    import spreg, libpysal
    w = libpysal.weights.full2W(W); w.transform = "r"
    m = spreg.Panel_FE_Lag(y[:, None], X, w)
    r = S.fit_lag(y, X, W, N, T, durbin=False, effects="ind")
    d1 = np.abs(np.r_[m.betas.ravel()] - np.r_[r["b"], r["rho"]]).max()
    m2 = spreg.Panel_FE_Error(y[:, None], X, w)
    r2 = S.fit_err(y, X, W, N, T, effects="ind")
    d2 = np.abs(np.r_[m2.betas.ravel()] - r2["coef"][:-1]).max()
    s1 = np.abs(m.std_err - r["se"][:-1]).max(); s2 = np.abs(m2.std_err - r2["se"][:-1]).max()
    print(f"[spreg] SAR-FE max |coef diff| = {d1:.2e}, |se diff| = {s1:.2e}")
    print(f"[spreg] SEM-FE max |coef diff| = {d2:.2e}, |se diff| = {s2:.2e}")
    ok &= max(d1, d2) < 1e-4 and max(s1, s2) < 1e-4
except ImportError:
    print("[spreg] not installed, skipped")

print("VALIDATION", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
