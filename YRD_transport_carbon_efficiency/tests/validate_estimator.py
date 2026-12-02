"""Validate src/spatial.py against two independent references.

(1) PySAL spreg (Panel_FE_Lag, Panel_FE_Error), city fixed effects, on the project panel.
(2) Stata xsmle: the thesis's Table 5-8 SDM (xsmle default random effects, original
    inverse-distance matrix and data in stata.zip). Coefficients printed in the thesis
    must be reproduced.
Run from the repository root:  python tests/validate_estimator.py
"""
import sys, io, zipfile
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

zp = C.ROOT / "stata.zip"
if zp.exists():
    z = zipfile.ZipFile(zp)
    def rd(name):
        for i in z.infolist():
            nm = i.filename
            try:
                nm = nm.encode("cp437").decode("utf-8")
            except Exception:
                pass
            if nm == "stata/" + name:
                return pd.read_stata(io.BytesIO(z.read(i)))
    d = rd("空间计量数据.dta").sort_values(["时间", "行政区划代码"])
    Wd = rd("空间权重矩阵反距离1.dta").to_numpy(float); Wd = Wd / Wd.sum(1, keepdims=True)
    xv = ["物流产业集聚程度", "政府干预", "经济密度", "工业化进程", "零售贸易业发展", "环保词频"]
    re = S.fit_lag_re(np.log(d["总效率"].to_numpy(float)), np.log(d[xv].to_numpy(float)), Wd, 26, 14)
    thesis = np.array([0.082, -0.109, 0.037, 0.055, -0.025, 0.030, -0.283, -0.772, 0.934, 1.273, -0.955, -0.033])
    got = re["coef"][1:13]
    print("[xsmle] thesis Table 5-8 SDM :", thesis)
    print("[xsmle] reproduced          :", np.round(got, 3), f" rho={re['rho']:.3f} (thesis 0.142)")
    d3 = np.abs(np.round(got, 3) - thesis).max()
    ok &= d3 <= 0.001 and abs(round(re["rho"], 3) - 0.142) <= 0.001
else:
    print("[xsmle] stata.zip not found, skipped")
print("VALIDATION", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
