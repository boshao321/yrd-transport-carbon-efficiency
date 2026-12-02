"""Sensitivity of the results to the treatment of fixed asset investment in 2018.

In 2018 the 2017 investment base was revised and growth was published on a comparable basis.
The compiled 2018 levels of Nanjing, Wuxi, Suzhou, and Zhenjiang follow the revised basis while
their 2017 levels follow the earlier one. Two variants are compared with the baseline:
  A  the 2018 value of Zhenjiang is kept as compiled instead of interpolated;
  B  the 2009-2017 levels of the four cities are rescaled to the revised basis with the published
     comparable growth of 2018 (Nanjing 9.4%, Wuxi 5.8%, Suzhou 4.5%, Zhenjiang -26.5%), keeping
     the compiled 2018 and 2019 levels. This assumes that the revision of the 2017 base applies
     proportionally to the earlier years of each city.
Output: output/k_2018_check.csv
"""
import sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, ".")
import config as C
from src.dea import evaluate
from src import spatial as S

G = {"南京市": 0.094, "无锡市": 0.058, "苏州市": 0.045, "镇江市": -0.265}
d = pd.read_csv(C.DATA / "dea_inputs.csv").sort_values(["year", "city"]).reset_index(drop=True)
e = pd.read_csv(C.DATA / "efficiency.csv").sort_values(["year", "city"]).reset_index(drop=True)
p = pd.read_csv(C.DATA / "panel.csv").sort_values(["year", "code"]).reset_index(drop=True)
W = pd.read_csv(C.DATA / "W_contiguity.csv", index_col=0).to_numpy(float)
xv = list(C.COVARIATES); j = xv.index("BU")
comp = d["K_compiled"] / d["deflator_2009eq1"]          # compiled values at 2009 prices

dA = d.copy()
m = (dA.city == "镇江市") & (dA.year == 2018)
dA.loc[m, "K"] = comp[m]
dB = dA.copy()
for c, g in G.items():
    k17 = d.loc[(d.city == c) & (d.year == 2017), "K_compiled"].iloc[0]
    k18 = d.loc[(d.city == c) & (d.year == 2018), "K_compiled"].iloc[0]
    f = k18 / ((1 + g) * k17)
    mm = (dB.city == c) & (dB.year <= 2017)
    dB.loc[mm, "K"] = dB.loc[mm, "K"] * f
    print(f"{c}: factor {f:.3f}")

rows = []
for tag, dd in [("Baseline", None), ("A: Zhenjiang 2018 as compiled", dA), ("B: four cities rescaled to the 2018 basis", dB)]:
    if dd is None:
        sc = e[["TCEE", "TSE", "TVE"]].to_numpy()
    else:
        sc = evaluate(dd, "global", C.STAGE_WEIGHTS, C.LINK)[:, :3]
    ee = d[["year", "city"]].assign(TCEE=sc[:, 0], TSE=sc[:, 1], TVE=sc[:, 2])
    mean = ee.groupby("year")[["TCEE", "TSE"]].mean()
    pp = p.drop(columns=["TCEE", "TSE", "TVE"]).merge(ee, on=["year", "city"], how="left")
    y = np.log(pp.TCEE.to_numpy(float)); X = np.log(pp[xv].to_numpy(float)); T = pp.year.nunique()
    fit = S.fit_lag(y, X, W, 26, T, True, "two", xv)
    pt, se = S.effects(fit, W, C.N_SIM, C.SEED)
    z = ee[ee.city == "镇江市"]
    rows.append(dict(variant=tag, TCEE_growth=mean.TCEE.loc[2019] / mean.TCEE.loc[2009],
                     TSE_growth=mean.TSE.loc[2019] / mean.TSE.loc[2009],
                     spearman_TCEE=stats.spearmanr(ee.TCEE, e.TCEE)[0],
                     share_TSE_below_TVE=float((ee.TVE - ee.TSE > 1e-6).mean()),
                     Zhenjiang_TCEE_2018=float(z[z.year == 2018].TCEE.iloc[0]),
                     BU_direct=pt[j, 0], BU_direct_p=2 * (1 - stats.norm.cdf(abs(pt[j, 0] / se[j, 0]))),
                     BU_total=pt[j, 2], BU_total_p=2 * (1 - stats.norm.cdf(abs(pt[j, 2] / se[j, 2])))))
out = pd.DataFrame(rows); out.to_csv(C.OUT / "k_2018_check.csv", index=False)
print(out.round(3).T.to_string())
