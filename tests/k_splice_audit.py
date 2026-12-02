"""Audit of the capital input K and of the splicing of statistical breaks.

1. Source audit of K (city total fixed asset investment): for each year, the number of cities
   whose compiled value can be checked against the city statistical panel, the number that
   match within 0.5%, and the share of cities whose nominal growth is an exact one decimal
   percentage, the signature of a level built from a published growth rate.
2. Deflation check: K, Y and Z2 equal the compiled nominal values divided by the deflator
   (apart from corrected observations).
3. Three capital settings (investment, investment scaled by the transport VA share, PIM stock):
   mean scores, growth of the yearly means, rank correlations with the baseline and the share
   of city years with TSE < TVE.
4. Spliced versus unspliced series: yearly mean TCEE, TSE and TVE, the stage ranking and the
   2019 excess CO2 share.
5. Sample ending in 2017, before K is built from growth rates for most cities: global frontier
   network SBM on 2009-2017 and the baseline SDM effects of ln BU.
Outputs: output/k_audit_by_year.csv, output/k_settings.csv, output/splice_by_year.csv,
         output/splice_summary.csv, output/sample2017.csv
"""
import sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, ".")
import config as C
from src.dea import evaluate
from src import spatial as S

d = pd.read_csv(C.DATA / "dea_inputs.csv").sort_values(["year", "city"]).reset_index(drop=True)
e = pd.read_csv(C.DATA / "efficiency.csv").sort_values(["year", "city"]).reset_index(drop=True)
assert (d[["year", "city"]].to_numpy() == e[["year", "city"]].to_numpy()).all()

# ---------------------------------------------------------------- 1. K source audit
raw = pd.read_excel(C.SRC_DEA, sheet_name="计算数据集")
kc = [c for c in raw.columns if "固定资产" in c][0]
raw = raw.rename(columns={"Period": "year", "City": "city", kc: "K_nominal"})[["year", "city", "K_nominal"]]
cp = pd.read_excel(C.SRC_CITYPANEL, usecols=["城市", "年份", "固定资产投资（万元）全市"])
cp.columns = ["city", "year", "K_panel"]
cp["year"] = pd.to_numeric(cp["year"], errors="coerce")
cp["K_panel"] = pd.to_numeric(cp["K_panel"], errors="coerce") * 1e-4
x = raw.merge(cp, on=["city", "year"], how="left").sort_values(["city", "year"])
x["growth_pct"] = x.groupby("city")["K_nominal"].pct_change() * 100
x["one_decimal"] = np.abs(x.growth_pct * 10 - np.round(x.growth_pct * 10)) < 0.005
rows = []
for yr in range(2009, 2020):
    g = x[x.year == yr]
    has = g.K_panel.notna()
    match = np.isclose(g.K_nominal[has], g.K_panel[has], rtol=5e-3)
    rows.append(dict(year=yr, cities=len(g), panel_value_available=int(has.sum()),
                     match_within_0_5pct=int(match.sum()),
                     one_decimal_growth_share=float(g.one_decimal.mean()) if yr > 2009 else np.nan,
                     median_nominal_growth_pct=float(g.growth_pct.median()) if yr > 2009 else np.nan,
                     cities_with_drop_over_15pct=int((g.growth_pct < -15).sum())))
ka = pd.DataFrame(rows)
ka.to_csv(C.OUT / "k_audit_by_year.csv", index=False)
flags = x[(x.year.between(2017, 2019)) & (x.growth_pct < -15)][["city", "year", "K_nominal", "growth_pct", "one_decimal"]]
flags.to_csv(C.OUT / "k_flags_2017_2019.csv", index=False)
print(ka.to_string(index=False)); print(flags.to_string(index=False))

# ---------------------------------------------------------------- 2. deflation
defl = d["deflator_2009eq1"]
for v in ["K", "Y", "Z2"]:
    same = np.isclose(d[v + "_compiled"] / defl, d[v], rtol=1e-6)
    print(f"[deflation] {v}: {same.sum()}/{len(d)} equal compiled/deflator (others are corrected observations)")


# ---------------------------------------------------------------- 3. capital settings
def summary(t, s, v, tag):
    m = pd.DataFrame({"year": e.year, "t": t, "s": s, "v": v}).groupby("year").mean()
    return dict(setting=tag, mean_TCEE=t.mean(), mean_TSE=s.mean(), mean_TVE=v.mean(),
                TCEE_2009=m.t.loc[2009], TCEE_2019=m.t.loc[2019], TCEE_growth=m.t.loc[2019] / m.t.loc[2009],
                TSE_2009=m.s.loc[2009], TSE_2019=m.s.loc[2019], TSE_growth=m.s.loc[2019] / m.s.loc[2009],
                spearman_TCEE=stats.spearmanr(t, e.TCEE)[0], spearman_TSE=stats.spearmanr(s, e.TSE)[0],
                share_TSE_below_TVE=float((v - s > 1e-6).mean()), share_ties=float(((v - s).abs() <= 1e-6).mean()))


ks = pd.DataFrame([summary(e.TCEE, e.TSE, e.TVE, "Investment (baseline)"),
                   summary(e.TCEE_Kalloc, e.TSE_Kalloc, e.TVE_Kalloc, "Investment x transport VA share"),
                   summary(e.TCEE_Kstock, e.TSE_Kstock, e.TVE_Kstock, "Capital stock (PIM)")])
ks.to_csv(C.OUT / "k_settings.csv", index=False)
print(ks.T.to_string())

# ---------------------------------------------------------------- 4. splicing
by = e.assign(C=d.C).groupby("year").agg(TCEE=("TCEE", "mean"), TCEE_unspliced=("TCEE_alt", "mean"),
                                        TSE=("TSE", "mean"), TSE_unspliced=("TSE_alt", "mean"),
                                        TVE=("TVE", "mean"), TVE_unspliced=("TVE_alt", "mean"),
                                        slack=("CO2_slack", "sum"), slack_unspliced=("CO2_slack_alt", "sum"),
                                        C=("C", "sum"))
by["excess_share"] = by.slack / by.C; by["excess_share_unspliced"] = by.slack_unspliced / by.C
by.to_csv(C.OUT / "splice_by_year.csv")
ss = pd.DataFrame([summary(e.TCEE, e.TSE, e.TVE, "Spliced (baseline)"),
                   summary(e.TCEE_alt, e.TSE_alt, e.TVE_alt, "Unspliced")])
ss["frontier_city_years"] = [int((e.TCEE > 1 - 1e-9).sum()), int((e.TCEE_alt > 1 - 1e-9).sum())]
ss["excess_CO2_2019"] = [by.excess_share.loc[2019], by.excess_share_unspliced.loc[2019]]
ss.to_csv(C.OUT / "splice_summary.csv", index=False)
print(by.round(3).to_string()); print(ss.T.to_string())

# ---------------------------------------------------------------- 5. sample 2009-2017
d17 = d[d.year <= 2017].reset_index(drop=True)
r = evaluate(d17, "global", C.STAGE_WEIGHTS, C.LINK)
e17 = d17[["year", "city"]].assign(TCEE=r[:, 0], TSE=r[:, 1], TVE=r[:, 2])
p = pd.read_csv(C.DATA / "panel.csv").sort_values(["year", "code"]).reset_index(drop=True)
p17 = p[p.year <= 2017].drop(columns=["TCEE", "TSE", "TVE"]).merge(e17, on=["year", "city"], how="left")
W = pd.read_csv(C.DATA / "W_contiguity.csv", index_col=0).to_numpy(float)
xv = list(C.COVARIATES); j = xv.index("BU")
out = []
m17 = e17.groupby("year")[["TCEE", "TSE"]].mean(); mf = e.groupby("year")[["TCEE", "TSE"]].mean()
for dv in ["TCEE", "TSE"]:
    for tag, df in [("2009-2017 frontier", p17), ("full sample", p[p.year <= 2017])]:
        y = np.log(df[dv].to_numpy(float)); X = np.log(df[xv].to_numpy(float)); T = df.year.nunique()
        fit = S.fit_lag(y, X, W, 26, T, True, "two", xv)
        pt, se = S.effects(fit, W, C.N_SIM, C.SEED)
        out.append(dict(dv=dv, scores=tag, BU_direct=pt[j, 0], BU_direct_se=se[j, 0],
                        BU_direct_p=2 * (1 - stats.norm.cdf(abs(pt[j, 0] / se[j, 0]))),
                        BU_total=pt[j, 2], BU_total_se=se[j, 2],
                        BU_total_p=2 * (1 - stats.norm.cdf(abs(pt[j, 2] / se[j, 2]))),
                        growth_2009_2017=(m17 if tag.startswith("2009") else mf)[dv].loc[2017] /
                                         (m17 if tag.startswith("2009") else mf)[dv].loc[2009]))
s17 = pd.DataFrame(out)
s17["share_TSE_below_TVE"] = float((e17.TVE - e17.TSE > 1e-6).mean())
s17["spearman_TCEE_vs_full"] = stats.spearmanr(e17.TCEE, e[e.year <= 2017].TCEE)[0]
s17.to_csv(C.OUT / "sample2017.csv", index=False)
print(s17.to_string())

# ---------------------------------------------------------------- 6. stage ranking under every variant
# A city year has TSE < TVE when TVE - TSE > 1e-6. Scores closer than that are ties; they occur
# only when both stage scores equal one, and they are not counted as TSE < TVE.
VAR = {"Baseline": "", "Labor and capital in service stage only": "_LKs1", "Fixed links": "_fixed",
       "Free links": "_free", "Variable returns to scale": "_vrs", "Road passenger volume added": "_pass",
       "Energy allocated by VA share": "_Ealt", "No energy input": "_noE", "Investment x VA share": "_Kalloc",
       "Capital stock": "_Kstock", "Unspliced series": "_alt", "Contemporaneous frontier": "_cont"}
rk = []
for lab, sf in VAR.items():
    s_, v_ = e["TSE" + sf], e["TVE" + sf]; dlt = v_ - s_
    tie = dlt.abs() <= 1e-6
    assert ((s_[tie] > 1 - 1e-6) & (v_[tie] > 1 - 1e-6)).all(), f"tie off the frontier in {lab}"
    m = e.assign(s=s_).groupby("year")["s"].mean()
    rk.append(dict(variant=lab, share_TSE_below_TVE=float((dlt > 1e-6).mean()), ties=int(tie.sum()),
                   share_TSE_above_TVE=float((dlt < -1e-6).mean()), mean_TSE=s_.mean(), mean_TVE=v_.mean(),
                   TSE_2009=m.loc[2009], TSE_2019=m.loc[2019]))
rk = pd.DataFrame(rk); rk.to_csv(C.OUT / "stage_ranking.csv", index=False)
print(rk.round(3).to_string(index=False))
