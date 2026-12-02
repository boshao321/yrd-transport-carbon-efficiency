"""Step 5. Descriptive statistics, spatial autocorrelation, specification tests, the main
two-way fixed-effects SDM, effect decomposition and robustness checks.
Outputs: output/tables.xlsx (one sheet per table), output/tables_tex/*.tex, output/results.json
"""
import json
import numpy as np, pandas as pd
from scipy import stats
import config as C
from src import spatial as S

XV = list(C.COVARIATES)
XL = {"Agg": "lnAgg", "Gov": "lnGov", "Eco": "lnEco", "Ind": "lnInd", "Ret": "lnTrade", "Env": "lnEnv", "BU": "lnBU"}
DVL = {"TCEE": "TCEE", "TSE": "TSE", "TVE": "TVE"}
p = pd.read_csv(C.DATA / "panel.csv").sort_values(["year", "code"]).reset_index(drop=True)
cities = pd.read_csv(C.DATA / "cities.csv")
Wc = pd.read_csv(C.DATA / "W_contiguity.csv", index_col=0)
Wd = pd.read_csv(C.DATA / "W_invdist.csv", index_col=0)
assert list(Wc.index) == list(cities["city"]) == list(p["city"].iloc[:26]), "row order mismatch"
Wc, Wd = Wc.to_numpy(float), Wd.to_numpy(float)
Wz = pd.read_csv(C.DATA / "W_zhoushan.csv", index_col=0).to_numpy(float)
Wk = pd.read_csv(C.DATA / "W_knn4.csv", index_col=0).to_numpy(float)
N = 26
tables, tex, res_json = {}, {}, {}


def stars(pv):
    return "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.1 else ""


def cell(est, se):
    pv = 2 * (1 - stats.norm.cdf(abs(est / se)))
    return f"{est:.3f}{stars(pv)}", f"({se:.3f})"


def design(df, dv, xv=XV):
    T = df["year"].nunique()
    return np.log(df[dv].to_numpy(float)), np.log(df[xv].to_numpy(float)), T


# ------------------------------------------------------------- Table 1 descriptive statistics
lab = {"TCEE": "Transport carbon emission efficiency", "TSE": "Service-stage efficiency",
       "TVE": "Value-stage efficiency", "Agg": "Transport agglomeration (location quotient)",
       "Gov": "Government intervention", "Eco": "GDP per land area (100m yuan/km2)",
       "Ind": "Industrialization", "Ret": "Trade development", "Env": "Environmental attention (word share)",
       "BU": "Built-up land share"}
t1 = pd.DataFrame([[v, lab[v], int(p[v].count()), p[v].mean(), p[v].std(), p[v].min(), p[v].max()]
                   for v in ["TCEE", "TSE", "TVE"] + XV + [v for v in ["BU", "Eco", "Agg"] if v not in XV]],
                  columns=["Code", "Variable", "N", "Mean", "SD", "Min", "Max"])
tables["T1_descriptive"] = t1

# ------------------------------------------------------------- Table 2 Moran's I by year
rows = []
for yr, g in p.groupby("year"):
    g = g.sort_values("code"); r = [yr]
    for v in ["TCEE", "TSE", "TVE"]:
        I, z, pv = S.moran(np.log(g[v].to_numpy(float)), Wc)
        r += [I, z, pv]
    rows.append(r)
tables["T2_moran"] = pd.DataFrame(rows, columns=["Year"] + [f"{v} {s}" for v in ["TCEE", "TSE", "TVE"]
                                                            for s in ["I", "z", "p"]])

# ------------------------------------------------------------- Table 3 specification tests
y, X, T = design(p, "TCEE")
names = [XL[v] for v in XV]
lm = S.lm_tests(y, X, Wc, N, T, "two")
sdm = S.fit_lag(y, X, Wc, N, T, True, "two", names)
sar = S.fit_lag(y, X, Wc, N, T, False, "two", names)
sem = S.fit_err(y, X, Wc, N, T, "two", names)
k = len(XV)
R = np.zeros((k, len(sdm["coef"]))); R[:, k:2 * k] = np.eye(k)
w_sar = S.wald(sdm["coef"], sdm["V"], R, np.zeros(k))
w_sem = S.wald_common_factor(sdm)
lr_sar = 2 * (sdm["ll"] - sar["ll"]); lr_sem = 2 * (sdm["ll"] - sem["ll"])
# Hausman: city fixed vs city random effects, both with year fixed effects
fe_i = sdm
Dyr = pd.get_dummies(p["year"], drop_first=True).to_numpy(float)
re_i = S.fit_lag_re(y, X, Wc, N, T, D=Dyr, durbin=True)
H = S.hausman(fe_i, re_i, k, True)
t3 = [[kk, v[0], 1, v[1]] for kk, v in lm.items()]
t3 += [["Wald test, SDM vs SAR", w_sar[0], w_sar[1], w_sar[2]],
       ["LR test, SDM vs SAR", lr_sar, k, 1 - stats.chi2.cdf(lr_sar, k)],
       ["Wald test, SDM vs SEM", w_sem[0], w_sem[1], w_sem[2]],
       ["LR test, SDM vs SEM", lr_sem, k, 1 - stats.chi2.cdf(lr_sem, k)],
       ["Hausman test, FE vs RE", H[0], H[1], H[2]]]
tables["T3_tests"] = pd.DataFrame(t3, columns=["Test", "Statistic", "df", "p-value"])

# ------------------------------------------------------------- Table 4 main SDM, Table 5 effects
main, eff_tab, eff_ci = {}, {}, {}
for dv in ["TCEE", "TSE", "TVE"]:
    y, X, T = design(p, dv)
    r = S.fit_lag(y, X, Wc, N, T, True, "two", names)
    pt, se, lo, hi = S.effects(r, Wc, C.N_SIM, C.SEED, ci=True)
    main[dv] = r; eff_tab[dv] = (pt, se); eff_ci[dv] = (lo, hi)


def coef_table(models, order):
    out = []
    for nm in order:
        a, b = [nm], [""]
        for r in models.values():
            if nm in r["names"]:
                j = r["names"].index(nm); c1, c2 = cell(r["coef"][j], r["se"][j])
            else:
                c1, c2 = "", ""
            a.append(c1); b.append(c2)
        out += [a, b]
    for key, f in [("sigma2", lambda r: f"{r['s2']:.4f}"), ("Log-likelihood", lambda r: f"{r['ll']:.2f}"),
                   ("R2 (within)", lambda r: f"{r['r2']:.3f}"), ("Observations", lambda r: f"{r['n']}"),
                   ("City FE", lambda r: "Yes"), ("Year FE", lambda r: "Yes")]:
        out.append([key] + [f(r) for r in models.values()])
    return pd.DataFrame(out, columns=["Variable"] + list(models))


order = names + ["W*" + n for n in names] + ["rho"]
tables["T4_sdm_main"] = coef_table(main, order)


def effect_table(effs, cols):
    out = []
    for j, nm in enumerate(names):
        for kind, kk in [("Direct", 0), ("Indirect", 1), ("Total", 2)]:
            a, b = [f"{nm} {kind}"], [""]
            for dv in cols:
                pt, se = effs[dv]
                c1, c2 = cell(pt[j, kk], se[j, kk]); a.append(c1); b.append(c2)
            out += [a, b]
    return pd.DataFrame(out, columns=["Effect"] + cols)


tables["T5_effects"] = effect_table(eff_tab, ["TCEE", "TSE", "TVE"])
# 95% simulated confidence intervals of the effects (percentiles of the draws)
ci_rows = []
for j, nm in enumerate(names):
    for kind, kk in [("Direct", 0), ("Indirect", 1), ("Total", 2)]:
        ci_rows.append([f"{nm} {kind}"] + [f"[{eff_ci[dv][0][j, kk]:.3f}, {eff_ci[dv][1][j, kk]:.3f}]"
                                           for dv in ["TCEE", "TSE", "TVE"]])
tables["T5b_effects_ci"] = pd.DataFrame(ci_rows, columns=["Effect", "TCEE", "TSE", "TVE"])

# ------------------------------------------------------------- Table 6 robustness
rob = {}
def run(df, dv, W, xv=XV, tag=None):
    y, X, T = design(df, dv, xv)
    r = S.fit_lag(y, X, W, N, T, True, "two", [XL.get(v, v) for v in xv])
    rob[tag] = (S.effects(r, W, C.N_SIM, C.SEED), r)

xv_agg = [v for v in XV if v != "Agg"]
# efficiency measurement
run(p, "TCEE", Wc, tag="(1) Baseline")
run(p, "TCEE_super", Wc, tag="(2) Super efficiency for frontier units")
run(p, "TCEE_cont", Wc, tag="(3) Contemporaneous frontier")
run(p, "TCEE_w46", Wc, tag="(4) Stage weights 0.4/0.6")
run(p, "TCEE_w64", Wc, tag="(5) Stage weights 0.6/0.4")
run(p, "TCEE_vrs", Wc, tag="(6) Variable returns to scale")
run(p, "TCEE_Kalloc", Wc, tag="(7) Capital allocated by VA share")
run(p, "TCEE_Kstock", Wc, tag="(8) Capital stock (perpetual inventory)")
run(p, "TCEE_LKs1", Wc, tag="(9) Labor and capital in service stage only")
other_links = [x for x in ["fixed", "free", "output"] if x != C.LINK]
for i, lk in enumerate(other_links):
    run(p, f"TCEE_{lk}", Wc, tag=f"({10 + i}) {lk.capitalize()} links")
run(p, "TCEE_Ealt", Wc, tag="(12) Energy allocated by VA share" if C.ENERGY_ALLOC == "co2"
    else "(12) Energy allocated by CO2 share")
run(p, "TCEE_noE", Wc, tag="(13) Without energy input")
run(p, "TCEE_pass", Wc, tag="(14) Road passenger volume as service output")
run(p, "TCEE_alt", Wc, tag="(15) Breaks not spliced" if C.BREAK_ADJUST else "(15) Breaks ratio-spliced")
# model specification
run(p, "TCEE", Wd, tag="(16) Inverse-distance W")
run(p, "TCEE", Wk, tag="(17) Four nearest neighbours W")
run(p, "TCEE", Wz, tag="(18) Zhoushan linked by fixed crossings only")
pl = p.sort_values(["code", "year"]).copy()
for v in XV:
    pl[v] = pl.groupby("code")[v].shift(1)
pl = pl.dropna(subset=XV).sort_values(["year", "code"]).reset_index(drop=True)
run(pl, "TCEE", Wc, tag="(19) Covariates lagged one year")
pn = p.copy()
for v in ["Gov", "Eco", "Ind", "Ret"]:
    pn[v] = pn[v + "_nt"]
run(pn, "TCEE", Wc, tag="(20) Ratios to GDP net of transport VA")
alt_land = "Eco" if "BU" in XV else "BU"
run(p, "TCEE", Wc, xv=[alt_land if v in ("BU", "Eco") else v for v in xv_agg], tag=f"(21) {alt_land} replaces the land variable")
run(p, "TCEE", Wc, xv=["Agg"] + xv_agg, tag="(22) With VA-based Agg")

# service stage under the alternative energy treatments (same layout as T6)
rob_main = rob; rob = {}
run(p, "TSE", Wc, tag="(1) Baseline")
run(p, "TSE_Ealt", Wc, tag="(2) Energy allocated by VA share")
run(p, "TSE_noE", Wc, tag="(3) Without energy input")
run(p, "TCEE_Ealt", Wc, tag="(4) TCEE, energy allocated by VA share")
run(p, "TCEE_noE", Wc, tag="(5) TCEE, without energy input")
rob_tse = rob; rob = rob_main

# ------------------------------------------------------------- SLX and residual dependence
# SLX: y = X b + WX t + city and year effects, OLS on the within-transformed data; with a
# row-standardized W the direct effect is b and the indirect effect is t.
slx = {}
for dv in ["TCEE", "TSE", "TVE"]:
    y_, X_, T_ = design(p, dv)
    Z_ = np.column_stack([X_, S.lag(Wc, X_, T_)])
    yt, Zt = S.within(y_, N, T_, "two"), S.within(Z_, N, T_, "two")
    bh = np.linalg.lstsq(Zt, yt, rcond=None)[0]; e_ = yt - Zt @ bh
    dof = N * T_ - Zt.shape[1] - N - T_ + 1
    Vb = (e_ @ e_ / dof) * np.linalg.inv(Zt.T @ Zt)
    lmr = S.lm_tests(y_, Z_, Wc, N, T_, "two")
    slx[dv] = (bh, np.sqrt(np.diag(Vb)), lmr, main[dv])
rows = []
k = len(XV)
for j, v in enumerate(XV):
    for kind, off in [("Direct", 0), ("Indirect", k)]:
        a_, b_ = [f"{XL[v]} {kind}"], [""]
        for dv in ["TCEE", "TSE", "TVE"]:
            c1, c2 = cell(slx[dv][0][j + off], slx[dv][1][j + off]); a_.append(c1); b_.append(c2)
        rows += [a_, b_]
for key in ["LM-lag", "Robust LM-lag", "LM-error", "Robust LM-error"]:
    rows.append([f"{key} (SLX residuals)"] + [f"{slx[dv][2][key][0]:.2f} [{slx[dv][2][key][1]:.3f}]" for dv in ["TCEE", "TSE", "TVE"]])
rw, rw_raw = [], []
for dv in ["TCEE", "TSE", "TVE"]:
    r_ = slx[dv][3]; j = r_["names"].index("rho"); w_ = (r_["coef"][j] / r_["se"][j]) ** 2
    rw.append(f"{w_:.2f} [{1 - stats.chi2.cdf(w_, 1):.3f}]"); rw_raw.append((w_, 1 - stats.chi2.cdf(w_, 1)))
rows.append(["Wald test, SDM versus SLX"] + rw)
tables["A4_slx"] = pd.DataFrame(rows, columns=["Effect", "TCEE", "TSE", "TVE"])
t3 += [["Wald test, SDM vs SLX", rw_raw[0][0], 1, rw_raw[0][1]]]
for key in ["LM-lag", "Robust LM-lag", "LM-error", "Robust LM-error"]:
    t3 += [[f"{key} on SLX residuals", slx["TCEE"][2][key][0], 1, slx["TCEE"][2][key][1]]]
tables["T3_tests"] = pd.DataFrame(t3, columns=["Test", "Statistic", "df", "p-value"])

# ------------------------------------------------------------- Table A3 Agg diagnostic
# Agg (VA-based) contains value added, the value-stage output; AggL (employment-based) contains
# transport employment, an input of both stages. A mechanical link shows up as an effect that
# appears only in the stages where the variable's components enter the efficiency score.
diag = {}
pe = p[p["year"] <= 2019].copy()            # total employment ends in 2019
assert pe["AggL"].notna().all()
for lab_, df_, av in [("VA-based Agg", p, "Agg"), ("Employment-based Agg", pe, "AggL")]:
    for dv in ["TCEE", "TSE", "TVE"]:
        y_, X_, T_ = design(df_, dv, [av] + xv_agg)
        r_ = S.fit_lag(y_, X_, Wc, N, T_, True, "two", ["lnAgg"] + [XL[v] for v in xv_agg])
        pt_, se_ = S.effects(r_, Wc, C.N_SIM, C.SEED)
        diag[(lab_, dv)] = [*cell(pt_[0, 0], se_[0, 0]), *cell(pt_[0, 1], se_[0, 1]), r_["n"]]
tables["A3_agg_diagnostic"] = pd.DataFrame(
    [[k[0], k[1], v[0], v[1], v[2], v[3], v[4]] for k, v in diag.items()],
    columns=["Measure", "Dependent", "Direct", "Direct SE", "Indirect", "Indirect SE", "N"])

def rob_table(rob, allnames):
  out = []
  for nm in allnames:
    for kind, kk in [("Direct", 0), ("Indirect", 1), ("Total", 2)]:
        a, b = [f"{nm} {kind}"], [""]
        for tag, ((pt, se), r) in rob.items():
            xn = r["names"][:r["nx"]]
            if nm in xn:
                j = xn.index(nm); c1, c2 = cell(pt[j, kk], se[j, kk])
            else:
                c1, c2 = "", ""
            a.append(c1); b.append(c2)
        out += [a, b]
  a, b = ["rho"], [""]
  for tag, (_, r) in rob.items():
    j = r["names"].index("rho"); c1, c2 = cell(r["coef"][j], r["se"][j]); a.append(c1); b.append(c2)
  out += [a, b, ["Observations"] + [str(r["n"]) for _, (_, r) in rob.items()]]
  return pd.DataFrame(out, columns=["Effect"] + list(rob))


allnames = [XL[v] for v in xv_agg] + [XL[alt_land], "lnAgg"]
tables["T6_robustness"] = rob_table(rob, allnames)
tables["A5_energy_stage"] = rob_table(rob_tse, [XL[v] for v in xv_agg])

# ------------------------------------------------------------- Appendix: SAR and SEM, dynamics
tables["A1_sar_sem"] = coef_table({"SDM": sdm, "SAR": sar}, order)
sem_rows = [[nm, *cell(sem["coef"][j], sem["se"][j])] for j, nm in enumerate(sem["names"][:-1])]
tables["A1b_sem"] = pd.DataFrame(sem_rows, columns=["Variable", "Estimate", "SE"])
dyn = pd.read_csv(C.DATA / "efficiency.csv").dropna(subset=["GMI"])
tables["A2_malmquist_by_year"] = dyn.groupby("year")[["GMI", "EC", "BPC", "TCEE", "TSE", "TVE"]].mean().reset_index()

# ------------------------------------------------------------- write
C.OUT.mkdir(exist_ok=True); (C.OUT / "tables_tex").mkdir(exist_ok=True)
with pd.ExcelWriter(C.OUT / "tables.xlsx") as xw:
    for nm, t in tables.items():
        t.to_excel(xw, sheet_name=nm[:31], index=False)
for nm, t in tables.items():
    t2 = t.copy()
    for c in t2.columns:
        if t2[c].dtype.kind == "f":
            t2[c] = t2[c].map(lambda v: f"{v:.3f}")
    body = t2.to_latex(index=False, escape=True, column_format="l" + "c" * (t2.shape[1] - 1))
    (C.OUT / "tables_tex" / f"{nm}.tex").write_text(body, encoding="utf-8")
res_json["main_TCEE"] = dict(zip(main["TCEE"]["names"], map(float, main["TCEE"]["coef"])))
res_json["tests"] = {r[0]: [float(r[1]), float(r[3])] for r in t3}
(C.OUT / "results.json").write_text(json.dumps(res_json, indent=1, ensure_ascii=False), encoding="utf-8")
print("[05] tables written:", ", ".join(tables))
