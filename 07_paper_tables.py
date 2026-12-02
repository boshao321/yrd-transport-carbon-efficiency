"""Step 7. Manuscript tables (booktabs) written to output/paper_tables/*.tex.
Every number in these tables comes from data/ and output/ produced by steps 01-06, so the
manuscript can \\input them directly and stays in sync with the pipeline."""
import numpy as np, pandas as pd
import config as C

OUT = C.OUT / "paper_tables"; OUT.mkdir(parents=True, exist_ok=True)
xl = pd.read_excel(C.OUT / "tables.xlsx", sheet_name=None)
st = pd.read_excel(C.OUT / "tables_spatiotemporal.xlsx", sheet_name=None)
LAB = {"lnAgg": r"$\ln Agg$", "lnGov": r"$\ln Gov$", "lnEco": r"$\ln Eco$", "lnBU": r"$\ln BU$", "lnInd": r"$\ln Ind$",
       "lnTrade": r"$\ln Trade$", "lnEnv": r"$\ln Env$"}


def lab(s):
    s = str(s)
    for k, v in LAB.items():
        if s == k:
            return v
        if s == "W*" + k:
            return r"$W\times$" + v
    return {"rho": r"$\rho$", "sigma2": r"$\sigma^2$", "Log-likelihood": "Log likelihood",
            "R2 (within)": r"$R^2$ (within)"}.get(s, s)


def clean(v):
    v = "" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    return v.replace("-", "$-$") if v.startswith("-") or v.startswith("(-") else v


def write(name, body):
    (OUT / f"{name}.tex").write_text(body, encoding="utf-8")


# ---------------------------------------------------------------- DEA variables
d = pd.read_csv(C.DATA / "dea_inputs.csv")
rows = [("Stage 1 and 2 input", "Transport employment", "$10^4$ persons", "L"),
        ("Stage 1 and 2 input", "Fixed asset investment", "$10^8$ yuan", "K"),
        ("Stage 1 input", "Highway length", "km", "H"),
        ("Stage 1 input", "Transport energy use", "$10^4$ t sce", "E"),
        ("Undesirable output", "Transport CO$_2$ emissions", "$10^4$ t", "C"),
        ("Link, stage 1 output", "Freight turnover", "$10^8$ t km", "Z1"),
        ("Link, stage 1 output", "Postal business volume", "$10^8$ yuan", "Z2"),
        ("Link, stage 1 output", "Freight volume", "$10^4$ t", "Z3"),
        ("Stage 2 output", "Transport value added", "$10^8$ yuan", "Y")]
b = [r"\begin{tabular}{lllrrrr}", r"\toprule",
     r"Role & Indicator & Unit & Mean & SD & Min & Max \\", r"\midrule"]
for role, ind, unit, v in rows:
    s = d[v] / (1e4 if v in ("C", "Z1", "Z2") else 100 if v == "E" else 1)
    fmt = lambda x: f"{x:,.2f}"
    b.append(f"{role} & {ind} & {unit} & {fmt(s.mean())} & {fmt(s.std())} & {fmt(s.min())} & {fmt(s.max())} \\\\")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_dea_vars", "\n".join(b))

# ---------------------------------------------------------------- descriptive statistics
t1 = xl["T1_descriptive"]
SYM = {"Ret": "Trade"}
DEFS = {"TCEE": "Overall efficiency, global frontier network SBM", "TSE": "Service stage efficiency",
        "TVE": "Value stage efficiency", "Agg": "Location quotient of transport value added (diagnostic)",
        "Gov": "Public budget expenditure / GDP", "Eco": "GDP per km$^2$ of land, $10^8$ yuan (robustness)",
        "BU": "Built-up area / administrative land area",
        "Ind": "Secondary industry value added / GDP", "Ret": "Wholesale and retail sales / GDP",
        "Env": "Share of environmental words in the government work report (\\%)"}
b = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Variable & Definition & Mean & SD & Min & Max \\", r"\midrule"]
for _, r in t1.iterrows():
    s_, df_ = SYM.get(r.Code, r.Code), DEFS[r.Code]
    k_ = 100 if s_ == "Env" else 1          # Env reported in percent
    b.append(f"${s_}$ & {df_} & {k_ * r.Mean:.3f} & {k_ * r.SD:.3f} & {k_ * r.Min:.3f} & {k_ * r.Max:.3f} \\\\")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_descriptive", "\n".join(b))

# ---------------------------------------------------------------- specification tests
t3 = xl["T3_tests"]
b = [r"\begin{tabular}{lrrr}", r"\toprule", r"Test & Statistic & df & $p$ value \\", r"\midrule"]
for _, r in t3.iterrows():
    name = r.Test.replace("SDM vs SAR", "SDM versus SAR").replace("SDM vs SEM", "SDM versus SEM").replace("FE vs RE", "fixed versus random effects").replace("SDM vs SLX", "SDM versus SLX").replace("LM-lag", "LM lag").replace("LM-error", "LM error")
    p = "$<0.001$" if r["p-value"] < 0.001 else f"{r['p-value']:.3f}"
    b.append(f"{name} & {r.Statistic:.3f} & {int(r.df)} & {p} \\\\")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_tests", "\n".join(b))


# ---------------------------------------------------------------- coefficient-type tables
def coef_block(t, first_col, cols, header):
    b = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule", " & ".join([""] + header) + r" \\", r"\midrule"]
    for _, r in t.iterrows():
        name = r[first_col]
        cells = [clean(r[c]) for c in cols]
        if pd.isna(name) or str(name) == "" or str(name) == "nan":
            b.append(" & " + " & ".join(cells) + r" \\")
        else:
            nm = str(name)
            if nm == "sigma2":
                b.append(r"\midrule")
            b.append(lab(nm) + " & " + " & ".join(cells) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(b)


t4 = xl["T4_sdm_main"]
write("tab_sdm", coef_block(t4, "Variable", ["TCEE", "TSE", "TVE"],
                            [r"(1) $\ln TCEE$", r"(2) $\ln TSE$", r"(3) $\ln TVE$"]))

t5 = xl["T5_effects"].copy()
t5ci = xl["T5b_effects_ci"].set_index("Effect")
b = [r"\begin{tabular}{llccc}", r"\toprule", r"Variable & Effect & (1) $\ln TCEE$ & (2) $\ln TSE$ & (3) $\ln TVE$ \\", r"\midrule"]
for i in range(0, len(t5), 2):
    var, kind = t5.iloc[i]["Effect"].rsplit(" ", 1)
    e = t5.iloc[i]; s = t5.iloc[i + 1]
    v = lab(var) if kind == "Direct" else ""
    b.append(f"{v} & {kind} & " + " & ".join(clean(e[c]) for c in ["TCEE", "TSE", "TVE"]) + r" \\")
    b.append(" & & " + " & ".join(str(t5ci.loc[e["Effect"], c]).replace("-", "$-$") for c in ["TCEE", "TSE", "TVE"]) + r" \\")
    if kind == "Total" and i + 2 < len(t5):
        b.append(r"\addlinespace")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_effects_ci", "\n".join(b))          # supplementary: effects with 95% confidence intervals
b = [r"\begin{tabular}{llccc}", r"\toprule", r"Variable & Effect & (1) $\ln TCEE$ & (2) $\ln TSE$ & (3) $\ln TVE$ \\", r"\midrule"]
for i in range(0, len(t5), 2):                 # main text: point estimates with significance stars only
    var, kind = t5.iloc[i]["Effect"].rsplit(" ", 1)
    e = t5.iloc[i]
    v = lab(var) if kind == "Direct" else ""
    b.append(f"{v} & {kind} & " + " & ".join(clean(e[c]) for c in ["TCEE", "TSE", "TVE"]) + r" \\")
    if kind == "Total" and i + 2 < len(t5):
        b.append(r"\addlinespace")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_effects", "\n".join(b))

t6 = xl["T6_robustness"].copy()
cols = list(t6.columns[1:])
short = {c: c.split(") ")[0] + ")" for c in cols}


def rob_panel(cs):
    b = [r"\begin{tabular}{ll" + "c" * len(cs) + "}", r"\toprule", "Variable & Effect & " + " & ".join(short[c] for c in cs) + r" \\", r"\midrule"]
    for i in range(0, len(t6) - 1, 2):
        nm = str(t6.iloc[i]["Effect"])
        if nm == "Observations":
            break
        e = t6.iloc[i]; s = t6.iloc[i + 1]
        if e[cs].isna().all():
            continue
        if nm == "rho":
            b.append(r"\midrule")
            b.append(r"$\rho$ & & " + " & ".join(clean(e[c]) for c in cs) + r" \\")
        else:
            var, kind = nm.rsplit(" ", 1)
            b.append(f"{lab(var) if kind == 'Direct' else ''} & {kind} & " + " & ".join(clean(e[c]) for c in cs) + r" \\")
        b.append(" & & " + " & ".join(clean(s[c]) for c in cs) + r" \\")
        if nm.endswith("Total"):
            b.append(r"\addlinespace")
    obs = t6[t6["Effect"] == "Observations"].iloc[0]
    b.append(r"\midrule")
    b.append("Observations & & " + " & ".join(str(obs[c]) for c in cs) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(b)


write("tab_robust_a", rob_panel(cols[:8]))
write("tab_robust_b", rob_panel(cols[8:15]))
write("tab_robust_c", rob_panel(cols[15:]))
# service stage under the alternative energy treatments (appendix)
t6_main = t6
t6 = xl["A5_energy_stage"].copy()
ecols = list(t6.columns[1:])
short = {c: c.split(") ")[0] + ")" for c in ecols}
write("tab_energy_stage", rob_panel(ecols))
t6 = t6_main; short = {c: c.split(") ")[0] + ")" for c in cols}

# ---------------------------------------------------------------- SLX (A4)
a4 = xl["A4_slx"]
b = [r"\begin{tabular}{llccc}", r"\toprule", r"Variable & Effect & (1) $\ln TCEE$ & (2) $\ln TSE$ & (3) $\ln TVE$ \\", r"\midrule"]
i = 0
while i < len(a4):
    nm = str(a4.iloc[i]["Effect"])
    if " (SLX residuals)" in nm or nm.startswith("Wald"):
        if " (SLX" in nm and "midrule" not in b[-1] and b[-1] != "":
            if not any("SLX residual" in x for x in b):
                b.append(r"\midrule")
        lbl = nm.replace(" (SLX residuals)", ", SLX residuals").replace("LM-lag", "LM lag").replace("LM-error", "LM error").replace("Wald test, SDM versus SLX", "Wald, $\\rho=0$ in SDM")
        b.append(lbl + " & & " + " & ".join(clean(a4.iloc[i][c]) for c in ["TCEE", "TSE", "TVE"]) + r" \\")
        i += 1; continue
    var, kind = nm.rsplit(" ", 1)
    e = a4.iloc[i]; se_ = a4.iloc[i + 1]
    b.append(f"{lab(var) if kind == 'Direct' else ''} & {kind} & " + " & ".join(clean(e[c]) for c in ["TCEE", "TSE", "TVE"]) + r" \\")
    b.append(" & & " + " & ".join(clean(se_[c]) for c in ["TCEE", "TSE", "TVE"]) + r" \\")
    i += 2
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_slx", "\n".join(b))

# ---------------------------------------------------------------- CO2 slack by year
e_ = pd.read_csv(C.DATA / "efficiency.csv").merge(d[["year", "city", "C"]], on=["year", "city"])
cs = e_.groupby("year").agg(C=("C", "sum"), S=("CO2_slack", "sum"), T=("TCEE", "mean")).reset_index()
b = [r"\begin{tabular}{rrrrr}", r"\toprule",
     r"Year & Mean $TCEE$ & CO$_2$ (Mt) & Excess CO$_2$ (Mt) & Excess share (\%) \\", r"\midrule"]
for _, r in cs.iterrows():
    b.append(f"{int(r.year)} & {r['T']:.3f} & {r.C / 1e6:.1f} & {r.S / 1e6:.1f} & {100 * r.S / r.C:.1f} \\\\")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_co2slack", "\n".join(b))

# ---------------------------------------------------------------- data corrections (appendix)
au = pd.read_csv(C.DATA / "audit_dea.csv")
EN = {"上海市": "Shanghai", "南京市": "Nanjing", "无锡市": "Wuxi", "常州市": "Changzhou", "苏州市": "Suzhou",
      "南通市": "Nantong", "盐城市": "Yancheng", "扬州市": "Yangzhou", "镇江市": "Zhenjiang", "泰州市": "Taizhou (JS)",
      "杭州市": "Hangzhou", "宁波市": "Ningbo", "嘉兴市": "Jiaxing", "湖州市": "Huzhou", "绍兴市": "Shaoxing",
      "金华市": "Jinhua", "舟山市": "Zhoushan", "台州市": "Taizhou (ZJ)", "合肥市": "Hefei", "芜湖市": "Wuhu",
      "马鞍山市": "Ma'anshan", "铜陵市": "Tongling", "安庆市": "Anqing", "滁州市": "Chuzhou", "池州市": "Chizhou",
      "宣城市": "Xuancheng"}
VN = {"L": "Transport employment", "K": "Fixed asset investment", "H": "Highway length", "E": "Transport energy use",
      "Z1": "Freight turnover", "Z2": "Postal business volume", "Z3": "Freight volume", "Y": "Transport value added",
      "P": "Road passenger volume", "E_va": "Transport energy use (value added allocation)"}
rows_ = []
sp = au[au.action.astype(str).str.startswith("spike")]
for v, g in sp.groupby("variable", sort=False):
    rows_.append(("Isolated spike", VN[v], "; ".join(f"{EN[r.city]} {r.year}" for r in g.itertuples())))
cb = au[au.compiled.astype(str).str.startswith("common break")]
for r in cb.itertuples():
    import re
    a_, u_ = re.findall(r"[0-9.]+", r.compiled)[:2]
    rows_.append(("Common break", VN[r.variable], f"All cities {r.year} (median growth {float(a_):.2f} vs {float(u_):.2f})"))
lb = au[au.compiled.astype(str).str.startswith("level break")].copy()
for v, g in lb.groupby("variable", sort=False):
    g = g.sort_values(["city", "year"])
    rows_.append(("City level shift", VN[v], "; ".join(f"{EN[r.city]} {r.year}" for r in g.itertuples())))
b = [r"\begin{tabularx}{\linewidth}{llX}", r"\toprule", r"Correction & Variable & Cities and years \\", r"\midrule"]
for t_, v_, c_ in rows_:
    b.append(f"{t_} & {v_} & {c_} \\\\")
b += [r"\bottomrule", r"\end{tabularx}"]
write("tab_corrections", "\n".join(b))

# ---------------------------------------------------------------- Agg diagnostic (A3)
a3 = xl["A3_agg_diagnostic"]
b = [r"\begin{tabular}{llcccc}", r"\toprule",
     r"Location quotient & Dependent variable & Direct effect & SE & Indirect effect & SE \\", r"\midrule"]
last = None
for _, r in a3.iterrows():
    m = {"VA-based Agg": "Value added based", "Employment-based Agg": "Employment based"}[r.Measure] if r.Measure != last else ""
    if last is not None and r.Measure != last:
        b.append(r"\addlinespace")
    last = r.Measure
    b.append(f"{m} & $\\ln {r.Dependent}$ & {clean(r.Direct)} & {clean(r['Direct SE'])} & {clean(r.Indirect)} & {clean(r['Indirect SE'])} \\\\")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_agg", "\n".join(b))
(OUT / "robust_columns.txt").write_text("\n".join(cols), encoding="utf-8")

# ---------------------------------------------------------------- Moran's I
t2 = xl["T2_moran"]
b = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r" & \multicolumn{2}{c}{$TCEE$} & \multicolumn{2}{c}{$TSE$} & \multicolumn{2}{c}{$TVE$} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Year & $I$ & $z$ & $I$ & $z$ & $I$ & $z$ \\", r"\midrule"]


def star(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


for _, r in t2.iterrows():
    cells = []
    for v in ["TCEE", "TSE", "TVE"]:
        cells += [clean(f"{r[f'{v} I']:.3f}{star(r[f'{v} p'])}"), clean(f"{r[f'{v} z']:.3f}")]
    b.append(f"{int(r.Year)} & " + " & ".join(cells) + r" \\")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_moran", "\n".join(b))

# ---------------------------------------------------------------- SDE and Dagum (selected years)
sd = st["T7_sde"]; dg = st["T8_dagum_gini"]
yrs = [2009, 2011, 2013, 2015, 2017, 2019]
b = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
     r"Year & Center ($^\circ$E) & Center ($^\circ$N) & Semi major (km) & Semi minor (km) & Azimuth ($^\circ$) & Area ($10^3$ km$^2$) & Gini \\",
     r"\midrule"]
for y in yrs:
    r = sd[sd.year == y].iloc[0]; g = dg[dg.year == y].iloc[0]
    b.append(f"{y} & {r.lon:.3f} & {r.lat:.3f} & {r.semi_major_km:.1f} & {r.semi_minor_km:.1f} & {r.azimuth_deg:.1f} & {r.area_km2 / 1e3:.1f} & {g.G:.3f} \\\\")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_sde", "\n".join(b))
# ---------------------------------------------------------------- Dagum decomposition by year
b = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
     r" & & \multicolumn{3}{c}{Contribution (\%)} & \multicolumn{3}{c}{Within province Gini} & \\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r"Year & $G$ & Within & Between & Transvariation & Jiangsu & Zhejiang & Anhui & \\", r"\midrule"]
b[0] = r"\begin{tabular}{lrrrrrrr}"
b[2] = r" & & \multicolumn{3}{c}{Contribution (\%)} & \multicolumn{3}{c}{Within province Gini} \\"
b[4] = r"Year & $G$ & Within & Between & Transvariation & Jiangsu & Zhejiang & Anhui \\"
for _, r in dg.iterrows():
    b.append(f"{int(r.year)} & {r.G:.3f} & {100 * r.share_within:.1f} & {100 * r.share_between:.1f} & {100 * r.share_transvariation:.1f} & "
             f"{r['Gjj_Jiangsu']:.3f} & {r['Gjj_Zhejiang']:.3f} & {r['Gjj_Anhui']:.3f} \\\\")
b += [r"\bottomrule", r"\end{tabular}"]
write("tab_dagum", "\n".join(b))
print(f"[07] paper tables: {len(list(OUT.glob('*.tex')))} files")

# ---------------------------------------------------------------- global sensitivity analysis (Sobol indices)
gs = C.OUT / "gsa_sobol.csv"
if gs.exists():
    sob = pd.read_csv(gs); sm = pd.read_csv(C.OUT / "gsa_summary.csv", index_col=0)
    OUTS = [("TCEE_growth", r"$TCEE$ growth"), ("TSE_growth", r"$TSE$ growth"),
            ("share_TSE_below_TVE", r"Share $TSE<TVE$"), ("excess_CO2_2019", r"Excess CO$_2$ 2019"),
            ("BU_direct", r"$BU$ direct"), ("BU_total", r"$BU$ total")]
    b = [r"\begin{tabular}{l" + "rr" * len(OUTS) + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{" + lb + "}" for _, lb in OUTS) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(OUTS))),
         "Factor & " + " & ".join(r"$S_i$ & $S_{Ti}$" for _ in OUTS) + r" \\", r"\midrule"]
    for f in sob["factor"].unique():
        cells = []
        for o, _ in OUTS:
            r = sob[(sob.output == o) & (sob.factor == f)].iloc[0]
            cells += [f"{r.S1:.2f}", f"{r.ST:.2f}"]
        b.append(f"{f} & " + " & ".join(cells) + r" \\")
    b.append(r"\midrule")
    fmt = lambda o, v: f"{100 * v:.1f}\\%" if o in ("share_TSE_below_TVE", "excess_CO2_2019") else f"{v:.2f}"
    b.append("Baseline & " + " & ".join(r"\multicolumn{2}{c}{" + fmt(o, sm.loc[o, "baseline"]) + "}" for o, _ in OUTS) + r" \\")
    fmt0 = lambda o, v: fmt(o, v).replace("-", "$-$")
    b.append(r"5th to 95th percentile & " + " & ".join(r"\multicolumn{2}{c}{" + fmt0(o, sm.loc[o, "5%"]) + " to " + fmt0(o, sm.loc[o, "95%"]) + "}" for o, _ in OUTS) + r" \\")
    sh = {"TCEE_growth": sm.loc["TCEE_growth", "share_above_one"], "TSE_growth": sm.loc["TSE_growth", "share_above_one"],
          "share_TSE_below_TVE": sm.loc["share_TSE_below_TVE", "share_above_half"], "excess_CO2_2019": None,
          "BU_direct": sm.loc["BU_direct", "share_positive"], "BU_total": sm.loc["BU_total", "share_positive"]}
    b.append(r"Share in the expected direction & " + " & ".join(
        r"\multicolumn{2}{c}{" + ("" if sh[o] is None else f"{100 * sh[o]:.1f}\\%") + "}" for o, _ in OUTS) + r" \\")
    if "share_positive_and_p_below_0.05" in sm:
        sg = {o: (sm.loc[o, "share_positive_and_p_below_0.05"] if o in ("BU_direct", "BU_total") else None) for o, _ in OUTS}
        b.append(r"Share positive and significant at 5\% & " + " & ".join(
            r"\multicolumn{2}{c}{" + ("" if sg[o] is None else f"{100 * sg[o]:.1f}\\%") + "}" for o, _ in OUTS) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}"]
    write("tab_gsa", "\n".join(b))

# ---------------------------------------------------------------- spliced versus unspliced series (Appendix)
sp = C.OUT / "splice_by_year.csv"
if sp.exists():
    by = pd.read_csv(sp, index_col=0); ss = pd.read_csv(C.OUT / "splice_summary.csv")
    b = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{$TCEE$} & \multicolumn{2}{c}{$TSE$} & \multicolumn{2}{c}{$TVE$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Year & Spliced & Unspliced & Spliced & Unspliced & Spliced & Unspliced \\", r"\midrule"]
    for yr, r in by.iterrows():
        b.append(f"{yr} & {r.TCEE:.3f} & {r.TCEE_unspliced:.3f} & {r.TSE:.3f} & {r.TSE_unspliced:.3f} & {r.TVE:.3f} & {r.TVE_unspliced:.3f} \\\\")
    s0, s1 = ss.iloc[0], ss.iloc[1]
    b += [r"\midrule",
          f"Growth, 2019/2009 & {s0.TCEE_growth:.2f} & {s1.TCEE_growth:.2f} & {s0.TSE_growth:.2f} & {s1.TSE_growth:.2f} & & \\\\",
          rf"Share $TSE<TVE$ & \multicolumn{{2}}{{c}}{{}} & {100 * s0.share_TSE_below_TVE:.1f}\% & {100 * s1.share_TSE_below_TVE:.1f}\% & & \\",
          f"Frontier city years & {int(s0.frontier_city_years)} & {int(s1.frontier_city_years)} & & & & \\\\",
          rf"Excess CO$_2$, 2019 & {100 * s0.excess_CO2_2019:.1f}\% & {100 * s1.excess_CO2_2019:.1f}\% & & & & \\",
          rf"Rank correlation with baseline & & {s1.spearman_TCEE:.3f} & & {s1.spearman_TSE:.3f} & & \\",
          r"\bottomrule", r"\end{tabular}"]
    write("tab_splice", "\n".join(b))
