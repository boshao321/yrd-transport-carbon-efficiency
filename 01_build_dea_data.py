"""Step 1. Assemble DEA inputs and audit them against the raw files in the folder.

Output: data/dea_inputs.csv, data/audit_dea.csv
Corrections applied (all recorded in audit_dea.csv; rules in src/clean.py):
  * Recording errors: Hampel spikes in values not confirmed by an independent source are
    replaced by log-linear interpolation within the city.
  * Level breaks in Y, H, Z1, Z2 (one-year jumps of 75% or more that persist, e.g. the 2019
    revision of Anhui transport value added after the fourth economic census) are removed
    by ratio splicing when config.BREAK_ADJUST is True.
  * CO2 (C) is taken directly from the gridded transport-sector inventory (D097, 运输_市) by city name.
    The compiled sheet carried Beihai's series for Nanjing.
  * Transport energy (E) is city energy consumption multiplied by the transport share of
    energy-related CO2 in the same inventory (config.ENERGY_ALLOC = "co2"). The compiled series,
    city energy x transport VA / GDP, is kept as E_va; it ties the energy input to value added,
    which is also the value-stage output and the numerator of the specialization index.
Monetary variables (K, Y, Z2) are converted to constant 2009 prices with the World Bank GDP
deflator for China. Checks reported (no change applied): energy = city energy x VA/GDP, transport employment,
GDP, freight volume, fixed-asset investment.
"""
import numpy as np, pandas as pd
import config as C
from src.clean import clean_spikes, splice_breaks, common_breaks

d = pd.read_excel(C.SRC_DEA, sheet_name="计算数据集")
d = d.rename(columns={
    "Period": "year", "City": "city",
    "一阶段投入：交通运输、仓储和邮政业城镇单位从业人员数": "L",
    "一阶段投入：固定资产投资额（亿元）": "K",
    "一阶段投入：公路里程数（公里）": "H",
    "一阶段投入：能源消耗量（百吨标准煤）": "E",
    "一阶段产出：运输碳排放量（吨）": "C_compiled",
    "中间：货物周转量": "Z1", "中间：邮政业务总量": "Z2", "中间：货运量": "Z3",
    "二阶段产出：交通运输、仓储和邮政业增加值": "Y"})
d = d[["year", "city", "L", "K", "H", "E", "C_compiled", "Z1", "Z2", "Z3", "Y"]].copy()
d["year"] = d["year"].astype(int)
# --- extrapolated values at the end of the compiled series (reason the sample ends in 2019) ---
ext_audit = []
for var in ["L", "Z1", "Z2", "Y"]:
    pv = d.pivot(index="city", columns="year", values=var)
    for yr in [2020, 2021, 2022]:
        if yr not in pv or yr - 2 not in pv:
            continue
        lin = (pv[yr] - (2 * pv[yr - 1] - pv[yr - 2])).abs() <= 1e-3 * pv[yr - 1].abs()
        moved = (pv[yr - 1] - pv[yr - 2]).abs() > 1e-3 * pv[yr - 1].abs()
        n = int((lin & moved).sum())
        if n:
            ext_audit.append([var, f"{n} cities", yr, "value = 2 x previous year - year before (linear extrapolation)",
                              "", "outside sample" if yr not in C.YEARS_DEA else "in sample"])
d = d[d["year"].isin(C.YEARS_DEA)].reset_index(drop=True)
w = pd.read_excel(C.SRC_DEA, sheet_name="物流行业权重")[["Period", "City", "能源消耗", "生产总值"]]
w.columns = ["year", "city", "E_city", "GDP"]
d = d.merge(w, on=["year", "city"], how="left")

audit = list(ext_audit)
# --- CO2 from source -------------------------------------------------------
co2 = pd.read_excel(C.SRC_CO2)
co2 = co2.melt(id_vars=["name"], value_vars=[str(y) for y in C.YEARS_DEA], var_name="year", value_name="C")
co2["year"] = co2["year"].astype(int)
d = d.merge(co2.rename(columns={"name": "city"}), on=["city", "year"], how="left")
assert d["C"].notna().all(), "CO2 missing for some city-year"
rel = (d["C_compiled"] - d["C"]).abs() / d["C"]
for _, r in d[rel > 1e-6].iterrows():
    audit.append(["C", r.city, r.year, r.C_compiled, r.C, "replaced by source value (D097 运输_市)"])

# --- energy chain -----------------------------------------------------------
en = pd.read_excel(C.SRC_ENERGY).rename(columns={"city": "city", "year": "year", "能源消费总量(百吨标准煤)": "E_src"})
en = en.dropna(subset=["year"]); en["year"] = en["year"].astype(int)
d = d.merge(en[["city", "year", "E_src"]], on=["city", "year"], how="left")
ok_e = np.isclose(d["E_city"], d["E_src"], rtol=1e-6)
ok_chain = np.isclose(d["E"], d["E_city"] * d["Y"] / d["GDP"], rtol=1e-6)
audit.append(["E", "all", "all", f"{ok_e.sum()}/{len(d)} city energy match source",
              f"{ok_chain.sum()}/{len(d)} equal city energy x VA/GDP", "check only"])

# --- transport energy allocated by the transport share of energy-related CO2 -------------
sec = []
for s_ in C.CO2_ENERGY_SECTORS:
    t = pd.read_excel(C.SRC_CO2DIR / s_ / "市_sum.xlsx")
    t = t.melt(id_vars=["name"], value_vars=[str(y) for y in C.YEARS_DEA], var_name="year", value_name=s_)
    t["year"] = t["year"].astype(int)
    sec.append(t.rename(columns={"name": "city"}).set_index(["city", "year"]))
sec = pd.concat(sec, axis=1).reset_index()
d = d.merge(sec, on=["city", "year"], how="left")
assert d[C.CO2_ENERGY_SECTORS].notna().all().all()
d["share_co2"] = d["运输"] / d[C.CO2_ENERGY_SECTORS].sum(axis=1)
d["E_va"] = d["E"]
d["E_co2"] = d["E_city"] * d["share_co2"]
d["E"] = d["E_co2"] if C.ENERGY_ALLOC == "co2" else d["E_va"]
audit.append(["E", "all", "all", "city energy x transport VA / GDP (compiled, kept as E_va)",
              "city energy x transport share of energy-related CO2 (E_co2)",
              f"main series: {'E_co2' if C.ENERGY_ALLOC == 'co2' else 'E_va'}; "
              f"mean transport share {d['share_co2'].mean():.3f} (CO2) vs {(d['Y'] / d['GDP']).mean():.3f} (VA)"])
d = d.drop(columns=C.CO2_ENERGY_SECTORS)

# --- city statistical panel (2000-2021) ------------------------------------
cpmap = {"城市": "city", "年份": "year", "第三产业_交通运输仓储和邮政业（人）全市": "L_src",
         "地区生产总值_当年价格-全市（亿元）": "GDP_src", "货运总量_万吨_全市": "Z3_src", "固定资产投资（万元）全市": "K_src",
         "公路客运量（万人）全市": "P_src"}
cp = pd.read_excel(C.SRC_CITYPANEL, usecols=list(cpmap)).rename(columns=cpmap)
cp["year"] = pd.to_numeric(cp["year"], errors="coerce")
cp = cp.dropna(subset=["year"]); cp["year"] = cp["year"].astype(int)
for c in ["L_src", "GDP_src", "Z3_src", "K_src", "P_src"]:
    cp[c] = pd.to_numeric(cp[c], errors="coerce")
x = d.merge(cp, on=["city", "year"], how="left")
assert (x[["city", "year"]].to_numpy() == d[["city", "year"]].to_numpy()).all()
# road passenger volume (10k persons): the only passenger output reported for every city year;
# used as a fourth service output in a sensitivity check
d["P"] = x["P_src"].to_numpy()
assert d["P"].notna().all(), "road passenger volume missing"
ok_E = (ok_e & ok_chain) if C.ENERGY_ALLOC == "va" else ok_e   # co2 version: city energy and CO2 both from source
verified = {"C": pd.Series(True, index=d.index), "E": pd.Series(ok_E, index=d.index),
            "P": pd.Series(True, index=d.index)}
for var, src, scale, label in [("L", "L_src", 1e-4, "transport employment (10k persons)"),
                               ("GDP", "GDP_src", 1, "GDP (100m yuan)"),
                               ("Z3", "Z3_src", 1, "total freight volume (10k t)"),
                               ("K", "K_src", 1e-4, "city total fixed-asset investment (100m yuan)")]:
    v = x[src] * scale; ok = v.notna()
    m = np.isclose(x.loc[ok, var], v[ok], rtol=5e-3)
    audit.append([var, "all", "all", label, f"{m.sum()}/{ok.sum()} match within 0.5%", "check only"])
    verified[var] = pd.Series(np.isclose(x[var], v, rtol=5e-3) & ok, index=d.index)

# --- recording errors: Hampel spikes in values not confirmed by an independent source ---
n_fix = 0
for var in ["L", "K", "H", "E", "Z1", "Z2", "Z3", "Y"]:
    d[var + "_compiled"] = d[var]
    ver = verified.get(var, pd.Series(False, index=d.index))
    d[var], log = clean_spikes(d, var, ver)
    n_fix += len(log)
    for c, yr, old, new, r in log:
        audit.append([var, c, yr, old, new, f"spike ({r}x local median), log-linear interpolation"])
# --- common breaks: coverage changes that hit all cities in the same year ---------------
# main data: ratio-spliced if C.BREAK_ADJUST; the other version is kept as *_alt for robustness
SPLICED = ["L", "K", "H", "E", "Z1", "Z2", "Z3", "Y", "P"]
for var in SPLICED + ["E_va"]:
    d[var + "_alt"] = d[var]
for var in SPLICED + ["E_va"]:
    spl, log = common_breaks(d, var)
    if C.BREAK_ADJUST:
        d[var] = spl
    else:
        d[var + "_alt"] = spl
    for yr, m, u in log:
        audit.append([var, "all cities", yr, f"common break: median growth {m} vs usual {u}", "",
                      "ratio-spliced in main data" if C.BREAK_ADJUST else "kept; spliced in robustness series"])
# --- level breaks in individual cities (statistical revisions) in variables without a source ---
for var in ["Y", "H", "Z1", "Z2", "P"]:
    spl, log = splice_breaks(d, var)
    if C.BREAK_ADJUST:
        d[var] = spl
    else:
        d[var + "_alt"] = splice_breaks(d.assign(**{var: d[var + "_alt"]}), var)[0]
    for c, yr, r in log:
        audit.append([var, c, yr, f"level break {r}x", "",
                      "ratio-spliced in main data" if C.BREAK_ADJUST else "kept; spliced in robustness series"])

d["K_alloc"] = d["K"] * d["Y"] / d["GDP"]   # robustness: capital allocated to transport by its VA share

# --- constant 2009 prices: World Bank GDP deflator (external/wb_gdp_deflator_CHN.csv) ---
defl = pd.read_csv(C.SRC_DEFLATOR)[["year", "deflator_2009eq1"]]
d = d.merge(defl, on="year", how="left")
assert d["deflator_2009eq1"].notna().all()
for v in ["K", "K_alt", "K_alloc", "Y", "Y_alt", "Z2", "Z2_alt"]:
    d[v] = d[v] / d["deflator_2009eq1"]
# --- capital stock by the perpetual inventory method (robustness for the investment flow) ---
# K_t = (1 - delta) K_{t-1} + I_t, delta = 9.6% (Zhang et al., 2004); initial stock
# K_2009 = I_2009 / (g + delta) with g the city's average real investment growth, 2009-2014
DELTA = 0.096
d = d.sort_values(["city", "year"])
ks = []
for c, gk in d.groupby("city", sort=False):
    I = gk["K"].to_numpy(float)
    g_ = np.exp(np.mean(np.diff(np.log(I[:6])))) - 1
    k_ = [I[0] / max(g_ + DELTA, 0.05)]
    for it_ in I[1:]:
        k_.append((1 - DELTA) * k_[-1] + it_)
    ks += list(zip(gk.index, k_))
d["K_stock"] = pd.Series(dict(ks))
d = d.sort_index()
audit.append(["K, Y, Z2", "all", "all", "current prices", "constant 2009 prices",
              "deflated with the World Bank GDP deflator for China (NY.GDP.DEFL.ZS)"])
d = d.drop(columns=["E_src"])
d.sort_values(["year", "city"]).to_csv(C.DATA / "dea_inputs.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(audit, columns=["variable", "city", "year", "compiled", "source", "action"]).to_csv(
    C.DATA / "audit_dea.csv", index=False, encoding="utf-8-sig")
print(f"[01] DEA inputs: {len(d)} rows; CO2 corrected for {int((rel > 1e-6).sum())} city-years; {n_fix} recording errors interpolated")
