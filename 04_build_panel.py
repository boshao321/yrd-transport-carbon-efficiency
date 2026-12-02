"""Step 4. Regression panel, 26 cities x 2009-2019. Every covariate is recomputed from its
components; no pre-computed ratio from the compiled sheet is used.

Agg  location quotient of transport VA: (VA_i/GDP_i) / (sum VA / sum GDP) over the 26 cities,
     using the same (break-adjusted) VA as the efficiency model
Gov  local general public budget expenditure / GDP
Eco  GDP / land area (100m yuan per km2)
Ind  secondary-industry value added / GDP (2017 is missing in every source and is interpolated within city)
Ret  sales of wholesale and retail enterprises above designated size / GDP (column 零售贸易额;
     matches 限额以上批发零售业商品销售总额 in the city statistical panel)
Env  share of environment-related words in the city government work report (词频频率);
     5 city-years missing in the source are filled by linear interpolation within the city
AggL employment-based location quotient (diagnostic; total employment is available up to 2019)
BU   built-up area of the urban districts / administrative land area of the city (land urbanization,
     robustness for Eco); 4 missing city-years filled by log-linear interpolation within the city
Output: data/panel.csv, data/audit_panel.csv
"""
import numpy as np, pandas as pd
import config as C

raw = pd.read_excel(C.SRC_PANEL, sheet_name="原始数据")
raw = raw.rename(columns={"市名": "city", "时间": "year", "GDP(万)": "GDP", "公共财政支出(万元)": "FISC",
                          "行政区域面积": "AREA", "第二产业增加值(万元)": "SEC", "零售贸易额(万元)": "RET",
                          "物流产业集聚程度": "Agg_compiled"})
p = raw[["city", "year", "GDP", "FISC", "AREA", "SEC", "RET", "Agg_compiled"]].copy()
p = p[p["year"].isin(C.YEARS_REG)].reset_index(drop=True)
dea = pd.read_csv(C.DATA / "dea_inputs.csv")[["city", "year", "Y", "Y_compiled", "GDP"]].rename(columns={"GDP": "GDP_yi"})
p = p.merge(dea, on=["city", "year"], how="left")
assert np.allclose(p["GDP"] / 1e4, p["GDP_yi"], rtol=1e-6), "GDP differs between the two compiled files"

p["Gov"] = p["FISC"] / p["GDP"]
p["Eco"] = p["GDP"] / p["AREA"] / 1e4
p["Ind"] = p["SEC"] / p["GDP"]
p["Ret"] = p["RET"] / p["GDP"]
# GDP net of transport value added (current prices, 10k yuan), for robustness of GDP-based ratios
p["GDPnt"] = p["GDP"] - p["Y_compiled"] * 1e4
p["Gov_nt"] = p["FISC"] / p["GDPnt"]
p["Eco_nt"] = p["GDPnt"] / p["AREA"] / 1e4
p["Ind_nt"] = p["SEC"] / p["GDPnt"]
p["Ret_nt"] = p["RET"] / p["GDPnt"]
tot = p.groupby("year")[["Y", "GDP_yi"]].transform("sum")
p["Agg"] = (p["Y"] / p["GDP_yi"]) / (tot["Y"] / tot["GDP_yi"])        # uses break-adjusted VA if BREAK_ADJUST
tot0 = p.groupby("year")[["Y_compiled", "GDP_yi"]].transform("sum")
p["Agg_check"] = (p["Y_compiled"] / p["GDP_yi"]) / (tot0["Y_compiled"] / tot0["GDP_yi"])   # compiled VA, for the audit

words = pd.read_excel(C.SRC_WORDS, sheet_name="精确词汇").rename(columns={"城市": "city", "年份": "year"})
words = words.dropna(subset=["year"]); words["year"] = words["year"].astype(int)
p = p.merge(words[["city", "year", "词频频率"]].rename(columns={"词频频率": "Env"}), on=["city", "year"], how="left")
miss = p[p["Env"].isna()][["city", "year"]]
p = p.sort_values(["city", "year"])
p["Env"] = p.groupby("city")["Env"].transform(lambda s: s.interpolate(limit_direction="both"))

cpmap = {"城市": "city", "年份": "year", "第三产业_交通运输仓储和邮政业（人）全市": "Lt",
         "城镇单位从业人员期末人数-全市(人)": "Lall", "第二产业占地区生产总值的比重-全市": "SECsh",
         "建成区面积（平方公里）市辖区": "BUA", "行政区域土地面积（平方公里）全市": "LAND"}
cp = pd.read_excel(C.SRC_CITYPANEL, usecols=list(cpmap)).rename(columns=cpmap)
cp["year"] = pd.to_numeric(cp["year"], errors="coerce"); cp = cp.dropna(subset=["year"]); cp["year"] = cp["year"].astype(int)
for c in ["Lt", "Lall", "SECsh", "BUA", "LAND"]:
    cp[c] = pd.to_numeric(cp[c], errors="coerce")
p = p.merge(cp, on=["city", "year"], how="left")
# cross-check the secondary-industry share against the city statistical panel
ok = p["SEC"].notna() & p["SECsh"].notna()
assert np.allclose(p.loc[ok, "Ind"], p.loc[ok, "SECsh"] / 100, atol=5e-4), "secondary share disagrees with city panel"
# secondary-industry VA is missing for 2017 in both sources; interpolate linearly within city
ind_missing = p.loc[p["Ind"].isna(), ["city", "year"]]
p = p.sort_values(["city", "year"])
p["Ind"] = p.groupby("city")["Ind"].transform(lambda s: s.interpolate(limit_direction="both"))
p["Ind_nt"] = p.groupby("city")["Ind_nt"].transform(lambda s: s.interpolate(limit_direction="both"))
p["BU"] = p["BUA"] / p["LAND"]
bu_missing = p.loc[p["BU"].isna(), ["city", "year"]]
p = p.sort_values(["city", "year"])
p["BU"] = p.groupby("city")["BU"].transform(lambda s: np.exp(np.log(s).interpolate(limit_direction="both")))
tl = p.groupby("year")[["Lt", "Lall"]].transform("sum", min_count=26)
p["AggL"] = (p["Lt"] / p["Lall"]) / (tl["Lt"] / tl["Lall"])

eff = pd.read_csv(C.DATA / "efficiency.csv")
p = p.merge(eff, on=["city", "year"], how="left")
codes = pd.read_csv(C.DATA / "cities.csv")
p = p.merge(codes, on="city", how="left")
p = p[p["year"].isin(C.YEARS_REG)].sort_values(["year", "code"]).reset_index(drop=True)
assert len(p) == 26 * len(C.YEARS_REG)
keep = ["code", "city", "year"] + [c for c in eff.columns if c not in ("city", "year", "GMI", "EC", "BPC")] + ["GMI", "EC", "BPC", "Agg", "Gov", "Eco", "Ind", "Ret", "Env", "AggL", "BU", "Gov_nt", "Eco_nt", "Ind_nt", "Ret_nt"]
p[keep].to_csv(C.DATA / "panel.csv", index=False, encoding="utf-8-sig")

assert p["Ind"].notna().all(), "Ind still missing"
aud = [["Env", r.city, r.year, "missing in source", "linear interpolation within city"] for r in miss.itertuples()]
aud += [["Ind", r.city, r.year, "secondary VA missing in all sources", "linear interpolation within city"]
        for r in ind_missing.itertuples()]
aud += [["BU", r.city, r.year, "built-up area missing in source", "log-linear interpolation within city"]
        for r in bu_missing.itertuples()]
diff = p[(p["Agg_check"] - p["Agg_compiled"]).abs() > 1e-3]
aud += [["Agg", r.city, r.year, f"compiled {r.Agg_compiled:.4f}", f"formula on compiled VA gives {r.Agg_check:.4f}"]
        for r in diff.itertuples()]
# the compiled regression sheet's Env column versus the word-frequency source
cs = pd.read_excel(C.SRC_PANEL, sheet_name="计算数据").rename(columns={"市名": "city", "时间": "year", "环保词频": "Env_compiled"})
ce = p.merge(cs[["city", "year", "Env_compiled"]], on=["city", "year"])
src_ok = ~ce.set_index(["city", "year"]).index.isin(list(zip(miss.city, miss.year)))
n_same = int(np.isclose(ce.loc[src_ok, "Env"], ce.loc[src_ok, "Env_compiled"], rtol=1e-4).sum())
aud.append(["Env", "all", "all", f"compiled sheet equals the city's own source value in {n_same}/{int(src_ok.sum())} obs",
            "Env taken from the source file (词频频率)"])
pd.DataFrame(aud, columns=["variable", "city", "year", "note", "action"]).to_csv(
    C.DATA / "audit_panel.csv", index=False, encoding="utf-8-sig")
print(f"[04] panel: {len(p)} obs; Env interpolated {len(miss)}; Agg differs from compiled in {len(diff)} obs")
p[keep].to_stata(C.DATA / "panel.dta", write_index=False, version=118)   # for stata/crosscheck.do
