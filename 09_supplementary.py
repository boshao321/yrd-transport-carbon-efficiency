"""Step 9. Supplementary Data S1 for the journal: city-year network SBM variables before and after
correction, the list of corrections, efficiency scores, and explanatory variables.
Output: output/Supplementary_Data_S1.xlsx
"""
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter
import config as C

EN = {"上海市": "Shanghai", "南京市": "Nanjing", "无锡市": "Wuxi", "常州市": "Changzhou", "苏州市": "Suzhou",
      "南通市": "Nantong", "盐城市": "Yancheng", "扬州市": "Yangzhou", "镇江市": "Zhenjiang", "泰州市": "Taizhou (Jiangsu)",
      "杭州市": "Hangzhou", "宁波市": "Ningbo", "嘉兴市": "Jiaxing", "湖州市": "Huzhou", "绍兴市": "Shaoxing",
      "金华市": "Jinhua", "舟山市": "Zhoushan", "台州市": "Taizhou (Zhejiang)", "合肥市": "Hefei", "芜湖市": "Wuhu",
      "马鞍山市": "Ma'anshan", "铜陵市": "Tongling", "安庆市": "Anqing", "滁州市": "Chuzhou", "池州市": "Chizhou",
      "宣城市": "Xuancheng"}
PROV = {310000: "Shanghai", 32: "Jiangsu", 33: "Zhejiang", 34: "Anhui"}
# variable, label with unit, divisor to the unit, deflated to 2009 prices
VARS = [("L", "Transport employment (10^4 persons)", 1, False),
        ("K", "Fixed asset investment (10^8 yuan, 2009 prices)", 1, True),
        ("H", "Highway length (km)", 1, False),
        ("E", "Transport energy use (10^4 t sce)", 100, False),
        ("C", "Transport CO2 emissions (10^4 t)", 1e4, False),
        ("Z1", "Freight turnover (10^8 t km)", 1e4, False),
        ("Z2", "Postal business volume (10^8 yuan, 2009 prices)", 1e4, True),
        ("Z3", "Freight volume (10^4 t)", 1, False),
        ("Y", "Transport value added (10^8 yuan, 2009 prices)", 1, True),
        ("P", "Road passenger volume (10^4 persons, sensitivity analysis)", 1, False)]

d = pd.read_csv(C.DATA / "dea_inputs.csv").sort_values(["city", "year"]).reset_index(drop=True)
cities = pd.read_csv(C.DATA / "cities.csv")
code = dict(zip(cities.city, cities.code))
base = pd.DataFrame({"City": d.city.map(EN), "City (Chinese)": d.city,
                     "Province": d.city.map(lambda c: PROV.get(code[c], PROV.get(code[c] // 10000))),
                     "Year": d.year})
inp = base.copy()
for v, label, div, defl in VARS:
    if v == "C":
        before = d["C"]
    elif v == "P":
        before = d["P_alt"]
    else:
        before = d[v + "_compiled"] / (d["deflator_2009eq1"] if defl else 1)
    inp[f"{label}, before correction"] = before / div
    inp[f"{label}, after correction"] = d[v] / div
inp["Energy allocated by value added share (10^4 t sce), after correction"] = d["E_va"] / 100

au = pd.read_csv(C.DATA / "audit_dea.csv")
au = au[au["action"].astype(str) != "outside sample"].copy()
au["city"] = au["city"].map(lambda c: EN.get(c, c))
au["action"] = au["action"].astype(str).str.replace("replaced by source value (D097 运输_市)",
                                                    "replaced by EDGAR v8.0 transport emissions summed within the city boundary", regex=False)
au.columns = ["Variable", "City", "Year", "Compiled value or rule", "Corrected value or source", "Action"]

eff = pd.read_csv(C.DATA / "efficiency.csv").sort_values(["city", "year"])
bnd = pd.read_csv(C.OUT / "co2_slack_bounds.csv").sort_values(["city", "year"])
ef = base.copy()
for c, lab in [("TCEE", "TCEE (overall efficiency)"), ("TSE", "TSE (service stage efficiency)"),
               ("TVE", "TVE (value stage efficiency)"), ("TCEE_super", "Super efficiency (ranking of frontier units)")]:
    ef[lab] = eff[c].to_numpy()
ef["Excess CO2 (10^4 t)"] = eff["CO2_slack"].to_numpy() / 1e4
ef["Excess CO2, minimum over optimal solutions (10^4 t)"] = bnd["slack_min"].to_numpy() / 1e4
ef["Excess CO2, maximum over optimal solutions (10^4 t)"] = bnd["slack_max"].to_numpy() / 1e4

p = pd.read_csv(C.DATA / "panel.csv").sort_values(["city", "year"])
cov = base.copy()
for c, lab in [("BU", "Built-up land share (built-up area of urban districts / administrative land area)"),
               ("Gov", "Government intervention (public budget expenditure / GDP)"),
               ("Ind", "Industrialization (secondary industry value added / GDP)"),
               ("Ret", "Trade development (wholesale and retail sales / GDP)"),
               ("Env", "Environmental attention (environmental word share of the government work report)"),
               ("Eco", "Economic density (GDP per km2 of land, 10^8 yuan)"),
               ("Gov_nt", "Government intervention, GDP net of transport value added"),
               ("Ind_nt", "Industrialization, GDP net of transport value added"),
               ("Ret_nt", "Trade development, GDP net of transport value added")]:
    cov[lab] = p[c].to_numpy()

readme = pd.DataFrame({"Supplementary Data S1": [
    "Land Use and Transport Carbon Efficiency in the Yangtze River Delta: A Network DEA and Spatial Analysis",
    "",
    "Sheet DEA_inputs: city year values of the network SBM variables before and after correction, 26 cities, 2009 to 2019.",
    "Before correction: values as compiled from the statistical yearbooks after verification against the source files, "
    "converted to 2009 prices where indicated. After correction: values used in the analysis, after interpolation of isolated "
    "recording errors and ratio splicing of statistical breaks (Section 3.7 and Supplementary Table S12).",
    "CO2 emissions are EDGAR v8.0 transport sector emissions summed within city boundaries; they are not corrected.",
    "Road passenger volume is used only in the sensitivity analysis; its 'before' series is the value before splicing.",
    "Sheet Corrections: every corrected observation and the rule applied.",
    "Sheet Efficiency: regular global frontier network SBM scores and excess CO2 with its bounds over all optimal solutions.",
    "Sheet Covariates: explanatory variables of the spatial models (levels; the models use logarithms).",
    "Sheets W_contiguity, W_inverse_distance, W_four_nearest and W_Zhoushan_road_only: row standardized spatial weight matrices.",
    "Sheet GSA_runs: the eight assumptions and the outputs of each of the 1296 specifications of the global sensitivity analysis, "
    "including the p values of the effects of ln BU. Sheet GSA_Sobol: first order (S1) and total (ST) Sobol indices.",
    "Sheet Run_settings: software versions, solver settings and the command that reproduces the analysis.",
    "Monetary values are deflated with the World Bank GDP deflator for China (2009 = 1).",
    "The Python code that reproduces the analysis accompanies this file; run_from_processed.py reproduces the results from the processed data."]})

# spatial weight matrices (row standardized, as used in the models) and the GSA outputs
names = [EN[c] for c in pd.read_csv(C.DATA / "cities.csv")["city"]]
Wsheets = {}
for f, sh in [("W_contiguity", "W_contiguity"), ("W_invdist", "W_inverse_distance"),
              ("W_knn4", "W_four_nearest"), ("W_zhoushan", "W_Zhoushan_road_only")]:
    w_ = pd.read_csv(C.DATA / f"{f}.csv", index_col=0)
    w_.index = names; w_.columns = names
    Wsheets[sh] = w_
gsa = pd.read_csv(C.DATA / "gsa_runs.csv")
gsa.insert(0, "specification", range(1, len(gsa) + 1))
gsa = gsa.rename(columns={"w": "service_stage_weight", "link": "link_treatment", "energy": "energy_input",
                          "capital": "capital_input", "shared": "labor_capital_allocation", "rts": "returns_to_scale",
                          "splice": "breaks_spliced", "pass": "road_passenger_output"})
sob = pd.read_csv(C.OUT / "gsa_sobol.csv")

import platform, numpy, scipy
run = pd.DataFrame({"Item": [
    "Software", "Python", "NumPy", "SciPy (linear programs solved with HiGHS through scipy.optimize.linprog)", "pandas",
    "Linear programs", "Scaling", "CO2 slack bounds", "Spatial models", "Effects", "Global sensitivity analysis",
    "Run", "Code"],
    "Setting": [
    "Python scripts in the replication folder; no commercial software is required",
    platform.python_version(), numpy.__version__, scipy.__version__, pd.__version__,
    "method highs (dual simplex with presolve, interior point and dual simplex without presolve as fallbacks); "
    "primal and dual feasibility tolerances 1e-7 (HiGHS defaults); every program returned status 0",
    "each variable divided by its value for the evaluated DMU, so all LP coefficients are of order one",
    "near optimal set: feasible solutions whose objective is at most the optimum times (1 + 1e-9); minimum and maximum of the slack over that set",
    "SDM with city and year fixed effects, maximum likelihood after removing city and year means; "
    "SLX by least squares after the same transformation",
    "2000 draws from the asymptotic distribution of the estimates, random seed 20261106; 95% intervals are the 2.5th and 97.5th percentiles",
    "full factorial design of 1296 specifications; Sobol indices computed exactly from the design (sheets GSA_runs and GSA_Sobol)",
    "python run_all.py runs every step from the raw files to the tables (about 25 minutes on two cores)",
    "python run_from_processed.py reproduces the results from the processed data in this file"]})

out = C.OUT / "Supplementary_Data_S1.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    inp.to_excel(xw, sheet_name="DEA_inputs", index=False)
    au.to_excel(xw, sheet_name="Corrections", index=False)
    ef.to_excel(xw, sheet_name="Efficiency", index=False)
    cov.to_excel(xw, sheet_name="Covariates", index=False)
    for sh, w_ in Wsheets.items():
        w_.to_excel(xw, sheet_name=sh)
    gsa.to_excel(xw, sheet_name="GSA_runs", index=False)
    sob.to_excel(xw, sheet_name="GSA_Sobol", index=False)
    run.to_excel(xw, sheet_name="Run_settings", index=False)

wb = load_workbook(out)
for ws in wb.worksheets:
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name="Arial", size=10, bold=(c.row == 1))
            if c.row == 1:
                c.alignment = Alignment(wrap_text=True, vertical="top")
            elif isinstance(c.value, float):
                c.number_format = ("0.0000" if (ws.title in ("Efficiency", "Covariates") and c.column > 4)
                                   or ws.title.startswith(("W_", "GSA")) else "#,##0.00")
    if ws.title == "README" or ws.title == "Run_settings":
        ws.column_dimensions["A"].width = 140 if ws.title == "README" else 40
        if ws.title == "Run_settings":
            ws.column_dimensions["B"].width = 120
        for row in ws.iter_rows(min_row=2):
            row[0].alignment = Alignment(wrap_text=True)
        continue
    ws.freeze_panes = "B2" if ws.title.startswith("W_") else "A2" if ws.title.startswith(("Corrections", "GSA")) else "E2"
    for j in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(j)].width = 18 if j > 4 or ws.title == "Corrections" else 14
    ws.row_dimensions[1].height = 75
wb.save(out)
print(f"[09] supplementary data: {out.name} ({len(inp)} city years, {len(au)} corrections)")
