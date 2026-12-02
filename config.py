"""Paths and fixed settings. Every script reads from here, so a rerun is fully determined by
the raw files listed below plus this file."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "相关数据汇总"
RAWDB = RAW / "相关原始数据库"

SRC_DEA = RAW / "网络DEA原始数据集.xlsx"                    # compiled DEA inputs (sheet 计算数据集)
SRC_PANEL = RAW / "计量数据集.xlsx"                          # compiled covariate components (sheet 原始数据, 区位商测算)
SRC_CO2DIR = RAWDB / "D097分行业碳排放数据/D097分行业碳排放数据/Excel格式/年度Excel"   # one folder per sector
SRC_CO2 = SRC_CO2DIR / "运输" / "市_sum.xlsx"
# energy-related sectors of the inventory; transport energy = city energy x transport share of their CO2
CO2_ENERGY_SECTORS = ["运输", "电力行业", "工业燃烧", "燃烧能源", "建筑物能源"]
SRC_ENERGY = RAWDB / "各城市-能源消费数据（2000-2022年）.xlsx"
SRC_WORDS = RAWDB / "环保词频和-地级市.xlsx"
SRC_CITYPANEL = RAWDB / "中国城市统计面板数据2000-2021年(2).xlsx"
SRC_DEFLATOR = HERE / "external" / "wb_gdp_deflator_CHN.csv"   # World Bank NY.GDP.DEFL.ZS, see external/README_external.txt
SRC_SHP = RAWDB / "D097分行业碳排放数据/D097分行业碳排放数据/Shp格式/运输_市.shp"   # city polygons for the weight matrices
# Base map files used only to draw the maps (cities, provinces, boundary lines)
SRC_GS = RAWDB / "天地图行政区划_GS20264921"
SRC_MAP = SRC_GS / "中国_市_面_GS20264921.shp"
SRC_PROV = SRC_GS / "中国_省_面_GS20264921.shp"
SRC_LINES = SRC_GS / "中国_境界线_GS20264921.shp"
MAP_ENCODING = "gbk"

DATA = HERE / "data"
OUT = HERE / "output"

# Sample 2009-2019. 2008 transport VA is inconsistent with later years (see README). For 2020-2022
# the compiled transport employment of 25 of 26 cities is a linear extrapolation of 2018-2019 (the
# source panel ends in 2019), and freight turnover and postal volume are extrapolated for many
# cities in 2021-2022 (step 01 reports these checks). Extend the range once yearbook values for
# 2020-2022 are added to the compiled sheet.
YEARS_DEA = range(2009, 2020)
YEARS_REG = range(2009, 2020)
STAGE_WEIGHTS = (0.5, 0.5)          # weights of the service stage and value stage in the network SBM
# Treatment of the links (freight turnover, postal volume, freight volume) in the network SBM:
# "output" = desirable outputs of the service stage, which must reach at least the observed level
# (shortfall slacks enter the service stage score); "fixed" = held at observed values; "free".
LINK = "output"
# Transport energy: "co2" allocates city energy by the transport share of energy-related CO2 in
# the emission inventory; "va" allocates it by the transport share of GDP (compiled data).
ENERGY_ALLOC = "co2"
SEED = 20261106                     # seed for simulated effect standard errors
N_SIM = 2000                        # draws for direct/indirect/total effects
# Zhoushan is an island city with no land border; the baseline matrix includes the following links
ZHOUSHAN_LINKS = ["上海市", "嘉兴市", "宁波市"]
# Explanatory variables of the main model. Agg (location quotient of transport VA) is excluded:
# its numerator is the value-stage output, so it is mechanically related to the efficiency score.
# It is reported as a diagnostic in table A3 and robustness column (19). BU (built-up land share)
# is the land variable; Eco (GDP per land area) enters robustness column (18).
COVARIATES = ["Gov", "BU", "Ind", "Ret", "Env"]
# Ratio-splice persistent level breaks (statistical revisions, coverage changes) in the
# DEA variables that have no independent source. False keeps the compiled levels.
BREAK_ADJUST = True
