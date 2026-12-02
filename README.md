# Land Use and Transport Carbon Efficiency in the Yangtze River Delta: Data and Code

This repository contains the processed data and the Python code that reproduce the results of

> He, Z.; Shao, B.; Dong, S.; Chen, T.; Chen, S.; Ye, C. Land Use and Transport Carbon Efficiency in the Yangtze River Delta: A Network DEA and Spatial Analysis. Manuscript submitted to *Land* (land-4723551).

The study evaluates 26 cities of the Yangtze River Delta urban agglomeration from 2009 to 2019 (286 city years) with a two stage network slacks based measure (SBM) under a global frontier, a global Malmquist index, spatial distribution measures, spatial Durbin and SLX models, and a variance based global sensitivity analysis of eight modeling assumptions (1296 specifications).

## Quick start

```
pip install -r requirements.txt
python run_from_processed.py            # use the archived sensitivity results
python run_from_processed.py --force    # recompute all 1296 specifications
```

`run_from_processed.py` recalculates the efficiency scores and Malmquist index from `data/dea_inputs.csv`, estimates the spatial models and robustness checks using the archived regression panel, and generates the LaTeX tables and Supplementary Data S1. By default, it uses the archived 1296 sensitivity runs and recalculates their summary statistics and Sobol indices. The `--force` option reruns the full sensitivity design. The spatial and temporal summary tables in `output/tables_spatiotemporal.xlsx` (standard deviational ellipses, Dagum Gini coefficients, and Malmquist means) are recalculated from the stored city centroids in `data/city_centroids.csv`; the maps require the original boundary data. The script also runs the numerical checks listed below. Execution time and numerical precision can depend on the computing environment.

`run_all.py` runs the complete pipeline from the raw source files. These files are not redistributed (see Raw data sources), so `run_all.py` works only after they are placed in the folder specified in `config.py`.

## Contents

| Path | Content |
|---|---|
| `config.py` | Sample period, link treatment, energy allocation, stage weights, random seed, covariates, and paths |
| `src/dea.py` | Two stage network SBM, super efficiency SBM, CO2 slack bounds, global Malmquist index |
| `src/spatial.py` | Spatial lag (SDM) and SLX estimators with two way fixed effects, LM tests, direct, indirect, and total effects |
| `src/clean.py` | Detection and correction of isolated outliers, common breaks, and level shifts |
| `01_build_dea_data.py` | Builds the network SBM variables from the raw files (raw files required) |
| `02_efficiency.py` | Efficiency scores under the baseline and all alternative specifications |
| `03_weights.py` | Spatial weight matrices and city centroids from the city boundaries (boundary files required) |
| `04_build_panel.py` | Explanatory variables of the regression panel (raw files required) |
| `05_models.py` | Descriptive statistics, Moran's I, specification tests, SDM, SLX, effects, robustness checks |
| `06_figures.py` | Figures and spatiotemporal tables (standard deviational ellipse, Dagum Gini, Malmquist); the maps require the boundary files |
| `08_sensitivity.py` | Global sensitivity analysis and exact Sobol indices |
| `07_paper_tables.py` | LaTeX tables |
| `09_supplementary.py` | Supplementary Data S1 |
| `tests/` | Numerical checks (see below) and the audit of the capital input |
| `stata/crosscheck.do` | Stata cross check of the SDM estimates (optional) |
| `data/` | Processed data (see Data dictionary) |
| `output/` | Supplementary Data S1 and outputs of the steps that require raw files |

## Data dictionary

`output/Supplementary_Data_S1.xlsx` is the documented version of the data, with English city names, labeled units, and one sheet per data set (README, DEA_inputs, Corrections, Efficiency, Covariates, four weight matrices, GSA_runs, GSA_Sobol, Run_settings). The CSV files in `data/` are the inputs of the code.

| File | Content |
|---|---|
| `data/dea_inputs.csv` | Network SBM variables by city and year. `L` transport employment (10^4 persons), `K` fixed asset investment (10^8 yuan, 2009 prices), `H` highway length (km), `E` transport energy (10^2 t standard coal), `C` transport CO2 (t, EDGAR v8.0), `Z1` freight turnover (10^4 t km), `Z2` postal business volume (10^4 yuan, 2009 prices), `Z3` freight volume (10^4 t), `Y` transport value added (10^8 yuan, 2009 prices), `P` road passenger volume (10^4 persons). Suffix `_compiled` gives the values before correction at current prices, `_alt` the unspliced series, `E_va` the energy input allocated by the value added share, `K_alloc` investment scaled by the transport value added share, `K_stock` the perpetual inventory capital stock, `deflator_2009eq1` the GDP deflator. |
| `data/audit_dea.csv`, `data/audit_panel.csv` | Every corrected observation with the compiled value, the source or rule, and the action taken |
| `data/efficiency.csv` | `TCEE`, `TSE`, `TVE`, and `CO2_slack` under the baseline and each alternative (suffixes: `_super` super efficiency, `_cont` contemporaneous frontier, `_w46` and `_w64` stage weights, `_Kalloc` and `_Kstock` capital, `_alt` unspliced, `_fixed` and `_free` links, `_Ealt` and `_noE` energy, `_vrs` variable returns, `_LKs1` labor and capital in the service stage only, `_pass` road passenger output); `GMI`, `EC`, `BPC` global Malmquist index and components |
| `data/panel.csv` | Regression panel: efficiency scores and the explanatory variables `Gov`, `BU`, `Ind`, `Ret`, `Env` (levels; the models use logarithms), `Eco`, the specialization indices `Agg` and `AggL`, and the ratios net of transport value added (`_nt`) |
| `data/W_*.csv` | Row standardized spatial weight matrices (`_raw` before standardization): contiguity, inverse distance, four nearest neighbors, contiguity with Zhoushan linked by fixed road connections only |
| `data/cities.csv`, `data/city_centroids.csv`, `data/distance_km.csv` | City codes, polygon centroids (WGS 84 / UTM zone 50N, m), and centroid distances (km) |
| `data/gsa_runs.csv` | The eight assumptions and the outputs of each of the 1296 sensitivity specifications |

City names in the data are in Chinese. The English names are listed in `09_supplementary.py` and used in Supplementary Data S1.

## Numerical checks

| Script | Check |
|---|---|
| `tests/check_stage_uniqueness.py` | Stage efficiencies are unique over the optimal solutions of every program |
| `tests/check_co2_slack_uniqueness.py` | Smallest and largest CO2 slack, in original units, over the near optimal set (objective at most the optimum times 1 + 1e-9; Equation 4 of the paper); writes `output/co2_slack_bounds.csv` |
| `tests/check_super_sbm.py` | Super efficiency programs: solver status, constraint violations, positive denominator, scores of at least one |
| `tests/check_gsa.py` | Complete balanced design, finite outputs, and Sobol indices recomputed from the stored runs |
| `tests/k_2018_check.py` | Treatment of fixed asset investment in 2018 |
| `tests/validate_estimator.py` | City fixed effects SAR and SEM estimates compared with PySAL spreg |

## Software and solver settings

Python 3.13 with the package versions in `requirements.txt`. Linear programs are solved with HiGHS through `scipy.optimize.linprog` at the default primal and dual feasibility tolerances of 1e-7. Each variable is divided by its value for the evaluated unit before a program is solved. Effects use 2000 draws with random seed 20261106.

## Raw data sources

The processed data were constructed from the China City Statistical Yearbook and the provincial and municipal statistical yearbooks and bulletins (transport employment, fixed asset investment, highway length, freight and postal output, transport value added, land areas, and the components of the explanatory variables), from city energy consumption statistics, from the EDGAR v8.0 sectoral emission grids (Crippa et al.), from the environmental word frequencies of municipal government work reports, and from the World Bank GDP deflator for China (`external/`). The compiled yearbook files, third party databases, and city boundary files are not redistributed here because of their terms of use. The processing of each source is described in Section 3.7 of the paper and documented in `data/audit_dea.csv` and `data/audit_panel.csv`.

## License and use

The original code is distributed under the MIT License (`LICENSE`). For data and outputs, the authors apply [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) only to material for which they hold the necessary rights. Third party source material, including the boundary data, remains subject to its original terms. The license does not grant additional rights to redistribute restricted source data.

## Contact

Shijun Chen (csj@tongji.edu.cn) and Chong Ye (yechong@fzu.edu.cn)
