"""Step 8. Variance-based global sensitivity analysis of the modeling assumptions.

Eight assumptions are treated as factors with uniformly distributed discrete levels:
  w      stage weight of the service stage   0.4, 0.5, 0.6
  link   link treatment                      output, fixed, free
  energy energy input                        CO2 share allocation, VA share allocation, none
  capital capital input                      investment flow, flow scaled by VA share, PIM stock
  shared labor and capital                   both stages, service stage only
  rts    returns to scale                    constant, variable
  splice break treatment                     ratio spliced, unspliced
  pass   road passenger volume as output     no, yes
The full factorial design (3^4 x 2^4 = 1296 specifications) is evaluated, so the first-order
and total Sobol indices (Sobol, 2001; Saltelli et al., 2008) are computed exactly from the grid
rather than estimated by Monte Carlo sampling:
  S_i  = Var(E[Y | X_i]) / Var(Y),   S_Ti = E[Var(Y | X_~i)] / Var(Y).
Outputs (Y): growth of mean TCEE and of mean TSE from 2009 to 2019, the share of city years in
which TSE < TVE, the 2019 excess CO2 share, and the direct and total SDM effects of ln BU on
ln TCEE (baseline covariates, contiguity W, point estimates).
The 1296 network SBM runs take about 15 minutes on two cores and are cached in
data/gsa_runs.csv; delete that file (or pass --force) to recompute.
Outputs: data/gsa_runs.csv, output/gsa_sobol.csv
"""
import itertools, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
import config as C
from src.dea import evaluate
from src import spatial as S

LEVELS = {
    "w": [0.4, 0.5, 0.6],
    "link": ["output", "fixed", "free"],
    "energy": ["co2", "va", "none"],
    "capital": ["flow", "va", "stock"],
    "shared": ["both", "service"],
    "rts": ["crs", "vrs"],
    "splice": ["yes", "no"],
    "pass": ["no", "yes"],
}
LABEL = {"w": "Stage weights", "link": "Link treatment", "energy": "Energy input", "capital": "Capital input",
         "shared": "Shared input allocation", "rts": "Returns to scale", "splice": "Break splicing",
         "pass": "Passenger output"}
DELTA = 0.096
TIE = 1e-6        # stage scores closer than this are ties (both stages on the frontier); ties are not counted as TSE < TVE


def pim(df, col):
    out = pd.Series(index=df.index, dtype=float)
    for _, gk in df.sort_values(["city", "year"]).groupby("city", sort=False):
        I = gk[col].to_numpy(float)
        g_ = np.exp(np.mean(np.diff(np.log(I[:6])))) - 1
        k_ = [I[0] / max(g_ + DELTA, 0.05)]
        for it_ in I[1:]:
            k_.append((1 - DELTA) * k_[-1] + it_)
        out.loc[gk.index] = k_
    return out


def inputs():
    d = pd.read_csv(C.DATA / "dea_inputs.csv").sort_values(["year", "city"]).reset_index(drop=True)
    d["K_alloc_alt"] = d["K_alt"] * d["K_alloc"] / d["K"]
    d["K_stock_alt"] = pim(d, "K_alt")
    return d


def one(args):
    spec, d = args
    x = d.copy()
    sfx = "" if spec["splice"] == "yes" else "_alt"
    for v in ["L", "H", "Z1", "Z2", "Z3", "Y", "P"]:
        x[v] = d[v + sfx]
    x["K"] = d[{"flow": "K", "va": "K_alloc", "stock": "K_stock"}[spec["capital"]] + sfx]
    x["E"] = d[("E" if spec["energy"] != "va" else "E_va") + sfx]
    in1 = ["L", "K", "H"] + (["E"] if spec["energy"] != "none" else [])
    links = ["Z1", "Z2", "Z3"] + (["P"] if spec["pass"] == "yes" else [])
    in2 = ["L", "K"] if spec["shared"] == "both" else []
    r = evaluate(x, "global", (spec["w"], 1 - spec["w"]), spec["link"], spec=dict(in1=in1, links=links, in2=in2),
                 rts=spec["rts"])
    return r


def main(force=False):
    t0 = time.time()
    cache = C.DATA / "gsa_runs.csv"
    grid = [dict(zip(LEVELS, v)) for v in itertools.product(*LEVELS.values())]
    raw = C.DATA / "gsa_scores.npz"
    if cache.exists() and not force:
        runs = pd.read_csv(cache)
    else:
        d = inputs()
        if raw.exists() and not force:
            res = list(np.load(raw)["scores"])
            bad = [k for k, r in enumerate(res) if np.isnan(r).any()]
            if bad:                                  # recompute specifications with a failed LP
                for k in bad:
                    res[k] = one((grid[k], d))
                np.savez_compressed(raw, scores=np.array(res))
        else:
            with Pool() as pool:
                res = pool.map(one, [(g, d) for g in grid], chunksize=4)
            np.savez_compressed(raw, scores=np.array(res))
        keys = d[["year", "city", "C"]]
        rows = []
        p = pd.read_csv(C.DATA / "panel.csv").sort_values(["year", "code"]).reset_index(drop=True)
        W = pd.read_csv(C.DATA / "W_contiguity.csv", index_col=0).to_numpy(float)
        Xp = np.log(p[list(C.COVARIATES)].to_numpy(float)); T = p["year"].nunique()
        jbu = list(C.COVARIATES).index("BU")
        n = len(C.COVARIATES)
        for g, r in zip(grid, res):
            if np.isnan(r).any():                 # an LP failed: record the specification without outputs
                rows.append({**g, "failed_lp": int(np.isnan(r[:, 0]).sum())}); continue
            e = keys.assign(TCEE=r[:, 0], TSE=r[:, 1], TVE=r[:, 2], slack=r[:, 3])
            m = e.groupby("year")[["TCEE", "TSE"]].mean()
            y19 = e[e.year == 2019]
            y = np.log(p[["year", "city"]].merge(e, on=["year", "city"], how="left")["TCEE"].to_numpy(float))
            fit = S.fit_lag(y, Xp, W, 26, T, True, "two", list(C.COVARIATES))
            th = fit["coef"]; c0 = 1 if fit["const"] else 0
            b_, t_, rho = th[c0 + jbu], th[c0 + n + jbu], th[len(th) - 2]
            Si = np.linalg.inv(np.eye(26) - rho * W) @ (b_ * np.eye(26) + t_ * W)
            pt = np.zeros((n, 3)); pt[jbu] = [np.trace(Si) / 26, Si.sum() / 26 - np.trace(Si) / 26, Si.sum() / 26]
            pt_s, se_s = S.effects(fit, W, C.N_SIM, C.SEED)      # simulated standard errors (as in Table 9)
            assert np.allclose(pt_s[jbu], pt[jbu])
            pz = 2 * (1 - stats.norm.cdf(np.abs(pt_s[jbu] / se_s[jbu])))
            rows.append({**g,
                         "TCEE_growth": m.TCEE.loc[2019] / m.TCEE.loc[2009],
                         "TSE_growth": m.TSE.loc[2019] / m.TSE.loc[2009],
                         "share_TSE_below_TVE": float((e.TVE - e.TSE > TIE).mean()),
                         "excess_CO2_2019": y19.slack.sum() / y19.C.sum(),
                         "share_TSE_equal_TVE": float((np.abs(e.TSE - e.TVE) <= TIE).mean()),
                         "BU_direct": pt[jbu, 0], "BU_total": pt[jbu, 2],
                         "BU_direct_p": pz[0], "BU_total_p": pz[2], "rho": rho,
                         "rho_p": 2 * (1 - stats.norm.cdf(abs(rho / fit["se"][len(th) - 2])))})
        runs = pd.DataFrame(rows)
        runs.to_csv(cache, index=False)
    outs = ["TCEE_growth", "TSE_growth", "share_TSE_below_TVE", "excess_CO2_2019", "BU_direct", "BU_total"]
    if "failed_lp" in runs:
        print(f"[08] {int(runs['failed_lp'].notna().sum())} specifications with a failed LP are excluded")
        runs = runs[runs["failed_lp"].isna()] if runs["failed_lp"].notna().any() else runs
    fac = list(LEVELS)
    rec = []
    for yv in outs:
        V = runs[yv].var(ddof=0)
        for f in fac:
            s1 = runs.groupby(f)[yv].mean().var(ddof=0) / V
            rest = [g for g in fac if g != f]
            st = runs.groupby(rest)[yv].var(ddof=0).mean() / V
            rec.append([yv, LABEL[f], s1, st])
    sob = pd.DataFrame(rec, columns=["output", "factor", "S1", "ST"])
    summ = runs[outs].describe(percentiles=[0.05, 0.5, 0.95]).T
    summ["baseline"] = runs.query("w == 0.5 and link == 'output' and energy == 'co2' and capital == 'flow' "
                                  "and shared == 'both' and rts == 'crs' and splice == 'yes' and `pass` == 'no'")[outs].iloc[0]
    summ["share_positive"] = (runs[outs] > 0).mean()
    summ["share_above_one"] = (runs[outs] > 1).mean()
    summ["share_above_half"] = (runs[outs] > 0.5).mean()
    for k in ["BU_direct", "BU_total"]:            # significance robustness (two sided, simulated SEs)
        summ.loc[k, "share_p_below_0.05"] = (runs[k + "_p"] < 0.05).mean()
        summ.loc[k, "share_p_below_0.10"] = (runs[k + "_p"] < 0.10).mean()
        summ.loc[k, "share_positive_and_p_below_0.05"] = ((runs[k] > 0) & (runs[k + "_p"] < 0.05)).mean()
    # failure accounting: every specification must have finite outputs
    assert np.isfinite(runs[outs].to_numpy()).all(), "non-finite GSA output"
    sob.to_csv(C.OUT / "gsa_sobol.csv", index=False)
    summ.to_csv(C.OUT / "gsa_summary.csv")
    print(f"[08] GSA: {len(runs)} specifications in {time.time() - t0:.0f}s")
    return runs, sob, summ


if __name__ == "__main__":
    main(force="--force" in sys.argv)
