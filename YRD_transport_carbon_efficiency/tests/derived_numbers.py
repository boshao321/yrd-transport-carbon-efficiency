"""Statistics quoted in the text that are derived from the GSA runs and the SLX LM tests.
Output: output/derived_numbers.csv (name, value)"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
import config as C
from src import spatial as S
r = pd.read_csv(C.DATA / "gsa_runs.csv")
rec = []
sig = lambda x, k: float(((x[k] > 0) & (x[k + "_p"] < 0.05)).mean())
os_ = r[(r.link == "output") & (r.splice == "yes")]
base = os_.query("w == 0.5 and energy == 'co2' and capital == 'flow' and shared == 'both' and rts == 'crs' and `pass` == 'no'").iloc[0]
rec += [("out_spliced_n", len(os_)), ("out_spliced_direct_sig", sig(os_, "BU_direct")), ("out_spliced_total_sig", sig(os_, "BU_total")),
        ("out_spliced_TCEE_growth_below_baseline", float((os_.TCEE_growth < base.TCEE_growth).mean())),
        ("out_spliced_TSE_growth_below_baseline", float((os_.TSE_growth < base.TSE_growth).mean())),
        ("spliced_direct_sig", sig(r[r.splice == "yes"], "BU_direct")), ("spliced_total_sig", sig(r[r.splice == "yes"], "BU_total"))]
for en in ["co2", "va", "none"]:
    rec.append((f"out_spliced_direct_sig_energy_{en}", sig(os_[os_.energy == en], "BU_direct")))
sv = r[(r.shared == "service") & (r.link == "output")]
rec.append(("service_only_output_links_share_TSE_lower_majority", float((sv.share_TSE_below_TVE > 0.5).mean())))
rec.append(("both_stages_share_TSE_lower_majority", float((r[r.shared == "both"].share_TSE_below_TVE > 0.5).mean())))
o = r[r.link == "output"]
rec += [("output_links_excess_min", o.excess_CO2_2019.min()), ("output_links_excess_max", o.excess_CO2_2019.max()),
        ("output_links_excess_median", o.excess_CO2_2019.median())]
# denominator of the robust LM tests on the SLX residuals of ln TCEE
p = pd.read_csv(C.DATA / "panel.csv").sort_values(["year", "code"]).reset_index(drop=True)
W = pd.read_csv(C.DATA / "W_contiguity.csv", index_col=0).to_numpy(float); N = 26; T = p.year.nunique()
y = np.log(p.TCEE.to_numpy(float)); X = np.log(p[list(C.COVARIATES)].to_numpy(float))
Z = np.column_stack([X, S.lag(W, X, T)])
yt, Zt = S.within(y, N, T, "two"), S.within(Z, N, T, "two")
b = np.linalg.lstsq(Zt, yt, rcond=None)[0]; e = yt - Zt @ b; s2 = e @ e / (N * T)
TW = np.trace(W @ W + W.T @ W)
WXb = S.within(S.lag(W, Zt @ b, T), N, T, "two"); M = WXb - Zt @ np.linalg.lstsq(Zt, WXb, rcond=None)[0]
J = (WXb @ M + T * TW * s2) / s2
rec += [("slx_J", J), ("slx_J_minus_TTW", J - T * TW), ("slx_J_minus_TTW_share", (J - T * TW) / J)]
out = pd.DataFrame(rec, columns=["name", "value"]); out.to_csv(C.OUT / "derived_numbers.csv", index=False)
print(out.to_string(index=False))
