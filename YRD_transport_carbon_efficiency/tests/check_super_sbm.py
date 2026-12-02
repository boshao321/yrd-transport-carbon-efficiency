"""Validation of the super efficiency network SBM (Eq. 4) for the frontier city years.
For every DMU with regular score 1 the scaled LP is solved again and the script reports the solver
status, the Charnes-Cooper scale t, the denominator D = 1/t, the CO2 slack relative to emissions,
and the recomputed ratio. It checks that D > 0, delta >= 1, and that delta equals the reported
TCEE_super. Output: output/super_sbm_check.csv
"""
import sys, numpy as np, pandas as pd
from scipy.optimize import linprog
sys.path.insert(0, ".")
import config as C
from src.dea import _build

d = pd.read_csv(C.DATA / "dea_inputs.csv").sort_values(["year", "city"]).reset_index(drop=True)
e = pd.read_csv(C.DATA / "efficiency.csv")
fr = e[e.TCEE >= 1 - 1e-9]
rows = []
for _, r in fr.iterrows():
    o = d[(d.city == r.city) & (d.year == r.year)].iloc[0]
    c, Aub, bub, Aeq, beq, bnd, P = _build(d, o, (0.5, 0.5), True, "output")
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bnd, method="highs")
    v = res.x; t = v[P["it"]]
    num = 0.5 * (1 + np.mean(v[P["s1"]] / t / P["x1"])) + 0.5 * (1 + np.mean(v[P["s2"]] / t / P["x2"]))
    D = 0.5 * (1 - (v[P["sb"]] / t / P["b"] + np.sum(v[P["sz"]] / t / P["z"])) / P["q1"]) + 0.5 * (1 - v[P["sy"]] / t / P["y"])
    viol = max(np.abs(Aeq @ v - beq).max(), (Aub @ v - bub).max())
    rows.append(dict(city=r.city, year=r.year, status=res.status, max_violation=viol, t=t, D=D, one_over_t=1 / t,
                     num=num, delta=num / D, delta_lp=res.fun, reported=r.TCEE_super,
                     sb_rel=v[P["sb"]] / t / P["b"], sy_rel=v[P["sy"]] / t / P["y"],
                     sz_rel_max=np.max(v[P["sz"]] / t / P["z"]), in1_rel_max=np.max(v[P["s1"]] / t / P["x1"])))
out = pd.DataFrame(rows).sort_values("delta", ascending=False)
out.to_csv(C.OUT / "super_sbm_check.csv", index=False)
ok = (out.status == 0).all() and (out.max_violation < 1e-7).all() and (out.D > 0).all() and (out.delta >= 1 - 1e-9).all() \
     and np.allclose(out.delta, out.reported, atol=1e-7) and np.allclose(out.D, out.one_over_t, atol=1e-7)
print(out.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
print("[super] all checks passed" if ok else "[super] CHECK FAILED"); sys.exit(0 if ok else 1)
