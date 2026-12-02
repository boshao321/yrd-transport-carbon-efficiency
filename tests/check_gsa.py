"""Independent check of the global sensitivity analysis from the 1296 rows of data/gsa_runs.csv:
complete balanced design, no failed or non-finite specification, and the Sobol indices recomputed
with both forms of the total index, S_Ti = E[Var(Y|X~i)]/Var(Y) = 1 - Var(E[Y|X~i])/Var(Y)."""
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, ".")
import config as C
runs = pd.read_csv(C.DATA / "gsa_runs.csv"); sob = pd.read_csv(C.OUT / "gsa_sobol.csv")
fac = ["w", "link", "energy", "capital", "shared", "rts", "splice", "pass"]
outs = ["TCEE_growth", "TSE_growth", "share_TSE_below_TVE", "excess_CO2_2019", "BU_direct", "BU_total"]
ok = len(runs) == 1296 and not runs.duplicated(fac).any() and "failed_lp" not in runs
ok &= all(runs[f].value_counts().nunique() == 1 for f in fac)            # every level equally often
ok &= bool(np.isfinite(runs[outs + ["BU_direct_p", "BU_total_p"]].to_numpy()).all())
LAB = dict(zip(fac, ["Stage weights", "Link treatment", "Energy input", "Capital input", "Shared input allocation",
                     "Returns to scale", "Break splicing", "Passenger output"]))
dev = 0.0
for y in outs:
    V = runs[y].var(ddof=0)
    for f in fac:
        rest = [g for g in fac if g != f]
        s1 = runs.groupby(f)[y].mean().var(ddof=0) / V
        st_a = runs.groupby(rest)[y].var(ddof=0).mean() / V
        st_b = 1 - runs.groupby(rest)[y].mean().var(ddof=0) / V
        r = sob[(sob.output == y) & (sob.factor == LAB[f])].iloc[0]
        dev = max(dev, abs(s1 - r.S1), abs(st_a - r.ST), abs(st_b - r.ST))
        ok &= -1e-12 <= s1 <= st_a + 1e-12 <= 1 + 1e-12
    ok &= sob[sob.output == y].S1.sum() <= 1 + 1e-9
print(f"[gsa] {len(runs)} specifications, balanced, all finite; max deviation of recomputed indices {dev:.1e}; "
      f"0 <= S_i <= S_Ti <= 1 for all factors: {'passed' if ok else 'FAILED'}")
sys.exit(0 if ok and dev < 1e-10 else 1)
