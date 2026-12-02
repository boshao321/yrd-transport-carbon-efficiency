"""Step 2. Efficiency scores.

Main measure: global-frontier network SBM (all 2009-2019 DMUs pooled), so levels are
comparable across years and can enter a panel regression. Links are treated as set in
config.LINK. All scores are regular network SBM scores bounded by one; TCEE_super ranks the
frontier units with super efficiency. CO2_slack is the excess CO2 at the optimal solution.
  TCEE = overall transport carbon emission efficiency
  TSE  = service-stage efficiency, TVE = value-stage efficiency
Also produced: contemporaneous-frontier scores, stage-weight variants (0.4/0.6, 0.6/0.4),
a variant with capital allocated by VA share, a variant with the other treatment of
level breaks (TCEE_alt; unadjusted if config.BREAK_ADJUST is True), the two other link
treatments (TCEE_fixed, TCEE_free, with stage scores), the other energy allocation (TCEE_Ealt),
and the global Malmquist index
GMI_t = TCEE_t / TCEE_{t-1} with EC (contemporaneous) and BPC = GMI/EC.
Output: data/efficiency.csv
"""
import time
import numpy as np, pandas as pd
import config as C
from src.dea import evaluate

t0 = time.time()
d = pd.read_csv(C.DATA / "dea_inputs.csv")
d = d.sort_values(["year", "city"]).reset_index(drop=True)
out = d[["year", "city"]].copy()

LK, SW = C.LINK, C.STAGE_WEIGHTS
# main scores: regular network SBM (bounded by one) against the global frontier
r = evaluate(d, "global", SW, LK)
out["TCEE"], out["TSE"], out["TVE"], out["CO2_slack"] = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
# super efficiency, used only to rank frontier units
out["TCEE_super"] = evaluate(d, "global", SW, LK, super_eff=True)[:, 0]
r = evaluate(d, "contemporaneous", SW, LK)
out["TCEE_cont"], out["TSE_cont"], out["TVE_cont"] = r[:, 0], r[:, 1], r[:, 2]
for tag, w in [("w46", (0.4, 0.6)), ("w64", (0.6, 0.4))]:
    out[f"TCEE_{tag}"] = evaluate(d, "global", w, LK)[:, 0]
for tag, kv in [("Kalloc", "K_alloc"), ("Kstock", "K_stock")]:
    dk = d.copy(); dk["K"] = dk[kv]
    r = evaluate(dk, "global", SW, LK)
    out[f"TCEE_{tag}"], out[f"TSE_{tag}"], out[f"TVE_{tag}"] = r[:, 0], r[:, 1], r[:, 2]
ds = d.copy()
for v in ["L", "K", "H", "E", "Z1", "Z2", "Z3", "Y"]:
    ds[v] = ds[v + "_alt"]
r = evaluate(ds, "global", SW, LK)
out["TCEE_alt"], out["TSE_alt"], out["TVE_alt"], out["CO2_slack_alt"] = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
for lk in [x for x in ["fixed", "free", "output"] if x != LK]:
    r = evaluate(d, "global", SW, lk)
    out[f"TCEE_{lk}"], out[f"TSE_{lk}"], out[f"TVE_{lk}"] = r[:, 0], r[:, 1], r[:, 2]
de = d.copy(); de["E"] = de["E_va"] if C.ENERGY_ALLOC == "co2" else de["E_co2"]
r = evaluate(de, "global", SW, LK)
out["TCEE_Ealt"], out["TSE_Ealt"], out["TVE_Ealt"] = r[:, 0], r[:, 1], r[:, 2]
# energy input dropped: CO2 alone carries the energy dimension of the service stage
r = evaluate(d, "global", SW, LK, spec=dict(in1=["L", "K", "H"]))
out["TCEE_noE"], out["TSE_noE"], out["TVE_noE"] = r[:, 0], r[:, 1], r[:, 2]
# variable returns to scale in both stages
r = evaluate(d, "global", SW, LK, rts="vrs")
out["TCEE_vrs"], out["TSE_vrs"], out["TVE_vrs"] = r[:, 0], r[:, 1], r[:, 2]
# shared inputs: labor and capital used only in the service stage
r = evaluate(d, "global", SW, LK, spec=dict(in2=[]))
out["TCEE_LKs1"], out["TSE_LKs1"], out["TVE_LKs1"] = r[:, 0], r[:, 1], r[:, 2]
# passenger output: road passenger volume as a fourth service output
r = evaluate(d, "global", SW, LK, spec=dict(links=["Z1", "Z2", "Z3", "P"]))
out["TCEE_pass"], out["TSE_pass"], out["TVE_pass"] = r[:, 0], r[:, 1], r[:, 2]
assert out.drop(columns=["year", "city"]).notna().all().all(), "some LP failed"

out = out.sort_values(["city", "year"])
g = out.groupby("city")
out["GMI"] = out["TCEE"] / g["TCEE"].shift(1)
out["EC"] = out["TCEE_cont"] / g["TCEE_cont"].shift(1)
out["BPC"] = out["GMI"] / out["EC"]
out.sort_values(["year", "city"]).to_csv(C.DATA / "efficiency.csv", index=False, encoding="utf-8-sig")
print(f"[02] efficiency scores for {len(out)} DMU-years in {time.time() - t0:.0f}s; "
      f"mean TCEE={out.TCEE.mean():.3f}, TSE={out.TSE.mean():.3f}, TVE={out.TVE.mean():.3f}")
