"""Check that the CO2 slacks behind the excess emissions (Table 3) are unique.

For every DMU the CO2 slack is minimized and maximized over the near optimal set of the regular
network SBM (src.dea.co2_slack_range). The bounds coincide up to solver tolerance for every
city year, so the annual excess CO2 does not depend on which optimal solution the solver
returns. Writes output/co2_slack_bounds.csv. Run from the repository root.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import config as C
from src.dea import co2_slack_range

d = pd.read_csv(C.DATA / "dea_inputs.csv").sort_values(["year", "city"]).reset_index(drop=True)
R = np.array([co2_slack_range(d, o, C.STAGE_WEIGHTS, C.LINK) for _, o in d.iterrows()])
b = d[["year", "city", "C"]].copy()
b["slack"], b["slack_min"], b["slack_max"] = R[:, 0], R[:, 1], R[:, 2]
b["range_share_of_C"] = (b.slack_max - b.slack_min) / b.C
b.to_csv(C.OUT / "co2_slack_bounds.csv", index=False, encoding="utf-8-sig")
y = b.groupby("year")[["C", "slack_min", "slack_max"]].sum()
gap = (100 * (y.slack_max - y.slack_min) / y.C).max()
ok = b.range_share_of_C.max() < 1e-4
print(f"[co2 slack] {len(b)} DMUs: largest range of the CO2 slack over the near optimal set "
      f"{100 * b.range_share_of_C.max():.4f}% of emissions; largest range of an annual excess share "
      f"{gap:.4f} percentage points -> {'unique' if ok else 'NOT unique'}")
if not ok:
    sys.exit(1)
