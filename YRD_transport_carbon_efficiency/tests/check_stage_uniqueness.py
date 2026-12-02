"""Check that the stage efficiencies reported in data/efficiency.csv are unique.

For every DMU the regular network SBM is solved, and on its optimal face the expression
num_k - r0 * den_k of each stage k (linear in the Charnes-Cooper variables) is minimized and
maximized. Both extremes equal zero if and only if the stage score num_k/den_k is the same at
every optimal solution. Run from the repository root:  python tests/check_stage_uniqueness.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import config as C
from src.dea import stage_range

d = pd.read_csv(C.DATA / "dea_inputs.csv").sort_values(["year", "city"]).reset_index(drop=True)
R = np.array([stage_range(d, o, C.STAGE_WEIGHTS, C.LINK) for _, o in d.iterrows()])
dev = np.maximum(R[:, 1], R[:, 3])
ok = dev.max() < 1e-4
print(f"[uniqueness] {len(d)} DMUs, link={C.LINK}: largest deviation of a stage score on the optimal face "
      f"{dev.max():.1e} -> {'unique' if ok else 'NOT unique'}")
if not ok:
    print(d.loc[dev >= 1e-4, ["year", "city"]].assign(dev=dev[dev >= 1e-4]))
    sys.exit(1)
