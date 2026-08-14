#!/usr/bin/env python3
"""Round-6: seed-robustness check for the E1 tail claim.

The only orbit member with a random realization is gauss1 (legacy runs
predate the crc32 seed fix). Recompute the E1 tail with the Gaussian member
EXCLUDED from S_max: if the conclusion stands without the random member, it
cannot depend on the noise realization.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
DCOLS_NOG = ["d_jpeg95", "d_bright_p1", "d_bright_m1", "d_shift1", "d_resize1"]

mse = pd.read_csv(RUNS / "mbt2018m_q1/measures.csv")
thr_full = float(np.nanpercentile(mse.S_max, 95))
thr_nog = float(np.nanpercentile(mse[DCOLS_NOG].max(axis=1), 95))

rows = []
for c in ("codlite_0_0039", "codlite_0_0156", "codlite_0_0312",
          "codlite_0_1250", "stablecodec_ft4", "msillm_q1"):
    df = pd.read_csv(RUNS / c / "measures.csv")
    s_nog = df[DCOLS_NOG].max(axis=1)
    rows.append({"codec": c,
                 "frac_full": round(float((df.S_max > thr_full).mean()) * 100, 2),
                 "frac_no_gauss": round(float((s_nog > thr_nog).mean()) * 100, 2)})
t = pd.DataFrame(rows)
t.to_csv(AN / "e1_seed_robustness.csv", index=False)
print(t.to_string(index=False))
# McNemar StableCodec vs CoD-Lite 0312 without the random member
a = pd.read_csv(RUNS / "stablecodec_ft4/measures.csv").set_index("image")
b = pd.read_csv(RUNS / "codlite_0_0312/measures.csv").set_index("image")
common = a.index.intersection(b.index)
ya = (a.loc[common, DCOLS_NOG].max(axis=1) > thr_nog)
yb = (b.loc[common, DCOLS_NOG].max(axis=1) > thr_nog)
n01 = int((~ya & yb).sum())
n10 = int((ya & ~yb).sum())
p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue
print(f"no-gauss tails: SC {ya.mean()*100:.2f}% vs CoD {yb.mean()*100:.2f}%; "
      f"McNemar discordant {n01}/{n10}, p~{min(p,1):.2e}")
