#!/usr/bin/env python3
"""Generator for the paper's E2 delivered-error claim (round-9: explicit
allow-list of the ten scientific configurations; integration-run tags like
ft8it/ft8it2 are audit artifacts and are deliberately excluded).

For every configuration with post-decoder measurements: AUROC of e0 (and
S_max) for the top decile of the delivered error rp_pj90 = d(x, PJ90(C(x))).
Writes analysis/e2_postdec_prediction.csv, the CSV behind
"top-decile AUROC >= 0.996 on all ten configurations with received-condition
measurements". (analysis/e2_prediction.csv is the LEGACY source-transcoding
definition and is kept for history only.)
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")

CONFIGS = ["codlite_0_0039", "codlite_0_0156", "codlite_0_0312",
           "codlite_0_1250", "stablecodec_ft32", "stablecodec_ft16",
           "stablecodec_ft8", "stablecodec_ft4", "msillm_q1", "mbt2018m_q1"]

rows = []
for name in CONFIGS:
    d = RUNS / name
    if not (d / "postdec.csv").exists() or not (d / "measures.csv").exists():
        raise SystemExit(f"missing postdec/measures for {name}")
    df = pd.read_csv(d / "postdec.csv").set_index("image").join(
        pd.read_csv(d / "measures.csv").set_index("image")[["e0", "S_max"]],
        how="inner")
    y = (df.rp_pj90 > df.rp_pj90.quantile(0.9)).astype(int)
    rows.append({"codec": d.name, "n": len(df),
                 "auroc_e0": round(roc_auc_score(y, df.e0), 5),
                 "auroc_S": round(roc_auc_score(y, df.S_max), 5)})
t = pd.DataFrame(rows)
t.to_csv(AN / "e2_postdec_prediction.csv", index=False)
print(t.to_string(index=False))
print("min e0 AUROC:", t.auroc_e0.min())
