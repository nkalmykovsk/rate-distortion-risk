#!/usr/bin/env python3
"""Round-4 (g): POST-DECODER fragility rfrag = d(C(x), PJ90(C(x))).

Global DINOv2 embedding distance (same Dino class as measures). Codecs:
codlite 0039/0312 + stablecodec. Reports AUROC of S_max / e0 predicting the
top-decile of rfrag (post-decoder analogue of the E2 fragility target).
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "/app/fc-pilot/harness")
from fc_orbit import Dino

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")


def pj90(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, subsampling=0)
    buf.seek(0)
    return Image.open(buf).convert("RGB").copy()


def dcos(a, b):
    return float(1 - (a * b).sum())


def main():
    from sklearn.metrics import roc_auc_score
    dino = Dino()
    all_rows = []
    for tier in ("codlite_0_0039", "codlite_0_0312", "stablecodec_ft4"):
        rows = []
        dirs = sorted(p for p in (RUNS / tier).iterdir() if p.is_dir())
        for i, d in enumerate(dirs):
            try:
                r0 = Image.open(d / "recon_original.png").convert("RGB")
            except Exception:
                continue
            e = dino.embed([r0, pj90(r0)])
            rows.append({"image": d.name, "codec": tier,
                         "rfrag_pj90": dcos(e[0], e[1])})
            if i % 200 == 0:
                print(tier, i, flush=True)
        df = pd.DataFrame(rows).set_index("image")
        m = pd.read_csv(RUNS / tier / "measures.csv").set_index("image")
        df = df.join(m[["S_max", "e0"]], how="inner")
        y = (df.rfrag_pj90 > df.rfrag_pj90.quantile(0.9)).astype(int)
        print(f"SUMMARY rfrag {tier}: n={len(df)} "
              f"med={df.rfrag_pj90.median():.4f} "
              f"AUROC S={roc_auc_score(y, df.S_max):.3f} "
              f"e0={roc_auc_score(y, df.e0):.3f}", flush=True)
        all_rows.append(df.reset_index())
    pd.concat(all_rows).to_csv(AN / "rfrag_pj90.csv", index=False)


if __name__ == "__main__":
    main()
