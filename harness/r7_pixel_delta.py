#!/usr/bin/env python3
"""Round-7: reproducible artifact for the single ft32 pixel-determinism
exception. Finds the non-identical decode pair(s), quantifies the delta,
and stores the full sparse difference so the claim is auditable offline.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

FP = Path("/app/fc-pilot")
AN = FP / "analysis"

det = pd.read_csv(AN / "sc_det_ham_ft32.csv")
bad = det[(det.variant == "det2") & (det.det_pixels == 0)]
print("non-identical decode pairs:", list(bad.image))
rows = []
for im in bad.image:
    a = np.asarray(Image.open(FP / f"sc_out_ft32/original/rec/{im}.png"),
                   np.int16)
    b = np.asarray(Image.open(FP / f"sc_out_ft32/det2/rec/{im}.png"), np.int16)
    d = b - a
    idx = np.argwhere(d != 0)
    vals = d[d != 0]
    np.savez_compressed(AN / f"pixel_delta_ft32_{im}.npz",
                        coords=idx.astype(np.uint16), delta=vals.astype(np.int8))
    rows.append({"image": im,
                 "n_pixels_diff": int((np.abs(d).max(axis=2) > 0).sum()),
                 "n_channels_diff": int(len(vals)),
                 "max_abs_delta": int(np.abs(vals).max()),
                 "all_pm1": bool(np.all(np.abs(vals) == 1))})
    print(rows[-1])
pd.DataFrame(rows).to_csv(AN / "pixel_delta_ft32_summary.csv", index=False)
print("pixel-delta artifact done")
