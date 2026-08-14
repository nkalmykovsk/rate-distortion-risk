#!/usr/bin/env python3
"""Round-4 (a): real determinism + Hamming for StableCodec.

- sc_out/gen2 (second encode of the SAME input x) is renamed det2: it is the
  determinism check (pilot semantics: det = second-encode bitstream equality).
- Verifies bitstream equality (bytes) AND decoded-pixel equality for all 867.
- Computes real bit_change (fc_orbit definition) for every orbit variant.
Writes analysis/sc_det_ham.csv + prints a summary.
"""
import filecmp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "/app/fc-pilot/harness")
from fc_orbit import bit_change

FP = Path("/app/fc-pilot")
SC = FP / "sc_out"

if (SC / "gen2").exists() and not (SC / "det2").exists():
    (SC / "gen2").rename(SC / "det2")
    print("renamed sc_out/gen2 -> sc_out/det2 (second-encode determinism run)")

imgs = sorted(p.stem for p in (SC / "original/bin").iterdir())
rows = []
det_bit = det_pix = 0
for im in imgs:
    b0 = (SC / "original/bin" / im)
    if not b0.exists():
        cand = list((SC / "original/bin").glob(f"{im}*"))
        b0 = cand[0]
    orig_bytes = b0.read_bytes()
    # determinism: bitstream + pixels
    b2 = list((SC / "det2/bin").glob(f"{im}*"))
    r2 = list((SC / "det2/rec").glob(f"{im}.*"))
    r0 = list((SC / "original/rec").glob(f"{im}.*"))
    same_bit = bool(b2 and filecmp.cmp(b0, b2[0], shallow=False))
    same_pix = bool(r2 and r0 and np.array_equal(
        np.asarray(Image.open(r0[0])), np.asarray(Image.open(r2[0]))))
    det_bit += same_bit
    det_pix += same_pix
    rows.append({"image": im, "variant": "det2",
                 "ham_vs_orig": bit_change(orig_bytes, b2[0].read_bytes()) if b2 else np.nan,
                 "det_bitstream": int(same_bit), "det_pixels": int(same_pix)})
    for v in ("gauss1", "jpeg95", "bright_p1", "bright_m1", "shift1", "resize1"):
        bv = list((SC / f"{v}/bin").glob(f"{im}*"))
        rows.append({"image": im, "variant": v,
                     "ham_vs_orig": bit_change(orig_bytes, bv[0].read_bytes())
                     if bv else np.nan})

df = pd.DataFrame(rows)
df.to_csv(FP / "analysis/sc_det_ham.csv", index=False)
print(f"det bitstream identical: {det_bit}/{len(imgs)}  "
      f"decoded pixels identical: {det_pix}/{len(imgs)}")
print(df[df.variant != "det2"].groupby("variant").ham_vs_orig.median().round(4))
