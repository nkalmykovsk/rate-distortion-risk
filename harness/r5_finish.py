#!/usr/bin/env python3
"""Determinism/Hamming + manifest + runs layout for one StableCodec rate.

Usage: r5_finish.py <ft-tag>   (e.g. ft8; sc_out folders live in sc_out_<tag>)
Mirrors r4a_det_ham.py + r4b_manifest3.py exactly, parametrized by rate.
"""
import filecmp
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "/app/fc-pilot/harness")
from fc_orbit import bit_change

TAG = sys.argv[1]
FP = Path("/app/fc-pilot")
SC = FP / f"sc_out_{TAG}"
root = FP / f"runs/stablecodec_{TAG}"
ORBIT = ("gauss1", "jpeg95", "bright_p1", "bright_m1", "shift1", "resize1")

imgs = sorted(p.stem for p in (SC / "original/bin").iterdir())
det_rows, man_rows = [], []
det_bit = det_pix = 0
for im in imgs:
    b0 = list((SC / "original/bin").glob(f"{im}*"))[0]
    orig_bytes = b0.read_bytes()
    b2 = list((SC / "det2/bin").glob(f"{im}*"))
    r2 = list((SC / "det2/rec").glob(f"{im}.*"))
    r0 = list((SC / "original/rec").glob(f"{im}.*"))
    same_bit = bool(b2 and filecmp.cmp(b0, b2[0], shallow=False))
    same_pix = bool(r2 and r0 and np.array_equal(
        np.asarray(Image.open(r0[0])), np.asarray(Image.open(r2[0]))))
    det_bit += same_bit
    det_pix += same_pix
    det_rows.append({"image": im, "variant": "det2",
                     "ham_vs_orig": bit_change(orig_bytes, b2[0].read_bytes())
                     if b2 else np.nan,
                     "det_bitstream": int(same_bit),
                     "det_pixels": int(same_pix)})
    # runs layout
    d = root / im
    d.mkdir(parents=True, exist_ok=True)
    src_in = FP / "variants/original" / f"{im}.png"
    if src_in.exists() and not (d / "input_original.png").exists():
        shutil.copy(src_in, d / "input_original.png")
    for v in ("original",) + ORBIT + ("holdout_jpeg90", "gen2"):
        cand = list((SC / f"{v}/rec").glob(f"{im}.*"))
        out = d / f"recon_{v}.png"
        if cand and not out.exists():
            shutil.copy(cand[0], out)
        bv = list((SC / f"{v}/bin").glob(f"{im}*"))
        if v == "gen2":
            g2b = bv
            man_rows.append({
                "image": im, "variant": "gen2",
                "payload_bytes": g2b[0].stat().st_size if g2b else 0,
                "ham_vs_orig": bit_change(orig_bytes, g2b[0].read_bytes())
                if g2b else np.nan,
                "deterministic": int(same_bit),
                "bitstream_deterministic": int(same_bit),
                "pixel_deterministic": int(same_pix)})
        elif v != "holdout_jpeg90":
            h = 0.0 if v == "original" else (
                bit_change(orig_bytes, bv[0].read_bytes()) if bv else np.nan)
            man_rows.append({"image": im, "variant": v,
                             "payload_bytes": bv[0].stat().st_size if bv else 0,
                             "ham_vs_orig": h})

pd.DataFrame(det_rows).to_csv(FP / f"analysis/sc_det_ham_{TAG}.csv", index=False)
pd.DataFrame(man_rows).to_csv(root / "manifest.csv", index=False)
man = pd.DataFrame(man_rows)
bpp = man[man.variant == "original"].payload_bytes.mean() * 8 / 512 / 512
print(f"SUMMARY {TAG}: det bit {det_bit}/{len(imgs)} pix {det_pix}/{len(imgs)} "
      f"bpp={bpp:.4f} manifest {len(man)} rows", flush=True)
