#!/usr/bin/env python3
"""Round-4 (b): manifest v3 for StableCodec with real Hamming/determinism.

Run AFTER the true gen2 pass (codec applied to recon_original, pilot
semantics). Copies recon_gen2 into runs/, rebuilds manifest with:
- orbit variants: real bit_change vs original bitstream (from sc_det_ham.csv);
- gen2 row: recompression payload + real bit_change + deterministic flag from
  the det2 second-encode check.
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/app/fc-pilot/harness")
from fc_orbit import bit_change

FP = Path("/app/fc-pilot")
root = FP / "runs/stablecodec_ft4"
SC = FP / "sc_out"

ham = pd.read_csv(FP / "analysis/sc_det_ham.csv")
det = ham[ham.variant == "det2"].set_index("image")
hamv = ham[ham.variant != "det2"].set_index(["image", "variant"]).ham_vs_orig

imgs = sorted(p.name for p in root.iterdir() if p.is_dir())
rows = []
n_copied = 0
for im in imgs:
    d = root / im
    g2r = list((SC / "gen2/rec").glob(f"{im}.*"))
    if g2r:
        shutil.copy(g2r[0], d / "recon_gen2.png")
        n_copied += 1
    b0 = list((SC / "original/bin").glob(f"{im}*"))
    g2b = list((SC / "gen2/bin").glob(f"{im}*"))
    for v in ("original", "gauss1", "jpeg95", "bright_p1", "bright_m1",
              "shift1", "resize1"):
        bv = list((SC / f"{v}/bin").glob(f"{im}*"))
        h = 0.0 if v == "original" else float(hamv.get((im, v), float("nan")))
        rows.append({"image": im, "variant": v,
                     "payload_bytes": bv[0].stat().st_size if bv else 0,
                     "ham_vs_orig": h})
    rows.append({
        "image": im, "variant": "gen2",
        "payload_bytes": g2b[0].stat().st_size if g2b else 0,
        "ham_vs_orig": bit_change(b0[0].read_bytes(), g2b[0].read_bytes())
        if (b0 and g2b) else float("nan"),
        "deterministic": int(det.loc[im, "det_bitstream"]) if im in det.index else 0,
        "bitstream_deterministic": int(det.loc[im, "det_bitstream"]) if im in det.index else 0,
        "pixel_deterministic": int(det.loc[im, "det_pixels"]) if im in det.index else 0,
    })
pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
man = pd.DataFrame(rows)
print(f"manifest v3: {len(man)} rows, recon_gen2 copied {n_copied}")
print("det frac:", man[man.variant == "gen2"].deterministic.mean().round(4),
      "| gen2 ham med:", man[man.variant == "gen2"].ham_vs_orig.median().round(4))
print(man[~man.variant.isin(["original", "gen2"])]
      .groupby("variant").ham_vs_orig.median().round(4))
