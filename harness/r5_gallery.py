#!/usr/bin/env python3
"""Gallery candidates for the code-release README.

For the top-K most unstable images (by S_max) of selected codecs, render a
strip: input | shipped C(x) | three orbit members. Saves one JPG per image
to /app/fc-pilot/gallery/<codec>__<image>.jpg plus a candidates.csv with
S_max/e0/bpp for caption writing.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

RUNS = Path("/app/fc-pilot/runs")
OUT = Path("/app/fc-pilot/gallery")
OUT.mkdir(exist_ok=True)
PICK = {
    "codlite_0_0039": 24,
    "stablecodec_ft4": 10,
    "msillm_q1": 6,
}
PANELS = ["input_original", "recon_original", "recon_gauss1",
          "recon_bright_p1", "recon_resize1"]
LABELS = ["input x", "shipped C(x)", "C(x, noise 1/255)",
          "C(x, +1% exposure)", "C(x, resampled)"]


def strip(d, out_path):
    ims = []
    for name in PANELS:
        p = d / f"{name}.png"
        if not p.exists():
            return False
        ims.append(Image.open(p).convert("RGB").resize((360, 360)))
    W, H, pad, cap = 360, 360, 4, 22
    canvas = Image.new("RGB", (len(ims) * (W + pad) - pad, H + cap), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (im, lab) in enumerate(zip(ims, LABELS)):
        canvas.paste(im, (i * (W + pad), cap))
        draw.text((i * (W + pad) + 4, 4), lab, fill="black")
    canvas.save(out_path, quality=92)
    return True


rows = []
for codec, k in PICK.items():
    df = pd.read_csv(RUNS / codec / "measures.csv").sort_values(
        "S_max", ascending=False).head(k)
    for _, r in df.iterrows():
        d = RUNS / codec / str(r.image)
        out = OUT / f"{codec}__{r.image}.jpg"
        if strip(d, out):
            rows.append({"codec": codec, "image": r.image,
                         "S_max": round(r.S_max, 3), "e0": round(r.e0, 3)})
pd.DataFrame(rows).to_csv(OUT / "candidates.csv", index=False)
print("gallery candidates:", len(rows))
