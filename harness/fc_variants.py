#!/usr/bin/env python3
"""Materialize orbit-variant input folders (for external codec CLIs).

Writes /app/fc-pilot/variants/{variant}/{image}.png for the 867-image list:
original + 6 benign orbit members. Deterministic crc32 seeds
(PYTHONHASHSEED-independent).
"""
import sys
import zlib
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, "/app/fc-pilot/harness")
from fc_orbit import make_variant, ORBIT

ROOT = Path("/app/fc-pilot")
OUT = ROOT / "variants"

KINDS = ("original",) + ORBIT + ("holdout_jpeg90",)
paths = [Path(p) for p in (ROOT / "imagelist.txt").read_text().split()]
for kind in KINDS:
    (OUT / kind).mkdir(parents=True, exist_ok=True)

for i, src in enumerate(paths):
    try:
        img = ImageOps.fit(Image.open(src).convert("RGB"), (512, 512),
                           Image.Resampling.LANCZOS)
    except Exception:
        continue
    stem = src.stem
    seed = zlib.crc32(stem.encode()) % 2**31
    for kind in KINDS:
        out = OUT / kind / f"{stem}.png"
        if out.exists():
            continue
        make_variant(img, kind, seed).save(out)
    if i % 200 == 0:
        print(i, flush=True)
print("variants done")
