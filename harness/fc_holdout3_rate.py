#!/usr/bin/env python3
"""Post-decoder received pipelines for ONE codec run dir (argv[1]).

Identical protocol to fc_holdout3.py (rp_pj90/pj70/pres075/pwebp80/pdouble
on the delivered reconstruction), parametrized by codec name.
"""
import io
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, "/app/fc-pilot/harness")
from fc_orbit import Dino

RUNS = Path("/app/fc-pilot/runs")
CODEC = sys.argv[1]
POST = ("pj90", "pj70", "pres075", "pwebp80", "pdouble")


def post(img, kind):
    if kind in ("pj90", "pj70"):
        q = 90 if kind == "pj90" else 70
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q, subsampling=0)
        buf.seek(0)
        return Image.open(buf).convert("RGB").copy()
    if kind == "pres075":
        return img.resize((384, 384), Image.Resampling.BILINEAR).resize(
            (512, 512), Image.Resampling.BILINEAR)
    if kind == "pwebp80":
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=80)
        buf.seek(0)
        return Image.open(buf).convert("RGB").copy()
    if kind == "pdouble":
        r = img.resize((460, 460), Image.Resampling.BILINEAR).resize(
            (512, 512), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        r.save(buf, format="JPEG", quality=90, subsampling=0)
        buf.seek(0)
        return Image.open(buf).convert("RGB").copy()
    raise ValueError(kind)


def dcos(a, b):
    return float(1 - (a * b).sum())


def main():
    dino = Dino()
    rows = []
    dirs = sorted(p for p in (RUNS / CODEC).iterdir() if p.is_dir())
    for i, d in enumerate(dirs):
        try:
            x = Image.open(d / "input_original.png").convert("RGB")
            r0 = Image.open(d / "recon_original.png").convert("RGB")
        except Exception:
            continue
        embs = dino.embed([x] + [post(r0, k) for k in POST])
        ex = embs[0]
        row = {"image": d.name}
        for k, e in zip(POST, embs[1:]):
            row[f"rp_{k}"] = dcos(ex, e)
        rows.append(row)
        if i % 200 == 0:
            print(CODEC, i, flush=True)
    pd.DataFrame(rows).to_csv(RUNS / CODEC / "postdec.csv", index=False)
    print(f"SUMMARY postdec {CODEC}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
