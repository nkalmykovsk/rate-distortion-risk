#!/usr/bin/env python3
"""DreamSim scores for the 400 certificate pairs; appends to the m1 CSV."""
import io
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

FP = Path("/app/fc-pilot")
RUNS = FP / "runs/codlite_0_0156"
DEV = "cuda"


def jpeg90(im):
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=90, subsampling=0)
    b.seek(0)
    return Image.open(b).convert("RGB").copy()


def pairs():
    key = pd.read_csv(FP / "analysis/labeling_key.csv",
                      dtype={"trial_id": str, "image": str, "public_id": str})
    cert = key[(key.task == "fidelity") & (key.kind == "real")
               & (key.codec == "codlite_0_0156")]
    for im in sorted(cert.image.dropna().unique()):
        d = RUNS / im
        if (d / "input_original.png").exists():
            yield im, Image.open(d / "input_original.png").convert("RGB"), \
                jpeg90(Image.open(d / "recon_original.png").convert("RGB"))


def main():
    cache = FP / "hfcache/dreamsim"
    cache.mkdir(parents=True, exist_ok=True)
    from dreamsim import dreamsim as load_dreamsim
    mdl, preprocess = load_dreamsim(pretrained=True, device=DEV,
                                    cache_dir=str(cache))
    rows = []
    with torch.no_grad():
        for im, x, dl in pairs():
            d = mdl(preprocess(x).to(DEV), preprocess(dl).to(DEV))
            rows.append({"image": im, "model": "dreamsim", "dist": float(d)})
    print(f"[dreamsim] {len(rows)} pairs", flush=True)
    out = FP / "analysis/metric_scores_cert400.csv"
    df = pd.read_csv(out, dtype={"image": str})
    df = df[df.model != "dreamsim"]
    pd.concat([df, pd.DataFrame(rows)]).to_csv(out, index=False)
    print("DONE m1b", flush=True)


if __name__ == "__main__":
    main()
