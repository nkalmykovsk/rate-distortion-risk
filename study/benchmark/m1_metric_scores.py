#!/usr/bin/env python3
"""Metric benchmark, part 1: per-pair scores from stronger embedding models.

Computes, for each of the 400 certificate pairs (x, delivered P(C(x))) at
CoD-Lite 0.0156 bpp, a semantic distance under several models:

  dinov2      facebook/dinov2-base           (the paper's metric, recomputed
                                              here for pipeline consistency)
  dinov2L     facebook/dinov2-large
  siglip2     google/siglip2-base-patch16-256 image tower
  dreamsim    ensemble metric trained on human similarity judgements

Labels are NEVER read here: this consumes stimuli only, so it is free to run
before the panel lock. The comparison against panel labels happens later, in
one place, after the lock opens.

Output: analysis/metric_scores_cert400.csv  (image, model, dist)
"""
import io
import sys
from pathlib import Path

import numpy as np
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


def batched(it, n=16):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


@torch.no_grad()
def run_hf_encoder(name, model_id, get_feats, preprocess):
    print(f"[{name}] loading {model_id}", flush=True)
    rows = []
    for chunk in batched(list(pairs())):
        ims = [im for _, im, _ in chunk] + [dl for _, _, dl in chunk]
        f = get_feats(preprocess(ims))
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        k = len(chunk)
        d = 1 - (f[:k] * f[k:]).sum(-1)
        rows += [{"image": chunk[i][0], "model": name, "dist": float(d[i])}
                 for i in range(k)]
    print(f"[{name}] {len(rows)} pairs", flush=True)
    return rows


def main():
    out = []

    from transformers import AutoImageProcessor, AutoModel
    for name, mid in (("dinov2", "facebook/dinov2-base"),
                      ("dinov2L", "facebook/dinov2-large")):
        proc = AutoImageProcessor.from_pretrained(mid)
        mdl = AutoModel.from_pretrained(mid,
                                        torch_dtype=torch.float16).eval().to(DEV)
        out += run_hf_encoder(
            name, mid,
            lambda px: mdl(pixel_values=px).pooler_output,
            lambda ims: proc(images=ims, return_tensors="pt")
            .pixel_values.half().to(DEV))
        del mdl
        torch.cuda.empty_cache()

    try:
        from transformers import AutoModel as AM, AutoProcessor
        mid = "google/siglip2-base-patch16-256"
        proc = AutoProcessor.from_pretrained(mid)
        mdl = AM.from_pretrained(mid, torch_dtype=torch.float16).eval().to(DEV)
        out += run_hf_encoder(
            "siglip2", mid,
            lambda px: mdl.get_image_features(pixel_values=px),
            lambda ims: proc(images=ims, return_tensors="pt")
            .pixel_values.half().to(DEV))
        del mdl
        torch.cuda.empty_cache()
    except Exception as e:
        print("[siglip2] SKIPPED:", repr(e)[:200], flush=True)

    try:
        from dreamsim import dreamsim as load_dreamsim
        mdl, preprocess = load_dreamsim(pretrained=True, device=DEV,
                                        cache_dir=str(FP / "hfcache/dreamsim"))
        rows = []
        for im, x, dl in pairs():
            d = mdl(preprocess(x).to(DEV), preprocess(dl).to(DEV))
            rows.append({"image": im, "model": "dreamsim", "dist": float(d)})
        print(f"[dreamsim] {len(rows)} pairs", flush=True)
        out += rows
    except Exception as e:
        print("[dreamsim] SKIPPED:", repr(e)[:200], flush=True)

    df = pd.DataFrame(out)
    df.to_csv(FP / "analysis/metric_scores_cert400.csv", index=False)
    print(df.groupby("model").dist.describe()[["count", "mean", "50%"]]
          .round(4).to_string(), flush=True)
    print("DONE m1", flush=True)


if __name__ == "__main__":
    main()
