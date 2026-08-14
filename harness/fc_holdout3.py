#!/usr/bin/env python3
"""Post-decoder received conditions (x/x' fix): delivered object = P(C(x)).

Pipelines P: jpeg90, jpeg70, resize075, webp80, double(resize0.9+jpeg90).
Loss target r_post_P = d_s(x, P(C(x))). Bitstream shipped is that of x;
fully consistent with Algorithm 1. CPU pipelines + DINOv2 on GPU.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

RUNS = Path("/app/fc-pilot/runs")
DEV = "cuda"
CODECS = ["codlite_0_0039", "codlite_0_0156", "codlite_0_0312",
          "codlite_0_1250", "mbt2018m_q1", "msillm_q1"]
POST = ("pj90", "pj70", "pres075", "pwebp80", "pdouble")


def post(img: Image.Image, kind: str) -> Image.Image:
    if kind == "pj90" or kind == "pj70":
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


class Dino:
    def __init__(self):
        from transformers import Dinov2Model
        self.m = Dinov2Model.from_pretrained("facebook/dinov2-base").eval().to(DEV)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(self, imgs):
        x = torch.stack([torch.from_numpy(np.asarray(
            im.resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255.0
            ).permute(2, 0, 1) for im in imgs]).to(DEV)
        f = self.m(pixel_values=(x - self.mean) / self.std).pooler_output
        return torch.nn.functional.normalize(f.float(), dim=1)


def main():
    dino = Dino()
    for c in CODECS:
        rows = []
        dirs = sorted(p for p in (RUNS / c).iterdir() if p.is_dir())
        for i, d in enumerate(dirs):
            try:
                x = Image.open(d / "input_original.png").convert("RGB")
                rec = Image.open(d / "recon_original.png").convert("RGB")
            except Exception:
                continue
            imgs = [x] + [post(rec, k) for k in POST]
            E = dino.embed(imgs)
            row = {"image": d.name}
            for k, v in zip(POST, E[1:]):
                row[f"rp_{k}"] = float(1 - (E[0] * v).sum())
            rows.append(row)
            if i % 200 == 0:
                print(c, i, flush=True)
        pd.DataFrame(rows).to_csv(RUNS / c / "postdec.csv", index=False)
        print(c, "DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
