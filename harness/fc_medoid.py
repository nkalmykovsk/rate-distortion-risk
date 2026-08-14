#!/usr/bin/env python3
"""E5: orbit-consensus encoding (medoid selection): training-free mitigation.

For each image and tier: embed input + the 7 orbit reconstructions (original +
K=6 benign members), pick the medoid reconstruction (min mean pairwise semantic
distance to the rest), and compare shipping it vs the default bitstream:
  e_def = d(x, C(x));  e_med = d(x, C(T_m x));  e_orc = min_v d(x, C(T_v x)).
Same rate, same codec, K decodes the router already performs.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
DEV = "cuda"
TIERS = ["codlite_0_0039", "codlite_0_0156", "codlite_0_0312", "codlite_0_1250"]
VARIANTS = ["original", "gauss1", "jpeg95", "bright_p1", "bright_m1",
            "shift1", "resize1"]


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
    for tier in TIERS:
        rows = []
        dirs = sorted(p for p in (RUNS / tier).iterdir() if p.is_dir())
        for i, d in enumerate(dirs):
            try:
                imgs = [Image.open(d / "input_original.png").convert("RGB")]
                imgs += [Image.open(d / f"recon_{v}.png").convert("RGB")
                         for v in VARIANTS]
            except Exception:
                continue
            E = dino.embed(imgs)                      # 8 x 768, normalized
            ex, R = E[0], E[1:]                       # input, 7 recons
            d_in = (1 - R @ ex).cpu().numpy()         # d(x, C(T_v x)) per v
            P = 1 - R @ R.T                           # pairwise among recons
            mean_pw = (P.sum(1) / (len(R) - 1)).cpu().numpy()
            m = int(np.argmin(mean_pw))               # medoid index
            rows.append({
                "image": d.name,
                "e_def": float(d_in[0]),
                "e_med": float(d_in[m]),
                "e_orc": float(d_in.min()),
                "medoid_variant": VARIANTS[m],
                "medoid_is_default": int(m == 0),
                "S_max": float(P[0].max().item()),
            })
            if i % 200 == 0:
                print(f"[{tier}] {i}/{len(dirs)}", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(AN / f"e5_medoid_{tier}.csv", index=False)
        tau_note = {}
        for name, col in (("def", "e_def"), ("med", "e_med"), ("orc", "e_orc")):
            tau_note[name] = {
                "mean": float(df[col].mean()),
                "p95": float(np.percentile(df[col], 95)),
            }
        imp = float((df.e_med < df.e_def).mean())
        print(tier, "mean:", round(tau_note["def"]["mean"], 4), "->",
              round(tau_note["med"]["mean"], 4),
              "p95:", round(tau_note["def"]["p95"], 4), "->",
              round(tau_note["med"]["p95"], 4),
              "improved_frac:", round(imp, 3),
              "oracle_mean:", round(tau_note["orc"]["mean"], 4), flush=True)


if __name__ == "__main__":
    main()
