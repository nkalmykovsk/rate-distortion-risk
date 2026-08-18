#!/usr/bin/env python3
"""E6 v2: honest localization with the texture baseline from internal review.

Target: top-decile DINO patches of the DELIVERED error d(x, PJ90(C(x))).
Predictors (all sender-side): U = orbit token disagreement (5 aligned recons);
Bdir = direct-error map d(x, C(x)) per patch (no orbit needed);
Btex = texture energy. All 867 images, both tiers. Also render token maps
for the hero figure (16x16 upsampled), replacing pixel-std maps.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
FIG = Path("/app/fc-pilot/figs")
DEV = "cuda"
ALIGNED = ["original", "gauss1", "jpeg95", "bright_p1", "bright_m1"]


class DinoPatch:
    def __init__(self):
        from transformers import Dinov2Model
        self.m = Dinov2Model.from_pretrained("facebook/dinov2-base").eval().to(DEV)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

    @torch.no_grad()
    def tokens(self, imgs):
        x = torch.stack([torch.from_numpy(np.asarray(
            im.resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255.0
            ).permute(2, 0, 1) for im in imgs]).to(DEV)
        h = self.m(pixel_values=(x - self.mean) / self.std).last_hidden_state
        return torch.nn.functional.normalize(h[:, 1:, :], dim=-1)


def pj90(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, subsampling=0)
    buf.seek(0)
    return Image.open(buf).convert("RGB").copy()


def main():
    from sklearn.metrics import roc_auc_score
    from scipy.ndimage import gaussian_filter
    dino = DinoPatch()
    hero_imgs = {"000000090284", "000000315492"}
    hero_maps = {}
    for tier in ("codlite_0_0039", "codlite_0_0312"):
        rows = []
        dirs = sorted(p for p in (RUNS / tier).iterdir() if p.is_dir())
        for i, d in enumerate(dirs):
            try:
                x = Image.open(d / "input_original.png").convert("RGB")
                recs = [Image.open(d / f"recon_{v}.png").convert("RGB")
                        for v in ALIGNED]
            except Exception:
                continue
            delivered = pj90(recs[0])
            T = dino.tokens([x, delivered] + recs)   # 0=x 1=P(C(x)) 2..6 recons
            tx, tdel, tr = T[0], T[1], T[2:]
            target = (1 - (tdel * tx).sum(-1)).cpu().numpy()
            Bdir = (1 - (tr[0] * tx).sum(-1)).cpu().numpy()
            pair, np_ = 0.0, 0
            for a in range(5):
                for b in range(a + 1, 5):
                    pair = pair + (1 - (tr[a] * tr[b]).sum(-1))
                    np_ += 1
            U = (pair / np_).cpu().numpy()
            g = np.asarray(recs[0].convert("L"), np.float32)
            gy, gx = np.gradient(g)
            tex = gaussian_filter(np.hypot(gx, gy), 4)
            Btex = tex.reshape(16, 32, 16, 32).mean(axis=(1, 3)).ravel()
            y = (target > np.quantile(target, 0.9)).astype(int)
            if y.sum() in (0, len(y)):
                continue
            rows.append({"image": d.name,
                         "auroc_U": roc_auc_score(y, U),
                         "auroc_Bdir": roc_auc_score(y, Bdir),
                         "auroc_Btex": roc_auc_score(y, Btex),
                         "auroc_UplusB": roc_auc_score(
                             y, (U - U.mean()) / (U.std() + 1e-9)
                             + (Bdir - Bdir.mean()) / (Bdir.std() + 1e-9))})
            if tier == "codlite_0_0039" and d.name in hero_imgs:
                hero_maps[d.name] = {"U": U.reshape(16, 16),
                                     "Bdir": Bdir.reshape(16, 16),
                                     "target": target.reshape(16, 16)}
            if i % 200 == 0:
                print(tier, i, flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(AN / f"e6c_delivered_{tier}.csv", index=False)
        print(tier, df.mean(numeric_only=True).round(3).to_dict(), flush=True)
        from scipy.stats import wilcoxon
        print(tier, "U>Btex p:", wilcoxon(df.auroc_U, df.auroc_Btex,
              alternative="greater").pvalue,
              "| Bdir>U p:", wilcoxon(df.auroc_Bdir, df.auroc_U,
              alternative="greater").pvalue, flush=True)

    # hero token maps
    np.savez(AN / "hero_token_maps.npz", **{f"{k}_{m}": v
             for k, d in hero_maps.items() for m, v in d.items()})
    print("hero maps saved:", list(hero_maps))


if __name__ == "__main__":
    main()
