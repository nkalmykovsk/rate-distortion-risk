#!/usr/bin/env python3
"""Cross-metric validation of E5 and E2 (professor pass).

Select best-of-orbit BY DINOv2, evaluate the selection in CLIP space, LPIPS
(one tier), and PSNR. Also: winner-variant histogram, adaptive-vs-fixed-variant
comparison, Wilcoxon significance, and cross-metric fragility AUROC
(score in DINOv2, loss in CLIP).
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
LPIPS_TIER = "codlite_0_0312"


class Embedder:
    def __init__(self, kind):
        self.kind = kind
        if kind == "dino":
            from transformers import Dinov2Model
            self.m = Dinov2Model.from_pretrained("facebook/dinov2-base").eval().to(DEV)
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
        else:
            from transformers import CLIPVisionModelWithProjection
            self.m = CLIPVisionModelWithProjection.from_pretrained(
                "openai/clip-vit-large-patch14").eval().to(DEV)
            self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073],
                                     device=DEV).view(1, 3, 1, 1)
            self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711],
                                    device=DEV).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, imgs):
        x = torch.stack([torch.from_numpy(np.asarray(
            im.resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255.0
            ).permute(2, 0, 1) for im in imgs]).to(DEV)
        x = (x - self.mean) / self.std
        if self.kind == "dino":
            f = self.m(pixel_values=x).pooler_output
        else:
            f = self.m(pixel_values=x).image_embeds
        return torch.nn.functional.normalize(f.float(), dim=1)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    dino, clip = Embedder("dino"), Embedder("clip")
    lpips_net = None
    for tier in TIERS:
        rows = []
        dirs = sorted(p for p in (RUNS / tier).iterdir() if p.is_dir())
        for i, d in enumerate(dirs):
            try:
                x = Image.open(d / "input_original.png").convert("RGB")
                recs = [Image.open(d / f"recon_{v}.png").convert("RGB")
                        for v in VARIANTS]
                hold = Image.open(d / "recon_holdout_jpeg90.png").convert("RGB")
            except Exception:
                continue
            imgs = [x] + recs + [hold]
            Ed, Ec = dino(imgs), clip(imgs)
            dd = (1 - Ed[1:8] @ Ed[0]).cpu().numpy()     # DINO d(x, recon_v)
            dc = (1 - Ec[1:8] @ Ec[0]).cpu().numpy()     # CLIP d(x, recon_v)
            k = int(np.argmin(dd))                        # select by DINO
            row = {"image": d.name, "winner": VARIANTS[k],
                   "dino_def": float(dd[0]), "dino_bo": float(dd[k]),
                   "clip_def": float(dc[0]), "clip_bo": float(dc[k]),
                   "clip_instab": float(1 - (Ec[1] @ Ec[8]).item()),
                   "dino_S": float((1 - Ed[2:8] @ Ed[1]).max().item())}
            for v, val in zip(VARIANTS, dc):
                row[f"clip_{v}"] = float(val)
            if tier == LPIPS_TIER:
                if lpips_net is None:
                    import lpips
                    lpips_net = lpips.LPIPS(net="vgg").to(DEV)
                xa = np.asarray(x, np.float32) / 127.5 - 1
                with torch.no_grad():
                    t = torch.stack([
                        torch.from_numpy(xa).permute(2, 0, 1),
                        torch.from_numpy(np.asarray(recs[0], np.float32) / 127.5 - 1
                                         ).permute(2, 0, 1),
                        torch.from_numpy(np.asarray(recs[k], np.float32) / 127.5 - 1
                                         ).permute(2, 0, 1)]).to(DEV)
                    row["lpips_def"] = float(lpips_net(t[0:1], t[1:2]).item())
                    row["lpips_bo"] = float(lpips_net(t[0:1], t[2:3]).item())
            xa8 = np.asarray(x, np.uint8)
            row["psnr_def"] = psnr(xa8, np.asarray(recs[0], np.uint8))
            row["psnr_bo"] = psnr(xa8, np.asarray(recs[k], np.uint8))
            rows.append(row)
            if i % 200 == 0:
                print(f"[{tier}] {i}/{len(dirs)}", flush=True)
        pd.DataFrame(rows).to_csv(AN / f"validate_{tier}.csv", index=False)
        print(f"[{tier}] saved {len(rows)} rows", flush=True)

    # ---------------- summary ----------------
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score
    out = []
    for tier in TIERS:
        df = pd.read_csv(AN / f"validate_{tier}.csv")
        clip_cut = 100 * (1 - df.clip_bo.mean() / df.clip_def.mean())
        p_clip = wilcoxon(df.clip_def, df.clip_bo, alternative="greater").pvalue
        p_dino = wilcoxon(df.dino_def, df.dino_bo, alternative="greater").pvalue
        # adaptive vs best fixed variant (in CLIP space)
        fixed_means = {v: df[f"clip_{v}"].mean() for v in VARIANTS}
        best_fixed = min(fixed_means, key=fixed_means.get)
        # cross-metric fragility: DINO orbit score -> top-decile CLIP instability
        y = (df.clip_instab > df.clip_instab.quantile(0.9)).astype(int)
        auroc_x = roc_auc_score(y, df.dino_S)
        rec = {
            "tier": tier,
            "clip_cut_pct": round(clip_cut, 2),
            "clip_improved_frac": round(float((df.clip_bo < df.clip_def).mean()), 3),
            "p_wilcoxon_clip": float(p_clip), "p_wilcoxon_dino": float(p_dino),
            "dpsnr_mean_db": round(float((df.psnr_bo - df.psnr_def).mean()), 3),
            "best_fixed_variant": best_fixed,
            "clip_best_fixed_mean": round(fixed_means[best_fixed], 4),
            "clip_adaptive_mean": round(float(df.clip_bo.mean()), 4),
            "winner_default_frac": round(float((df.winner == "original").mean()), 3),
            "auroc_cross_metric_fragility": round(float(auroc_x), 3),
        }
        if "lpips_def" in df:
            rec["lpips_cut_pct"] = round(
                100 * (1 - df.lpips_bo.mean() / df.lpips_def.mean()), 2)
        out.append(rec)
        print(rec, flush=True)
    pd.DataFrame(out).to_csv(AN / "validate_summary.csv", index=False)
    # winner histogram across tiers
    hists = {}
    for tier in TIERS:
        df = pd.read_csv(AN / f"validate_{tier}.csv")
        hists[tier] = df.winner.value_counts(normalize=True).round(3).to_dict()
    print("winner distribution:", hists)
    pd.DataFrame(hists).to_csv(AN / "validate_winners.csv")


if __name__ == "__main__":
    main()
