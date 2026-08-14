#!/usr/bin/env python3
"""Round-4/6 (d): REAL 4-bit quantization (serialized blob round trip) of the direct-error map (E6 claim).

Protocol identical to fc_spatial3: target = top-decile DINO patches of the
delivered error d(x, PJ90(C(x))), 16x16 token grid, both CoD-Lite tiers.
For each image: Bdir float AUROC vs 4-bit-quantized AUROC (per-map min/max
uniform quantizer, min/max stored as 2 float16 = 4 B metadata), plus the
actual serialized size (128 B raw nibbles; zlib as an entropy proxy).
"""
import io
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
DEV = "cuda"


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


def serialize4(m):
    """Pack the 256-entry map into an ACTUAL 132-byte blob:
    2 x float16 endpoints (4 B) + 128 B of 4-bit codes."""
    lo, hi = np.float16(m.min()), np.float16(m.max())
    rng = max(float(hi) - float(lo), 1e-9)
    q = np.clip(np.round((m - float(lo)) / rng * 15), 0, 15).astype(np.uint8)
    blob = np.array([lo, hi], dtype=np.float16).tobytes() \
        + (q[0::2] << 4 | q[1::2]).tobytes()
    assert len(blob) == 132, len(blob)
    return blob


def deserialize4(blob):
    lo, hi = np.frombuffer(blob[:4], dtype=np.float16).astype(np.float64)
    rng = max(hi - lo, 1e-9)
    b = np.frombuffer(blob[4:], dtype=np.uint8)
    q = np.empty(256, np.uint8)
    q[0::2], q[1::2] = b >> 4, b & 0x0F
    return lo + q / 15.0 * rng


def main():
    from sklearn.metrics import roc_auc_score
    dino = DinoPatch()
    for tier in ("codlite_0_0039", "codlite_0_0312"):
        rows = []
        dirs = sorted(p for p in (RUNS / tier).iterdir() if p.is_dir())
        for i, d in enumerate(dirs):
            try:
                x = Image.open(d / "input_original.png").convert("RGB")
                r0 = Image.open(d / "recon_original.png").convert("RGB")
            except Exception:
                continue
            T = dino.tokens([x, pj90(r0), r0])
            tx, tdel, tr0 = T[0], T[1], T[2]
            target = (1 - (tdel * tx).sum(-1)).cpu().numpy()
            Bdir = (1 - (tr0 * tx).sum(-1)).cpu().numpy()
            y = (target > np.quantile(target, 0.9)).astype(int)
            if y.sum() in (0, len(y)):
                continue
            blob = serialize4(Bdir)
            dq = deserialize4(blob)
            rows.append({"image": d.name,
                         "auroc_float": roc_auc_score(y, Bdir),
                         "auroc_4bit": roc_auc_score(y, dq),
                         "bytes_raw": len(blob),
                         "bytes_zlib": len(zlib.compress(blob, 9))})
            if i % 200 == 0:
                print(tier, i, flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(AN / f"e6d_quantized_{tier}.csv", index=False)
        print(f"SUMMARY {tier}: n={len(df)} "
              f"AUROC float={df.auroc_float.mean():.4f} "
              f"4bit={df.auroc_4bit.mean():.4f} "
              f"raw={df.bytes_raw.mean():.0f}B "
              f"zlib={df.bytes_zlib.mean():.1f}B "
              f"bpp_raw={df.bytes_raw.mean() * 8 / 512 / 512:.5f}", flush=True)


if __name__ == "__main__":
    main()
