#!/usr/bin/env python3
"""Regenerate the rate-ladder gallery figures (08_rate_ladder_codlite.jpg,
09_face_resynthesis_codlite.jpg): one image decoded at all four CoD-Lite
rates, full-frame strip with a banner zoom, plus the face-crop strip.

The decodes reproduce the measurement semantics of fc_orbit.py exactly
(compress -> decompress -> inference under bf16 autocast; DINOv2-base
pooled cosine for e0) and the script refuses to run on checkpoints whose
sha256 differs from data/analysis/checkpoint_hashes_v4.txt, so the figure
stays consistent with the released tables. CPU works (minutes per rate);
CUDA is used when available. On CPU/GPU the decodes differ within device
numerics; e0 shifts in the third decimal.

Checkpoints and vendor code are public: github.com/microsoft/GenCodec
(CoD_Lite; weights on Hugging Face, zhaoyangjia/CoD_Lite).

Usage:
  FC_CKPTS=/path/to/ckpts FC_VENDOR=/path/to/GenCodec/CoD_Lite \
      python3 fig_ladder_strip.py --image input_original.png --out-dir .
The input is the 512x512 center-fit PNG (see fc_variants.py). The crop
boxes default to the shipped example (COCO val 000000090284).
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

RATES = ["0_0039", "0_0156", "0_0312", "0_1250"]
BPP = {"0_0039": "0.0039", "0_0156": "0.0156",
       "0_0312": "0.0312", "0_1250": "0.125"}
SHA256 = {  # data/analysis/checkpoint_hashes_v4.txt
    "0_0039": "1a5a25902ac3eafe7f52f271ad6dbbdaa727846731bdeb00001e7266cc86f596",
    "0_0156": "f6ff74ee293efe22f142837b7a5919023cf67c23b0310c48b6d085396a018ef6",
    "0_0312": "af74235d4ec4485c425bb6de93354d0a3abfc6f060cac350c2a7ea3dbd65e0ca",
    "0_1250": "3db507c942d2b5230a75d1447b796387085a79454aa0c89d5989500d974fc133",
}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sha(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def font(size):
    for cand in ["/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(cand):
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def decode(ckpts, vendor, rate, x):
    import yaml
    from omegaconf import OmegaConf
    sys.path.insert(0, str(vendor))
    from cod.utils.test_utils import instantiate_class, load_model
    ck = ckpts / f"CoD_Lite_bpp_{rate}.pt"
    got = sha(ck)
    if got != SHA256[rate]:
        sys.exit(f"checkpoint mismatch for {rate}: {got[:16]} != recorded")
    cfg = OmegaConf.create(yaml.safe_load(open(ck.with_suffix(".yaml"))))
    net = instantiate_class(cfg.model.net)
    if DEV == "cuda":
        net = net.cuda()
    net = load_model(torch.load(ck, map_location="cpu"), net, prefix="net.")
    net.eval()
    h, w = x.shape[-2:]
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        stream = bytes(net.compress(x.to(DEV)))
        cond = net.decompress(list(stream), h, w, DEV)
        y = net.inference(torch.zeros_like(x, device=DEV), cond=cond)
    y = ((y.float().clamp(-1, 1) + 1) * 127.5).round().byte()[0]
    del net
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return len(stream), Image.fromarray(y.permute(1, 2, 0).cpu().numpy())


class Dino:
    def __init__(self):
        from transformers import Dinov2Model
        self.m = Dinov2Model.from_pretrained(
            "facebook/dinov2-base").eval().to(DEV)
        self.mean = torch.tensor([0.485, 0.456, 0.406]
                                 ).view(1, 3, 1, 1).to(DEV)
        self.std = torch.tensor([0.229, 0.224, 0.225]
                                ).view(1, 3, 1, 1).to(DEV)

    @torch.no_grad()
    def embed(self, im):
        x = torch.from_numpy(np.asarray(
            im.resize((224, 224), Image.Resampling.BICUBIC),
            np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEV)
        f = self.m(pixel_values=(x - self.mean) / self.std).pooler_output
        return torch.nn.functional.normalize(
            f.float(), dim=1)[0].cpu().numpy()


def strip(panels, zoom_box, footer, out, w=512, zh=185):
    hdr, gap, ftr = 46, 6, 64
    sheet = Image.new("RGB", (len(panels) * (w + gap) - gap,
                              hdr + w + (gap + zh if zoom_box else 0) + ftr),
                      "white")
    d = ImageDraw.Draw(sheet)
    for i, (img, lab, tag) in enumerate(panels):
        img = img.convert("RGB").resize((w, w))
        x = i * (w + gap)
        d.text((x + 6, 10), lab, font=font(24), fill="black")
        if tag:
            d.text((x + 300, 10), tag, font=font(24), fill=(190, 40, 40))
        sheet.paste(img, (x, hdr))
        if zoom_box:
            sheet.paste(img.crop(zoom_box).resize((w, zh)),
                        (x, hdr + w + gap))
    y = hdr + w + (gap + zh if zoom_box else 0) + 8
    for j, line in enumerate(footer):
        d.text((6, y + 27 * j), line, font=font(21),
               fill="black" if j == 0 else (90, 90, 90))
    sheet.save(out, quality=90)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="512x512 center-fit PNG")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--face-box", default="352,60,512,220")
    ap.add_argument("--zoom-box", default="0,6,512,106")
    a = ap.parse_args()
    ckpts = Path(os.environ.get("FC_CKPTS", "ckpts"))
    vendor = Path(os.environ.get("FC_VENDOR", "GenCodec/CoD_Lite"))
    out = Path(a.out_dir)
    fb = tuple(int(v) for v in a.face_box.split(","))
    zb = tuple(int(v) for v in a.zoom_box.split(","))

    from torchvision.transforms.functional import to_tensor
    img = Image.open(a.image).convert("RGB")
    if img.size != (512, 512):
        sys.exit(f"expected 512x512 center-fit input, got {img.size}")
    x = to_tensor(img).unsqueeze(0)

    dino = Dino()
    ref = dino.embed(img)
    panels = [(img, "original", "")]
    for rate in RATES:
        nbytes, r = decode(ckpts, vendor, rate, x)
        e0 = float(1.0 - (ref * dino.embed(r)).sum())
        tag = "reject, escalate" if rate == "0_0039" else ""
        panels.append((r, f"{BPP[rate]} bpp    e0 = {e0:.3f}", tag))
        print(f"{BPP[rate]} bpp: payload {nbytes} bytes, e0 = {e0:.3f}",
              flush=True)

    strip(panels, zb,
          ["The same image through all four CoD-Lite rates.",
           "Decodes verified against data/analysis/checkpoint_hashes_v4.txt;"
           " cf. data/runs/codlite_*/measures.csv."],
          out / "08_rate_ladder_codlite.jpg")
    face = [(p.convert("RGB").resize((512, 512)).crop(fb), lab.split("    ")[0]
             if i < 4 else lab, "") for i, (p, lab, _) in enumerate(panels)]
    strip(face, None,
          ["Face crop of the same ladder: a plausible face is synthesized"
           " at every rate rather than transmitted."],
          out / "09_face_resynthesis_codlite.jpg", w=320)


if __name__ == "__main__":
    main()
