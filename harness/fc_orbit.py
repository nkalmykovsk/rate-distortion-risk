#!/usr/bin/env python3
"""False-certainty pilot harness (paper: Rate-Distortion-Risk).

Phase A (generate): for each image build a benign orbit, encode-decode with a
codec, store reconstructions + payloads + manifest.
Phase B (measure): DINOv2 semantic distances, token Hamming, face-identity and
OCR risk on eligible images -> one master CSV per codec.

Protocol (pre-registered): orbit K=6 benign transforms; held-out received
condition = JPEG-90 resave (never in the orbit); determinism verified
bit-exactly; 512x512 center-fit inputs.
"""
import argparse
import io
import zlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps

ROOT = Path("/app/fc-pilot")
Image.MAX_IMAGE_PIXELS = None
DEV = "cuda" if torch.cuda.is_available() else "cpu"

ORBIT = ("gauss1", "jpeg95", "bright_p1", "bright_m1", "shift1", "resize1")
SPECIAL = ("original", "holdout_jpeg90", "gen2")


# ------------------------------------------------------------ transforms
def make_variant(img: Image.Image, kind: str, seed: int) -> Image.Image:
    a = np.asarray(img, dtype=np.uint8)
    if kind == "original":
        return img
    if kind == "gauss1":
        rng = np.random.default_rng(seed)
        return Image.fromarray(
            np.clip(a.astype(np.float32) + rng.normal(0, 1.0, a.shape), 0, 255)
            .astype(np.uint8))
    if kind in ("jpeg95", "holdout_jpeg90"):
        q = 95 if kind == "jpeg95" else 90
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q, subsampling=0)
        buf.seek(0)
        return Image.open(buf).convert("RGB").copy()
    if kind == "bright_p1":
        return ImageEnhance.Brightness(img).enhance(1.01)
    if kind == "bright_m1":
        return ImageEnhance.Brightness(img).enhance(0.99)
    if kind == "shift1":
        s = np.empty_like(a)
        s[:, 1:] = a[:, :-1]
        s[:, 0] = a[:, 0]
        return Image.fromarray(s)
    if kind == "resize1":
        return img.resize((507, 507), Image.Resampling.BILINEAR).resize(
            (512, 512), Image.Resampling.BILINEAR)
    raise ValueError(kind)


# ---------------------------------------------------------------- codecs
class CodLite:
    def __init__(self, rate: str):
        sys.path.insert(0, str(ROOT / "repos/GenCodec/CoD_Lite"))
        from finetuned_one_step_codec.inference import load_net
        ck = ROOT / f"ckpts/CoD_Lite_bpp_{rate}.pt"
        yml = ROOT / f"ckpts/CoD_Lite_bpp_{rate}.yaml"
        self.net = load_net(str(ck), str(yml))
        self.name = f"codlite_{rate}"

    def code(self, img: Image.Image):
        from torchvision.transforms.functional import to_tensor
        x = to_tensor(img).unsqueeze(0).cuda()
        h, w = x.shape[-2:]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            stream = bytes(self.net.compress(x))
            cond = self.net.decompress(list(stream), h, w, "cuda")
            out = self.net.inference(torch.zeros_like(x), cond=cond)
        out = ((out.float().clamp(-1, 1) + 1) * 127.5).round().byte()[0]
        return stream, Image.fromarray(out.permute(1, 2, 0).cpu().numpy())


class CompressAICodec:
    def __init__(self, arch: str, q: int):
        from compressai.zoo import cheng2020_anchor, mbt2018_mean
        zoo = {"cheng2020": cheng2020_anchor, "mbt2018m": mbt2018_mean}
        self.net = zoo[arch](quality=q, pretrained=True).eval().to(DEV)
        self.name = f"{arch}_q{q}"

    def code(self, img: Image.Image):
        x = torch.from_numpy(np.asarray(img, np.float32) / 255.0
                             ).permute(2, 0, 1).unsqueeze(0).to(DEV)
        with torch.no_grad():
            enc = self.net.compress(x)
            dec = self.net.decompress(enc["strings"], enc["shape"])
        stream = b"".join(s[0] for s in enc["strings"])
        out = (dec["x_hat"].clamp(0, 1)[0] * 255).round().byte()
        return stream, Image.fromarray(out.permute(1, 2, 0).cpu().numpy())


class MSILLM:
    """MS-ILLM (Muckley et al., ICML 2023) via neuralcompression zoo."""

    def __init__(self, q: int):
        from neuralcompression.zoo import (msillm_quality_1, msillm_quality_2,
                                           msillm_quality_3)
        zoo = {1: msillm_quality_1, 2: msillm_quality_2, 3: msillm_quality_3}
        self.net = zoo[q](pretrained=True).eval().to(DEV)
        if hasattr(self.net, "update"):
            self.net.update()
        if hasattr(self.net, "update_tensor_devices"):
            self.net.update_tensor_devices("compress")
        self.name = f"msillm_q{q}"

    @staticmethod
    def _flatten(strings):
        out = []
        for s in strings:
            if isinstance(s, (list, tuple)):
                out += MSILLM._flatten(s)
            elif isinstance(s, bytes):
                out.append(s)
        return out

    def code(self, img: Image.Image):
        x = torch.from_numpy(np.asarray(img, np.float32) / 255.0
                             ).permute(2, 0, 1).unsqueeze(0).to(DEV)
        with torch.no_grad():
            try:
                enc = self.net.compress(x, force_cpu=False)
                dec = self.net.decompress(enc, force_cpu=False)
            except TypeError:
                enc = self.net.compress(x)
                dec = self.net.decompress(enc)
        if isinstance(enc, dict):
            parts = enc.get("strings", [])
        else:
            parts = (list(getattr(enc, "latent_strings", []) or [])
                     + list(getattr(enc, "hyper_latent_strings", []) or [])
                     or getattr(enc, "strings", None) or [])
        stream = b"".join(self._flatten(parts))
        xh = dec["x_hat"] if isinstance(dec, dict) else dec
        if hasattr(xh, "sample"):
            xh = xh.sample
        out = (xh.clamp(0, 1)[0] * 255).round().byte()
        return stream, Image.fromarray(out.permute(1, 2, 0).cpu().numpy())


class JPEGCodec:
    def __init__(self, q: int):
        self.q = q
        self.name = f"jpeg_q{q}"

    def code(self, img: Image.Image):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.q)
        stream = buf.getvalue()
        buf.seek(0)
        return stream, Image.open(buf).convert("RGB").copy()


def build_codec(spec: str):
    kind, _, arg = spec.partition(":")
    if kind == "codlite":
        return CodLite(arg)
    if kind in ("cheng2020", "mbt2018m"):
        return CompressAICodec(kind, int(arg))
    if kind == "msillm":
        return MSILLM(int(arg))
    if kind == "jpeg":
        return JPEGCodec(int(arg))
    raise ValueError(spec)


# ---------------------------------------------------------------- phase A
def bit_change(a: bytes, b: bytes) -> float:
    n = max(len(a), len(b))
    a, b = a.ljust(n, b"\0"), b.ljust(n, b"\0")
    return sum((x ^ y).bit_count() for x, y in zip(a, b)) / max(8 * n, 1)


def phase_a(codec_spec: str, list_file: str, out_root: str, limit: int = 0):
    codec = build_codec(codec_spec)
    out = Path(out_root) / codec.name
    out.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in Path(list_file).read_text().split()]
    if limit:
        paths = paths[:limit]
    rows = []
    t0 = time.time()
    for i, src in enumerate(paths):
        try:
            img = ImageOps.fit(Image.open(src).convert("RGB"), (512, 512),
                               Image.Resampling.LANCZOS)
        except Exception:
            continue
        stem = src.stem
        d = out / stem
        d.mkdir(exist_ok=True)
        img.save(d / "input_original.png")
        streams = {}
        for kind in ("original",) + ORBIT + ("holdout_jpeg90",):
            v = make_variant(img, kind, seed=zlib.crc32(stem.encode()) % 2**31 + 7)
            s, rec = codec.code(v)
            streams[kind] = s
            rec.save(d / f"recon_{kind}.png")
            rows.append({"image": stem, "variant": kind,
                         "payload_bytes": len(s),
                         "ham_vs_orig": bit_change(streams["original"], s)})
        # determinism + second generation
        s2, rec2 = codec.code(img)
        det = int(s2 == streams["original"])
        det_pix = int(np.array_equal(
            np.asarray(rec2), np.asarray(
                Image.open(d / "recon_original.png").convert("RGB"))))
        g2s, g2 = codec.code(Image.open(d / "recon_original.png").convert("RGB"))
        g2.save(d / "recon_gen2.png")
        rows.append({"image": stem, "variant": "gen2", "payload_bytes": len(g2s),
                     "ham_vs_orig": bit_change(streams["original"], g2s),
                     "deterministic": det,
                     "bitstream_deterministic": det,
                     "pixel_deterministic": det_pix})
        if i % 100 == 0:
            print(f"[{codec.name}] {i}/{len(paths)} "
                  f"({(time.time()-t0)/max(i,1):.2f}s/img)", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    print(f"[{codec.name}] DONE {len(paths)} images", flush=True)


# ---------------------------------------------------------------- phase B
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
        return torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy()


def dcos(a, b):
    return float(1.0 - (a * b).sum())


def phase_b(codec_dir: str):
    import pandas as pd
    cdir = Path(codec_dir)
    man = pd.read_csv(cdir / "manifest.csv")
    dino = Dino()
    try:
        from facenet_pytorch import MTCNN, InceptionResnetV1
        mtcnn = MTCNN(keep_all=False, device=DEV)
        facenet = InceptionResnetV1(pretrained="vggface2").eval().to(DEV)
    except Exception as e:
        mtcnn = facenet = None
        print("face models unavailable:", e, flush=True)

    rows = []
    img_dirs = sorted(p for p in cdir.iterdir() if p.is_dir())
    for i, d in enumerate(img_dirs):
        try:
            x = Image.open(d / "input_original.png").convert("RGB")
            recs = {k: Image.open(d / f"recon_{k}.png").convert("RGB")
                    for k in ("original",) + ORBIT + ("holdout_jpeg90", "gen2")}
        except Exception:
            continue
        embs = dino.embed([x] + list(recs.values()))
        ex, er = embs[0], dict(zip(recs.keys(), embs[1:]))
        orbit_d = [dcos(er[k], er["original"]) for k in ORBIT]
        row = {
            "image": d.name,
            "e0": dcos(ex, er["original"]),
            "S_max": max(orbit_d), "S_med": float(np.median(orbit_d)),
            "r_recv": dcos(ex, er["holdout_jpeg90"]),
            "instab_recv": dcos(er["original"], er["holdout_jpeg90"]),
            "gen2_drift": dcos(er["original"], er["gen2"]),
        }
        for k, v in zip(ORBIT, orbit_d):
            row[f"d_{k}"] = v
        # face identity risk on eligible images
        if mtcnn is not None:
            try:
                box, prob = mtcnn.detect(x)
                if box is not None and prob[0] is not None and prob[0] > 0.95:
                    b = box[0]
                    if min(b[2] - b[0], b[3] - b[1]) >= 96:
                        crops = [im.crop(b).resize((160, 160)) for im in
                                 (x, recs["original"], recs["holdout_jpeg90"])]
                        t = torch.stack([torch.from_numpy(
                            np.asarray(c, np.float32)).permute(2, 0, 1)
                            for c in crops]).to(DEV)
                        f = facenet((t - 127.5) / 128.0)
                        f = torch.nn.functional.normalize(f, dim=1)
                        row["face_d0"] = float(1 - (f[0] * f[1]).sum())
                        row["face_drecv"] = float(1 - (f[0] * f[2]).sum())
            except Exception:
                pass
        # OCR risk on eligible images
        try:
            import pytesseract
            t_orig = "".join(ch for ch in pytesseract.image_to_string(x)
                             if ch.isalnum())
            if len(t_orig) >= 12:
                def cer(s):
                    t = "".join(ch for ch in pytesseract.image_to_string(s)
                                if ch.isalnum())
                    import difflib
                    return 1.0 - difflib.SequenceMatcher(None, t_orig, t).ratio()
                row["ocr_cer0"] = cer(recs["original"])
                row["ocr_cer_recv"] = cer(recs["holdout_jpeg90"])
        except Exception:
            pass
        rows.append(row)
        if i % 100 == 0:
            print(f"[measure] {i}/{len(img_dirs)}", flush=True)
    df = pd.DataFrame(rows)
    man_orig = man[man.variant != "original"][
        ["image", "variant", "ham_vs_orig"]]
    ham = man_orig.pivot_table(index="image", columns="variant",
                               values="ham_vs_orig")
    ham.columns = [f"ham_{c}" for c in ham.columns]
    df = df.merge(ham.reset_index(), on="image", how="left")
    det = man[man.variant == "gen2"][["image", "deterministic"]]
    df = df.merge(det, on="image", how="left")
    df.to_csv(cdir / "measures.csv", index=False)
    print(f"[measure] wrote {len(df)} rows -> {cdir}/measures.csv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("generate")
    a.add_argument("--codec", required=True)
    a.add_argument("--list", required=True)
    a.add_argument("--out", default=str(ROOT / "runs"))
    a.add_argument("--limit", type=int, default=0)
    b = sub.add_parser("measure")
    b.add_argument("--dir", required=True)
    args = ap.parse_args()
    if args.cmd == "generate":
        phase_a(args.codec, args.list, args.out, args.limit)
    else:
        phase_b(args.dir)
