#!/usr/bin/env python3
"""Render the README concept figure (data/gallery/00_concept.jpg).

One image (COCO val 000000090284) carries the whole argument:
  (a) at a fixed rate, imperceptibly perturbed inputs decode to different
      invented content (tiles cropped from the released orbit strip
      data/gallery/03_text_pseudoglyphs_codlite0039.jpg);
  (b) with more bits the image converges to the original and
  (c) the face never does (original + the four ladder decodes; regenerate
      the decodes with fig_ladder_strip.py, sha256-verified checkpoints);
  (d) the deployment certificate: shipped fraction and measured marginal
      harm per target alpha, means over the 40 splits of
      data/analysis/bench_v3_single.csv. No number is typed in by hand;
      panel (d) is recomputed from the CSV on every run.

Usage:
  python3 fig_concept.py --input input_original.png --recons-dir recons \
      [--release-root ..] [--out data/gallery/00_concept.jpg]
`--input` is the 512x512 center-fit original of 000000090284 (fc_variants.py);
`--recons-dir` holds recon_0_0039/0_0156/0_0312/0_1250.png from
fig_ladder_strip.py. Text uses only ASCII (plus the Greek alpha).
"""
import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RATES = ["0_0039", "0_0156", "0_0312", "0_1250"]
BPP = {"0_0039": "0.0039 bpp", "0_0156": "0.0156 bpp",
       "0_0312": "0.0312 bpp", "0_1250": "0.125 bpp"}
W, M, GAP, NCOL = 1920, 16, 8, 5
TW = (W - 2 * M - (NCOL - 1) * GAP) // NCOL
COLX = [M + i * (TW + GAP) for i in range(NCOL)]
ZH = round(TW * 100 / 512)
FACE = (352, 60, 512, 220)          # the fig_ladder_strip.py face box
ZOOM512 = (0, 6, 512, 106)          # the fig_ladder_strip.py banner box
INK, SUB, RED = (20, 20, 20), (105, 105, 105), (170, 40, 40)
BLUE, BLUET, REDBAR = (120, 170, 220), (50, 90, 140), (220, 120, 110)


def font(size, bold=False):
    for c in (["/System/Library/Fonts/Helvetica.ttc"] if not bold else []) + \
            ["/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf"
             % ("-Bold" if bold else "")]:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--release-root", default=str(here.parent))
    ap.add_argument("--input", required=True,
                    help="512x512 center-fit original PNG of 000000090284")
    ap.add_argument("--recons-dir", required=True,
                    help="dir with recon_<rate>.png from fig_ladder_strip.py")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rel = Path(a.release_root)
    out = a.out or str(rel / "data/gallery/00_concept.jpg")

    # certificate numbers: means over the 40 splits, straight from the CSV
    groups = defaultdict(list)
    with open(rel / "data/analysis/bench_v3_single.csv") as f:
        for row in csv.DictReader(f):
            groups[row["alpha"]].append(row)
    cert = []
    for al in ["0.02", "0.05", "0.1"]:
        rows = groups[al]
        ship = sum(float(r["ship"]) for r in rows) / len(rows)
        harm = sum(float(r["marginal"]) for r in rows) / len(rows)
        cert.append((float(al), ship, harm))

    # source tiles
    strip = Image.open(
        rel / "data/gallery/03_text_pseudoglyphs_codlite0039.jpg").convert("RGB")
    # strip geometry: 22 px header, five 360x360 tiles, 4 px gaps
    orbit = [strip.crop((i * 364, 22, i * 364 + 360, 382)) for i in range(5)]
    orbit_zoom = [t.crop((0, 4, 360, 75)) for t in orbit]
    orig = Image.open(a.input).convert("RGB")
    ladder = [orig] + [Image.open(Path(a.recons_dir) / f"recon_{r}.png"
                                  ).convert("RGB") for r in RATES]
    ladder_zoom = [t.crop(ZOOM512) for t in ladder]
    faces = [t.crop(FACE) for t in ladder]

    img = Image.new("RGB", (W, 2100), "white")
    d = ImageDraw.Draw(img)
    y = 14

    def header(txt, subs=()):
        nonlocal y
        d.text((M, y), txt, font=font(29, True), fill=INK)
        y += 40
        for s in subs:
            d.text((M, y), s, font=font(21), fill=SUB)
            y += 31

    def tile_labels(labels):
        nonlocal y
        for i, lab in enumerate(labels):
            d.text((COLX[i] + 2, y), lab, font=font(22), fill=INK)
        y += 30

    def tile_row(tiles, h):
        nonlocal y
        for i, t in enumerate(tiles):
            img.paste(t.resize((TW, h), Image.LANCZOS), (COLX[i], y))
        y += h

    d.text((M, y), "False certainty in generative image compression, on one image",
           font=font(33, True), fill=INK)
    d.text((W - M - 620, y + 8), "CoD-Lite (one-step diffusion), COCO val 000000090284",
           font=font(20), fill=SUB)
    y += 52

    header("(a)  One rate (0.0039 bpp): imperceptible input changes decode to different content",
           ["every output is the deterministic, fully confident decode of its input; "
            "the differences are content the codec invented"])
    tile_labels(["input x", "shipped C(x)", "C(x + noise 1/255)",
                 "C(x, +1% exposure)", "C(x, resampled)"])
    tile_row(orbit, TW)
    y += 4
    tile_row(orbit_zoom, ZH)
    y += 30

    header("(b)  More bits: the image converges to the original...",
           ["the same image through all four CoD-Lite rates; the invented banner text "
            "returns to \"adidas\""])
    tile_labels(["original"] + [BPP[r] for r in RATES])
    tile_row(ladder, TW)
    y += 4
    tile_row(ladder_zoom, ZH)
    y += 30

    header("(c)  ...but the face never does: a plausible face is synthesized at every rate",
           ["face crop of the same ladder; at 0.125 bpp the whole image is a "
            "4096-byte payload, identity cannot fit"])
    fh = 240
    for i, fc in enumerate(faces):
        fx = COLX[i] + (TW - fh) // 2
        img.paste(fc.resize((fh, fh), Image.LANCZOS), (fx, y))
        d.rectangle([fx, y, fx + fh - 1, y + fh - 1], outline=(200, 200, 200))
    y += fh + 30

    header("(d)  The certificate: shipped harm provably <= α (conformal risk control)",
           ["routing on the sender's own decode-error score e0 at 0.0039 bpp; "
            "certified: the marginal harm rate of shipped images stays <= α",
            "bars: means over the 40 calibration/test splits of "
            "data/analysis/bench_v3_single.csv (paper E3)"])
    bar_x0, bar_x1, xmax = 320, 1690, 40.0

    def bx(v):
        return bar_x0 + (bar_x1 - bar_x0) * v / xmax

    rowh, bh1, bh2 = 62, 22, 14
    for al, ship, harm in cert:
        ap_, sp, hp = al * 100, ship * 100, harm * 100
        d.text((M + 8, y + 8), "target α = %.0f%%" % ap_, font=font(23, True), fill=INK)
        d.rectangle([bx(0), y + 4, bx(sp), y + 4 + bh1], fill=BLUE)
        d.text((bx(sp) + 8, y + 5), "ships %.1f%% of images" % sp, font=font(21), fill=BLUET)
        d.rectangle([bx(0), y + 8 + bh1, bx(hp), y + 8 + bh1 + bh2], fill=REDBAR)
        d.text((bx(max(hp, ap_)) + 26, y + 5 + bh1),
               "harm %.2f%%  <=  α = %.0f%%" % (hp, ap_), font=font(21), fill=RED)
        for yy in range(y + 2, y + 10 + bh1 + bh2, 6):
            d.line([bx(ap_), yy, bx(ap_), yy + 3], fill=INK, width=2)
        y += rowh
    for v in [0, 10, 20, 30, 40]:
        d.line([bx(v), y + 2, bx(v), y + 8], fill=SUB)
        d.text((bx(v) - 8, y + 10), "%d%%" % v, font=font(18), fill=SUB)
    d.line([bx(0), y + 2, bx(xmax), y + 2], fill=SUB)
    y += 38

    d.text((M, y), "All panels are real decodes of COCO val 000000090284 (CC BY 2.0, "
                   "data/analysis/gallery_attribution.csv); nothing is illustrative.",
           font=font(18), fill=SUB)
    y += 26
    d.text((M, y), "(a) tiles from data/gallery/03_text_pseudoglyphs_codlite0039.jpg; "
                   "(b, c) decodes regenerated with the public sha256-verified checkpoints "
                   "(harness/fig_ladder_strip.py).", font=font(18), fill=SUB)
    y += 34

    img.crop((0, 0, W, y)).save(out, quality=93)
    print("saved", out)


if __name__ == "__main__":
    main()
