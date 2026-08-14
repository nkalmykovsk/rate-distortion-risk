#!/usr/bin/env python3
"""Round-8: comprehensive fail-fast verification for the StableCodec driver.

Modes:
  post_compress <tag>: for every stage folder: rec AND bin contain exactly
                         the imagelist ID set (no missing, no extras, no
                         duplicates) and every payload is finite and > 0.
  post_manifest <tag>: manifest has exactly the expected variant set, one
                         row per (image, variant), finite nonzero payloads,
                         and measures/postdec row counts match.
Exits nonzero on the first violation.
"""
import sys
from pathlib import Path

FP = Path("/app/fc-pilot")
MODE, TAG = sys.argv[1], sys.argv[2]
IDS = {Path(l).stem for l in FP.joinpath("imagelist.txt").read_text().split()}
STAGES = ["original", "gauss1", "jpeg95", "bright_p1", "bright_m1", "shift1",
          "resize1", "holdout_jpeg90", "det2", "gen2"]


def die(msg):
    print(f"VERIFY FAIL: {msg}", flush=True)
    sys.exit(1)


if MODE == "post_compress":
    root = FP / f"sc_out_{TAG}"
    for st in STAGES:
        for kind in ("rec", "bin"):
            files = list((root / st / kind).iterdir())
            stems = [f.name.split(".")[0] for f in files]
            if len(stems) != len(set(stems)):
                die(f"{st}/{kind}: duplicate IDs")
            missing = IDS - set(stems)
            extra = set(stems) - IDS
            if missing or extra:
                die(f"{st}/{kind}: missing={len(missing)} extra={len(extra)}")
            if kind == "bin":
                for f in files:
                    if f.stat().st_size <= 0:
                        die(f"{st}/bin/{f.name}: empty payload")
    print(f"VERIFY OK post_compress {TAG}: {len(IDS)} IDs x {len(STAGES)} "
          f"stages, rec+bin exact, payloads > 0", flush=True)

elif MODE == "post_manifest":
    import numpy as np
    import pandas as pd
    root = FP / f"runs/stablecodec_{TAG}"
    man = pd.read_csv(root / "manifest.csv")
    want_var = {"original", "gauss1", "jpeg95", "bright_p1", "bright_m1",
                "shift1", "resize1", "gen2"}
    if set(man.variant.unique()) != want_var:
        die(f"manifest variants {sorted(man.variant.unique())}")
    if man.duplicated(["image", "variant"]).any():
        die("manifest duplicate (image, variant) rows")
    got_pairs = set(zip(man.image.astype(str), man.variant))
    want_pairs = {(i, v) for i in IDS for v in want_var}
    if got_pairs != want_pairs:
        die(f"manifest not the full 867x8 product: "
            f"missing={len(want_pairs - got_pairs)} "
            f"extra={len(got_pairs - want_pairs)}")
    if not (man.payload_bytes > 0).all() \
            or not np.isfinite(man.payload_bytes).all():
        die("manifest payload not finite/nonzero")
    if not np.isfinite(man.ham_vs_orig.dropna()).all():
        die("manifest ham_vs_orig not finite")
    m = pd.read_csv(root / "measures.csv")
    p = pd.read_csv(root / "postdec.csv")
    core = {"measures": ["e0", "S_max", "S_med", "r_recv", "instab_recv",
                         "gen2_drift"],
            "postdec": ["rp_pj90", "rp_pj70", "rp_pres075", "rp_pwebp80",
                        "rp_pdouble"]}
    for name, df in (("measures", m), ("postdec", p)):
        ids = set(df.image.astype(str))
        if ids != IDS or len(df) != len(IDS):
            die(f"{name}: not the exact unique 867-ID set "
                f"(rows={len(df)}, missing={len(IDS - ids)}, "
                f"extra={len(ids - IDS)})")
        cols = [c for c in core[name] if c in df.columns]
        if len(cols) != len(core[name]):
            die(f"{name}: missing core columns "
                f"{set(core[name]) - set(df.columns)}")
        if not np.isfinite(df[cols].to_numpy()).all():
            die(f"{name}: non-finite values in core columns {cols}")
        # face_*/ocr_* columns are intentionally sparse (subset of images)
    g = man[man.variant == "gen2"]
    if g.bitstream_deterministic.mean() != 1.0:
        die("bitstream determinism < 1.0")
    print(f"VERIFY OK post_manifest {TAG}: manifest/measures/postdec exact, "
          f"bitstream det 1.0, pixel det {g.pixel_deterministic.mean():.4f}",
          flush=True)
else:
    die(f"unknown mode {MODE}")
