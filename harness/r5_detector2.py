#!/usr/bin/env python3
"""Round-5b: ORBIT-level detector instability (task-grounded false certainty).

For each codec: DETR detections on the shipped reconstruction C(x) vs the
reconstructions of two benign orbit members, C(x+noise) and C(resample(x)).
TC = 1 - F1 (class + IoU >= 0.5, score >= 0.7) between the two object sets.
A distortion codec should give TC ~ 0 (recons barely move); a generative
codec that re-invents content should flip detected objects.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, "/app/fc-pilot/harness")
from r5_detector import Detr, task_change

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
CODECS = ["codlite_0_0039", "codlite_0_0312", "stablecodec_ft4",
          "msillm_q1", "mbt2018m_q1", "jpeg_q10"]


def main():
    det = Detr()
    summary = []
    for codec in CODECS:
        rows = []
        dirs = sorted(p for p in (RUNS / codec).iterdir() if p.is_dir())
        for i, d in enumerate(dirs):
            try:
                r0 = Image.open(d / "recon_original.png").convert("RGB")
                rg = Image.open(d / "recon_gauss1.png").convert("RGB")
                rr = Image.open(d / "recon_resize1.png").convert("RGB")
            except Exception:
                continue
            d0, dg, dr = det.detect([r0, rg, rr])
            tcg, ng = task_change(d0, dg)
            tcr, nr = task_change(d0, dr)
            rows.append({"image": d.name, "n_obj_r0": len(d0["labels"]),
                         "tc_gauss": tcg, "nchg_gauss": ng,
                         "tc_resize": tcr, "nchg_resize": nr})
            if i % 200 == 0:
                print(codec, i, flush=True)
        df = pd.DataFrame(rows).set_index("image")
        df.reset_index().to_csv(AN / f"task_orbit_{codec}.csv", index=False)
        has = df[df.n_obj_r0 > 0]
        s = {"codec": codec, "n": len(has),
             "tcg_med": round(float(has.tc_gauss.median()), 3),
             "tcg_any": round(float((has.nchg_gauss > 0).mean()), 3),
             "tcr_med": round(float(has.tc_resize.median()), 3),
             "tcr_any": round(float((has.nchg_resize > 0).mean()), 3)}
        summary.append(s)
        print("SUMMARY orbit-task", s, flush=True)
    pd.DataFrame(summary).to_csv(AN / "task_orbit_summary.csv", index=False)


if __name__ == "__main__":
    main()
