#!/usr/bin/env python3
"""Detector-grounded (task-level) validation, v1: input vs delivered.

Superseded by r5_detector2.py: comparing input against delivered mixes the
rate effect across codec families; use within-codec only.

DETR (facebook/detr-resnet-50, pure-PyTorch NMS-free) on input x vs the
DELIVERED reconstruction PJ90(C(x)). Task change TC = 1 - F1 between the two
detection sets (class match + IoU >= 0.5, score >= 0.7).

Outputs per codec: TC distribution, fraction with any object change,
AUROC of e0 / DINO delivered error (rp_pj90) for predicting top-decile TC.
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
DEV = "cuda"
CODECS = ["codlite_0_0039", "codlite_0_0312", "stablecodec_ft4",
          "msillm_q1", "mbt2018m_q1"]


def pj90(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, subsampling=0)
    buf.seek(0)
    return Image.open(buf).convert("RGB").copy()


class Detr:
    def __init__(self):
        from transformers import DetrForObjectDetection, DetrImageProcessor
        self.proc = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
        self.m = DetrForObjectDetection.from_pretrained(
            "facebook/detr-resnet-50").eval().to(DEV)

    @torch.no_grad()
    def detect(self, imgs, thr=0.7):
        inputs = self.proc(images=imgs, return_tensors="pt").to(DEV)
        out = self.m(**inputs)
        sizes = torch.tensor([im.size[::-1] for im in imgs]).to(DEV)
        res = self.proc.post_process_object_detection(
            out, target_sizes=sizes, threshold=thr)
        return [{"labels": r["labels"].cpu().numpy(),
                 "boxes": r["boxes"].cpu().numpy()} for r in res]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ar = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ar if ar > 0 else 0.0


def task_change(da, db):
    na, nb = len(da["labels"]), len(db["labels"])
    if na == 0 and nb == 0:
        return 0.0, 0
    used = np.zeros(nb, bool)
    tp = 0
    for i in range(na):
        best, bj = 0.0, -1
        for j in range(nb):
            if used[j] or da["labels"][i] != db["labels"][j]:
                continue
            v = iou(da["boxes"][i], db["boxes"][j])
            if v > best:
                best, bj = v, j
        if best >= 0.5:
            used[bj] = True
            tp += 1
    f1 = 2 * tp / (na + nb) if (na + nb) else 1.0
    return 1.0 - f1, max(na, nb) - tp


def main():
    from sklearn.metrics import roc_auc_score
    det = Detr()
    summary = []
    for codec in CODECS:
        rows = []
        dirs = sorted(p for p in (RUNS / codec).iterdir() if p.is_dir())
        for i, d in enumerate(dirs):
            try:
                x = Image.open(d / "input_original.png").convert("RGB")
                r0 = Image.open(d / "recon_original.png").convert("RGB")
            except Exception:
                continue
            dx, dr = det.detect([x, pj90(r0)])
            tc, nchg = task_change(dx, dr)
            rows.append({"image": d.name, "tc": tc, "n_changed": nchg,
                         "n_obj_x": len(dx["labels"])})
            if i % 200 == 0:
                print(codec, i, flush=True)
        df = pd.DataFrame(rows).set_index("image")
        m = pd.read_csv(RUNS / codec / "measures.csv").set_index("image")
        p = pd.read_csv(RUNS / codec / "postdec.csv").set_index("image")
        df = df.join(m[["e0", "S_max"]], how="inner").join(
            p[["rp_pj90"]], how="inner")
        df.reset_index().to_csv(AN / f"task_detector_{codec}.csv", index=False)
        has = df[df.n_obj_x > 0]
        y = (has.tc > has.tc.quantile(0.9)).astype(int)
        s = {"codec": codec, "n_withobj": len(has),
             "tc_med": round(float(has.tc.median()), 4),
             "frac_anychange": round(float((has.n_changed > 0).mean()), 4),
             "auroc_e0": round(roc_auc_score(y, has.e0), 3) if y.nunique() > 1 else np.nan,
             "auroc_rp": round(roc_auc_score(y, has.rp_pj90), 3) if y.nunique() > 1 else np.nan}
        summary.append(s)
        print("SUMMARY task", s, flush=True)
    pd.DataFrame(summary).to_csv(AN / "task_detector_summary.csv", index=False)


if __name__ == "__main__":
    main()
