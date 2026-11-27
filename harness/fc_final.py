#!/usr/bin/env python3
"""Final submission ablations + qualitative strip.

(1) K-ablation: fragility AUROC of S_K as K grows (random variant subsets).
(2) Cross-perturbation: score without the JPEG-95 orbit member (holdout is
    JPEG-90) -> does fragility AUROC and the tiered guarantee survive?
(3) Qualitative strip: top-instability pilot images at 0.0039 bpp.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
FIG = Path("/app/fc-pilot/figs")
SEED = 20260811
TIERS = ["codlite_0_0039", "codlite_0_0156", "codlite_0_0312", "codlite_0_1250"]
DCOLS = ["d_gauss1", "d_jpeg95", "d_bright_p1", "d_bright_m1", "d_shift1", "d_resize1"]


def zn(x):
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)


def k_ablation():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED)
    rows = []
    for c in ("codlite_0_0039", "codlite_0_0312"):
        df = pd.read_csv(RUNS / c / "measures.csv").dropna(subset=DCOLS + ["instab_recv"])
        y = (df.instab_recv > df.instab_recv.quantile(0.9)).astype(int)
        D = df[DCOLS].to_numpy()
        for K in range(1, 7):
            aucs = []
            for _ in range(30):
                idx = rng.choice(6, size=K, replace=False)
                aucs.append(roc_auc_score(y, D[:, idx].max(axis=1)))
            rows.append({"codec": c, "K": K,
                         "auroc_mean": float(np.mean(aucs)),
                         "auroc_p05": float(np.quantile(aucs, 0.05))})
    t = pd.DataFrame(rows)
    t.to_csv(AN / "abl_K.csv", index=False)
    print(t.round(3).to_string(index=False))


def cross_perturbation():
    from sklearn.metrics import roc_auc_score
    noj = [c for c in DCOLS if c != "d_jpeg95"]
    rows = []
    for c in TIERS:
        df = pd.read_csv(RUNS / c / "measures.csv").dropna(subset=DCOLS + ["instab_recv", "e0"])
        y = (df.instab_recv > df.instab_recv.quantile(0.9)).astype(int)
        rows.append({
            "codec": c,
            "auroc_S_full": float(roc_auc_score(y, df[DCOLS].max(axis=1))),
            "auroc_S_noJPEG": float(roc_auc_score(y, df[noj].max(axis=1))),
        })
    t = pd.DataFrame(rows)
    t.to_csv(AN / "abl_crossperturb.csv", index=False)
    print(t.round(3).to_string(index=False))

    # tiered policy with the no-JPEG score
    def crc_lambda(losses, scores, alpha):
        order = np.argsort(scores)
        s, l = scores[order], losses[order]
        csum = np.cumsum(l)
        n = len(s)
        last = np.searchsorted(s, s, side="right") - 1
        ok = (csum[last] + 1) / (n + 1) <= alpha
        if not ok.any():
            return -np.inf
        return float(s[np.max(np.nonzero(ok)[0])])

    rng = np.random.default_rng(SEED)
    D = {}
    for c in TIERS:
        df = pd.read_csv(RUNS / c / "measures.csv").set_index("image")
        man = pd.read_csv(RUNS / c / "manifest.csv")
        bits = man[man.variant == "original"].set_index("image").payload_bytes
        df["bits"] = bits
        D[c] = df
    mse = pd.read_csv(RUNS / "mbt2018m_q1/measures.csv").set_index("image")
    common = sorted(set.intersection(*[set(d.index) for d in D.values()]) & set(mse.index))
    tau = float(np.nanpercentile(mse.r_recv, 95))
    L = {c: (D[c].loc[common].r_recv > tau).to_numpy().astype(float) for c in TIERS}
    S = {c: (zn(D[c].loc[common].e0.to_numpy())
             + zn(D[c].loc[common][noj].max(axis=1).to_numpy())) for c in TIERS}
    n = len(common)
    out = []
    for alpha in (0.02, 0.05, 0.10):
        emp = []
        for _ in range(20):
            idx = rng.permutation(n)
            cal, test = idx[: n // 2], idx[n // 2:]
            aK = alpha / len(TIERS)
            lam = {c: crc_lambda(L[c][cal], S[c][cal], aK) for c in TIERS}
            shipped = np.full(len(test), -1)
            loss = np.zeros(len(test))
            for k, c in enumerate(TIERS):
                m = (shipped == -1) & (S[c][test] <= lam[c])
                shipped[m] = k
                loss[m] = L[c][test][m]
            emp.append(float(loss.mean()))
        out.append({"alpha": alpha, "policy_risk_noJPEG_score": float(np.mean(emp))})
        print(out[-1])
    pd.DataFrame(out).to_csv(AN / "abl_crossperturb_policy.csv", index=False)


def qualitative():
    from PIL import Image, ImageDraw
    c = "codlite_0_0039"
    df = pd.read_csv(RUNS / c / "measures.csv").sort_values("S_max", ascending=False)
    picks = df.head(12).image.tolist()
    # prefer COCO scenes (people/objects) over pure texture
    chosen = [i for i in picks if not str(i).startswith(("08", "kodim"))][:2] or picks[:2]
    variants = ["original", "gauss1", "jpeg95", "shift1", "holdout_jpeg90"]
    labels = ["input x", "C(x)", "C(x+noise)", "C(jpeg95 x)", "C(shift x)", "C(jpeg90 x)"]
    size, pad, lab_h = 170, 2, 14
    W = len(labels) * (size + pad)
    H = len(chosen) * (size + pad + lab_h)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    for r, im in enumerate(chosen):
        d = RUNS / c / str(im)
        cells = [Image.open(d / "input_original.png")]
        cells += [Image.open(d / f"recon_{v}.png") for v in variants]
        y = r * (size + pad + lab_h)
        for col, (cell, lab) in enumerate(zip(cells, labels)):
            canvas.paste(cell.resize((size, size)), (col * (size + pad), y + lab_h))
            if r == 0:
                draw.text((col * (size + pad) + 2, 1), lab, fill="black")
    canvas.save(FIG / "fig1b_orbit_strip.jpg", quality=93)
    print("strip:", chosen)


if __name__ == "__main__":
    print("== K-ablation ==");        k_ablation()
    print("\n== cross-perturbation =="); cross_perturbation()
    print("\n== qualitative ==");      qualitative()
