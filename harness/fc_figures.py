#!/usr/bin/env python3
"""Letter figures (IEEE column, ~3.45in). F2 tails, F3 rate-risk, F4 mechanism."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
FIG = Path("/app/fc-pilot/figs")
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "lines.linewidth": 1.2, "figure.dpi": 200,
    "font.family": "serif", "mathtext.fontset": "cm",
})
W = 3.45

CODECS = [
    ("codlite_0_0039", "CoD-Lite 0.0039", "#b2182b", "-"),
    ("codlite_0_0156", "CoD-Lite 0.0156", "#d6604d", "-"),
    ("codlite_0_0312", "CoD-Lite 0.0312", "#f4a582", "-"),
    ("codlite_0_1250", "CoD-Lite 0.125", "#fcbba1", "-"),
    ("stablecodec_ft4", "StableCodec 0.029", "#35978f", (0, (3, 1, 1, 1))),
    ("msillm_q1", "GAN (MS-ILLM) 0.053", "#7b3294", "-."),
    ("mbt2018m_q1", "MSE (mbt2018) q1", "#2166ac", "--"),
    ("mbt2018m_q3", "MSE (mbt2018) q3", "#4393c3", "--"),
    ("jpeg_q10", "JPEG q10", "#4d4d4d", ":"),
    ("jpeg_q30", "JPEG q30", "#8c8c8c", ":"),
]


def f2_tails():
    fig, ax = plt.subplots(figsize=(W, 1.64))
    for c, lab, col, ls in CODECS:
        if not (RUNS / c / "measures.csv").exists():
            continue
        s = np.sort(pd.read_csv(RUNS / c / "measures.csv").S_max.dropna())
        ccdf = 1.0 - np.arange(1, len(s) + 1) / len(s)
        ax.plot(s, ccdf, color=col, linestyle=ls, label=lab)
    thr = float(np.nanpercentile(
        pd.read_csv(RUNS / "mbt2018m_q1/measures.csv").S_max, 95))
    ax.axvline(thr, color="k", lw=1.0, linestyle=(0, (4, 2)))
    ax.text(thr + 0.006, 1.6e-3, "MSE p95", fontsize=6, ha="left",
            va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.05)
    ax.set_xlim(0, 0.55)
    ax.set_xlabel(r"orbit spread $\widehat{S}_K(x)$ (DINOv2 distance)")
    ax.set_ylabel("fraction exceeding")
    ax.legend(ncol=2, frameon=True, framealpha=1.0, facecolor="white",
              edgecolor="none", fontsize=5.5, handlelength=1.1,
              columnspacing=0.7, labelspacing=0.28, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_tails.pdf", bbox_inches="tight", pad_inches=0.05)
    print("fig2 done")


def f3_raterisk():
    import json
    rows = pd.read_csv(AN / "bench_v3_tiered.csv")
    fx = pd.read_csv(AN / "bench_v3_fixed.csv").groupby("tier")[["bpp", "risk"]].mean()
    e0b = rows[rows["mode"] == "budget"].rename(columns={"total": "total_delivered"})
    e0n = rows[rows["mode"] == "naive"].rename(columns={"total": "total_delivered"})
    gb = e0b.groupby("alpha")[["bpp", "total_delivered"]].mean().reset_index()
    gn = e0n.groupby("alpha")[["bpp", "total_delivered"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.40),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    fr = sorted((r.bpp, r.risk) for t, r in fx.iterrows() if t.startswith("codlite"))
    ax.plot([b for b, _ in fr], [r for _, r in fr], "o", ls="none",
            color="#b2182b", ms=3.5, label="fixed rate (CoD-Lite)")
    m = fx.loc["mbt2018m_q1"]
    ax.plot([m.bpp], [m.risk], "s", color="#2166ac", ms=4, label="MSE codec q1")
    ax.plot(gb.bpp, gb.total_delivered, "D", ls="none", color="#1a7837",
            ms=3.5, label="certified ladder ($e_0$, ${\\alpha}/M$)")
    offs = [(7, 2), (-4, -12), (-30, -2)]
    for (_, r), off in zip(gb.iterrows(), offs):
        ax.annotate("${\\alpha}$=" + f"{r.alpha:g}", (r.bpp, r.total_delivered),
                    textcoords="offset points", xytext=off, fontsize=6,
                    color="#1a7837")
    ax.plot(gn.bpp, gn.total_delivered, "x", color="#d95f02", ms=5, mew=1.4,
            label="naive per-tier (violates)")
    ax.set_xscale("log")
    ax.set_xlabel("average rate (bpp)")
    ax.set_ylabel("total risk")
    ax.legend(frameon=True, framealpha=1.0, facecolor="white",
              edgecolor="none", loc="upper right", fontsize=5.2,
              handlelength=0.9, labelspacing=0.25, borderpad=0.3)
    ax.set_ylim(bottom=-0.05)
    ax = axes[1]
    alphas = sorted(e0b.alpha.unique())
    for i, a in enumerate(alphas):
        y = e0b[e0b.alpha == a].total_delivered.to_numpy()
        ax.scatter(np.full(len(y), i) + rng_jitter(len(y)), y, s=4,
                   color="#1a7837", alpha=0.5, linewidths=0)
        ax.hlines(y.mean(), i - 0.25, i + 0.25, color="#1a7837", lw=1.6)
        ax.hlines(a, i - 0.32, i + 0.32, color="k", lw=1.0, linestyles="--")
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"{a:g}" for a in alphas])
    ax.set_xlabel("target ${\\alpha}$ (dashed)")
    ax.set_ylabel("risk / split")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_raterisk.pdf", bbox_inches="tight", pad_inches=0.05)
    print("fig3 done")


def rng_jitter(n):
    return (np.linspace(-0.18, 0.18, n))


def f4_mechanism():
    t = pd.read_csv(AN / "e4_mechanism.csv").set_index("codec")
    fig, ax = plt.subplots(figsize=(W, 1.35))
    avail = [(c, lab, col, ls) for c, lab, col, ls in CODECS if c in t.index]
    order = [c for c, *_ in avail]
    vals = [t.loc[c, "gain_med"] for c in order]
    cols = [col for _, _, col, _ in avail]
    ax.bar(range(len(order)), vals, color=cols)
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([lab.replace("CoD-Lite ", "CoD\n").replace(
        "GAN (MS-ILLM) ", "GAN\n").replace(
        "MSE (mbt2018) ", "MSE\n").replace("JPEG ", "JPEG\n")
        for _, lab, *_ in avail], fontsize=6)
    ax.set_ylabel(r"decoder gain $L_{\mathsf{D}}$ (med.)")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_mechanism.pdf", bbox_inches="tight", pad_inches=0.05)
    print("fig4 done")


if __name__ == "__main__":
    f2_tails()
    f3_raterisk()
    f4_mechanism()
