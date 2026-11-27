#!/usr/bin/env python3
"""E5 analysis: best-of-orbit shipping: fidelity gain + composition with CRC."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
SEED = 20260811
TIERS = ["codlite_0_0039", "codlite_0_0156", "codlite_0_0312", "codlite_0_1250"]
MSE = "mbt2018m_q1"


def zn(x):
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)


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


def stats():
    rows = []
    for t in TIERS:
        df = pd.read_csv(AN / f"e5_medoid_{t}.csv")
        rows.append({
            "tier": t,
            "mean_def": df.e_def.mean(), "mean_bo": df.e_orc.mean(),
            "mean_cut_pct": 100 * (1 - df.e_orc.mean() / df.e_def.mean()),
            "p95_def": np.percentile(df.e_def, 95),
            "p95_bo": np.percentile(df.e_orc, 95),
            "p95_cut_pct": 100 * (1 - np.percentile(df.e_orc, 95)
                                  / np.percentile(df.e_def, 95)),
            "improved_frac": (df.e_orc < df.e_def).mean(),
            "default_is_best_frac": (df.e_orc >= df.e_def - 1e-9).mean(),
        })
    t = pd.DataFrame(rows).round(4)
    t.to_csv(AN / "e5_bestoforbit.csv", index=False)
    print(t.to_string(index=False))


def composition(alphas=(0.02, 0.05, 0.10), splits=20):
    rng = np.random.default_rng(SEED)
    mse = pd.read_csv(RUNS / MSE / "measures.csv").set_index("image")
    tau = float(np.nanpercentile(mse.r_recv, 95))
    D, B = {}, {}
    for t in TIERS:
        m = pd.read_csv(RUNS / t / "measures.csv").set_index("image")
        e5 = pd.read_csv(AN / f"e5_medoid_{t}.csv").set_index("image")
        j = m.join(e5[["e_orc"]], how="inner")
        D[t] = j
        man = pd.read_csv(RUNS / t / "manifest.csv")
        B[t] = man[man.variant == "original"].set_index("image").payload_bytes
    common = sorted(set.intersection(*[set(D[t].index) for t in TIERS]))
    px = 512 * 512
    S = {t: (zn(D[t].loc[common].e0.to_numpy())
             + zn(D[t].loc[common].S_max.to_numpy())) for t in TIERS}
    L_def = {t: (D[t].loc[common].r_recv > tau).to_numpy().astype(float)
             for t in TIERS}
    L_bo = {t: (D[t].loc[common].e_orc > tau).to_numpy().astype(float)
            for t in TIERS}
    bits = {t: B[t].loc[common].to_numpy() * 8 / px for t in TIERS}
    n = len(common)
    print(f"base loss rates default vs best-of-orbit:")
    for t in TIERS:
        print(f"  {t}: {L_def[t].mean():.3f} -> {L_bo[t].mean():.3f}")
    out = []
    for mode, L in (("default", L_def), ("best_of_orbit", L_bo)):
        for alpha in alphas:
            emp, bpps = [], []
            for _ in range(splits):
                idx = rng.permutation(n)
                cal, test = idx[: n // 2], idx[n // 2:]
                aK = alpha / len(TIERS)
                lam = {t: crc_lambda(L[t][cal], S[t][cal], aK) for t in TIERS}
                shipped = np.full(len(test), -1)
                loss = np.zeros(len(test))
                bpp = np.full(len(test), 0.1642)  # MSE fallback bpp
                for k, t in enumerate(TIERS):
                    m = (shipped == -1) & (S[t][test] <= lam[t])
                    shipped[m] = k
                    loss[m] = L[t][test][m]
                    bpp[m] = bits[t][test][m]
                emp.append(loss.mean())
                bpps.append(bpp.mean())
            out.append({"mode": mode, "alpha": alpha,
                        "risk": float(np.mean(emp)),
                        "bpp": float(np.mean(bpps))})
            print(out[-1])
    pd.DataFrame(out).to_csv(AN / "e5_composition.csv", index=False)


if __name__ == "__main__":
    print("== best-of-orbit fidelity =="); stats()
    print("\n== composition with certified routing =="); composition()
