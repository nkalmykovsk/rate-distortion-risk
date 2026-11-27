#!/usr/bin/env python3
"""Post-decoder tau-sweep for the budget ladder.

Mirrors fc_routing_bench3's budget-tiered block; only the tau percentile
varies over {90, 92.5, 95, 97.5, 99} of the MSE codec's rp_pj90 on the
design split. Also prints the post-decoder E1 received-condition fraction.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
SEED = 20260813
R = 40
TIERS = ["codlite_0_0039", "codlite_0_0156", "codlite_0_0312", "codlite_0_1250"]
MSE = "mbt2018m_q1"
PX = 512 * 512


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


def main():
    rng = np.random.default_rng(SEED)
    D = {}
    for t in TIERS + [MSE]:
        m = pd.read_csv(RUNS / t / "measures.csv").set_index("image")
        p = pd.read_csv(RUNS / t / "postdec.csv").set_index("image")
        man = pd.read_csv(RUNS / t / "manifest.csv")
        m["bits"] = man[man.variant == "original"].set_index(
            "image").payload_bytes * 8 / PX
        D[t] = m.join(p, how="inner")
    common = sorted(set.intersection(*[set(D[t].index) for t in D]))
    for t in D:
        D[t] = D[t].loc[common]
    n = len(common)
    mse_bits = float(D[MSE].bits.mean())
    e0 = {t: D[t].e0.to_numpy() for t in TIERS}
    B = {t: D[t].bits.to_numpy() for t in TIERS}
    RPj = {t: D[t]["rp_pj90"].to_numpy() for t in TIERS + [MSE]}

    # E1 post-decoder received fraction (descriptive, all data)
    thr_all = float(np.percentile(RPj[MSE], 95))
    for t in TIERS:
        print(f"E1-postdec {t}: frac rp_pj90 above MSE-p95 = "
              f"{(RPj[t] > thr_all).mean() * 100:.1f}%")

    rows = []
    for rep in range(R):
        perm = rng.permutation(n)
        des, cal, test = perm[:216], perm[216:541], perm[541:]
        for taup in (90, 92.5, 95, 97.5, 99):
            tau = float(np.percentile(RPj[MSE][des], taup))
            L = {t: (RPj[t] > tau).astype(float) for t in TIERS}
            L_mse = (RPj[MSE] > tau).astype(float)
            for alpha in (0.02, 0.05, 0.10):
                lam = {t: crc_lambda(L[t][cal], e0[t][cal], alpha / len(TIERS))
                       for t in TIERS}
                shipped = np.full(len(test), -1)
                loss = L_mse[test].copy()
                bpp = np.full(len(test), mse_bits)
                for k, t in enumerate(TIERS):
                    mkr = (shipped == -1) & (e0[t][test] <= lam[t])
                    shipped[mkr] = k
                    loss[mkr] = L[t][test][mkr]
                    bpp[mkr] = B[t][test][mkr]
                rows.append({"rep": rep, "tau_pct": taup, "alpha": alpha,
                             "marginal": float((loss * (shipped >= 0)).mean()),
                             "total": float(loss.mean()),
                             "bpp": float(bpp.mean())})
    df = pd.DataFrame(rows)
    df.to_csv(AN / "bench_v3_tausweep.csv", index=False)
    g = df.groupby(["tau_pct", "alpha"]).mean(numeric_only=True).drop(
        columns="rep").round(4)
    print(g)
    a05 = df[df.alpha == 0.05].groupby("tau_pct").bpp.mean()
    print(f"rate ratio p90/p99 at alpha=0.05: {a05.loc[90] / a05.loc[99]:.2f}x")


if __name__ == "__main__":
    main()
