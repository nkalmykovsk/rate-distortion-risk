#!/usr/bin/env python3
"""Tiered alpha/M ladder bench on the 4-rate StableCodec family.

Exact fc_routing_bench3 protocol: SEED 20260813, R=40, 216/325/326 splits,
tau = design p95 of MSE rp_pj90, loss = 1{rp_pj90 > tau}, score = e0,
budget (alpha/M) vs naive per-tier, MSE fallback, per-split fixed baselines.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
SEED = 20260813
R = 40
TIERS = ["stablecodec_ft32", "stablecodec_ft16", "stablecodec_ft8",
         "stablecodec_ft4"]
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
    print(f"n={n}")
    for t in TIERS:
        print(t, "bpp=", round(float(D[t].bits.mean()), 4))
    mse_bits = float(D[MSE].bits.mean())
    e0 = {t: D[t].e0.to_numpy() for t in TIERS}
    B = {t: D[t].bits.to_numpy() for t in TIERS}
    RPj = {t: D[t]["rp_pj90"].to_numpy() for t in TIERS + [MSE]}
    alphas = (0.02, 0.05, 0.10)

    rows, fixed_rows = [], []
    for rep in range(R):
        perm = rng.permutation(n)
        des, cal, test = perm[:216], perm[216:541], perm[541:]
        tau = float(np.percentile(RPj[MSE][des], 95))
        L = {t: (RPj[t] > tau).astype(float) for t in TIERS}
        L_mse = (RPj[MSE] > tau).astype(float)
        for t in TIERS:
            fixed_rows.append({"rep": rep, "tier": t,
                               "risk": float(L[t][test].mean()),
                               "bpp": float(B[t][test].mean())})
        for mode in ("budget", "naive"):
            for alpha in alphas:
                a_t = alpha / len(TIERS) if mode == "budget" else alpha
                lam = {t: crc_lambda(L[t][cal], e0[t][cal], a_t) for t in TIERS}
                shipped = np.full(len(test), -1)
                loss = L_mse[test].copy()
                bpp = np.full(len(test), mse_bits)
                for k, t in enumerate(TIERS):
                    mkr = (shipped == -1) & (e0[t][test] <= lam[t])
                    shipped[mkr] = k
                    loss[mkr] = L[t][test][mkr]
                    bpp[mkr] = B[t][test][mkr]
                rows.append({"rep": rep, "mode": mode, "alpha": alpha,
                             "marginal": float((loss * (shipped >= 0)).mean()),
                             "total": float(loss.mean()),
                             "bpp": float(bpp.mean()),
                             "ship_gen": float((shipped >= 0).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(AN / "bench_sc_tiered.csv", index=False)
    pd.DataFrame(fixed_rows).to_csv(AN / "bench_sc_fixed.csv", index=False)
    g = df.groupby(["mode", "alpha"]).mean(numeric_only=True).drop(
        columns="rep").round(4)
    print("== StableCodec 4-rate ladder ==")
    print(g)
    for a in alphas:
        exc = (df[(df["mode"] == "budget") & (df.alpha == a)].total > a).sum()
        print(f"LADDER budget alpha={a}: total exceeds in {exc}/40 reps")
    print(pd.DataFrame(fixed_rows).groupby("tier").mean(
        numeric_only=True).drop(columns="rep").round(4))


if __name__ == "__main__":
    main()
