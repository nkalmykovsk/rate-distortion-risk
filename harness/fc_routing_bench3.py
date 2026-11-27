#!/usr/bin/env python3
"""Bench v3: consistent post-decoder loss, valid LTT, per-split fixed
baselines, cross-pipeline transfer.

Delivered object = P(C(x)); shipped bitstream is that of x (consistent with
Algorithm 1). Primary received condition P = post-decoder JPEG-90 (rp_pj90).
Splits: design 216 / cal 325 / test 326, R = 40 re-splits (overlapping;
reported as mean and range over repetitions, not CI).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
SEED = 20260813
R = 40
TIERS = ["codlite_0_0039", "codlite_0_0156", "codlite_0_0312", "codlite_0_1250"]
MSE = "mbt2018m_q1"
PX = 512 * 512
PIPES = ["rp_pj90", "rp_pj70", "rp_pres075", "rp_pwebp80", "rp_pdouble"]


def load():
    D = {}
    for t in TIERS + [MSE]:
        m = pd.read_csv(RUNS / t / "measures.csv").set_index("image")
        p = pd.read_csv(RUNS / t / "postdec.csv").set_index("image")
        man = pd.read_csv(RUNS / t / "manifest.csv")
        m["bits"] = man[man.variant == "original"].set_index("image").payload_bytes * 8 / PX
        D[t] = m.join(p, how="inner")
    common = sorted(set.intersection(*[set(D[t].index) for t in D]))
    for t in D:
        D[t] = D[t].loc[common]
    return D, common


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


def ltt_lambda(losses_cal, scores_cal, grid, alpha_c=0.10, delta=0.10):
    """Valid fixed-sequence LTT: design-fixed ascending lambda grid, exact
    binomial p-values, stop at first failure, return last passing lambda."""
    best = -np.inf
    for lam in grid:
        ship = scores_cal <= lam
        n_ship = int(ship.sum())
        if n_ship == 0:
            continue
        bad = int(losses_cal[ship].sum())
        p = binom.cdf(bad, n_ship, alpha_c)
        if p <= delta:
            best = float(lam)
        else:
            break
    return best


def main():
    rng = np.random.default_rng(SEED)
    D, common = load()
    n = len(common)
    print(f"n={n}")
    mse_bits = float(D[MSE].bits.mean())
    alphas = (0.02, 0.05, 0.10)
    e0 = {t: D[t].e0.to_numpy() for t in TIERS}
    Sm = {t: D[t].S_max.to_numpy() for t in TIERS}
    B = {t: D[t].bits.to_numpy() for t in TIERS}
    RP = {t: {p: D[t][p].to_numpy() for p in PIPES} for t in TIERS + [MSE]}

    tiered_rows, fixed_rows, single_rows, ltt_rows, transfer_rows = [], [], [], [], []
    for rep in range(R):
        perm = rng.permutation(n)
        des, cal, test = perm[:216], perm[216:541], perm[541:]
        tau = float(np.percentile(RP[MSE]["rp_pj90"][des], 95))
        L = {t: (RP[t]["rp_pj90"] > tau).astype(float) for t in TIERS}
        L_mse = (RP[MSE]["rp_pj90"] > tau).astype(float)

        # per-split fixed-rate baselines (fair protocol for Fig. 4)
        for t in TIERS:
            fixed_rows.append({"rep": rep, "tier": t,
                               "risk": float(L[t][test].mean()),
                               "bpp": float(B[t][test].mean())})
        fixed_rows.append({"rep": rep, "tier": MSE,
                           "risk": float(L_mse[test].mean()), "bpp": mse_bits})

        # single-tier CRC + valid LTT at lowest tier
        t0 = TIERS[0]
        grid = np.quantile(e0[t0][des], np.arange(0.10, 0.62, 0.02))
        for alpha in alphas:
            lam = crc_lambda(L[t0][cal], e0[t0][cal], alpha)
            ship = e0[t0][test] <= lam
            single_rows.append({
                "rep": rep, "alpha": alpha, "ship": float(ship.mean()),
                "marginal": float((L[t0][test] * ship).mean()),
                "cond": float(L[t0][test][ship].mean()) if ship.any() else np.nan,
                "total": float(np.where(ship, L[t0][test], L_mse[test]).mean()),
            })
        lamc = ltt_lambda(L[t0][cal], e0[t0][cal], grid)
        shipc = e0[t0][test] <= lamc
        ltt_rows.append({
            "rep": rep, "certified_nonempty": int(shipc.sum() > 0),
            "ship": float(shipc.mean()),
            "cond": float(L[t0][test][shipc].mean()) if shipc.any() else np.nan,
        })

        # comb-score tiered budget (head-to-head with e0)
        for alpha in alphas:
            lamc2 = {}
            for t in TIERS:
                zc = ((e0[t] - e0[t][des].mean()) / (e0[t][des].std() + 1e-12)
                      + (Sm[t] - Sm[t][des].mean()) / (Sm[t][des].std() + 1e-12))
                lamc2[t] = (crc_lambda(L[t][cal], zc[cal], alpha / len(TIERS)), zc)
            shipped = np.full(len(test), -1)
            loss = L_mse[test].copy()
            bpp = np.full(len(test), mse_bits)
            for k, t in enumerate(TIERS):
                lam_t, zc = lamc2[t]
                mkr = (shipped == -1) & (zc[test] <= lam_t)
                shipped[mkr] = k
                loss[mkr] = L[t][test][mkr]
                bpp[mkr] = B[t][test][mkr]
            tiered_rows.append({"rep": rep, "mode": "budget_comb", "alpha": alpha,
                                "marginal": float((loss * (shipped >= 0)).mean()),
                                "total": float(loss.mean()), "bpp": float(bpp.mean())})

        # tiered ladder budget vs naive (e0 score)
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
                gen = shipped >= 0
                tiered_rows.append({
                    "rep": rep, "mode": mode, "alpha": alpha,
                    "marginal": float((loss * gen).mean()),
                    "total": float(loss.mean()), "bpp": float(bpp.mean()),
                })
                # cross-pipeline transfer for the budget policy at each alpha
                if mode == "budget":
                    for p in PIPES:
                        Lp = {t: (RP[t][p] > tau).astype(float) for t in TIERS}
                        Lpm = (RP[MSE][p] > tau).astype(float)
                        lossp = Lpm[test].copy()
                        for k, t in enumerate(TIERS):
                            mkr = shipped == k
                            lossp[mkr] = Lp[t][test][mkr]
                        transfer_rows.append({
                            "rep": rep, "alpha": alpha, "pipe": p,
                            "total": float(lossp.mean())})
                    # pipeline-specific recalibration (resize) at this alpha
                    p = "rp_pwebp80"
                    taup = float(np.percentile(RP[MSE][p][des], 95))
                    Lp = {t: (RP[t][p] > taup).astype(float) for t in TIERS}
                    Lpm = (RP[MSE][p] > taup).astype(float)
                    lamp = {t: crc_lambda(Lp[t][cal], e0[t][cal],
                                          alpha / len(TIERS)) for t in TIERS}
                    sh = np.full(len(test), -1)
                    lossp = Lpm[test].copy()
                    for k, t in enumerate(TIERS):
                        mkr = (sh == -1) & (e0[t][test] <= lamp[t])
                        sh[mkr] = k
                        lossp[mkr] = Lp[t][test][mkr]
                    transfer_rows.append({"rep": rep, "alpha": alpha,
                                          "pipe": p + "_recal",
                                          "total": float(lossp.mean())})

    for name, rows in (("v3_single", single_rows), ("v3_tiered", tiered_rows),
                       ("v3_fixed", fixed_rows), ("v3_ltt", ltt_rows),
                       ("v3_transfer", transfer_rows)):
        pd.DataFrame(rows).to_csv(AN / f"bench_{name}.csv", index=False)

    print("== single-tier (e0) ==")
    print(pd.DataFrame(single_rows).groupby("alpha").mean(numeric_only=True)
          .drop(columns="rep").round(4))
    print("== tiered ==")
    print(pd.DataFrame(tiered_rows).groupby(["mode", "alpha"])
          .mean(numeric_only=True).drop(columns="rep").round(4))
    t = pd.DataFrame(tiered_rows)
    for a in alphas:
        exc = ((t[(t["mode"] == "budget") & (t.alpha == a)].total > a).sum())
        print(f"budget alpha={a}: reps exceeding = {exc}/40")
    print("== fixed (per-split) ==")
    print(pd.DataFrame(fixed_rows).groupby("tier").mean(numeric_only=True)
          .drop(columns="rep").round(4))
    print("== LTT (alpha_c=0.1, delta=0.1) ==")
    print(pd.DataFrame(ltt_rows).mean(numeric_only=True).round(4))
    print("== transfer (budget policy) ==")
    print(pd.DataFrame(transfer_rows).groupby(["pipe", "alpha"])
          .mean(numeric_only=True).drop(columns="rep").round(4))


if __name__ == "__main__":
    main()
