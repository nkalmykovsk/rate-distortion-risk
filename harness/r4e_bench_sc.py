#!/usr/bin/env python3
"""Single-tier CRC routing + pipeline transfer for StableCodec.

Mirrors fc_routing_bench3 exactly: SEED 20260813, R=40, splits 216/325/326,
tau = design-split p95 of the MSE codec's rp_pj90, loss = 1{rp_pj90 > tau},
score = e0, MSE fallback for total risk. Transfer: same shipped set, losses
under the four other post-decoder pipelines at the SAME tau; WebP also with
pipeline-specific recalibration.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
SEED = 20260813
R = 40
T = "stablecodec_ft4"
MSE = "mbt2018m_q1"
PIPES = ["rp_pj90", "rp_pj70", "rp_pres075", "rp_pwebp80", "rp_pdouble"]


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
    for t in (T, MSE):
        m = pd.read_csv(RUNS / t / "measures.csv").set_index("image")
        p = pd.read_csv(RUNS / t / "postdec.csv").set_index("image")
        D[t] = m.join(p, how="inner")
    common = sorted(set(D[T].index) & set(D[MSE].index))
    for t in D:
        D[t] = D[t].loc[common]
    n = len(common)
    print(f"n={n}")
    e0 = D[T].e0.to_numpy()
    RP = {t: {p: D[t][p].to_numpy() for p in PIPES} for t in (T, MSE)}
    alphas = (0.02, 0.05, 0.10)

    single_rows, transfer_rows = [], []
    for rep in range(R):
        perm = rng.permutation(n)
        des, cal, test = perm[:216], perm[216:541], perm[541:]
        tau = float(np.percentile(RP[MSE]["rp_pj90"][des], 95))
        L = (RP[T]["rp_pj90"] > tau).astype(float)
        L_mse = (RP[MSE]["rp_pj90"] > tau).astype(float)
        for alpha in alphas:
            lam = crc_lambda(L[cal], e0[cal], alpha)
            ship = e0[test] <= lam
            single_rows.append({
                "rep": rep, "alpha": alpha, "ship": float(ship.mean()),
                "marginal": float((L[test] * ship).mean()),
                "cond": float(L[test][ship].mean()) if ship.any() else np.nan,
                "total": float(np.where(ship, L[test], L_mse[test]).mean())})
            for p in PIPES:
                Lp = (RP[T][p] > tau).astype(float)
                Lpm = (RP[MSE][p] > tau).astype(float)
                transfer_rows.append({
                    "rep": rep, "alpha": alpha, "pipe": p,
                    "marginal": float((Lp[test] * ship).mean()),
                    "total": float(np.where(ship, Lp[test], Lpm[test]).mean())})
            p = "rp_pwebp80"
            taup = float(np.percentile(RP[MSE][p][des], 95))
            Lp = (RP[T][p] > taup).astype(float)
            Lpm = (RP[MSE][p] > taup).astype(float)
            lamp = crc_lambda(Lp[cal], e0[cal], alpha)
            shp = e0[test] <= lamp
            transfer_rows.append({
                "rep": rep, "alpha": alpha, "pipe": p + "_recal",
                "marginal": float((Lp[test] * shp).mean()),
                "total": float(np.where(shp, Lp[test], Lpm[test]).mean())})

    s = pd.DataFrame(single_rows)
    t = pd.DataFrame(transfer_rows)
    s.to_csv(AN / "bench_sc_single.csv", index=False)
    t.to_csv(AN / "bench_sc_transfer.csv", index=False)
    print("== StableCodec single-tier (e0) ==")
    print(s.groupby("alpha").mean(numeric_only=True).drop(columns="rep").round(4))
    print("== transfer (marginal) ==")
    print(t.groupby(["pipe", "alpha"]).marginal.mean().round(4))


if __name__ == "__main__":
    main()
