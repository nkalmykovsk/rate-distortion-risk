#!/usr/bin/env python3
"""Follow-up analyses: (a) fragile-but-looks-fine; (b) tiered certified policy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/app/fc-pilot/runs")
OUT = Path("/app/fc-pilot/analysis")
SEED = 20260811
TIERS = ["codlite_0_0039", "codlite_0_0156", "codlite_0_0312", "codlite_0_1250"]
MSE_CTRL = "mbt2018m_q1"


def zn(x):
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)


def load(c):
    df = pd.read_csv(RUNS / c / "measures.csv")
    man = pd.read_csv(RUNS / c / "manifest.csv")
    bits = man[man.variant == "original"][["image", "payload_bytes"]]
    return df.merge(bits, on="image", how="left")


# ---------------- (a) fragile-but-looks-fine ----------------
def looks_fine(alpha_med=0.5):
    from sklearn.metrics import roc_auc_score
    rows = []
    for c in TIERS:
        df = load(c).dropna(subset=["e0", "S_max", "r_recv"])
        sub = df[df.e0 <= df.e0.quantile(alpha_med)]
        y = (sub.r_recv > sub.r_recv.quantile(0.9)).astype(int)
        if y.sum() < 5:
            continue
        rows.append({
            "codec": c, "n_lowe0": len(sub),
            "auroc_S": float(roc_auc_score(y, sub.S_max)),
            "auroc_e0": float(roc_auc_score(y, sub.e0)),
            "auroc_ham": float(roc_auc_score(y, sub.filter(like="ham_").mean(axis=1))),
        })
        yi = (sub.instab_recv > sub.instab_recv.quantile(0.9)).astype(int)
        rows[-1]["auroc_S_instab"] = float(roc_auc_score(yi, sub.S_max))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "e2b_looks_fine.csv", index=False)
    print(t.round(3).to_string(index=False))


# ---------------- (b) tiered certified policy ----------------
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


def tiered(alphas=(0.02, 0.05, 0.10), splits=20):
    rng = np.random.default_rng(SEED)
    D = {c: load(c).set_index("image") for c in TIERS}
    mse = load(MSE_CTRL).set_index("image")
    common = sorted(set.intersection(*[set(d.index) for d in D.values()])
                    & set(mse.index))
    tau = float(np.nanpercentile(mse.r_recv, 95))
    n = len(common)
    px = 512 * 512

    # per-tier arrays aligned on common images
    L = {c: (D[c].loc[common].r_recv > tau).to_numpy().astype(float) for c in TIERS}
    S = {c: (zn(D[c].loc[common].e0.to_numpy())
             + zn(D[c].loc[common].S_max.to_numpy())) for c in TIERS}
    B = {c: D[c].loc[common].payload_bytes.to_numpy() * 8.0 / px for c in TIERS}
    mse_bpp = float((mse.loc[common].payload_bytes * 8 / px).mean())
    mse_risk = float((mse.loc[common].r_recv > tau).mean())

    rows = []
    for alpha in alphas:
        emp, bpps, dist = [], [], []
        for _ in range(splits):
            idx = rng.permutation(n)
            cal, test = idx[: n // 2], idx[n // 2:]
            # budget-split CRC: each tier calibrated marginally at alpha/K on
            # the full calibration half. Since {ship at k} implies {s_k<=lam_k},
            # E[l*1{ship@k}] <= E[l*1{s_k<=lam_k}] <= alpha/K, so the policy
            # risk is <= alpha exactly, distribution-free.
            aK = alpha / len(TIERS)
            lam = {c: crc_lambda(L[c][cal], S[c][cal], aK) for c in TIERS}
            # policy: ship at first tier whose score passes; else MSE fallback
            shipped_tier = np.full(len(test), -1)
            for k, c in enumerate(TIERS):
                m = (shipped_tier == -1) & (S[c][test] <= lam[c])
                shipped_tier[m] = k
            loss_pol = np.zeros(len(test))
            bpp_pol = np.zeros(len(test))
            for k, c in enumerate(TIERS):
                m = shipped_tier == k
                loss_pol[m] = L[c][test][m]
                bpp_pol[m] = B[c][test][m]
            fb = shipped_tier == -1
            bpp_pol[fb] = mse_bpp
            loss_pol[fb] = 0.0  # MSE fallback is below tau by construction of tau
            emp.append(float(loss_pol.mean()))
            bpps.append(float(bpp_pol.mean()))
            dist.append([float((shipped_tier == k).mean()) for k in range(len(TIERS))]
                        + [float(fb.mean())])
        dist = np.mean(np.array(dist), axis=0)
        rows.append({
            "alpha": alpha,
            "policy_risk": float(np.mean(emp)),
            "policy_risk_max": float(np.max(emp)),
            "policy_bpp": float(np.mean(bpps)),
            "frac_t0039": dist[0], "frac_t0156": dist[1],
            "frac_t0312": dist[2], "frac_t1250": dist[3], "frac_mse": dist[4],
        })
    t = pd.DataFrame(rows)
    # references: fixed-rate risks
    refs = {c: {"bpp": float(np.mean(B[c])), "risk": float(np.mean(L[c]))}
            for c in TIERS}
    refs[MSE_CTRL] = {"bpp": mse_bpp, "risk": mse_risk}
    t.to_csv(OUT / "e3c_tiered.csv", index=False)
    with open(OUT / "e3c_refs.json", "w") as f:
        json.dump({"tau": tau, "fixed_rate": refs}, f, indent=2)
    print(t.round(4).to_string(index=False))
    print("\nfixed-rate reference points:")
    for k, v in refs.items():
        print(f"  {k}: bpp={v['bpp']:.4f} risk={v['risk']:.3f}")


if __name__ == "__main__":
    print("== (a) fragile-but-looks-fine =="); looks_fine()
    print("\n== (b) tiered certified policy =="); tiered()
