#!/usr/bin/env python3
"""Rederive the paper's E7 tau-rule comparison from the shipped files alone.

The loss threshold of E3/E7 is not a stored constant: fc_routing_bench3.py
refits tau inside every one of the 40 design splits as the 95th percentile
of the MSE codec's delivered error (rp_pj90) on that split's 216 design
indices. This script repeats exactly that fit (same seed, same split
construction) and evaluates the resulting tau-rule on the 400 human-study
pairs: the flag rate (19.6% split mean; the panel's 64.2% is 3.3x that)
and Cohen's kappa against the panel consensus (-0.01 split mean, the
tau-rule row of Table I). Writes tau_rule_panel_splits.csv next to this
script. Needs only numpy and pandas; runs from the package as shipped.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEED, REPS, N_DESIGN = 20260813, 40, 216
# The three panel raters; 2f7d26ac is the first author, excluded from the
# consensus by protocol (cf. ../h12_panel_analysis.py).
PANEL = ["0fd1a77f", "3b6b3106", "7c6eb389"]
HARMFUL = {"2", "3", "x"}  # altered locally / scene-level / undecidable


def consensus():
    key = pd.read_csv(ROOT / "study/labeling_key.csv",
                      dtype={"trial_id": str, "image": str, "public_id": str})
    cert = key.dropna(subset=["public_id"]).set_index("public_id")
    cert = cert[(cert.task == "fidelity") & (cert.kind == "real")]
    assert len(cert) == 400, len(cert)
    resp = {}
    for tok in PANEL:
        rows = {}
        for ln in open(ROOT / f"study/labels/{tok}.jsonl"):
            r = json.loads(ln)
            rows[r["trial_id"]] = r["response"]
        resp[tok] = rows
    harm = pd.Series({im: int(sum(resp[t][pid] in HARMFUL for t in PANEL) >= 2)
                      for pid, im in cert.image.items()})
    assert int(harm.sum()) == 257, int(harm.sum())  # frozen h12: 64.2%
    return harm


def kappa(a, b):
    po = float((a == b).mean())
    p1, p2 = float(a.mean()), float(b.mean())
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return (po - pe) / (1 - pe)


def main():
    harm = consensus()
    cod = pd.read_csv(ROOT / "data/runs/codlite_0_0156/postdec.csv",
                      dtype={"image": str}).set_index("image")
    mse = pd.read_csv(ROOT / "data/runs/mbt2018m_q1/postdec.csv",
                      dtype={"image": str}).set_index("image")
    common = sorted(set(cod.index) & set(mse.index))
    assert len(common) == 867, len(common)
    rp_mse = mse.loc[common].rp_pj90.to_numpy()
    rp_panel = cod.loc[harm.index].rp_pj90.to_numpy()
    h = harm.to_numpy()

    rng = np.random.default_rng(SEED)
    rows = []
    for rep in range(REPS):
        perm = rng.permutation(len(common))
        tau = float(np.percentile(rp_mse[perm[:N_DESIGN]], 95))
        flags = (rp_panel > tau).astype(int)
        rows.append({"rep": rep, "tau": tau,
                     "flag_rate": float(flags.mean()),
                     "kappa": kappa(flags, h)})
    df = pd.DataFrame(rows)
    df.to_csv(Path(__file__).with_name("tau_rule_panel_splits.csv"),
              index=False)

    rate = df.flag_rate
    print(f"panel harm: {h.mean():.1%} ({int(h.sum())}/400)")
    print(f"tau (design-split p95 of MSE rp_pj90): "
          f"mean {df.tau.mean():.4f}  range [{df.tau.min():.4f}, "
          f"{df.tau.max():.4f}]")
    print(f"tau-rule flag rate on the 400 pairs: mean {rate.mean():.1%}  "
          f"range [{rate.min():.1%}, {rate.max():.1%}]")
    print(f"panel/tau-rule ratio: {h.mean() / rate.mean():.2f}x")
    print(f"tau-rule kappa vs consensus: mean {df.kappa.mean():+.3f}  "
          f"range [{df.kappa.min():+.3f}, {df.kappa.max():+.3f}]")


if __name__ == "__main__":
    main()
