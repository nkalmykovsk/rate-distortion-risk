#!/usr/bin/env python3
"""Frozen multi-rater analysis for the remote panel (fixed before any label).

Usage:
  h12_panel_analysis.py <labels_dir> <sealed_key.csv>
      [--deadline 2026-08-23T20:59:00Z] [--author tok1,tok2] [--force]

Pre-registered pipeline, executed in this order and nothing else:
 1. Cutoff. Only rows with server_ts <= deadline (default 23:59 MSK
    2026-08-23 = 20:59 UTC) enter any computation; later rows are counted
    and reported. Before the deadline the script prints counts only and
    refuses aggregates (--force is for synthetic dry runs).
 2. Ingest labels/<token>.jsonl. Within one rater, the row with the LATEST
    client timestamp per trial wins (undo and offline corrections produce
    several rows; file order breaks ties). Rows whose server-stamped bundle
    prefix differs from the expected one are counted and reported.
 3. Completion: a rater is COMPLETE iff their deduplicated in-cutoff rows
    cover all 400 certificate trial ids (kind real, task fidelity).
 4. Panel: all complete raters, minus the author tokens (--author). With
    >= 3 members: consensus analysis. With 1-2: per-adjudicator wording,
    no consensus. With 0: descriptive only.
 5. Primary loss per image: majority of 1{response in {2,3,x}}, tie -> 1.
 6. Certificate: e0 from the key, 200/200 splits, default_rng(20260813),
    R=40, tie-inclusive threshold, alphas .02/.05/.10 with event counts;
    primary alpha=0.05; bootstrap over images B=2000 on the fixed splits.
 7. Always reported, never selected among: QC per rater (catch-0 accuracy,
    retest agreement, X rate, RT median and <400 ms fraction, devices),
    harm by device, desktop-DOMINANT subpanel certificate (>= 90% desktop
    answers, >= 3 raters), strict-loss sensitivity, per-rater certificates,
    partial-session agreement with the panel, author-vs-panel agreement,
    side-bias check, adversarial flip curve to k=60.
"""
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DEADLINE = "2026-08-23T20:59:00Z"          # 23:59 MSK
MIN_PANEL = 3
SEED, R, BOOT = 20260813, 40, 2000
ALPHAS = (0.02, 0.05, 0.10)
HARM = {"2", "3", "x"}
STRICT = {"3", "x"}


def parse_ts(v):
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except Exception:
        return None


def crc_lambda(losses, scores, alpha):
    o = np.argsort(scores, kind="stable")
    s_, l_ = scores[o], losses[o]
    csum = np.cumsum(l_)
    n = len(s_)
    last = np.searchsorted(s_, s_, side="right") - 1
    okv = (csum[last] + 1) / (n + 1) <= alpha
    return float(s_[np.max(np.nonzero(okv)[0])]) if okv.any() else -np.inf


def make_splits(n, seed=SEED, reps=R):
    rng = np.random.default_rng(seed)
    return [rng.permutation(n) for _ in range(reps)]


def certificate(e0, loss, splits, alphas=ALPHAS):
    ncal = len(e0) // 2
    out = []
    for a in alphas:
        marg, ship, ev_, exc = [], [], [], 0
        for p in splits:
            cal, te = p[:ncal], p[ncal:]
            lam = crc_lambda(loss[cal], e0[cal], a)
            sh = e0[te] <= lam
            m = float((loss[te] * sh).mean())
            marg.append(m); ship.append(float(sh.mean()))
            ev_.append(float(loss[cal].sum())); exc += m > a
        out.append({"alpha": a, "marginal": np.mean(marg),
                    "ship": np.mean(ship), "cal_events": np.mean(ev_),
                    "exceed": f"{exc}/{len(splits)}"})
    return pd.DataFrame(out)


def load_rater(path, cutoff, expected_bundle):
    """Dedup by latest client ts (file order as tie-break); apply cutoff."""
    best, order, late, badbundle = {}, {}, 0, 0
    for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines()):
        try:
            r = json.loads(ln)
            tid = str(r["trial_id"])
        except Exception:
            continue
        sts = parse_ts(r.get("server_ts"))
        if cutoff and sts and sts > cutoff:
            late += 1
            continue
        if expected_bundle and str(r.get("bundle", ""))[:8] != expected_bundle[:8]:
            badbundle += 1
        cts = parse_ts(r.get("ts")) or datetime.min.replace(tzinfo=timezone.utc)
        if tid not in best or (cts, i) >= order[tid]:
            best[tid] = r
            order[tid] = (cts, i)
    return best, late, badbundle


def votes_matrix(raters, ids, resp_set):
    return np.array([[1.0 if raters[r][t]["response"] in resp_set else 0.0
                      for t in ids] for r in raters])


def main():
    args = sys.argv[1:]
    labels_dir = Path(args[0])
    key = pd.read_csv(args[1], dtype={"trial_id": str, "image": str,
                                      "public_id": str})
    deadline = parse_ts(args[args.index("--deadline") + 1]
                        if "--deadline" in args else DEFAULT_DEADLINE)
    authors = set((args[args.index("--author") + 1].split(",")
                   if "--author" in args else []))
    force = "--force" in args
    now = datetime.now(timezone.utc)

    k = key.dropna(subset=["public_id"]).set_index("public_id")
    cert_ids = set(k[(k.task == "fidelity") & (k.kind == "real")].index)
    expected_bundle = ""
    br = Path(__file__).parent.parent / "fc-labeling-remote/bundle_root.txt"
    if br.exists():
        expected_bundle = br.read_text().strip()[:16]
    print(f"certificate ids: {len(cert_ids)} | deadline: {deadline} | "
          f"expected bundle: {expected_bundle or '?'}")

    panel, partial, author = {}, {}, {}
    n_late = n_badbundle = 0
    for f in sorted(labels_dir.glob("*.jsonl")):
        if f.name in ("_all.jsonl", "events.jsonl"):
            continue
        rows, late, bad = load_rater(f, deadline, expected_bundle)
        n_late += late; n_badbundle += bad
        target = author if f.stem in authors else (
            panel if cert_ids <= set(rows) else partial)
        target[f.stem] = rows
    print(f"complete panel raters: {sorted(panel)}")
    print(f"partial: { {r: len(v) for r, v in partial.items()} }")
    print(f"author tokens (reliability set): {sorted(author)}")
    print(f"rows after deadline (excluded): {n_late} | "
          f"bundle-prefix mismatches (reported, kept): {n_badbundle}")

    if now < deadline and not force:
        print(f"\nDEADLINE NOT REACHED ({deadline}). Counts only; no "
              "aggregate is computed. --force is for synthetic dry runs.")
        return
    if not panel:
        print("\nNo complete rater: descriptive counts only.")
        return

    # ---------------- QC (reported, never used to exclude)
    print("\nQC per panel rater")
    for r, rows in panel.items():
        cid = [t for t in rows if t in k.index
               and k.loc[t, "kind"] == "catch_identical"]
        cacc = np.mean([rows[t]["response"] == "0" for t in cid]) if cid else np.nan
        rep = [t for t in rows if t in k.index and k.loc[t, "kind"] == "repeat"]
        agr = []
        for t in rep:
            po = k[k.trial_id == k.loc[t, "repeat_of"]].index
            if len(po) and po[0] in rows:
                agr.append(rows[t]["response"] == rows[po[0]]["response"])
        rts = [float(v.get("rt_ms", np.nan)) for v in rows.values()]
        print(f"  {r}: catch0 {cacc:.2f} | retest "
              f"{np.mean(agr) if agr else float('nan'):.2f} | "
              f"X {np.mean([v['response'] == 'x' for v in rows.values()]):.1%} | "
              f"RT med {np.nanmedian(rts) / 1000:.1f}s, <400ms "
              f"{np.nanmean([t < 400 for t in rts]):.1%} | "
              f"devices {Counter(v.get('mode', '?') for v in rows.values())}")

    sub = k.loc[sorted(cert_ids)]
    e0 = sub.e0.to_numpy(float)
    ids = list(sub.index)
    splits = make_splits(len(e0))

    # ---------------- R < MIN_PANEL: per-adjudicator branch
    if len(panel) < MIN_PANEL:
        print(f"\nPANEL HAS {len(panel)} MEMBER(S) < {MIN_PANEL}: consensus "
              "is not computed; per-adjudicator results follow, to be "
              "reported in per-adjudicator wording.")
        for r in panel:
            v = votes_matrix({r: panel[r]}, ids, HARM)[0]
            print(f"\n  adjudicator {r}: harm {v.mean():.1%}")
            print(certificate(e0, v, splits).to_string(
                index=False, float_format=lambda x: f"{x:.4f}"))
        return

    # ---------------- consensus
    votes = votes_matrix(panel, ids, HARM)
    loss = ((votes.mean(axis=0) >= 0.5)).astype(float)     # tie -> 1
    print(f"\npanel harm rate (majority, tie->1): {loss.mean():.1%} of "
          f"{len(loss)}; per-rater {[f'{v.mean():.1%}' for v in votes]}")
    pa = votes.mean()
    pe = pa * pa + (1 - pa) * (1 - pa)
    po = np.mean([(votes[i] == votes[j]).mean()
                  for i in range(len(votes)) for j in range(i + 1, len(votes))])
    print(f"pairwise agreement {po:.3f} | chance-corrected "
          f"{(po - pe) / (1 - pe):.3f}")

    dev_rows = [(v.get("mode", "?"), 1.0 if v["response"] in HARM else 0.0)
                for r in panel for t, v in panel[r].items() if t in cert_ids]
    dd = pd.DataFrame(dev_rows, columns=["mode", "harm"])
    print("\nharm by device (pooled panel answers):")
    print(dd.groupby("mode").agg(n=("harm", "size"), harm=("harm", "mean"))
          .round(3).to_string())
    desk = [r for r in panel
            if np.mean([panel[r][t].get("mode") == "desktop"
                        for t in cert_ids if t in panel[r]]) >= 0.9]
    if len(desk) >= MIN_PANEL:
        ld = ((votes_matrix({r: panel[r] for r in desk}, ids, HARM)
               .mean(axis=0) >= 0.5)).astype(float)
        print(f"\nco-primary sensitivity: desktop-DOMINANT subpanel {sorted(desk)}")
        print(certificate(e0, ld, splits).to_string(
            index=False, float_format=lambda x: f"{x:.4f}"))
    else:
        print(f"\ndesktop-dominant subpanel skipped: {len(desk)} < {MIN_PANEL}")

    print("\nPRIMARY: certificate under the panel-consensus loss")
    print(certificate(e0, loss, splits).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nsensitivity: strict loss 1{response in {3,x}}")
    ls = ((votes_matrix(panel, ids, STRICT).mean(axis=0) >= 0.5)).astype(float)
    print(certificate(e0, ls, splits).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nper-rater certificates (alpha=0.05)")
    for i, r in enumerate(panel):
        c = certificate(e0, votes[i], splits, alphas=(0.05,)).iloc[0]
        print(f"  {r}: ship {c.ship:.1%} risk {c.marginal:.4f}")

    # partial sessions: agreement with the consensus on overlap
    for r, rows in partial.items():
        ov = [t for t in rows if t in cert_ids]
        if len(ov) >= 20:
            v = np.array([1.0 if rows[t]["response"] in HARM else 0.0 for t in ov])
            m = np.array([loss[ids.index(t)] for t in ov])
            print(f"partial {r}: n={len(ov)} agreement with consensus "
                  f"{(v == m).mean():.2f}")

    # author reliability set vs the consensus
    for r, rows in author.items():
        ov = [t for t in rows if t in cert_ids]
        if len(ov) >= 20:
            v = np.array([1.0 if rows[t]["response"] in HARM else 0.0 for t in ov])
            m = np.array([loss[ids.index(t)] for t in ov])
            print(f"author {r}: n={len(ov)} agreement with consensus "
                  f"{(v == m).mean():.2f} | author harm {v.mean():.1%} "
                  f"vs panel {m.mean():.1%}")

    # side-bias: consensus harm when the delivered panel was left vs right
    if "side_flipped_final" in k.columns:
        fl = sub.side_flipped_final.fillna(0).to_numpy(float)
        h0, h1 = loss[fl == 0].mean(), loss[fl == 1].mean()
        n0, n1 = int((fl == 0).sum()), int((fl == 1).sum())
        se = np.sqrt(h0 * (1 - h0) / max(n0, 1) + h1 * (1 - h1) / max(n1, 1))
        print(f"\nside bias: harm {h0:.1%} (n={n0}) vs {h1:.1%} (n={n1}), "
              f"diff {(h1 - h0):+.1%} (+-{1.96 * se:.1%})")

    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(BOOT):
        s_ = rng.integers(0, len(e0), len(e0))
        c = certificate(e0[s_], loss[s_], splits, alphas=(0.05,)).iloc[0]
        boots.append([c.ship, c.marginal])
    b = np.array(boots)
    print(f"\nbootstrap (B={BOOT}) alpha=0.05: ship "
          f"[{np.percentile(b[:, 0], 2.5):.1%}, {np.percentile(b[:, 0], 97.5):.1%}] "
          f"risk [{np.percentile(b[:, 1], 2.5):.4f}, "
          f"{np.percentile(b[:, 1], 97.5):.4f}]")

    order = np.argsort(e0)
    flips = []
    for kf in range(0, 61, 5):
        lf = loss.copy()
        nf = 0
        for i in order:
            if nf >= kf:
                break
            if lf[i] == 0:
                lf[i] = 1; nf += 1
        flips.append((kf, certificate(e0, lf, splits, alphas=(0.05,))
                      .iloc[0].marginal))
    brk = [kf for kf, m in flips if m > 0.05]
    print(f"adversarial flips to exceed alpha=0.05: "
          f"{min(brk) if brk else '>60'} of {len(loss)}")


if __name__ == "__main__":
    main()
