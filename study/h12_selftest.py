#!/usr/bin/env python3
"""Synthetic end-to-end test of the frozen pipeline (kept in the package).

Fabricates a label set that exercises every pre-registered branch: three
complete raters (two desktop, one mobile), one partial rater, one author
token, out-of-order revisions (an offline correction arriving after a newer
row), and rows past the deadline. Runs h12_panel_analysis.py twice (R=3
consensus; R=2 per-adjudicator) and checks the markers that matter.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = Path.home() / "Desktop/false-certainty-backups/labeling_key.csv"
OUT = Path("/tmp/h12_selftest")


def build(labels, include_third=True):
    labels.mkdir(parents=True, exist_ok=True)
    for f in labels.glob("*.jsonl"):
        f.unlink()
    key = pd.read_csv(KEY, dtype={"public_id": str})
    k = key.dropna(subset=["public_id"])
    fid = k[k.task == "fidelity"]
    random.seed(7)
    raters = [("aaaa1111", "desktop"), ("bbbb2222", "desktop")]
    if include_third:
        raters.append(("cccc3333", "mobile"))
    for tok, mode in raters:
        with open(labels / f"{tok}.jsonl", "w") as fh:
            for _, row in fid.iterrows():
                resp = random.choices(["0", "1", "2", "3", "x"],
                                      [10, 55, 25, 6, 4])[0]
                if row.kind == "catch_identical":
                    resp = "0" if random.random() < 0.9 else "1"
                fh.write(json.dumps({
                    "rater": tok, "trial_id": row.public_id,
                    "task": "fidelity", "response": resp, "mode": mode,
                    "rt_ms": 4000, "ts": "2026-08-20T10:00:00Z",
                    "bundle": "selftest0", "server_ts": "2026-08-20T10:00:01Z",
                }) + "\n")
    # partial rater: 50 rows
    with open(labels / "dddd4444.jsonl", "w") as fh:
        for _, row in fid[fid.kind == "real"].head(50).iterrows():
            fh.write(json.dumps({
                "rater": "dddd4444", "trial_id": row.public_id,
                "task": "fidelity", "response": "1", "mode": "desktop",
                "rt_ms": 3000, "ts": "2026-08-20T11:00:00Z",
                "server_ts": "2026-08-20T11:00:01Z"}) + "\n")
    # author token: full pass, all "1"
    with open(labels / "eeee5555.jsonl", "w") as fh:
        for _, row in fid.iterrows():
            fh.write(json.dumps({
                "rater": "eeee5555", "trial_id": row.public_id,
                "task": "fidelity", "response": "1", "mode": "desktop",
                "rt_ms": 2000, "ts": "2026-08-20T12:00:00Z",
                "server_ts": "2026-08-20T12:00:01Z"}) + "\n")
    # out-of-order revision: rater aaaa answers one trial "0" with a LATER
    # client ts but EARLIER file position must lose; append the older row
    # after the newer one - the ts rule must pick the later ts
    t0 = fid[fid.kind == "real"].iloc[0].public_id
    with open(labels / "aaaa1111.jsonl", "a") as fh:
        fh.write(json.dumps({"rater": "aaaa1111", "trial_id": t0,
                             "task": "fidelity", "response": "3",
                             "mode": "desktop", "rt_ms": 5000,
                             "ts": "2026-08-21T09:00:00Z",
                             "server_ts": "2026-08-21T09:00:01Z"}) + "\n")
        fh.write(json.dumps({"rater": "aaaa1111", "trial_id": t0,
                             "task": "fidelity", "response": "0",
                             "mode": "desktop", "rt_ms": 100,
                             "ts": "2026-08-19T09:00:00Z",
                             "server_ts": "2026-08-21T10:00:00Z"}) + "\n")
        # and one row past the deadline: must be excluded
        fh.write(json.dumps({"rater": "aaaa1111", "trial_id": t0,
                             "task": "fidelity", "response": "x",
                             "mode": "desktop", "rt_ms": 100,
                             "ts": "2026-08-30T09:00:00Z",
                             "server_ts": "2026-08-30T09:00:01Z"}) + "\n")


def run(labels):
    return subprocess.run(
        [sys.executable, str(HERE / "h12_panel_analysis.py"), str(labels),
         str(KEY), "--author", "eeee5555", "--force"],
        capture_output=True, text=True).stdout


def main():
    labels = OUT / "labels"
    build(labels, include_third=True)
    out = run(labels)
    checks = {
        "consensus computed": "PRIMARY: certificate under the panel-consensus" in out,
        "deadline exclusion counted": "rows after deadline (excluded): 1" in out,
        "bundle mismatches reported": "bundle-prefix mismatches" in out,
        "author separated": "author eeee5555" in out,
        "partial agreement": "partial dddd4444" in out,
        "device table": "harm by device" in out,
        "side bias": "side bias" in out,
        "flip curve": "adversarial flips" in out,
    }
    build(labels, include_third=False)
    out2 = run(labels)
    checks["R=2 per-adjudicator branch"] = "per-adjudicator" in out2 and \
        "PRIMARY: certificate under the panel-consensus" not in out2
    log = HERE / "h12_selftest_log.txt"
    log.write_text("SELFTEST RESULTS\n" + "".join(
        f"  [{'PASS' if v else 'FAIL'}] {n}\n" for n, v in checks.items())
        + "\n--- R=3 run tail ---\n" + out[-2200:]
        + "\n--- R=2 run tail ---\n" + out2[-1200:])
    print(log.read_text()[:800])
    if not all(checks.values()):
        sys.exit(1)
    print("ALL SELFTEST CHECKS PASSED")


if __name__ == "__main__":
    main()
