#!/usr/bin/env python3
"""Check every invariant the pre-registration claims, on the delivered files.

Run from either bundle directory:  python3 verify.py [path-to-sealed-key]

The protocol cites this script instead of quoting positions and counts that
go stale on every rebuild. Anything printed as FAIL must be fixed before a
single trial is labeled.
"""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYPATH = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path.home() / "Desktop/false-certainty-backups/labeling_key.csv"
fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


man = json.loads((HERE / "manifest.json").read_text())
trials = man["trials"]
img = HERE / "img"
print(f"\n{HERE.name}: {len(trials)} trials")

# ---------- integrity ----------
refs = [Path(p).name for t in trials for p in t["images"]]
have = {p.name for p in img.iterdir() if p.suffix == ".png"}
check("every referenced panel exists", not [r for r in refs if r not in have])
check("no orphan panels", not (have - set(refs)),
      f"{len(have - set(refs))} extra")
check("no panel shared between trials", len(set(refs)) == len(refs))
check("trial ids opaque and unique",
      all(len(t["id"]) == 12 and all(c in "0123456789abcdef" for c in t["id"])
          for t in trials) and len({t["id"] for t in trials}) == len(trials))
check("panel names opaque",
      all(len(Path(r).stem) == 16 and all(c in "0123456789abcdef" for c in Path(r).stem)
          for r in refs))

# ---------- no side cue ----------
sizes_eq = [os.path.getsize(HERE / t["images"][0]) == os.path.getsize(HERE / t["images"][1])
            for t in trials]
check("both panels of a pair have identical byte size", all(sizes_eq),
      f"{sizes_eq.count(False)} unequal")


def chunks(p):
    b = Path(p).read_bytes()
    out, i = [], 8
    while i < len(b):
        ln = int.from_bytes(b[i:i + 4], "big")
        out.append(b[i + 4:i + 8].decode("latin1"))
        i += 12 + ln
    return out


sym = [Counter(chunks(HERE / t["images"][0])) == Counter(chunks(HERE / t["images"][1]))
       for t in trials[:200]]
check("panels of a pair carry the same PNG chunk types", all(sym),
      f"{sym.count(False)} asymmetric of {len(sym)}")
blob = json.dumps(man)
leaks = [w for w in ("codlite", "stablecodec", "msillm", "mbt2018", "gauss",
                     "jpeg", "bright", "resize", "_a.", "_b.") if w in blob]
check("manifest leaks no condition names", not leaks, str(leaks))
check("directory listing blocked", (img / "index.html").exists())
# known, accepted residual channel (Amendment 3.4): MEASURE it, do not
# just mention it, so its size is on record and never a surprise
def idat_len(p):
    b = Path(p).read_bytes()
    i, total = 8, 0
    while i < len(b):
        ln = int.from_bytes(b[i:i + 4], "big")
        if b[i + 4:i + 8] == b"IDAT":
            total += ln
        i += 12 + ln
    return total
n_diff = sum(idat_len(HERE / t["images"][0]) != idat_len(HERE / t["images"][1])
             for t in trials)
print(f"  [note] accepted channel (Amendment 3.4): within-pair IDAT lengths "
      f"differ on {n_diff}/{len(trials)} trials; rendered pixels unaffected")

# ---------- hashes ----------
bm = json.loads((HERE / "bundle_manifest.json").read_text())
mism = []
for k, v in bm["files"].items():
    if k.startswith("img/") or k in ("manifest.json", "index.html", "server.py"):
        f = HERE / k
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != v:
            mism.append(k)
check("every recorded hash matches the delivered file", not mism,
      f"stale: {mism[:4]}")
root = hashlib.sha256("\n".join(
    f"{k} {v}" for k, v in sorted(bm["files"].items())).encode()).hexdigest()
check("recorded root equals the recomputed root over the hash list",
      root == bm["root_sha256_of_listed_files"])
check("bundle_root.txt equals the recorded root",
      (HERE / "bundle_root.txt").exists()
      and (HERE / "bundle_root.txt").read_text().strip() == root)

# ---------- order, needs the sealed key ----------
if not KEYPATH.exists():
    print(f"  [skip] order checks: sealed key not found at {KEYPATH}")
else:
    import pandas as pd
    key = pd.read_csv(KEYPATH, dtype={"trial_id": str, "image": str, "public_id": str})
    k = key.dropna(subset=["public_id"]).set_index("public_id")
    pos = {t["id"]: i for i, t in enumerate(trials)}
    task = {t["id"]: t["task"] for t in trials}
    kind = {i: k.loc[i, "kind"] for i in pos if i in k.index}
    scored = ("real", "anchor", "premise_input", "catch_identical", "catch_different")

    ok_train = True
    for tk in set(task.values()):
        tr = [pos[i] for i in pos if task[i] == tk and kind.get(i) == "training"]
        sc = [pos[i] for i in pos if task[i] == tk and kind.get(i) in scored]
        if tr and sc and max(tr) > min(sc):
            ok_train = False
    check("training precedes every scored trial of its block", ok_train)

    gaps = []
    for i in pos:
        if kind.get(i) == "repeat":
            o = k.loc[i, "repeat_of"]
            oid = k[k.trial_id == o].index
            if len(oid) and oid[0] in pos:
                gaps.append(pos[i] - pos[oid[0]])
    check("every retest follows its original by >= 112 trials",
          bool(gaps) and min(gaps) >= 112, f"min gap {min(gaps) if gaps else 'n/a'}")

    cert = k[(k.task == "fidelity") & (k.kind == "real")]
    other = k[k.kind.isin(["training", "catch_identical", "anchor"])]
    pre = 0
    for im in set(cert.image.dropna()) & set(other.image.dropna()):
        cid = cert[cert.image == im].index[0]
        if cid not in pos:
            continue
        pre += any(pos[o] < pos[cid] for o in other[other.image == im].index if o in pos)
    check("no certificate trial preceded by the same source image", pre == 0,
          f"{pre} pre-exposed")

    seq = [task[t["id"]] for t in trials if kind.get(t["id"]) != "repeat"]
    runs = [b for i, b in enumerate(seq) if i == 0 or seq[i - 1] != b]
    check("scored blocks are contiguous (retests may sit later by design)",
          len(runs) == len(set(runs)), str(runs))

    ce = [(pos[i], float(k.loc[i, "e0"])) for i in pos
          if kind.get(i) == "real" and task[i] == "fidelity" and i in k.index
          and pd.notna(k.loc[i, "e0"])]
    if ce:
        from scipy.stats import spearmanr
        r = spearmanr([x for x, _ in ce], [y for _, y in ce]).statistic
        check("presentation position uncorrelated with e0", abs(r) < 0.05, f"rho={r:+.4f}")
        ims = [k.loc[i, "image"] for i in pos if kind.get(i) == "real"
               and task[i] == "fidelity"]
        check("certificate images are distinct", len(set(ims)) == len(ims),
              f"{len(ims)} trials, {len(set(ims))} images")

print(f"\n{'ALL CHECKS PASSED' if not fails else 'FAILURES: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
