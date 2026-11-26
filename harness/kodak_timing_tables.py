"""Rebuild the Kodak-24 codec and sender timing tables from the recorded GPU runs."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parents[1] / "data/analysis/kodak_timings"
TIERS = {
    "codlite": ["0_0039", "0_0156", "0_0312", "0_1250"],
    "stablecodec": ["ft32", "ft16", "ft8", "ft4"],
}
MODES = ["matched_encode", "route", "route_orbit"]


def read_run(name):
    return json.loads((DATA / "raw" / f"bench-{name}.json").read_text())


def write_table(name, rows):
    with (DATA / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def latency(values):
    values = sorted(values)
    pos = 0.95 * (len(values) - 1)
    fraction = pos % 1
    p95 = values[int(pos)] * (1 - fraction) + values[math.ceil(pos)] * fraction
    return mean(values), median(values), p95


def codec_table():
    specs = [f"{family}:{tier}" for family, tiers in TIERS.items() for tier in tiers]
    specs += ["msillm:1", "mbt2018m:1", "mbt2018m:3", "jpeg:10", "jpeg:30"]
    table = []
    for spec in specs:
        profile = read_run(spec.replace(":", "_"))
        rows = profile["rows"]
        enc, enc_med, enc_p95 = latency(r["enc_ms"] for r in rows)
        dec, dec_med, dec_p95 = latency(r["dec_ms"] for r in rows)
        table.append(dict(codec=spec, params=profile["params"],
                          enc_gflops=profile["encode"]["flops"] / 1e9 or "",
                          dec_gflops=profile["decode"]["flops"] / 1e9 or "",
                          bpp=mean(r["payload_bytes"] for r in rows) * 8 / 512**2,
                          n=len(rows), enc_mean_ms=enc, dec_mean_ms=dec,
                          enc_median_ms=enc_med, dec_median_ms=dec_med,
                          enc_p95_ms=enc_p95, dec_p95_ms=dec_p95))
    return table


def sender_work(family, mode, row, costs, embedding):
    tiers = TIERS[family]
    fallback = row["tier"] == "fallback"
    selected = "mbt2018m:1" if fallback else f"{family}:{row['tier']}"
    if mode == "matched_encode":
        return costs[selected][0]
    # The source needs one embedding. Each visited tier encodes, decodes and embeds once.
    attempts = row["attempts"]
    assert attempts == (len(tiers) if fallback else tiers.index(row["tier"]) + 1)
    total = embedding + sum(sum(costs[f"{family}:{t}"]) + embedding for t in tiers[:attempts])
    if fallback:
        return total + costs[selected][0]
    if mode == "route_orbit":
        total += 6 * (sum(costs[selected]) + embedding)
    return total


def sender_table(codecs):
    costs = {r["codec"]: (r["enc_gflops"], r["dec_gflops"]) for r in codecs}
    table = []
    for family, run in [("codlite", "router"), ("stablecodec", "router_stable")]:
        profile = read_run(run)
        embedding = profile["dino_profile"]["flops"] / 1e9
        previous = {}
        previous_gflops = None
        for mode in MODES:
            paired = {(r["image"], r["rep"]): r for r in profile["rows"] if r["mode"] == mode}
            assert len(paired) == 24 * 3
            if previous:
                assert paired.keys() == previous.keys()
                for key, row in paired.items():
                    assert (row["tier"], row["payload_bytes"]) == (previous[key]["tier"], previous[key]["payload_bytes"])
            avg, med, p95 = latency(r["ms"] for r in paired.values())
            gflops = mean(sender_work(family, mode, r, costs, embedding) for r in paired.values())
            delta = mean(row["ms"] - previous[key]["ms"] for key, row in paired.items()) if previous else 0.0
            table.append(dict(family=family, mode=mode, n=len(paired), mean_ms=avg, median_ms=med,
                              p95_ms=p95, increment_ms=delta, mean_gflops=gflops,
                              increment_gflops=gflops - previous_gflops if previous_gflops is not None else 0.0))
            previous, previous_gflops = paired, gflops
    return table


if __name__ == "__main__":
    codecs = codec_table()
    write_table("codecs.csv", codecs)
    write_table("sender.csv", sender_table(codecs))
