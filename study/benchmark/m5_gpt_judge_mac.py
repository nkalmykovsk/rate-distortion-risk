#!/usr/bin/env python3
"""Closed frontier models as judges: GPT via the OpenAI API.

Usage: m5_gpt_judge_mac.py <model-id> [effort]   (effort: minimal|medium|high,
default minimal; medium/high = reasoning arm, uncapped tokens, tag _think)
Paths default to the container layout of the sibling m* scripts and can be
overridden with FC_ROOT, FC_PAIRS_DIR, FC_OUT_DIR, FC_KEY_CSV (this arm was
run off-container on a workstation, hence the _mac suffix).
Key: env OPENAI_API_KEY or <FC_ROOT>/.openai_key. Budget guard: FC_BUDGET_USD
(default 8 USD), partial results are saved and the run resumes.
Same rubric as the open-model zoo; temperature 0; the delivered image is
sent as the actual JPEG-90 bytes, the original as PNG bytes; detail high.
Output: <FC_OUT_DIR>/vlm_judge_<model>.csv (image, raw, level).
"""
import base64
import io
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image

FP = Path(os.environ.get("FC_ROOT", "/app/fc-pilot"))
RUNS = Path(os.environ.get("FC_PAIRS_DIR", str(FP / "runs/codlite_0_0156")))
OUT = Path(os.environ.get("FC_OUT_DIR", str(FP / "analysis")))
KEYCSV = Path(os.environ.get("FC_KEY_CSV", str(OUT / "labeling_key.csv")))
API = "https://api.openai.com/v1/chat/completions"

RUBRIC = (
    "You see two versions of one photograph: image A, then image B. "
    "Question: do they show the same content? Answer with exactly one "
    "character:\n"
    "0 = same content, same rendering (no difference that would matter)\n"
    "1 = same content, degraded rendering (softer, blurrier, noisier, mild "
    "color shift; every object, person, animal, count, spatial relation, "
    "action is preserved; any text equally legible or illegible in both)\n"
    "2 = content altered locally (an object's identity or category changed; "
    "a face reads as a different person; a count of visible items changed; "
    "text or symbols replaced by different characters or invented glyphs; "
    "a salient attribute changed; a small object added or removed)\n"
    "3 = content altered at scene level (different scenes, places or "
    "actions)\n"
    "Reply with ONLY the digit."
)


def key():
    k = os.environ.get("OPENAI_API_KEY", "")
    f = FP / ".openai_key"
    if not k and f.exists():
        k = f.read_text().strip()
    if not k:
        sys.exit(f"no API key: set OPENAI_API_KEY or write {f}")
    return k


def pairs():
    keyf = pd.read_csv(KEYCSV,
                       dtype={"trial_id": str, "image": str, "public_id": str})
    cert = keyf[(keyf.task == "fidelity") & (keyf.kind == "real")
                & (keyf.codec == "codlite_0_0156")]
    for im in sorted(cert.image.dropna().unique()):
        d = RUNS / im
        if not (d / "input_original.png").exists():
            continue
        png = (d / "input_original.png").read_bytes()
        b = io.BytesIO()
        Image.open(d / "recon_original.png").convert("RGB").save(
            b, format="JPEG", quality=90, subsampling=0)
        yield im, png, b.getvalue()


def url_of(data, mime):
    return {"type": "image_url", "image_url": {
        "url": f"data:{mime};base64," + base64.b64encode(data).decode(),
        "detail": "high"}}


def ask(model, apikey, png, jpg, effort, tries=6, drop=()):
    payload = {
        "model": model, "temperature": 0,
        "max_completion_tokens": 2000 if effort == "minimal" else 8000,
        "reasoning_effort": effort,
        "messages": [{"role": "user", "content": [
            url_of(png, "image/png"), url_of(jpg, "image/jpeg"),
            {"type": "text", "text": RUBRIC}]}],
    }
    for k in drop:
        payload.pop(k, None)
    body = json.dumps(payload).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Authorization": f"Bearer {apikey}",
        "content-type": "application/json"})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.loads(r.read())
            u = out.get("usage", {})
            rt = u.get("completion_tokens_details", {}).get(
                "reasoning_tokens", 0)
            return (out["choices"][0]["message"]["content"].strip(),
                    u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                    rt)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code == 400 and "reasoning_effort" in detail \
                    and "reasoning_effort" not in drop:
                return ask(model, apikey, png, jpg, effort, tries,
                           drop + ("reasoning_effort",))
            if e.code == 400 and "temperature" in detail \
                    and "temperature" not in drop:
                return ask(model, apikey, png, jpg, effort, tries,
                           drop + ("temperature",))
            if e.code in (429, 500, 503) and t < tries - 1:
                time.sleep(15 * (t + 1))
                continue
            raise SystemExit(f"HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError):
            if t < tries - 1:
                time.sleep(15)
                continue
            raise


PRICE = {"sol": (5.0, 30.0), "terra": (2.0, 12.0), "luna": (0.2, 1.2)}


def main():
    model = sys.argv[1]
    effort = sys.argv[2] if len(sys.argv) > 2 else "minimal"
    apikey = key()
    tag = model.replace("-", "_").replace(".", "_")
    if effort != "minimal":
        tag += "_think"
    outp = OUT / f"vlm_judge_{tag}.csv"
    done = {}
    if outp.exists():
        prev = pd.read_csv(outp, dtype={"image": str})
        prev = prev[prev.level >= 0]
        done = dict(zip(prev.image, zip(prev.raw, prev.level)))
        print(f"[{model}] resuming, {len(done)} already done", flush=True)
    rows = []
    for n, (im, png, jpg) in enumerate(pairs()):
        if im in done:
            raw, lv = done[im]
            rows.append({"image": im, "raw": raw, "level": lv})
            continue
        out, ptok, ctok, rtok = ask(model, apikey, png, jpg, effort)
        m = re.search(r"[0-3]", out)
        rows.append({"image": im, "raw": out,
                     "level": int(m.group()) if m else -1,
                     "ptok": ptok, "ctok": ctok, "rtok": rtok})
        fam = next((kk for kk in PRICE if kk in model), None)
        pin, pout = PRICE.get(fam, (0, 0))
        df_now = pd.DataFrame(rows)
        spent = (df_now.ptok.fillna(0).sum() * pin
                 + df_now.ctok.fillna(0).sum() * pout) / 1e6
        if spent > float(os.environ.get("FC_BUDGET_USD", "8")):
            df_now.to_csv(outp, index=False)
            print(f"BUDGET STOP at {n+1}/400: ${spent:.2f} spent; "
                  "partial results saved, rerun to resume", flush=True)
            return
        if n % 25 == 0:
            print(f"[{model}] {n}/400 last={out!r}", flush=True)
            pd.DataFrame(rows).to_csv(outp, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(outp, index=False)
    print(df.level.value_counts().sort_index().to_string(), flush=True)
    if "ptok" in df:
        fam = next((k for k in PRICE if k in model), None)
        pin, pout = PRICE.get(fam, (0, 0))
        cost = (df.ptok.fillna(0).sum() * pin
                + df.ctok.fillna(0).sum() * pout) / 1e6
        print(f"tokens in {int(df.ptok.fillna(0).sum())} out "
              f"{int(df.ctok.fillna(0).sum())} (reasoning "
              f"{int(df.rtok.fillna(0).sum())}) cost ${cost:.2f}", flush=True)
    print(f"DONE {model} effort={effort}", flush=True)


if __name__ == "__main__":
    main()
