#!/usr/bin/env python3
"""Finish the pairs the local run could not settle, through OpenRouter.

The local Qwen3.8-27B thinking run left some pairs without a verdict: the
reasoning trace hit the token budget before closing. Those pairs are not
dropped; they are re-asked here with the same rubric and the same model, a
large reasoning budget, and the provider recorded per row, so the final
table covers all 400 pairs and every row says where it came from.

Key: ~/.fc_openrouter_key (or OPENROUTER_API_KEY). Pairs dir:
FC_PAIRS_DIR env; result CSV: FC_THINK_CSV env (default: next to this
script).
Usage: m12_openrouter_finish.py [model-id]
"""
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image

RUNS = Path(os.environ.get(
    "FC_PAIRS_DIR", str(Path.home() / "fc-judge-pairs/codlite_0_0156")))
CSV = Path(os.environ.get(
    "FC_THINK_CSV",
    str(Path(__file__).with_name("vlm_judge_qwen38_27b_think_bf16.csv"))))
API = "https://openrouter.ai/api/v1/chat/completions"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen/qwen3.8-27b"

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
    k = os.environ.get("OPENROUTER_API_KEY", "")
    f = Path.home() / ".fc_openrouter_key"
    if not k and f.exists():
        k = f.read_text().strip()
    if not k:
        sys.exit("no key: write it to ~/.fc_openrouter_key")
    return k


def as_url(data, mime):
    return {"type": "image_url", "image_url": {
        "url": f"data:{mime};base64," + base64.b64encode(data).decode()}}


def stimuli(image):
    d = RUNS / image
    png = (d / "input_original.png").read_bytes()
    b = io.BytesIO()
    Image.open(d / "recon_original.png").convert("RGB").save(
        b, format="JPEG", quality=90, subsampling=0)
    return png, b.getvalue()


def ask(apikey, png, jpg, tries=5):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            as_url(png, "image/png"), as_url(jpg, "image/jpeg"),
            {"type": "text", "text": RUBRIC}]}],
        "max_tokens": 16000, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
        "reasoning": {"effort": "high"},
    }).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Authorization": f"Bearer {apikey}",
        "Content-Type": "application/json",
        "X-Title": "false-certainty judge benchmark"})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                out = json.loads(r.read())
            m = out["choices"][0]["message"]
            return (m.get("content") or "").strip(), \
                (m.get("reasoning") or ""), \
                out.get("provider", "?"), out.get("usage", {})
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503) and t < tries - 1:
                time.sleep(20 * (t + 1))
                continue
            sys.exit(f"HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError):
            if t < tries - 1:
                time.sleep(20)
                continue
            raise


def main():
    apikey = key()
    df = pd.read_csv(CSV, dtype={"image": str})
    if "via" not in df.columns:
        df["via"] = "local"
    todo = df.index[df.level < 0].tolist()
    print(f"{len(df)} rows, {len(todo)} without a verdict -> asking {MODEL}",
          flush=True)
    ptok = ctok = 0
    for n, i in enumerate(todo):
        im = df.at[i, "image"]
        png, jpg = stimuli(im)
        content, reasoning, provider, usage = ask(apikey, png, jpg)
        hits = re.findall(r"[0-3]", content)
        lvl = int(hits[-1]) if hits else -1
        df.at[i, "level"] = lvl
        df.at[i, "raw"] = (reasoning + "\n</think>\n" + content).strip()
        df.at[i, "think_chars"] = len(reasoning)
        df.at[i, "via"] = f"openrouter:{provider}"
        ptok += usage.get("prompt_tokens", 0)
        ctok += usage.get("completion_tokens", 0)
        df.to_csv(CSV, index=False)
        print(f"  {n + 1}/{len(todo)} {im} level={lvl} "
              f"reasoning={len(reasoning)} chars via {provider}", flush=True)
    left = int((df.level < 0).sum())
    cost = ptok * 0.45e-6 + ctok * 3.2e-6
    print(f"\nsettled {len(df) - left}/{len(df)}; still unresolved {left}")
    print(f"tokens in {ptok} out {ctok} -> about ${cost:.2f}")
    print(df.level.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
