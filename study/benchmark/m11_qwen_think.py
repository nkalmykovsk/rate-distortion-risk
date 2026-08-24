#!/usr/bin/env python3
"""Qwen3.8-27B as a judge in thinking mode, batched and shardable.

Same rubric and stimuli as the rest of the judge zoo; the differences are
forced by the model rather than chosen:

  * thinking is on and decoded with the vendor's recommended sampling
    (temperature 1.0, top_p 0.95, top_k 20), because greedy decoding is
    discouraged for reasoning mode;
  * a verdict counts only if the trace actually closed with </think>. An
    unfinished trace is recorded as level -1, never guessed at from digits
    that appear inside the reasoning;
  * unfinished pairs are simply left at -1, and a later pass with a larger
    MAXNEW picks them up, because resume skips only rows with level >= 0.

Environment:
  BATCH   sequences generated together (default 4)
  MAXNEW  reasoning budget in tokens (default 4096)
  SHARD   "i/N", process only every N-th pair starting at i (default "0/1")
  QUANT4  set to 1 to load in 4-bit instead of bfloat16

Output: analysis/vlm_judge_qwen38_27b_think_bf16[_s<i>].csv
"""
import io
import os
import re
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

FP = Path("/app/fc-pilot")
RUNS = FP / "runs/codlite_0_0156"
MID = "Qwen/Qwen3.8-27B"
DEV = "cuda"
SEED = 20260813

BATCH = int(os.environ.get("BATCH", "4"))
MAXNEW = int(os.environ.get("MAXNEW", "4096"))
SHARD = os.environ.get("SHARD", "0/1")
QUANT4 = os.environ.get("QUANT4", "") == "1"
SI, SN = (int(v) for v in SHARD.split("/"))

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


def jpeg90(im):
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=90, subsampling=0)
    b.seek(0)
    return Image.open(b).convert("RGB").copy()


def pairs():
    key = pd.read_csv(FP / "analysis/labeling_key.csv",
                      dtype={"trial_id": str, "image": str, "public_id": str})
    cert = key[(key.task == "fidelity") & (key.kind == "real")
               & (key.codec == "codlite_0_0156")]
    names = sorted(cert.image.dropna().unique())
    for n, im in enumerate(names):
        if n % SN != SI:
            continue
        d = RUNS / im
        if (d / "input_original.png").exists():
            yield im, Image.open(d / "input_original.png").convert("RGB"), \
                jpeg90(Image.open(d / "recon_original.png").convert("RGB"))


def verdict(out):
    """A level is read only from what follows a closed reasoning trace."""
    if "</think>" not in out:
        return -1
    hits = re.findall(r"[0-3]", out.rsplit("</think>", 1)[-1])
    return int(hits[-1]) if hits else -1


def main():
    from transformers import AutoProcessor, BitsAndBytesConfig
    import transformers
    proc = AutoProcessor.from_pretrained(MID, max_pixels=768 * 768)
    proc.tokenizer.padding_side = "left"
    mkw = {"quantization_config": BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4")} if QUANT4 else {"dtype": torch.bfloat16}
    print(f"[qwen38-think] loading {MID} 4bit={QUANT4} batch={BATCH} "
          f"maxnew={MAXNEW} shard={SHARD}", flush=True)
    mdl = transformers.AutoModelForImageTextToText.from_pretrained(
        MID, device_map=DEV, **mkw).eval()

    tag = "qwen38_27b_think_bf16" + (f"_s{SI}" if SN > 1 else "")
    out_csv = FP / f"analysis/vlm_judge_{tag}.csv"
    done = {}
    if out_csv.exists():
        prev = pd.read_csv(out_csv, dtype={"image": str})
        done = {r.image: r._asdict() for r in prev.itertuples()}
        n_ok = sum(1 for v in done.values() if v["level"] >= 0)
        print(f"[qwen38-think] resuming: {n_ok} settled, "
              f"{len(done) - n_ok} unfinished to retry", flush=True)

    todo, rows = [], []
    for im, x, dl in pairs():
        if im in done and done[im]["level"] >= 0:
            rows.append({k: done[im][k] for k in
                         ("image", "raw", "level", "think_chars")})
        else:
            todo.append((im, x, dl))
    print(f"[qwen38-think] {len(rows)} carried over, {len(todo)} to generate",
          flush=True)

    for b0 in range(0, len(todo), BATCH):
        chunk = todo[b0:b0 + BATCH]
        texts, images = [], []
        for _, x, dl in chunk:
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": x},
                {"type": "image", "image": dl},
                {"type": "text", "text": RUBRIC}]}]
            texts.append(proc.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=True))
            images.append([x, dl])
        inputs = proc(text=texts, images=images, padding=True,
                      return_tensors="pt").to(DEV)
        torch.manual_seed(SEED + b0)
        with torch.no_grad():
            gen = mdl.generate(**inputs, do_sample=True, temperature=1.0,
                               top_p=0.95, top_k=20, max_new_tokens=MAXNEW)
        new = gen[:, inputs["input_ids"].shape[1]:]
        outs = proc.batch_decode(new, skip_special_tokens=False)
        for (im, _, _), out in zip(chunk, outs):
            out = re.sub(r"<\|[^|]*\|>", "", out).strip()
            lvl = verdict(out)
            rows.append({"image": im, "raw": out, "level": lvl,
                         "think_chars": len(out.rsplit("</think>", 1)[0])})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        d = pd.DataFrame(rows[-len(chunk):])
        print(f"[qwen38-think] {len(rows)}/{len(rows) + len(todo) - b0 - len(chunk)}"
              f" levels={list(d.level)} chars={list(d.think_chars)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    fin = df[df.level >= 0]
    print(df.level.value_counts().sort_index().to_string(), flush=True)
    print(f"[qwen38-think] settled {len(fin)}/{len(df)}; trace median "
          f"{fin.think_chars.median():.0f} chars", flush=True)
    print("DONE qwen38_think", flush=True)


if __name__ == "__main__":
    main()
