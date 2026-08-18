#!/usr/bin/env python3
"""VLM-as-judge on the 400 certificate pairs (Qwen2.5-VL-7B-Instruct).

The model answers the human study's rubric question for each pair
(original, delivered). Greedy decoding, fixed presentation order
(original first); one digit 0-3 expected. Output:
analysis/vlm_judge_cert400.csv (image, raw, level).
"""
import io
import re
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

FP = Path("/app/fc-pilot")
RUNS = FP / "runs/codlite_0_0156"
DEV = "cuda"
MID = "Qwen/Qwen2.5-VL-7B-Instruct"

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
    for im in sorted(cert.image.dropna().unique()):
        d = RUNS / im
        if (d / "input_original.png").exists():
            yield im, Image.open(d / "input_original.png").convert("RGB"), \
                jpeg90(Image.open(d / "recon_original.png").convert("RGB"))


def main():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MID, max_pixels=768 * 768)
    mdl = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MID, torch_dtype=torch.float16, device_map=DEV).eval()
    rows = []
    for n, (im, x, dl) in enumerate(pairs()):
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": x},
            {"type": "image", "image": dl},
            {"type": "text", "text": RUBRIC}]}]
        text = proc.apply_chat_template(msgs, tokenize=False,
                                        add_generation_prompt=True)
        inputs = proc(text=[text], images=[x, dl],
                      return_tensors="pt").to(DEV)
        with torch.no_grad():
            gen = mdl.generate(**inputs, max_new_tokens=4, do_sample=False)
        out = proc.batch_decode(gen[:, inputs.input_ids.shape[1]:],
                                skip_special_tokens=True)[0].strip()
        m = re.search(r"[0-3]", out)
        rows.append({"image": im, "raw": out,
                     "level": int(m.group()) if m else -1})
        if n % 25 == 0:
            print(f"[qwen] {n}/400 last={out!r}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(FP / "analysis/vlm_judge_cert400.csv", index=False)
    print(df.level.value_counts().sort_index().to_string(), flush=True)
    print("DONE m2", flush=True)


if __name__ == "__main__":
    main()
