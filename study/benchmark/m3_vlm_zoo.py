#!/usr/bin/env python3
"""VLM-as-judge zoo: same rubric as m2, other families and scales.

Usage: m3_vlm_zoo.py <tag>. One model per process; the model's HF cache
directory is deleted after a successful run to keep the disk clean.
Output: analysis/vlm_judge_<tag>.csv (image, raw, level).
"""
import io
import os
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

FP = Path("/app/fc-pilot")
RUNS = FP / "runs/codlite_0_0156"
DEV = "cuda"

# tag: (model id, load in 4bit, thinking model: parse after </think>)
MODELS = {
    "internvl3_8b": ("OpenGVLab/InternVL3-8B-hf", False, False),
    "llava_ov_7b": ("llava-hf/llava-onevision-qwen2-7b-ov-hf", False, False),
    "qwen25vl_32b_4bit": ("Qwen/Qwen2.5-VL-32B-Instruct", True, False),
    "mimo_vl_7b": ("XiaomiMiMo/MiMo-VL-7B-RL", False, True),
    "qwen3_vl_8b": ("Qwen/Qwen3-VL-8B-Instruct", False, False),
    "internvl35_8b": ("OpenGVLab/InternVL3_5-8B-HF", False, False),
    "qwen38_27b_4bit": ("Qwen/Qwen3.8-27B", True, True),
    "gemma4_31b_4bit": ("google/gemma-4-31B-it", True, False),
    "qwen38_27b_bf16": ("Qwen/Qwen3.8-27B", False, False),
}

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
    tag = sys.argv[1]
    mid, quant, think = MODELS[tag]
    from transformers import AutoProcessor, BitsAndBytesConfig
    klasses = []
    for kname in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        try:
            klasses.append(getattr(__import__("transformers"), kname))
        except AttributeError:
            pass
    pkw = {"max_pixels": 768 * 768} if "Qwen" in mid else {}
    proc = AutoProcessor.from_pretrained(mid, **pkw)
    if quant:
        mkw = {"quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4")}
    else:
        mkw = {"torch_dtype": torch.bfloat16}
    print(f"[{tag}] loading {mid} quant4={quant}", flush=True)
    mdl = err = None
    for K in klasses:
        try:
            mdl = K.from_pretrained(mid, device_map=DEV, **mkw).eval()
            break
        except (ValueError, KeyError, TypeError) as e:
            err = e
    if mdl is None:
        raise err
    rows = []
    for n, (im, x, dl) in enumerate(pairs()):
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": x},
            {"type": "image", "image": dl},
            {"type": "text", "text": RUBRIC}]}]
        tkw = {"enable_thinking": False} if tag.startswith("qwen38") else {}
        text = proc.apply_chat_template(msgs, tokenize=False,
                                        add_generation_prompt=True, **tkw)
        inputs = proc(text=[text], images=[x, dl], return_tensors="pt").to(DEV)
        for k in inputs:
            if torch.is_tensor(inputs[k]) and inputs[k].dtype == torch.float32:
                inputs[k] = inputs[k].to(torch.bfloat16)
        with torch.no_grad():
            gen = mdl.generate(**inputs, do_sample=False,
                               max_new_tokens=768 if think else 8)
        out = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)[0].strip()
        tail = out.rsplit("</think>", 1)[-1] if think else out
        m = re.search(r"[0-3]", tail)
        rows.append({"image": im, "raw": out,
                     "level": int(m.group()) if m else -1})
        if n % 25 == 0:
            print(f"[{tag}] {n}/400 last={out!r}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(FP / f"analysis/vlm_judge_{tag}.csv", index=False)
    print(df.level.value_counts().sort_index().to_string(), flush=True)
    del mdl
    torch.cuda.empty_cache()
    hub = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() \
        / "hub" / f"models--{mid.replace('/', '--')}"
    if hub.exists():
        shutil.rmtree(hub)
        print(f"[{tag}] cache {hub} deleted", flush=True)
    print(f"DONE {tag}", flush=True)


if __name__ == "__main__":
    main()
