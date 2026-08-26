#!/bin/bash
# Provenance file v4: checkpoint + environment hashes.
set -u
FP=/app/fc-pilot
OUT=$FP/analysis/checkpoint_hashes_v4.txt
{
echo "# checkpoint + environment provenance v4 (round-6)"
echo "## StableCodec repo"
(cd $FP/repos/StableCodec 2>/dev/null && git rev-parse HEAD 2>/dev/null | sed "s/^/commit /")
echo "## StableCodec checkpoints (all used rates) + ELIC"
sha256sum $FP/repos/StableCodec/ckpts/stablecodec_ft4.pkl \
          $FP/repos/StableCodec/ckpts/stablecodec_ft8.pkl \
          $FP/repos/StableCodec/ckpts/stablecodec_ft16.pkl \
          $FP/repos/StableCodec/ckpts/stablecodec_ft32.pkl \
          $FP/repos/StableCodec/ckpts/elic_official.pth
echo "## SD-Turbo (stabilityai/sd-turbo)"
sha256sum $FP/repos/sd-turbo/unet/diffusion_pytorch_model.safetensors \
          $FP/repos/sd-turbo/vae/diffusion_pytorch_model.safetensors
echo "## CoD-Lite checkpoints"
sha256sum $FP/ckpts/* 2>/dev/null | grep -E "\.pth|\.pt|\.ckpt" | head -10
echo "## MS-ILLM weights (torch hub cache)"
ls -la /root/.cache/torch/hub/checkpoints/msillm_target_0.035bpp.ckpt | awk "{print \$5, \$9}"
sha256sum /root/.cache/torch/hub/checkpoints/msillm_target_0.035bpp.ckpt
find /root/.cache/torch -iname "*.pt*" -o -iname "*.ckpt" 2>/dev/null | while read f; do ls -la "$f" | awk "{print \$5, \$9}"; sha256sum "$f"; done | head -20
find /root/.cache/neuralcompression -type f 2>/dev/null | head -5
python3 -c "import neuralcompression; print('neuralcompression', neuralcompression.__version__)" 2>/dev/null
echo "## HuggingFace model revisions (commit of cached snapshot)"
for m in /root/.cache/huggingface/hub/models--*/; do
  name=$(basename $m | sed "s/models--//; s/--/\//g")
  ref=$(ls $m/snapshots/ 2>/dev/null | head -1)
  [ -z "$ref" ] && ref=$(cat $m/refs/main 2>/dev/null)
  echo "$name @ ${ref:-unknown}"
done
echo "stabilityai/sd-turbo local clone commit: $(cd $FP/repos/sd-turbo && git rev-parse HEAD 2>/dev/null || echo n/a)"
echo "## venv_sc freeze (StableCodec CLI env)"
$FP/venv_sc/bin/pip freeze 2>/dev/null | grep -viE "file:///|avito"
echo "## SYSTEM environment: exact versions of the harness import closure"
echo "# (full container freeze withheld: corporate environment; the list below"
echo "#  is the complete set of third-party packages the harness imports)"
python3 - <<'PYV'
mods = ["torch", "torchvision", "numpy", "pandas", "scipy", "sklearn", "PIL",
        "matplotlib", "transformers", "compressai", "neuralcompression",
        "pytesseract", "facenet_pytorch", "huggingface_hub", "safetensors"]
import importlib
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "unavailable:", type(e).__name__)
PYV
python3 -c "import sys, torch; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda)"
nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | sed "s/^/nvidia driver /"
} > $OUT 2>&1
wc -l $OUT
