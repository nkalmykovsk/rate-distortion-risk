#!/bin/bash
# Fix venv_sc: replace cu13 torch stack with driver-compatible cu121 build,
# add xxhash, verify imports + CUDA, then relaunch the StableCodec driver.
set -u
FP=/app/fc-pilot
PIP="$FP/venv_sc/bin/pip"
PY="$FP/venv_sc/bin/python"
S=$FP/harness/venv_fix.status
L=$FP/harness/venv_fix.log
echo "RUNNING uninstall" > $S

$PIP uninstall -y torch torchvision triton \
  nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime \
  nvidia-cudnn-cu13 nvidia-cufft nvidia-cufile nvidia-curand nvidia-cusolver \
  nvidia-cusparse nvidia-cusparselt-cu13 nvidia-nccl-cu13 nvidia-nvjitlink \
  nvidia-nvshmem-cu13 nvidia-nvtx >> $L 2>&1

echo "RUNNING pip install torch 2.4.1" > $S
$PIP install --index-url https://pypi.org/simple \
  torch==2.4.1 torchvision==0.19.1 xxhash >> $L 2>&1 \
  || { echo "FIX FAIL: pip install (see venv_fix.log)" > $S; exit 1; }

echo "RUNNING verify" > $S
CUDA_VISIBLE_DEVICES=3 $PY - >> $L 2>&1 <<'EOF' || { echo "FIX FAIL: verify (see venv_fix.log)" > $S; exit 1; }
import torch, xxhash
print("torch", torch.__version__, "cuda", torch.version.cuda)
x = torch.zeros(8, device="cuda").sum()
print("cuda tensor ok", float(x))
import compressai, diffusers, transformers, torch_geometric
print("imports ok: compressai", compressai.__version__,
      "diffusers", diffusers.__version__)
print("VERIFY OK")
EOF

echo "VENV FULL OK (torch 2.4.1+cu121)" > $FP/harness/venv_sc3.status
echo "FIX OK. Next: bash harness/sc_driver_v3.sh <ckpt-tag>" > $S
