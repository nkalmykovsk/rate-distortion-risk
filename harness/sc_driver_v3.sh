#!/bin/bash
# StableCodec canonical driver v3 (round-6): rate-parametrized, correct
# stage order, single clean end-to-end log.
#
# Usage: sc_driver_v3.sh <ckpt-tag> [dir-tag]
#   ckpt-tag: which checkpoint (ft4/ft8/ft16/ft32 -> ckpts/stablecodec_<tag>.pkl)
#   dir-tag:  output naming (default = ckpt-tag); folders sc_out_<dir-tag>/,
#             runs/stablecodec_<dir-tag>/
#
# Stages: variants -> 8 input compressions -> det2 (second encode of x) ->
# gen2 (encode of reconstructions) -> runs/ layout -> det/Hamming + manifest
# (r5_finish.py) -> measure -> postdec.
set -euo pipefail
CKPT=${1:?usage: sc_driver_v3.sh <ckpt-tag> [dir-tag]}
TAG=${2:-$CKPT}
FP=/app/fc-pilot
SC=$FP/repos/StableCodec
PY=$FP/venv_sc/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
LOG=$FP/harness/sc_v3_${TAG}.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
fail() { log "FAILED: $1"; exit 1; }

grep -q "VENV FULL OK" $FP/harness/venv_sc3.status || fail "venv not ready"
log "driver v3 start: ckpt=$CKPT tag=$TAG driver_sha256=$(sha256sum $0 | cut -d\  -f1)"

python3 $FP/harness/fc_variants.py >> $LOG 2>&1 || fail variants
log "variants ok"

N_EXPECT=$(awk 'END{print NR}' $FP/imagelist.txt)
compress() {  # $1 out-name  $2 input folder
  OUT=$FP/sc_out_$TAG/$1
  if [ -d "$OUT/rec" ] && [ "$(ls $OUT/rec | wc -l)" -eq "$N_EXPECT" ]; then
    log "skip $1 (complete: $N_EXPECT)"
    return 0
  fi
  mkdir -p $OUT/rec $OUT/bin
  log "compress $1 <- $2"
  (cd $SC && $PY src/compress.py --sd_path=$FP/repos/sd-turbo \
    --elic_path=ckpts/elic_official.pth --codec_path=ckpts/stablecodec_$CKPT.pkl \
    --img_path=$2/ --rec_path=$OUT/rec/ --bin_path=$OUT/bin/) >> $LOG 2>&1 \
    || fail "compress $1"
  n=$(ls $OUT/rec | wc -l)
  [ "$n" -eq "$N_EXPECT" ] || fail "compress $1 incomplete ($n/$N_EXPECT)"
}

for v in original gauss1 jpeg95 bright_p1 bright_m1 shift1 resize1 holdout_jpeg90; do
  compress $v $FP/variants/$v
done
compress det2 $FP/variants/original          # second independent encode of x
compress gen2 $FP/sc_out_$TAG/original/rec   # encode of the reconstructions
log "verify post_compress"
python3 $FP/harness/r8_verify.py post_compress $TAG >> $LOG 2>&1 || fail verify_compress

log "runs layout"
TAG=$TAG python3 - >> $LOG 2>&1 <<'PYC' || fail layout
import os
import shutil
from pathlib import Path
TAG = os.environ["TAG"]
FP = Path("/app/fc-pilot")
root = FP / f"runs/stablecodec_{TAG}"
variants = ["original", "gauss1", "jpeg95", "bright_p1", "bright_m1",
            "shift1", "resize1", "holdout_jpeg90", "gen2"]
n = 0
for src_in in sorted((FP / "variants/original").glob("*.png")):
    im = src_in.stem
    d = root / im
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "input_original.png").exists():
        shutil.copy(src_in, d / "input_original.png")
    for v in variants:
        out = d / f"recon_{v}.png"
        cand = list((FP / f"sc_out_{TAG}/{v}/rec").glob(f"{im}.*"))
        if cand and not out.exists():
            shutil.copy(cand[0], out)
    n += 1
print("layout ok", n)
PYC

log "det/Hamming + manifest"
python3 $FP/harness/r5_finish.py $TAG >> $LOG 2>&1 || fail finish
log "measure"
python3 $FP/harness/fc_orbit.py measure --dir $FP/runs/stablecodec_$TAG >> $LOG 2>&1 \
  || fail measure
log "postdec"
python3 $FP/harness/fc_holdout3_rate.py stablecodec_$TAG >> $LOG 2>&1 || fail postdec
log "verify post_manifest"
python3 $FP/harness/r8_verify.py post_manifest $TAG >> $LOG 2>&1 || fail verify_manifest
python3 - >> $LOG 2>&1 <<PYS || fail integration_check
import pandas as pd
m = pd.read_csv("/app/fc-pilot/runs/stablecodec_$TAG/measures.csv")
p = pd.read_csv("/app/fc-pilot/runs/stablecodec_$TAG/postdec.csv")
man = pd.read_csv("/app/fc-pilot/runs/stablecodec_$TAG/manifest.csv")
g = man[man.variant == "gen2"]
print("INTEGRATION CHECK: measures", len(m), "postdec", len(p),
      "bitstream_det", g.bitstream_deterministic.mean().round(4),
      "pixel_det", g.pixel_deterministic.mean().round(4))
assert len(m) == $N_EXPECT and len(p) == $N_EXPECT, "row-count mismatch"
assert g.bitstream_deterministic.mean() == 1.0, "bitstream determinism failed"
PYS
log "SC V3 ALL DONE ($CKPT -> $TAG)"
