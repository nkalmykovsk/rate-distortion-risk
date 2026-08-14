#!/bin/bash
# Round-5: full StableCodec ladder: three more rates (ft32/ft16/ft8),
# each with 10 folders (orbit + holdout + det2 + gen2), measure, postdec;
# then the tiered ladder bench.
set -u
FP=/app/fc-pilot
SC=$FP/repos/StableCodec
PY=$FP/venv_sc/bin/python
export CUDA_VISIBLE_DEVICES=3
S=$FP/harness/r5.status
LOG=$FP/harness/r5.log
log() { echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
fail() { echo "R5 FAIL: $1" > $S; log "FAILED $1"; exit 1; }

compress() {  # $1 rate-tag  $2 out-name  $3 input folder
  OUT=$FP/sc_out_$1/$2
  [ -d "$OUT/rec" ] && [ "$(ls $OUT/rec | wc -l)" -ge 860 ] && { log "skip $1/$2"; return 0; }
  mkdir -p $OUT/rec $OUT/bin
  log "compress $1/$2"
  (cd $SC && $PY src/compress.py --sd_path=$FP/repos/sd-turbo \
    --elic_path=ckpts/elic_official.pth --codec_path=ckpts/stablecodec_$1.pkl \
    --img_path=$3/ --rec_path=$OUT/rec/ --bin_path=$OUT/bin/) >> $LOG 2>&1 \
    || fail "compress $1/$2"
}

for RATE in ft32 ft16 ft8; do
  echo "RUNNING $RATE compress" > $S
  for v in original gauss1 jpeg95 bright_p1 bright_m1 shift1 resize1 holdout_jpeg90; do
    compress $RATE $v $FP/variants/$v
  done
  compress $RATE det2 $FP/variants/original
  compress $RATE gen2 $FP/sc_out_$RATE/original/rec
  echo "RUNNING $RATE finish" > $S
  python3 $FP/harness/r5_finish.py $RATE >> $LOG 2>&1 || fail "finish $RATE"
  echo "RUNNING $RATE measure" > $S
  python3 $FP/harness/fc_orbit.py measure --dir $FP/runs/stablecodec_$RATE >> $LOG 2>&1 \
    || fail "measure $RATE"
  echo "RUNNING $RATE postdec" > $S
  python3 $FP/harness/fc_holdout3_rate.py stablecodec_$RATE >> $LOG 2>&1 \
    || fail "postdec $RATE"
  log "$RATE DONE"
done

echo "RUNNING ladder bench" > $S
python3 $FP/harness/r5_bench_ladder.py >> $LOG 2>&1 || fail "bench"
log "R5 ALL DONE"
echo "R5 OK" > $S
touch $FP/harness/r5.done
