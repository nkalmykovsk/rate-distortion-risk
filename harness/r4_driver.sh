#!/bin/bash
# Round-4 internal-review-fix driver: sequential recomputes on GPU3.
set -u
FP=/app/fc-pilot
SC=$FP/repos/StableCodec
PY=$FP/venv_sc/bin/python
export CUDA_VISIBLE_DEVICES=3
S=$FP/harness/r4.status
LOG=$FP/harness/r4.log
log() { echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
step() { echo "RUNNING $1" > $S; log "step $1"; }
fail() { echo "R4 FAIL: $1" > $S; log "FAILED $1"; exit 1; }

step a_det_ham
python3 $FP/harness/r4a_det_ham.py >> $LOG 2>&1 || fail a_det_ham

step b_gen2_cli
if [ ! -d $FP/sc_out/gen2/rec ] || [ "$(ls $FP/sc_out/gen2/rec 2>/dev/null | wc -l)" -lt 860 ]; then
  mkdir -p $FP/sc_out/gen2/rec $FP/sc_out/gen2/bin
  cd $SC
  $PY src/compress.py --sd_path=$FP/repos/sd-turbo --elic_path=ckpts/elic_official.pth \
    --codec_path=ckpts/stablecodec_ft4.pkl --img_path=$FP/sc_out/original/rec/ \
    --rec_path=$FP/sc_out/gen2/rec/ --bin_path=$FP/sc_out/gen2/bin/ >> $LOG 2>&1 \
    || fail b_gen2_cli
fi

step c_manifest3
python3 $FP/harness/r4b_manifest3.py >> $LOG 2>&1 || fail c_manifest3

step d_measure
python3 $FP/harness/fc_orbit.py measure --dir $FP/runs/stablecodec_ft4 >> $LOG 2>&1 || fail d_measure
python3 - >> $LOG 2>&1 <<'PYS'
import pandas as pd
df = pd.read_csv("/app/fc-pilot/runs/stablecodec_ft4/measures.csv")
print("SUMMARY re-measure: n=", len(df),
      "S_med=", round(df.S_max.median(), 4), "e0_med=", round(df.e0.median(), 4),
      "gen2_drift med=", round(df.gen2_drift.median(), 4))
PYS

step e_quantmap
python3 $FP/harness/r4d_quantmap.py >> $LOG 2>&1 || fail e_quantmap

step f_rfrag
python3 $FP/harness/r4g_rfrag.py >> $LOG 2>&1 || fail f_rfrag

step g_bench_sc
python3 $FP/harness/r4e_bench_sc.py >> $LOG 2>&1 || fail g_bench_sc

step h_tausweep
python3 $FP/harness/r4f_tausweep.py >> $LOG 2>&1 || fail h_tausweep

step i_figures
python3 $FP/harness/fc_hero3.py >> $LOG 2>&1 || fail i_hero
python3 $FP/harness/fc_figures.py >> $LOG 2>&1 || fail i_figures

log "R4 ALL DONE"
echo "R4 OK" > $S
touch $FP/harness/r4.done
