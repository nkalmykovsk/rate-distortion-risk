#!/bin/bash
# Round-6 driver: quantmap blob rerun -> manifests with pixel_deterministic
# -> provenance v4 -> seed-robustness -> clean integration run (ft8 -> ft8it).
set -u
FP=/app/fc-pilot
export CUDA_VISIBLE_DEVICES=3
S=$FP/harness/r6.status
LOG=$FP/harness/r6.log
log() { echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
fail() { echo "R6 FAIL: $1" > $S; log "FAILED $1"; exit 1; }

echo "RUNNING quantmap blob" > $S
python3 $FP/harness/r4d_quantmap.py >> $LOG 2>&1 || fail quantmap

echo "RUNNING manifests pixel_det" > $S
python3 $FP/harness/r4b_manifest3.py >> $LOG 2>&1 || fail manifest_ft4
for t in ft32 ft16 ft8; do
  python3 $FP/harness/r5_finish.py $t >> $LOG 2>&1 || fail manifest_$t
done

echo "RUNNING hashes v4" > $S
bash $FP/harness/r6_hashes.sh >> $LOG 2>&1 || fail hashes

echo "RUNNING seed robustness" > $S
python3 $FP/harness/r6_seed_robustness.py >> $LOG 2>&1 || fail seedrob

echo "RUNNING integration ft8->ft8it" > $S
rm -rf $FP/sc_out_ft8it $FP/runs/stablecodec_ft8it
: > $FP/harness/sc_v3_ft8it.log
bash $FP/harness/sc_driver_v3.sh ft8 ft8it >> $LOG 2>&1 || fail integration
grep -q "SC V3 ALL DONE" $FP/harness/sc_v3_ft8it.log || fail integration_marker

log "R6 ALL DONE"
echo "R6 OK" > $S
touch $FP/harness/r6.done
