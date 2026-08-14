#!/bin/bash
# Round-8 driver: hashes v3-fix -> e2 postdec CSV -> COCO licenses ->
# clean integration rerun with the HARDENED driver (fresh tag ft8it2).
set -u
FP=/app/fc-pilot
export CUDA_VISIBLE_DEVICES=3
S=$FP/harness/r8.status
LOG=$FP/harness/r8.log
log() { echo "[$(date +%H:%M:%S)] $*" >> $LOG; }
fail() { echo "R8 FAIL: $1" > $S; log "FAILED $1"; exit 1; }

echo "RUNNING hashes" > $S
bash $FP/harness/r6_hashes.sh >> $LOG 2>&1 || fail hashes

echo "RUNNING e2 postdec csv" > $S
python3 $FP/harness/e2_postdec_prediction.py >> $LOG 2>&1 || fail e2csv

echo "RUNNING coco licenses" > $S
python3 $FP/harness/r8_coco_lic.py >> $LOG 2>&1 || fail cocolic

echo "RUNNING integration ft8->ft8it2 (hardened driver)" > $S
rm -rf $FP/sc_out_ft8it2 $FP/runs/stablecodec_ft8it2
: > $FP/harness/sc_v3_ft8it2.log
bash $FP/harness/sc_driver_v3.sh ft8 ft8it2 >> $LOG 2>&1 || fail integration
grep -q "SC V3 ALL DONE" $FP/harness/sc_v3_ft8it2.log || fail integration_marker
grep -q "VERIFY OK post_manifest" $FP/harness/sc_v3_ft8it2.log || fail verify_marker

log "R8 ALL DONE"
echo "R8 OK" > $S
touch $FP/harness/r8.done
