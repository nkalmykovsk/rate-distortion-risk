#!/bin/bash
# Freeze the study: hash every component and print one root digest to email.
cd "$(dirname "$0")"
{
  echo "RDR human adjudication study — freeze record"
  echo "date_local: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo
  for f in PROTOCOL.md index.html manifest.json bundle_manifest.json START_HERE.md h12_panel_analysis.py h12_selftest.py h12_selftest_log.txt; do
    printf "%-34s %s\n" "$f" "$(shasum -a 256 "$f" | cut -d' ' -f1)"
  done
  for f in ../fc-labeling-r2/manifest.json ../fc-labeling-r2/bundle_manifest.json \
           ../fc-labeling-r2/index.html ../fc-labeling-r2/READ_ME_FIRST.md \
           ../fc-labeling-remote/manifest.json ../fc-labeling-remote/index.html \
           ../fc-labeling-remote/server.py ../fc-labeling-remote/bundle_manifest.json; do
    printf "%-34s %s\n" "r2/$(basename $f)" "$(shasum -a 256 "$f" | cut -d' ' -f1)"
  done
  printf "%-34s %s\n" "main bundle root (stimuli+key+analysis)" \
    "$(cat bundle_root.txt)"
  printf "%-34s %s\n" "r2 bundle root" "$(cat ../fc-labeling-r2/bundle_root.txt)"
  printf "%-34s %s\n" "remote bundle root" "$(cat ../fc-labeling-remote/bundle_root.txt)"
  printf "%-34s %s\n" "entries in main bundle" \
    "$(python3 -c "import json;print(json.load(open('bundle_manifest.json'))['n_files'])")"
} > FREEZE.txt
ROOT=$(shasum -a 256 FREEZE.txt | cut -d' ' -f1)
echo "root: $ROOT" >> FREEZE.txt
cat FREEZE.txt
echo
echo "EMAIL THIS LINE TO YOUR SUPERVISOR BEFORE TRIAL 1:"
echo "RDR labeling study frozen, root SHA-256 = $ROOT"
