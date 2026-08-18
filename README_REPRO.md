# Audit and reproduction package

For the paper "False Certainty in Generative Image Compression:
Rate-Distortion-Risk and Certified Deployment". Package v14, 2026-08-18.

**How `harness/` is organized.** `fc_*.py` are the pipeline stages in the order
they run (orbit measurement, holdout conditions, routing bench, figures).
`rN_*` scripts are the analyses added in internal-review round N (the authors'
own pre-submission audit passes; the paper has not been through journal review),
kept under their original names so the logs, the checkpoint hashes and the
numbers they produced stay traceable to each other; `*_driver.sh` are the
end-to-end runners for a round. The order to run them in is the numbered list below.

**Scope, stated plainly.** This is (a) a per-image AUDIT package: every number
in the paper recomputes from the CSVs in `data/analysis/` and `data/runs/` with the
scripts in `harness/`; and (b) ONE clean fresh-output integration run from
pre-materialized inputs (venv, input variants, checkpoints, and model caches
are reused; all outputs regenerated): `sc_driver_v3.sh ft8 ft8it2`, executed
with the hardened round-8 driver (its sha256 is printed in the first log
line; log: `data/logs/sc_v3_ft8it2.log`; outputs: `data/runs/stablecodec_ft8it2/`).
The earlier `ft8it` run/log predates the hardened driver and is kept for
history only. Raw inputs, reconstructions, and bitstreams (~60 GB) are not
included for size; inputs regenerate deterministically from `data/imagelist.txt`
(867 entries, NO trailing newline: count records, do not `wc -l`) + crc32
seeds via `fc_variants.py`. All scripts assume the single-root
`/app/fc-pilot` layout (a deliberate container constant, not configurable).

Everything below was produced inside one container (CUDA 12.6 driver,
single H100, `CUDA_VISIBLE_DEVICES=3`). Two Python environments:

- **system python3** (measures, benches, figures): torch 2.6.0+cu124,
  transformers 4.40; exact versions of the harness import closure are listed
  in `data/analysis/checkpoint_hashes_v4.txt` (the full container freeze is
  withheld: corporate environment).
- **venv_sc** (StableCodec CLI only): torch 2.4.1+cu121, diffusers 0.25.1,
  transformers 4.46.3, freeze in `data/analysis/checkpoint_hashes_v4.txt`.
  Built by `harness/venv_fix.sh` (replaces any cu13 torch with 2.4.1+cu121;
  the pinned wheels are the fix for the "driver too old" failure).

## Pipeline order

1. `harness/fc_variants.py`, materialize input variants
   (original + 6 orbit + holdout_jpeg90), 512^2 center-fit,
   deterministic crc32(stem) seeds.
2. CoD-Lite / MSE / JPEG / MS-ILLM runs: `harness/fc_orbit.py generate`
   (in-process variants incl. holdout_jpeg90, det + gen2 semantics below).
3. StableCodec: `harness/sc_driver_v3.sh <ckpt-tag> [dir-tag]`, compresses
   the 8 input folders plus `det2` (SECOND independent encode of the
   originals; determinism check) and `gen2` (encode of the reconstructions;
   second-generation semantics, matching `fc_orbit.phase_a`); verifies the
   exact 867-ID set in every rec/ and bin/ folder with nonzero payloads
   (`r8_verify.py post_compress`); then `r5_finish.py <tag>` (real bit-level
   Hamming `bit_change`, bitstream AND decoded-pixel determinism, manifest
   with `bitstream_deterministic`/`pixel_deterministic`), the standard
   `fc_orbit.py measure`, `fc_holdout3_rate.py` (postdec), and
   `r8_verify.py post_manifest` (manifest variant set, unique IDs, finite
   nonzero payloads, row counts, determinism). (`r4a_det_ham.py`/
   `r4b_manifest3.py` are the ft4-era equivalents, kept for audit.)
4. Post-decoder received conditions: `harness/fc_holdout3.py`
   (`fc_holdout3_sc.py` for StableCodec) -> `data/runs/*/postdec.csv`
   (rp_pj90 / rp_pj70 / rp_pres075 / rp_pwebp80 / rp_pdouble).
5. Benches: `harness/fc_routing_bench3.py` (single/tiered/LTT/fixed/
   transfer), `harness/r4e_bench_sc.py` (StableCodec single-tier +
   transfer), `harness/r4f_tausweep.py` (post-decoder tau sweep),
   `harness/r4g_rfrag.py` (post-decoder fragility d(C(x), PJ90(C(x)))),
   `harness/e2_postdec_prediction.py` -> `data/analysis/e2_postdec_prediction.csv`
   (the CSV behind the paper's E2 delivered-error AUROC >= 0.996 claim).
6. E6: `harness/fc_spatial3.py` (float maps) and `harness/r4d_quantmap.py`
   (REAL 4-bit quantization of the direct-error map + serialized sizes).
7. Figures: `harness/fc_figures.py`, `harness/fc_hero3.py`.

## Notes

- gen2 vs det2: `gen2` follows the pilot semantics (codec applied to the
  reconstruction; second generation). `det2` is the determinism check
  (second encode of the same input). StableCodec determinism at the primary
  rate (ft4): 867/867 byte-identical bitstreams AND 867/867 pixel-identical
  decodes (`data/analysis/sc_det_ham.csv`); ladder rates: see round-5 note -
  ft32 has ONE +-1-of-255 pixel exception at an identical bitstream.
- Seed scope: `fc_orbit.py` orbit seeds are crc32-based as of round 4
  (previously `hash(stem)`, PYTHONHASHSEED-dependent). Archived
  CoD-Lite/MSE/JPEG runs were generated before the fix. The claim we make,
  and the only one: the E1 tail conclusion does not depend on the Gaussian
  noise realization, verified by recomputing the tails with the (only)
  random member excluded (`data/analysis/e1_seed_robustness.csv`; exact McNemar
  p=1.61e-5 for StableCodec-vs-CoD-Lite without it).
  `data/analysis/abl_crossperturb.csv` is a separate member-removal ablation
  (drops the JPEG-95 member) and does NOT vary the noise realization.
- Splits everywhere: design 216 / calibration 325 / test 326, R=40
  overlapping re-splits, seed 20260813; tau and score scaling fitted on
  the design split only.
- `data/analysis/checkpoint_hashes_v4.txt` (v3 kept for history): sha256 of
  StableCodec ft4/ft8/ft16/ft32, ELIC, SD-Turbo UNet/VAE, CoD-Lite AND the
  MS-ILLM checkpoint (msillm_target_0.035bpp.ckpt); HF snapshot revisions
  incl. the SD-Turbo local-clone commit; the StableCodec repo commit; the
  venv freeze; the system-side import-closure version list.
- `data/legacy/` holds superseded tables kept for audit only (the pre-v3 e3_routing_* benches, superseded by `data/analysis/bench_v3_*`, and the pixel-level e6_spatial_* tables, superseded by the semantic E6 analysis):
  `bench_tiered_rows.csv`, `bench_single_rows.csv`, `bench_tau_rows.csv`
  (pre-v3 bench, numbers differ from the canonical `data/analysis/bench_v3_*`)
  and `e2_prediction.csv` (old source-transcoding E2 definition; the
  canonical delivered-error CSV is `data/analysis/e2_postdec_prediction.csv`,
  generated over an explicit allow-list of the ten scientific
  configurations, integration tags ft8it/ft8it2 excluded).

## Round-5 additions

- **StableCodec 4-rate ladder**: `harness/r5_ladder.sh` runs ft32/ft16/ft8
  (0.0078/0.0134/0.0203 bpp; ft4 = 0.029 from round 4) through the same
  10-folder pipeline, then `r5_bench_ladder.py`
  -> `data/analysis/bench_sc_tiered.csv`, `bench_sc_fixed.csv`.
  Result: naive marginal 2.2/2.1/1.9x alpha; budget certified marginal
  0.0039/0.0286/0.0597 <= alpha, fallback-inclusive total
  0.0067/0.0306/0.0606 (above alpha in 1/40 reps per level).
- **Determinism at ladder rates**: bitstreams bit-exact 867/867 at every
  rate; decoded pixels 867/867 at ft16/ft8 and 866/867 at ft32: image 0462
  differs by EXACTLY +-1 8-bit level on 7,401 pixels at an identical
  216-byte bitstream (GPU nondeterminism in the one-step decoder).
  Reproducible artifact: `data/analysis/pixel_delta_ft32_0462.npz` +
  `pixel_delta_ft32_summary.csv`; per-image flags in
  `data/analysis/sc_det_ham_ft32.csv`.
- **Task-grounded orbit instability**: `harness/r5_detector2.py` (DETR
  detr-resnet-50) compares detections on C(x) vs C(x + noise 1/255):
  median task-F1 change 0.125-0.222 for generative codecs vs 0.034 for the
  MSE codec, i.e. 3.6-6.4x (`data/analysis/task_orbit_*.csv`). The v1 experiment
  (`r5_detector.py`, input-vs-delivered) is rate-confounded across families;
  use within-codec only.
- **Gallery**: `harness/r5_gallery.py` renders the README strips; per-image
  source/license attribution for the public picks is in
  `data/analysis/gallery_attribution.csv`.

## Round-6 additions

- `r4d_quantmap.py`: ACTUAL 132-byte blob per map (2xfloat16 endpoints +
  128 B nibbles, asserted) with deserialize-then-score: AUROC 0.9858/0.9847.
- Manifests carry `bitstream_deterministic` and `pixel_deterministic`.
- `r6_seed_robustness.py` -> `data/analysis/e1_seed_robustness.csv` (see Notes).
- `sc_driver_v3.sh` (stage-order fix, rate-parametrized); `venv_fix.sh` no
  longer relaunches a driver.

## Round-7 additions

- `checkpoint_hashes_v4.txt` completed (MS-ILLM sha256).
- Figures regenerated with TrueType (Type-42) fonts, no Type-3 in the PDF.
- `r7_pixel_delta.py` -> the ft32/0462 sparse-difference artifact.
- `r6_seed_robustness.py` p-value fix (test already two-sided): p=1.61e-5.

## Round-8 additions (internal-review fixes)

- **Driver correctness**: `data/imagelist.txt` has no trailing newline, so
  `wc -l` undercounts (866); the driver now counts records with awk and
  verifies the EXACT 867-ID set in every rec/ and bin/ folder, rejects
  duplicates/extras/missing/empty payloads (`r8_verify.py`), asserts
  manifest variants/uniqueness/finiteness and row counts, and prints its
  own sha256 into the log. Fresh clean rerun: tag `ft8it2`.
- **E2 traceability**: `e2_postdec_prediction.py` + CSV added; legacy
  tables moved to `data/legacy/`.
- **Licensing**: LICENSE (MIT, code only) and NOTICE.md (datasets, model
  weights, per-image gallery attribution) ship inside this package;
  `data/analysis/gallery_attribution.csv` lists flickr/coco URLs and CC licenses
  for every COCO-derived gallery image.
- Ylabel clipping in Figs. 3-4 fixed (short labels + explicit padding).
- System freeze replaced by the curated import-closure list (see above).

## Round-9 additions (internal-review fixes)

- `e2_postdec_prediction.py`: explicit ten-configuration allow-list
  (regenerated CSV has exactly 10 rows; integration tags excluded).
- `r8_verify.py post_manifest`: full 867x8 (image, variant) Cartesian
  check, exact unique ID sets for measures/postdec, np.isfinite on all
  required core metric columns (face_*/ocr_* are intentionally sparse and
  excluded from the finiteness check).
- `data/analysis/pixel_delta_artifact/`: the two operand decodes
  (original/det2 PNG) and both bitstreams for the ft32/0462 exception,
  with SHA256SUMS, the comparison can now be redone from raw files.
- Measurement tables (`data/analysis/`, `data/runs/`, `data/legacy/` CSVs) are released
  under CC BY 4.0; harness code under MIT (see LICENSE/NOTICE.md).
- Log provenance: the E2 block inside `data/logs/r8.log` is the pre-allow-list
  historical run (11 rows incl. an integration tag); the canonical
  ten-configuration run is `data/logs/e2_round9.log`, matching
  `data/analysis/e2_postdec_prediction.csv`.
