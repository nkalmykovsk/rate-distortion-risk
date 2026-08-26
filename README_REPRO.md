# Reproduction guide

For the paper "False Certainty in Generative Image Compression:
Rate-Distortion-Risk and Certified Deployment". Package v18, 2026-08-26.

**How `harness/` is organized.** `fc_*.py` are the pipeline stages in the
order they run (orbit measurement, holdout conditions, routing bench,
figures). `rN_*` scripts are later analysis batches; their names match the
run logs and the tables they produced, so results stay traceable.
`*_driver.sh` are end-to-end runners. The order to run everything is the
numbered list below.

**Scope.** This is (a) a per-image audit package: every number in the paper
recomputes from the CSVs in `data/analysis/` and `data/runs/` with the
scripts in `harness/`; and (b) one clean fresh-output integration run from
pre-materialized inputs (venv, input variants, checkpoints and model caches
reused; all outputs regenerated): `sc_driver_v3.sh ft8 ft8it2`, log
`data/logs/sc_v3_ft8it2.log`, outputs `data/runs/stablecodec_ft8it2/`. The
driver prints its own sha256 into the log and verifies the exact 867-image
set with nonzero payloads in every folder (`r8_verify.py`).

Raw inputs, reconstructions and bitstreams (~60 GB) are not included for
size; inputs regenerate deterministically from `data/imagelist.txt` (867
records, no trailing newline: count records, do not `wc -l`) plus
crc32-seeded variants via `fc_variants.py`. All scripts assume the
single-root `/app/fc-pilot` layout (a deliberate container constant).

**Environment.** One container, single H100, CUDA 12.6 driver. Two Python
environments:

- **system python3** (measures, benches, figures): torch 2.6.0+cu124,
  transformers 4.40; exact versions of the harness import closure are in
  `data/analysis/checkpoint_hashes_v4.txt`.
- **venv_sc** (StableCodec CLI only): torch 2.4.1+cu121, diffusers 0.25.1,
  transformers 4.46.3; built by `harness/venv_fix.sh` (pins the wheels that
  fix the "driver too old" failure).

## Pipeline order

1. `harness/fc_variants.py`: materialize input variants (original + 6 orbit
   + holdout_jpeg90), 512^2 center-fit, deterministic crc32(stem) seeds.
2. CoD-Lite / MSE / JPEG / MS-ILLM runs: `harness/fc_orbit.py generate`
   (in-process variants incl. holdout_jpeg90, det + gen2 semantics below).
3. StableCodec: `harness/sc_driver_v3.sh <ckpt-tag> [dir-tag]` compresses
   the 8 input folders plus `det2` (second independent encode of the
   originals; determinism check) and `gen2` (encode of the reconstructions;
   second-generation semantics), then `r5_finish.py <tag>` (bit-level
   Hamming, bitstream and decoded-pixel determinism, manifest),
   `fc_orbit.py measure`, `fc_holdout3_rate.py`, and
   `r8_verify.py post_manifest`.
4. Post-decoder received conditions: `harness/fc_holdout3.py`
   (`fc_holdout3_sc.py` for StableCodec) -> `data/runs/*/postdec.csv`
   (rp_pj90 / rp_pj70 / rp_pres075 / rp_pwebp80 / rp_pdouble).
5. Benches: `harness/fc_routing_bench3.py` (single / tiered / LTT / fixed /
   transfer), `r4e_bench_sc.py` (StableCodec), `r5_bench_ladder.py`
   (four-rate ladder -> `bench_sc_tiered.csv`, `bench_sc_fixed.csv`),
   `r4f_tausweep.py`, `r4g_rfrag.py`, and `e2_postdec_prediction.py`
   -> `data/analysis/e2_postdec_prediction.csv` (explicit allow-list of the
   ten scientific configurations; the CSV behind the paper's E2 claim).
6. E6: `harness/fc_spatial3.py` (float maps) and `r4d_quantmap.py` (real
   4-bit quantization: 2x float16 endpoints + 128 B nibbles = 132 bytes per
   map, asserted, with deserialize-then-score AUROC 0.9858/0.9847).
7. Figures and gallery: `fc_figures.py`, `fc_hero3.py`, `r5_gallery.py`
   (per-image source and license attribution:
   `data/analysis/gallery_attribution.csv`), `fig_ladder_strip.py`
   (rate-ladder strips from the public sha256-verified checkpoints).
8. Task-grounded check: `r5_detector2.py` (DETR on C(x) vs C(x + noise))
   -> `data/analysis/task_orbit_*.csv`.

## Notes

- **gen2 vs det2.** `gen2` re-encodes the reconstruction (second
  generation); `det2` re-encodes the same input (determinism check).
  Determinism: bitstreams bit-exact 11,271/11,271 across all
  configurations; StableCodec decoded pixels identical in 3,467/3,468
  pairs. The single exception (image 0462 at 0.0078 bpp) differs by exactly
  +-1 of 255 on 7,401 pixels at a bit-identical bitstream; both operand
  decodes and bitstreams ship in `data/analysis/pixel_delta_artifact/` with
  SHA256SUMS, so the comparison can be redone from raw files.
- **Seed scope.** Orbit seeds are crc32-based. The E1 tail conclusion does
  not depend on the Gaussian noise realization: recomputing the tails with
  the only random member excluded keeps the result (exact McNemar
  p = 1.61e-5; `data/analysis/e1_seed_robustness.csv`).
  `data/analysis/abl_crossperturb.csv` is a separate member-removal
  ablation (drops the JPEG-95 member).
- **Splits everywhere.** Design 216 / calibration 325 / test 326, R = 40
  overlapping re-splits, seed 20260813; tau and score scaling fitted on the
  design split only.
- **Checkpoints.** `data/analysis/checkpoint_hashes_v4.txt`: sha256 of
  StableCodec ft4/ft8/ft16/ft32, ELIC, SD-Turbo UNet/VAE, CoD-Lite and the
  MS-ILLM checkpoint, HF snapshot revisions, the StableCodec repo commit,
  the venv freeze, and the system-side version list.
- **Ladder rates.** StableCodec ft32/ft16/ft8 (0.0078/0.0134/0.0203 bpp;
  ft4 = 0.029) run through the same pipeline by `r5_ladder.sh`; results in
  `data/analysis/bench_sc_tiered.csv` and `bench_sc_fixed.csv`.
- **Legacy.** `data/legacy/` holds superseded tables kept only so numbers
  quoted in earlier drafts stay checkable; the canonical successors live in
  `data/analysis/` (see `data/README.md`).

## Licensing

Code under MIT (`LICENSE`); measurement tables and panel data under
CC BY 4.0; datasets and model weights belong to their owners. Details and
per-image gallery attribution: `NOTICE.md`.
