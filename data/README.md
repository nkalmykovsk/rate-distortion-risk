# Data

Every number in the paper is recomputable from the tables here. Nothing in this
directory needs a GPU, a checkpoint, or a dataset download; the reconstructions
themselves (about 60 GB of PNGs) are not shipped, and `harness/` regenerates
them from the public checkpoints listed in `analysis/checkpoint_hashes_v4.txt`.

```
runs/       per-codec measurement tables, one row per image
analysis/   derived tables, one group per experiment
gallery/    the qualitative strips used in the README
legacy/     superseded tables, kept so old numbers stay auditable
logs/       end-to-end run logs
imagelist.txt   the 867 image ids of the corpus, in canonical order
```

## imagelist.txt

The corpus: Kodak (24), DIV2K validation (500), COCO val2017 (343), all
center-fit to 512x512, in the order every table is keyed by. Two things to know
before reusing it: the paths are absolute paths on the machine the runs were
made on, so a reproducer rewrites the prefix, and the file has no trailing
newline, so count records with `awk 'END{print NR}'` rather than `wc -l`
(which reports 866).

## runs/

One directory per codec configuration, three tables each, 867 rows per table
keyed by `image`.

| file | columns | meaning |
|---|---|---|
| `measures.csv` | `e0`, `S_max`, `S_med`, `r_recv`, `instab_recv`, `gen2_drift`, `d_<transform>` | `e0` is the sender's direct error `d(x, C(x))`; `S_max`/`S_med` are the orbit spread over the K benign re-encodings; `r_recv` is the delivered error under the primary received condition; `d_gauss1`, `d_jpeg95`, `d_bright_p1`, `d_bright_m1`, `d_shift1`, `d_resize1` are the per-member distances |
| `postdec.csv` | `rp_pj90`, `rp_pj70`, `rp_pres075`, `rp_pwebp80`, `rp_pdouble` | delivered error `d(x, P(C(x)))` under the five post-decoding pipelines; `rp_pj90` (JPEG-90) is the paper's primary condition |
| `manifest.csv` | `variant`, `payload_bytes`, `ham_vs_orig`, `deterministic` | per orbit member: bitstream size, normalized Hamming distance to the original bitstream, and whether a repeated encode reproduced it bit-exactly |

Configurations present: CoD-Lite at 0.0039/0.0156/0.0312/0.125 bpp,
StableCodec at ft4/ft8/ft16/ft32, MS-ILLM (GAN) at q1, mbt2018-mean (MSE) at
q1/q3, JPEG at q10/q30. Two extra directories, `stablecodec_ft8it` and
`stablecodec_ft8it2`, are clean end-to-end integration reruns of the ft8 rate;
they are excluded from every scientific table by an explicit allow-list in
`harness/e2_postdec_prediction.py`, which is why the paper counts thirteen
configurations and this directory holds fifteen.

## analysis/

**Thresholds and gates.** `gates.json` records the pilot gate outcomes and two
thresholds, neither of which is the loss threshold of the paper. Its `tau`
(0.2876) is the 95th percentile of the MSE codec's *source-perturbation* error
over the full corpus; the loss used in E3 and E7 is thresholded per split by
`harness/fc_routing_bench3.py`, which takes the 95th percentile of the MSE
codec's *delivered* error (`rp_pj90`) on that split's design indices (0.278 on
average). `mse_p95_thr` (0.058) is the orbit-spread threshold behind the E1 tail
fractions.

**E1, instability is heavy-tailed.** `e1_tails.csv` is the canonical table:
per codec, `S_med`, `S_p95`, `S_p99`, `tail_frac_vs_mse_p95` (0.9654, 0.7497,
0.4383 for the three CoD-Lite tiers, the paper's 96.5/75.0/43.8%),
`instab_tail_frac`, `e0_med`, `r_recv_med`, `gen2_med`. `e1_seed_robustness.csv`
repeats the tail fraction with one orbit member dropped (`frac_full` versus
`frac_no_gauss`), and `subgroups.csv` holds the OCR breakdown on the 12
text-bearing images (`ocr_cer_med` = 1.0 up to 0.0312 bpp, 0.944 for the MSE
codec).

**E2, base error versus fragility.** `e2_postdec_prediction.csv` (per codec:
`auroc_e0`, `auroc_S` on the delivered error), `rfrag_pj90.csv` (per-image
post-decoder fragility), `e2b_looks_fine.csv` (the low-`e0` subpopulation, where
the orbit statistic still separates fragile images), `abl_K.csv` (orbit size
ablation), `abl_crossperturb.csv` and `abl_crossperturb_policy.csv` (removing
the JPEG-95 member: no family leakage).

**E3, certified routing.** `bench_v3_*.csv` for the CoD-Lite ladder and
`bench_sc_*.csv` for the StableCodec ladder, with the same schema per family:
`single` (one tier), `tiered` (`rep`, `mode`, `alpha`, `marginal`, `total`,
`bpp`; `mode` is naive or budget), `fixed` (per-split fixed-rate baselines),
`transfer` (the five received pipelines). `bench_v3_tausweep.csv` sweeps `tau`
over the MSE 90th to 99th percentiles, `bench_v3_ltt.csv` holds the
Learn-Then-Test conditional certification, and `e3c_tiered.csv` records where
the ladder sends each image (`frac_t0039` and the other tier fractions).

**E4, decoder gain.** `e4_mechanism.csv` (`ham_med`, `gain_med`, `gain_p95` per
codec: semantic motion per unit of bitstream change).

**E5, best-of-orbit and the single-metric caution.** `e5_bestoforbit.csv`
(selection-metric gains per tier), `validate_summary.csv` (the cross-metric
summary per tier: `clip_cut_pct`, the Wilcoxon p-values for CLIP and DINOv2,
`dpsnr_mean_db`), `validate_<config>.csv` (per image: the
winner, and DINOv2, CLIP, LPIPS, PSNR for the default and the selected member,
which is where the 6.2x inflation comes from), `e5_composition.csv` (composing
best-of-orbit with the certified policy), `e5_medoid_<config>.csv` (the medoid
variant, reported as negative).

**E6, localization and the shipped map.** `e6b_semantic.csv` and
`e6b_semantic_full.csv` (per-patch orbit map versus texture baseline on DINOv2
tokens), `e6c_delivered_<config>.csv` (the direct-error map against the
delivered-error target), `e6d_quantized_<config>.csv` (`auroc_float`,
`auroc_4bit`, `bytes_raw`, `bytes_zlib`: the 132-byte map), `hero_token_maps.npz`
(the token maps drawn in Fig. 2 of the paper).

**Task-grounded check.** `task_orbit_<config>.csv` and `task_orbit_summary.csv`
(DETR detections on `C(x)` versus `C(x + noise)`: `tcg_med`, `tcg_any`),
`task_detector_<config>.csv` and its summary (the earlier delivered-damage
variant, reported as a negative result: it cannot separate families).

**Determinism and provenance.** `sc_det_ham.csv` and `sc_det_ham_ft*.csv`
(repeated encodes: bit-exact bitstreams, pixel comparison), the
`pixel_delta_ft32_*` files plus `pixel_delta_artifact/` (both encodes, both
decodes and their SHA256SUMS for the single sub-LSB case),
`checkpoint_hashes_v4.txt` (sha256 of every checkpoint and the full environment
freeze; `v3` kept for history), `gallery_attribution.csv` (source and license of
every gallery image).

## gallery/

Seven orbit strips (input, shipped reconstruction, orbit members) referenced
from the top-level README, plus `candidates.csv` with the `S_max` and `e0` of
every candidate image considered, so the picks can be checked for
cherry-picking. `00_concept.jpg` is the top-level README concept figure: the
orbit tiles of strip 03, the rate ladder and its face crop, and the
single-tier certificate bars, which are recomputed from
`analysis/bench_v3_single.csv` at render time; rebuild with
`../harness/fig_concept.py`. `08_rate_ladder_codlite.jpg` and
`09_face_resynthesis_codlite.jpg` are the rate-ladder figures (one image,
all four CoD-Lite rates, plus its face crop): decodes regenerated with the
public checkpoints, sha256-verified against
`analysis/checkpoint_hashes_v4.txt`; rebuild with
`../harness/fig_ladder_strip.py`. Source and license of every gallery image:
`analysis/gallery_attribution.csv`.

## legacy/

Superseded tables kept only so that numbers quoted in earlier drafts remain
checkable: the pre-v3 routing and tau benches (replaced by `analysis/bench_v3_*`),
an early E2 prediction table, and the pixel-level version of E6 (replaced by the
semantic analysis, `analysis/e6b_*`). Nothing here is used by the paper.

## logs/

Successful end-to-end runs: `e2_round9.log` is the canonical E2 log,
`sc_v3_ft8it*.log` are the clean StableCodec integration runs, the rest are the
staged pipeline runs referenced in `README_REPRO.md`.
