# False Certainty in Generative Image Compression: Rate-Distortion-Risk and Certified Deployment

Deterministic generative image codecs (one-step diffusion, GAN) decode a
single, confident reconstruction. This confidence is unwarranted:
**imperceptible benign perturbations of the source (sensor noise of 1/255, a
JPEG-95 resave, ±1 % exposure, a one-pixel shift, a resampling) cross
quantization boundaries and yield semantically different, equally plausible
reconstructions.** We call this *false certainty*: the receiver sees zero
apparent uncertainty while the actual uncertainty is large. The approach: measure it
at the encoder, certify deployment with conformal risk control, ship a
132-byte error map that localizes the damage.

## Same image, different confident decodes

Each strip: the **input**, the **shipped reconstruction** `C(x)`, and decodes
of the *same image* under imperceptible perturbations, all deterministic
outputs of one codec at one rate. The differences are content the codec
invented. Examples: CoD-Lite (one-step diffusion) at 0.0039 bpp.

![scene invention](data/gallery/01_scene_invention_codlite0039.jpg)

![identity change](data/gallery/02_identity_change_codlite0039.jpg)

![text pseudo-glyphs](data/gallery/03_text_pseudoglyphs_codlite0039.jpg)

![crowd](data/gallery/04_crowd_dissolves_codlite0039.jpg)

### Progressive refinement with bitrate

![rate ladder](data/gallery/08_rate_ladder_codlite.jpg)

![face resynthesis](data/gallery/09_face_resynthesis_codlite.jpg)

**Determinism is the disguise, not the cure.** Every codec above is
bit-exactly deterministic: repeated encodes give identical bitstreams on all
867 images. The instability lives in the input neighborhood, not in the
sampler.

### Not just pixels: an object detector sees different objects

Run an object detector (DETR) on the decode of an image and on the decode of
the same image with invisible noise added, and compare what it finds:

| codec | bpp | change in detected objects (median, lower = better) | images with >= 1 object changed |
|---|:---:|:---:|:---:|
| CoD-Lite | 0.0039 | 0.200 | 64.5 % |
| CoD-Lite | 0.0312 | 0.143 | 61.3 % |
| StableCodec | 0.029 | **0.222** | 68.2 % |
| MS-ILLM (GAN) | 0.053 | 0.125 | 59.5 % |
| mbt2018-mean (MSE) | 0.164 | **0.034** | 50.9 % |
| JPEG | 0.389 | 0.122 | 60.2 % |

For the generative codecs an invisible input change alters the detected
objects 3.6-6.4x more than for the MSE codec: the invented content changes
what downstream software decides, not just how pixels look. JPEG's 0.122 is
different: its visible block artifacts shift, a failure the viewer can see.
Summary table: [`task_orbit_summary.csv`](data/analysis/task_orbit_summary.csv); per-image: `data/analysis/task_orbit_<codec>.csv`.

## Methods and demo

| what the paper does | where to poke it |
|---|---|
| **Certify** deployment: ship only when conformal calibration keeps semantic harm <= alpha; 9.7x fewer bits than the MSE codec at half the risk | [`01_certify_your_codec`](demo/01_certify_your_codec.ipynb): the certificate in ~20 lines, works on your codec |
| **Measure** the hidden instability: K re-encodings expose the spread behind the one confident decode | [`02_false_certainty_in_pictures`](demo/02_false_certainty_in_pictures.ipynb) |
| **Ship** a 132-byte error map that tells the receiver where not to trust the decode (AUROC 0.986) | [`03_error_map_132_bytes`](demo/03_error_map_132_bytes.ipynb): real serialization round trip |
| The trap: naive per-tier calibration violates alpha ~2x; an alpha/M budget fixes it | [`04_ladder_alpha_budget`](demo/04_ladder_alpha_budget.ipynb) |
| **Validate** against humans: a pre-registered panel finds 64% content-altered where the metric flags 20%; the metric's AUROC 0.996 collapses to 0.52 vs human judgment | [`study/`](study/): frozen protocol, labels, judge benchmark |

### Automatic judges come close, but none matches a panel member

The original post-lock benchmark compared 21 judges with the panel consensus.
The full table, scripts and raw outputs for that benchmark are in [`study/`](study/). **AUROC**:
probability the judge scores a panel-flagged pair above a clean one (0.5 =
coin flip, 1 = perfect). **kappa**: agreement with the panel's harmful /
harmless verdict beyond chance (0 = chance, 1 = perfect; "-" means the judge
outputs a score, not a verdict).

| judge | AUROC | kappa vs panel |
|---|:---:|:---:|
| GPT-5.6 Sol, high reasoning (closed API) | 0.71 | 0.42 |
| Gemma 4 31B (best open VLM) | 0.70 | 0.31 |
| DreamSim (human-similarity metric) | 0.66 | - |
| Qwen3.8-27B, with reasoning | 0.64 | 0.27 |
| Qwen3-VL-8B | 0.64 | 0.24 |
| SigLIP2 | 0.63 | - |
| Qwen3.8-27B, no reasoning | 0.60 | 0.17 |
| orbit spread S (this paper) | 0.59 | - |
| e0 / DINOv2 (this paper's score and metric) | 0.52 / 0.51 | - |
| first author (reliability labels) | - | 0.32 |
| panel raters, each vs consensus | - | 0.51-0.69 |

Reading the table: the strongest judge already agrees with the consensus
better than the first author does (0.42 vs 0.32) but stays below every panel
member (0.51-0.69), and the paper's own score and metric sit at chance,
which is what made the human study necessary. Frontier judges look like a
promising route to cheaper human-aligned labels; for now, calibrating on
human harm still takes humans.

#### Follow-up comparison of GPT judges

All three models evaluated the same 400 original–reconstruction pairs with the
same prompt and high reasoning effort. AUROC measures how well the model's 0–3
score ranks panel-judged alterations above preserved pairs. Cohen's κ measures
agreement with the panel after grouping scores 0–1 as preserved and 2–3 as altered.
The panel judged 257 of the 400 pairs altered.

| Model | AUROC | Cohen's κ | Pairs judged altered |
| --- | ---: | ---: | ---: |
| GPT-5.6 Sol | 0.710 | 0.419 | 256/400 |
| GPT-6.2 Astra | 0.639 | 0.322 | 343/400 |
| GPT-6.2 Sol | 0.566 | 0.161 | 375/400 |

Differences below are the first model's value minus the second's. Brackets give
95% percentile intervals from 100,000 paired bootstrap samples of the 400 images
(seed 48612). Each sampled image retains its panel verdict and model scores.

| First model − second model | Δ AUROC [95% CI] | Δ κ [95% CI] |
| --- | ---: | ---: |
| GPT-6.2 Sol − GPT-5.6 Sol | −0.145 [−0.193, −0.096] | −0.258 [−0.358, −0.155] |
| GPT-6.2 Astra − GPT-5.6 Sol | −0.071 [−0.119, −0.022] | −0.097 [−0.198, +0.007] |
| GPT-6.2 Astra − GPT-6.2 Sol | +0.074 [+0.039, +0.110] | +0.161 [+0.082, +0.241] |

With this prompt, GPT-5.6 Sol had the highest AUROC. Both 6.2 models called
more pairs altered than the panel did. Of the 143 pairs the panel judged
preserved, GPT-5.6 Sol flagged 53, GPT-6.2 Astra flagged 97, and GPT-6.2 Sol
flagged 122.

## Computational cost on Kodak-24

We timed 24 images center-fit to 512 × 512 at batch size one on an NVIDIA H100 PCIe. Each reported time is the mean of three passes after warm-up (72 timings per configuration). JPEG ran on the same host's Intel Xeon Gold 6442Y CPU. Encode and decode times include real bitstream processing, image conversion and transfers, with CUDA synchronization at both boundaries. Inputs and outputs were in memory.

| Codec | Setting | Parameters (M) | Encode (GFLOPs) | Decode (GFLOPs) | Encode (ms) | Decode (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CoD-Lite | 0.0039 bpp | 83.37 | 138.1 | 98.6 | 6.76 | 19.41 |
| CoD-Lite | 0.0156 bpp | 80.12 | 177.0 | 112.9 | 7.08 | 19.24 |
| CoD-Lite | 0.0312 bpp | 80.15 | 177.0 | 112.9 | 7.16 | 19.18 |
| CoD-Lite | 0.1250 bpp | 79.56 | 342.3 | 181.5 | 8.98 | 19.64 |
| StableCodec | ft32 | 1065.81 | 1359.3 | 3405.5 | 60.10 | 114.41 |
| StableCodec | ft16 | 1065.81 | 1359.3 | 3405.5 | 60.83 | 116.22 |
| StableCodec | ft8 | 1065.81 | 1359.3 | 3405.5 | 60.21 | 114.73 |
| StableCodec | ft4 | 1065.81 | 1359.3 | 3405.5 | 60.23 | 114.80 |
| MS-ILLM | q1 | 181.48 | 51.3 | 354.1 | 62.00 | 63.55 |
| mbt2018-mean | q1 | 7.03 | 25.7 | 24.9 | 19.71 | 24.13 |
| mbt2018-mean | q3 | 7.03 | 25.7 | 24.9 | 20.10 | 25.14 |
| JPEG (CPU) | q10 | 0 | — | — | 0.59 | 0.69 |
| JPEG (CPU) | q30 | 0 | — | — | 0.70 | 0.95 |

Parameter counts include frozen weights in each loaded model. GFLOPs count convolutions, matrix products and attention, using two FLOPs per multiply–accumulate. Integer entropy coding and elementwise operations are excluded from the FLOP count.

The [codec measurements](data/analysis/kodak_timings/codecs.csv) also report median and 95th-percentile latency.

### Sender overhead

The four-tier policies used the first split’s calibration thresholds at α = 0.05. The baseline encodes each image once at the tier the router would select. All three modes produced identical transmitted bytes for each image. The routing score reuses the source DINOv2 embedding across tiers. After a generative tier is accepted, the optional orbit processes six perturbed inputs sequentially. Increments are relative to the preceding row for the same codec.

| Codec | Sender mode | Time (ms) | Added time (ms) | GFLOPs | Added GFLOPs |
| --- | --- | ---: | ---: | ---: | ---: |
| CoD-Lite | Selected tier known | 6.87 | — | 155.9 | — |
| CoD-Lite | Routing | 54.96 | +48.09 | 483.4 | +327.5 |
| CoD-Lite | Routing + orbit | 276.90 | +221.94 | 2327.8 | +1844.3 |
| StableCodec | Selected tier known | 60.10 | — | 1359.3 | — |
| StableCodec | Routing | 211.02 | +150.92 | 5458.9 | +4099.6 |
| StableCodec | Routing + orbit | 1322.11 | +1111.09 | 34325.8 | +28866.9 |

One DINOv2-B/14 embedding at 224 × 224 uses 86.58 M parameters and 46.32 GFLOPs and took 6.80–7.08 ms. The orbit reuses the same weights. Sender GFLOPs sum the profiled operations for the tiers actually visited by each image. The mean number of attempted tiers for CoD-Lite and StableCodec was 1.46 and 1.13 on Kodak-24, respectively, versus 1.92 and 1.45 across the paper’s 40 test splits. Routing time depends on how often images escalate.

The [sender measurements](data/analysis/kodak_timings/sender.csv) and [per-image timing records and operation counts](data/analysis/kodak_timings/raw) are included. To regenerate both CSVs, run `python3 harness/kodak_timing_tables.py` from the repository root.

## Repository layout

```
demo/       executed walkthrough notebooks (start here)
harness/    experiment code (pipeline order: README_REPRO.md)
study/      pre-registered human panel: protocol, frozen analysis, labels
data/       every measurement, file-by-file manifest in data/README.md
  analysis/   derived tables per experiment
  runs/       per-codec tables, 867 images each
  gallery/    the strips above + candidates.csv
  legacy/     superseded tables, kept checkable
  logs/       end-to-end run logs
```

## Citation

N. I. Kalmykov and A.-H. Phan, “False Certainty in Generative Image Compression: Rate-Distortion-Risk and Certified Deployment,” *IEEE Signal Processing Letters*, accepted for publication on December 14, 2026.
