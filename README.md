# False Certainty in Generative Image Compression: Rate-Distortion-Risk and Certified Deployment

**Nikolay I. Kalmykov and Anh-Huy Phan**<br>
Accepted for publication in *IEEE Signal Processing Letters* on December 14, 2026.

[Demo notebooks](#demo-notebooks) · [Human study](study/README_STUDY.md) · [Reproduction guide](README_REPRO.md) · [Citation](#citation)

A small change in exposure can push an image across a quantization boundary. A deterministic generative codec may then reconstruct different faces or lettering. We call this **false certainty** because the viewer sees one plausible image with no indication of which details are unstable. We measure that instability by re-encoding small variations of the source.

## One image, two experiments

**Change the input.** At 0.0039 bits per pixel (bpp), the banner lettering changes when we add noise, adjust exposure, or resample the photo before encoding with CoD-Lite.

![Original tennis photo and four CoD-Lite reconstructions showing different shapes in place of the banner text](data/gallery/03_text_pseudoglyphs_codlite0039.jpg)

**Change the bitrate.** Using the original photo at all four rates, CoD-Lite recovers the lettering as the bitrate increases.

![The banner text becomes legible as the rate increases from 0.0039 to 0.125 bpp](data/gallery/08_rate_ladder_codlite.jpg)

<details>
<summary>More examples of changes to scenes, faces, and crowds</summary>

![Scene changes under small input perturbations](data/gallery/01_scene_invention_codlite0039.jpg)

![Changes in facial features at a fixed bitrate](data/gallery/02_identity_change_codlite0039.jpg)

![Changes in the reconstructed crowd](data/gallery/04_crowd_dissolves_codlite0039.jpg)

![Facial detail across bitrates](data/gallery/09_face_resynthesis_codlite.jpg)

[Full gallery](data/gallery/)

</details>

## Main results

- **Bitrate.** At a target risk of 5%, our encoder selected a bitrate for each image and used **45.5% fewer payload bits** than fixed-rate CoD-Lite at 0.03125 bpp. Mean delivered risk measured with DINOv2 was 2.68% versus 2.84% across 40 splits.
- **Human judgments.** At 0.0156 bpp, three raters judged **257 of 400** CoD-Lite reconstructions (64.2%) to have altered content by majority vote. The DINOv2 threshold flagged 19.6% of the same pairs on average. Our routing score achieved AUROC ≥ 0.996 for detecting the top 10% of delivered DINOv2 errors across ten configurations and 0.52 for predicting [human judgments](study/README_STUDY.md).
- **Localization.** A **132-byte** map lets the receiver locate patches with large DINOv2 errors without seeing the original image. It achieved AUROC 0.986 at 0.0039 bpp and 0.985 at 0.0312 bpp.

**What the guarantee covers.** The encoder selects the lowest bitrate whose reconstruction error passes a calibrated threshold. If all *M* tiers fail, it uses a distortion-optimized codec. Under exchangeability, conformal risk control with a budget of α/M per tier bounds the marginal probability of sending a harmful generative reconstruction by α for the calibrated loss. At α = 0.05, this means at most five such events per 100 inputs in expectation. The bound excludes fallback errors.

## Demo notebooks

Preview the saved outputs on GitHub or run the notebooks from [`demo/`](demo/) on CPU with Jupyter, NumPy, pandas, and Matplotlib.

| Notebook | What you can do |
| --- | --- |
| [01 · Calibrate a codec](demo/01_certify_your_codec.ipynb) | Calibrate a threshold for one CoD-Lite tier using stored scores and losses. |
| [02 · Inspect reconstructions](demo/02_false_certainty_in_pictures.ipynb) | Compare reconstruction variability with an MSE reference. |
| [03 · Encode an error map](demo/03_error_map_132_bytes.ipynb) | Pack and unpack a 16 × 16 map in 132 bytes and test how well it locates large errors. |
| [04 · Allocate the risk budget](demo/04_ladder_alpha_budget.ipynb) | Compare α and α/M per tier for CoD-Lite and StableCodec. |

## Additional results

<details>
<summary>Object detection under input noise (DETR)</summary>

We added Gaussian noise (σ = 1/255) before encoding and compared DETR outputs on the two reconstructions. We kept images with at least one initial detection. Change is 1 − F1 for detections matched by class and IoU ≥ 0.5 at a score threshold of 0.7.

| Codec | bpp | Images | Median change | Images with a change |
| --- | ---: | ---: | ---: | ---: |
| CoD-Lite | 0.0039 | 667 | 0.200 | 64.5% |
| CoD-Lite | 0.0312 | 688 | 0.143 | 61.3% |
| StableCodec | 0.029 | 711 | 0.222 | 68.2% |
| MS-ILLM | 0.053 | 696 | 0.125 | 59.5% |
| mbt2018-mean | 0.164 | 713 | 0.034 | 50.9% |
| JPEG | 0.389 | 655 | 0.122 | 60.2% |

[Summary CSV](data/analysis/task_orbit_summary.csv) · [Per-image tables](data/analysis/) · [Evaluation script](harness/r5_detector2.py)

</details>

<details>
<summary>Automatic judges and the human panel</summary>

After locking the panel labels, we evaluated [21 automatic judges](study/README_STUDY.md). AUROC measures how well a score ranks altered pairs above preserved ones. Cohen’s κ measures agreement with the panel beyond chance.

| Judge | AUROC | κ vs. panel |
| --- | ---: | ---: |
| GPT-5.6 Sol, high reasoning (closed API) | 0.71 | 0.42 |
| Gemma 4 31B (best open VLM) | 0.70 | 0.31 |
| DreamSim (human-similarity metric) | 0.66 | — |
| Qwen3.8-27B, with reasoning | 0.64 | 0.27 |
| Qwen3-VL-8B | 0.64 | 0.24 |
| SigLIP2 | 0.63 | — |
| Qwen3.8-27B, no reasoning | 0.60 | 0.17 |
| Orbit spread | 0.59 | — |
| Routing score (`e0`) | 0.52 | — |
| Delivered DINOv2 error | 0.51 | — |
| First author (independent labels) | — | 0.32 |
| Panel raters (each vs. consensus) | — | 0.51–0.69 |

Each panel member contributed to the consensus used for this comparison. The first author and the automatic judges did not.

[Study protocol](study/PROTOCOL.md) · [Panel labels](study/labels/) · [Benchmark data and scripts](study/benchmark/)

</details>

<details>
<summary>Follow-up comparison of GPT judges on the same 400 pairs</summary>

This exploratory comparison used the same prompt and high reasoning effort for all three models. AUROC uses the original 0–3 scores. For Cohen’s κ, scores of 0–1 indicate preserved content and 2–3 indicate altered content. The panel judged 257 pairs altered.

| Model | AUROC | Cohen's κ | Pairs judged altered |
| --- | ---: | ---: | ---: |
| GPT-5.6 Sol | 0.710 | 0.419 | 256/400 |
| GPT-6.2 Astra | 0.639 | 0.322 | 343/400 |
| GPT-6.2 Sol | 0.566 | 0.161 | 375/400 |

We computed 95% percentile intervals from 100,000 paired bootstrap samples of the 400 images (seed 48612), keeping each image’s panel verdict and model scores together.

| First model − second model | Δ AUROC [95% CI] | Δ κ [95% CI] |
| --- | ---: | ---: |
| GPT-6.2 Sol − GPT-5.6 Sol | −0.145 [−0.193, −0.096] | −0.258 [−0.358, −0.155] |
| GPT-6.2 Astra − GPT-5.6 Sol | −0.071 [−0.119, −0.022] | −0.097 [−0.198, +0.007] |
| GPT-6.2 Astra − GPT-6.2 Sol | +0.074 [+0.039, +0.110] | +0.161 [+0.082, +0.241] |

Of 143 pairs the panel judged preserved, GPT-5.6 Sol flagged 53, GPT-6.2 Astra 97, and GPT-6.2 Sol 122.

</details>

<details>
<summary>Codec latency, parameters, and computation on Kodak-24</summary>

We timed three passes over 24 images (512 × 512, batch size one) after warm-up on an NVIDIA H100 PCIe. JPEG ran on the host’s Intel Xeon Gold 6442Y. Each mean covers 72 measurements, including bitstream processing, image conversion, and transfers. We kept inputs and outputs in memory and synchronized CUDA at both timing boundaries.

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

Counts include frozen weights. GFLOPs cover convolutions and matrix products, including attention, at two FLOPs per multiply–accumulate. We exclude integer entropy coding and elementwise operations.

[Median and 95th-percentile latencies](data/analysis/kodak_timings/codecs.csv)

</details>

<details>
<summary>Sender overhead for bitrate selection and perturbation tests</summary>

On Kodak-24 (H100 PCIe, α = 0.05, first split), the baseline encodes once at the selected tier. Routing chooses the tier. The optional orbit adds six sequential re-encodings of perturbed inputs. All modes transmitted identical bytes per image. Increments compare consecutive rows for each codec.

| Codec | Sender mode | Time (ms) | Added time (ms) | GFLOPs | Added GFLOPs |
| --- | --- | ---: | ---: | ---: | ---: |
| CoD-Lite | Selected tier known | 6.87 | — | 155.9 | — |
| CoD-Lite | Routing | 54.96 | +48.09 | 483.4 | +327.5 |
| CoD-Lite | Routing + orbit | 276.90 | +221.94 | 2327.8 | +1844.3 |
| StableCodec | Selected tier known | 60.10 | — | 1359.3 | — |
| StableCodec | Routing | 211.02 | +150.92 | 5458.9 | +4099.6 |
| StableCodec | Routing + orbit | 1322.11 | +1111.09 | 34325.8 | +28866.9 |

The encoder reuses one DINOv2-B/14 source embedding (224 × 224, 86.58 M parameters, 46.32 GFLOPs, 6.80–7.08 ms). Costs include all attempted tiers. CoD-Lite and StableCodec averaged 1.46 and 1.13 attempts on Kodak-24 versus 1.92 and 1.45 across the 40 test splits.

Run `python3 harness/kodak_timing_tables.py` from the repository root to regenerate the [sender](data/analysis/kodak_timings/sender.csv) and [codec](data/analysis/kodak_timings/codecs.csv) tables from the [per-image records](data/analysis/kodak_timings/raw/).

</details>

## Repository layout

- [`demo/`](demo/) — executed notebooks
- [`harness/`](harness/) — experiment scripts and [run order](README_REPRO.md)
- [`study/`](study/README_STUDY.md) — study protocol, labels, and evaluation scripts
- [`data/`](data/README.md) — per-image measurements, tables, examples, and logs

## Citation

If you use the code, measurements, or panel labels, please cite our paper.

```bibtex
@article{kalmykov2026falsecertainty,
  title   = {False Certainty in Generative Image Compression:
             Rate-Distortion-Risk and Certified Deployment},
  author  = {Kalmykov, Nikolay I. and Phan, Anh-Huy},
  journal = {IEEE Signal Processing Letters},
  year    = {in press},
  note    = {Accepted for publication on December 14, 2026}
}
```
