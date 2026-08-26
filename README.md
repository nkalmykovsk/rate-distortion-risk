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

We benchmarked 21 judges against the panel consensus (post-lock exploratory;
full table, scripts and raw model outputs in [`study/`](study/)). **AUROC**:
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

Paper under review; citation will appear here.
