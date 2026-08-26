# False Certainty in Generative Image Compression: Rate-Distortion-Risk and Certified Deployment

Code, measurements, and reproducibility package for the paper (N. I. Kalmykov, A.-H. Phan).

Deterministic generative image codecs (one-step diffusion, GAN) decode a
single, confident reconstruction. This confidence is unwarranted:
**imperceptible benign perturbations of the source (sensor noise of 1/255, a
JPEG-95 resave, ±1 % exposure, a one-pixel shift, a resampling) cross
quantization boundaries and yield semantically different, equally plausible
reconstructions.** We call this *false certainty*: the receiver sees zero
apparent uncertainty while the actual uncertainty is large. The paper measures
it at the encoder, certifies deployment around it with conformal risk control,
and ships a 132-byte error map that localizes the damage.

![concept: false certainty on one image, and the certificate](data/gallery/00_concept.jpg)

*The paper in one figure: (a) at a fixed rate, imperceptible input changes
decode to different invented content; (b) more bits make the image converge to
the original; (c) the face never converges; (d) the conformal certificate
ships 27.5/30.9/36.0% of images at a measured harm rate of 1.55/4.86/9.98%,
below the targets α = 2/5/10% (means over the 40 splits of
`data/analysis/bench_v3_single.csv`). Every panel is a real decode of COCO val
000000090284; rebuild with `harness/fig_concept.py`.*

## The problem, on real images

Each strip: the **input**, the **shipped reconstruction** `C(x)`, and decodes
of the *same image* under imperceptible perturbations, all deterministic
outputs of one codec at one rate. The differences are content the codec
invented.

### A different scene per re-encode (CoD-Lite, 0.0039 bpp)
![scene invention](data/gallery/01_scene_invention_codlite0039.jpg)
The child and the room are re-invented differently in every orbit member
(orbit spread S = 0.60: the highest in the corpus).

### A different person (CoD-Lite, 0.0039 bpp)
![identity change](data/gallery/02_identity_change_codlite0039.jpg)
The young man becomes an elderly person; the resampled input decodes to yet
another identity. Any downstream consumer of such reconstructions inherits this
instability silently.

### Text becomes confident pseudo-glyphs (CoD-Lite, 0.0039 bpp)
![text pseudo-glyphs](data/gallery/03_text_pseudoglyphs_codlite0039.jpg)
"adidas" is replaced by a *different* set of invented glyphs in each member
(zoom in: the letter shapes, and even the glyph count, vary member to member):
OCR character error rate is 1.0, i.e., every reading is wrong, and every
reading is different (paper, E1).

### Does more bitrate fix it? The image converges; the face does not
![rate ladder](data/gallery/08_rate_ladder_codlite.jpg)
The same image through all four CoD-Lite rates: the invented banner text
returns to "adidas" and the sender-side error `e0` falls
0.41 -> 0.18 -> 0.045 -> 0.013 (values recomputed from the regenerated
decodes, see the strip footer). Convergence is per-image, not just on
average: over the whole corpus, 95.2% of the 867 images have strictly
decreasing e0 across the four rates, and 100% are better at 0.125 bpp than
at 0.0039 (from `data/runs/codlite_*/measures.csv`).

![face resynthesis](data/gallery/09_face_resynthesis_codlite.jpg)
Zoom on the face of that same ladder, though: at every rate, including the
highest, the decoder synthesizes a plausible face rather than transmitting
the real one; the whole image is a 4096-byte payload at 0.125 bpp, so
identity cannot fit in the bitstream. The global metric barely notices
(e0 = 0.013) while a viewer looks at the face first: the metric-vs-human
gap that E7 quantifies. Decodes regenerated with the public checkpoints
(sha256-verified against `data/analysis/checkpoint_hashes_v4.txt`);
rebuild both figures with `harness/fig_ladder_strip.py`.

### A crowd that dissolves differently every time (CoD-Lite, 0.0039 bpp)
![crowd](data/gallery/04_crowd_dissolves_codlite0039.jpg)
Hundreds of people and umbrellas become different abstract textures per
member, while the shipped reconstruction *looks* plausible and the
sender-side error is low (`e0` = 0.25 vs the 0.40 tier median). This is the
"fragile-but-looks-fine" subpopulation the orbit diagnostic exposes.

### Not a one-codec artifact (MS-ILLM GAN, 0.053 bpp)
![gan dish](data/gallery/07_dish_reinvented_msillm.jpg)
The dish contents are re-invented per member in a GAN codec: the phenomenon
is generative, not diffusion-specific. An architecturally unrelated second
diffusion codec behaves the same way: StableCodec shows the same heavy tail
(38.2 % vs 43.8 % of images above the MSE codec's 95th percentile at the
adjacent rate, paper E1), and the whole certification protocol replicates on
its four-rate ladder (paper E3; strip:
`data/gallery/06_people_reinvented_stablecodec.jpg`).

**Determinism is the disguise, not the cure.** Every codec above is
bit-exactly deterministic: two independent encodes give identical bitstreams
on all 867 images at every rate, and identical decoded pixels at all primary
rates (at the lowest auxiliary ladder rate, 0.0078 bpp, one image of 867 decodes
with an exactly-±1-of-255 difference on 7,401 pixels while its bitstream is
bit-identical, GPU nondeterminism in the decoder; artifact:
`data/analysis/pixel_delta_ft32_0462.npz`). The instability
lives in the input neighborhood, not in the sampler.

### Task-grounded check: do detected objects flip across the orbit?

DETR detections on `C(x)` vs `C(x + noise 1/255)` (pixel-aligned member;
class + IoU ≥ 0.5 matching, score ≥ 0.7; images with ≥ 1 object):

| codec | bpp | median task-F1 change | ≥ 1 object changed |
|---|---|---|---|
| CoD-Lite | 0.0039 | 0.200 | 64.5 % |
| CoD-Lite | 0.0312 | 0.143 | 61.3 % |
| StableCodec | 0.029 | **0.222** | 68.2 % |
| MS-ILLM (GAN) | 0.053 | 0.125 | 59.5 % |
| mbt2018-mean (MSE) | 0.164 | **0.034** | 50.9 % |
| JPEG | 0.389 | 0.122 | 60.2 % |

An imperceptible input change flips the *detected object set* of generative
reconstructions 3.6-6.4× more (median) than for the MSE-optimized neural
codec.
Part of the ~51 % "any change" floor is detector jitter on borderline
objects, and JPEG's 0.122 is noise moving its visible block artifacts, a
different failure mode from confident replacement. Full per-image tables:
`data/analysis/task_orbit_*.csv`.

## What the paper does about it

1. **Measures** the instability at the encoder from K re-encodings of a benign
   orbit (finite-sample quantile bound).
2. **Certifies deployment**: conformal risk control over a rate ladder
   (ship / escalate / MSE-fallback) bounds the marginal semantic harm of
   shipped generative content at any target α under exchangeability; naive
   per-tier calibration violates α by up to 2.3×, and an α/M budget restores
   exactness on both the CoD-Lite and the StableCodec four-rate ladders.
   The certified policy delivers 0.017 bpp at α = 0.05: 9.7× fewer bits than
   the MSE codec at half the delivered risk.
3. **Ships the receiver's missing uncertainty signal**: the sender's 4-bit
   16×16 direct-error map (132 B/image) localizes DINOv2-defined delivered
   errors in the tested setting at AUROC 0.986.
4. **Validates the loss against humans**: a pre-registered three-rater panel
   judged all 400 delivered pairs at 0.0156 bpp. The panel finds 64.2% of
   delivered reconstructions content-altered, 3.3× the metric threshold's
   19.6% (split mean); recalibrated on the panel labels, the certificate
   holds on the human loss (ships 7.2% at α = 0.05, risk 0.042), while e0's within-metric AUROC of 0.996
   collapses to 0.52 against human judgment. Protocol, frozen analysis,
   pseudonymized labels and the judge benchmark: [`study/`](study/).

### Can any automatic judge replace the human panel?

We benchmarked 21 judges against the panel consensus (post-lock exploratory;
full table, scripts and raw model outputs in [`study/`](study/)):

| judge | AUROC | kappa vs panel |
|---|---|---|
| GPT-5.6 Sol, high reasoning (closed API) | 0.71 | 0.42 |
| Gemma 4 31B (best open VLM) | 0.70 | 0.31 |
| DreamSim (human-similarity metric) | 0.66 | - |
| Qwen3-VL-8B | 0.64 | 0.24 |
| e0 / DINOv2 (the paper's score and metric) | 0.52 / 0.51 | - |
| first author (reliability labels) | - | 0.32 |
| panel raters, each vs consensus | - | 0.51-0.69 |

The best judge matches the author's agreement with the consensus and still
misses a fifth of panel-flagged alterations; none reaches a panel member.

## Demo notebooks

Short, self-contained walkthroughs in [`demo/`](demo/). They run from the
CSV/NPZ tables shipped in this repository; no GPU, checkpoints or datasets
needed.

| notebook | what it shows |
|---|---|
| [`01_certify_your_codec`](demo/01_certify_your_codec.ipynb) | the conformal certificate in ~20 lines, and the template for certifying your own codec |
| [`02_false_certainty_in_pictures`](demo/02_false_certainty_in_pictures.ipynb) | gallery strips plus the heavy-tail CCDF, recomputed from the per-image tables |
| [`03_error_map_132_bytes`](demo/03_error_map_132_bytes.ipynb) | the 4-bit direct-error map: maps rendered, serialized to exactly 132 bytes, AUROC before/after |
| [`04_ladder_alpha_budget`](demo/04_ladder_alpha_budget.ipynb) | why naive per-tier calibration violates alpha ~2x on both codec families, and the alpha/M fix |

## Repository layout

```
demo/       executed walkthrough notebooks (start here)
harness/    all experiment code (see README_REPRO.md for the pipeline order)
study/      the pre-registered human panel: protocol, frozen analysis, labels
data/       every measurement, described file by file in data/README.md
  analysis/   derived tables, one group per experiment
  runs/       per-codec measures/manifest/postdec tables (867 images each)
  gallery/    the concept figure + the strips above + candidates.csv
  legacy/     superseded tables, kept so older numbers stay checkable
  logs/       successful end-to-end run logs
```

Environment, checkpoint sha256 hashes, and the exact reproduction order are in
`README_REPRO.md` and `data/analysis/checkpoint_hashes_v4.txt`. What changed and
when: `CHANGELOG.md`.

## Citation

Paper under review; citation will appear here.
