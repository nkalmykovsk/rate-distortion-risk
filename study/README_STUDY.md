# Human adjudication study (paper experiment E7)

Pre-registered three-rater study behind experiment E7 of the paper: do humans
judge the delivered reconstructions of CoD-Lite at 0.0156 bpp as showing the
same content as the source?

## Integrity chain

Everything that could bias the result was frozen and hashed before the first
external label existed. `FREEZE.txt` lists the SHA-256 of the protocol, the
rating app, the trial manifests, the sealed answer key and the analysis
script, and commits to one root digest; the root was emailed to the
supervisor before data collection. `FREEZE_amend1-5_root229ff1.txt` is the
pre-close freeze; `FREEZE.txt` is the final record after Amendment 6 (early
close, all-party written consent, decided on answer counts only, before any
label content was seen).

Frozen files are included byte-exact, including their typography; reformatting
them would break the digests. Terminology note: where the frozen PROTOCOL.md
says "reviewers flagged this in four rounds", it refers to the authors' own
internal pre-submission review rounds (the `rN_*` scripts in `harness/`), not
to journal review; the paper had not been submitted anywhere when the protocol
was frozen. Verify, for example:

    shasum -a 256 PROTOCOL.md h12_panel_analysis.py

and compare with the lines in `FREEZE.txt`.

## Files

- `PROTOCOL.md` - pre-registration: rubric, sample, bias controls, frozen
  analysis decisions, amendments 1-6 (all dated; nothing changed after labels
  existed except by dated amendment).
- `h12_panel_analysis.py` - the frozen analysis (`h12` is the internal
  experiment id of the study pipeline; the prefix is kept because the file
  is hash-frozen under this name). Refuses to compute any
  aggregate before the deadline. `h12_selftest.py` and its log exercise every
  branch on synthetic data (9/9 PASS).
- `h12_report_20260816.txt` - output of the frozen analysis on the real
  labels: the numbers quoted in E7.
- `labeling_key.csv` - the answer key (trial id to image, codec, condition,
  side), sealed during collection, published after the analysis lock.
- `labels/` - collected answers, verbatim as written by the server. Raters
  are opaque pre-issued tokens; no names were ever collected. Token
  `2f7d26ac` is the first author (reliability set, excluded from the panel by
  `--author`); `0fd1a77f`, `3b6b3106`, `7c6eb389` are the three external
  panel raters. `events.jsonl` holds consent and image-loading events.
- `remote_bundle/` - the rating app served to raters (`index.html`,
  `server.py`) and the hashed trial manifests. Stimulus PNGs are not included
  for size reasons; their SHA-256 are pinned in `bundle_manifest.json` and
  they are reproducible from `data/runs/` plus `labeling_key.csv` (byte-equalized
  PNG pairs, single IDAT, no ICC, per-trial private copies).
- `author_bundle/` - manifests of the author's full 1207-trial bundle
  (fidelity, anchor, premise, orbit, localization blocks), same integrity
  scheme. Only the 438-trial certificate bundle entered the paper (438 = 400
  certificate pairs + 8 catch + 20 retest + 10 training trials; only the
  400 enter any statistic).
- `verify.py`, `freeze.sh` - the invariant checker (18 checks: blinding,
  ordering, byte equality, pre-exposure, position-vs-score correlation) and
  the freeze script.
- `benchmark/` - post-lock exploratory comparison of automatic judges
  against the panel consensus: embedding metrics (`m1_metric_scores.py`,
  `metric_scores_cert400.csv`) and vision-language models as judges
  (`m2_vlm_judge.py`, `m3_vlm_zoo.py`, `vlm_judge_*.csv`; raw model outputs
  kept verbatim). These were run only after the panel analysis was locked and
  are labeled exploratory in the paper.

## Judge leaderboard (vs panel consensus, 400 pairs, harm base rate 64.2%)

Context: human pairwise chance-corrected agreement is 0.20-0.36; the author
agrees with the panel consensus at kappa 0.32. Every VLM answered the exact
rubric question of the study, greedy decoding, direct answer (no reasoning
chains except MiMo, which cannot disable them).

| judge | kind | AUROC | kappa | declared harm | recall |
|---|---|---|---|---|---|
| GPT-5.6 Sol, reasoning high | closed API, Aug 2026 | 0.710 | 0.419 | 64.0% | 79.0% |
| GPT-5.6 Sol, reasoning minimal | closed API, Aug 2026 | 0.696 | 0.382 | 65.0% | 78.6% |
| Gemma 4 31B (4-bit) | VLM, Aug 2026 | 0.703 | 0.312 | 43.0% | 55.6% |
| Qwen3-VL-8B | VLM, Oct 2025 | 0.637 | 0.239 | 49.0% | 58.4% |
| Qwen3.8-27B, reasoning (bf16) | VLM, Aug 2026 | 0.643 | 0.268 | 54.0% | 64.0% |
| Qwen3.8-27B (bf16) | VLM, Aug 2026 | 0.603 | 0.168 | 24.0% | 31.5% |
| Qwen3.8-27B (4-bit) | VLM, Aug 2026 | 0.600 | 0.158 | 19.2% | 26.5% |
| GPT-5.6 Terra, reasoning medium | closed API | 0.636 | 0.226 | 32.8% | 42.4% |
| GPT-5.6 Terra, reasoning minimal | closed API | 0.639 | 0.233 | 33.2% | 43.2% |
| GPT-5.6 Luna, reasoning medium | closed API | 0.579 | 0.122 | 15.8% | 21.4% |
| GPT-5.6 Luna, reasoning minimal | closed API | 0.563 | 0.096 | 15.8% | 20.2% |
| Qwen2.5-VL-32B (4-bit) | VLM | 0.545 | 0.094 | 13.5% | 17.9% |
| MiMo-VL-7B-RL (thinking) | VLM | 0.545 | 0.086 | 75.8% | 78.6% |
| LLaVA-OneVision-7B | VLM | 0.685 | 0.025 | 2.2% | 3.5% |
| Qwen2.5-VL-7B | VLM | 0.557 | 0.014 | 1.2% | 1.9% |
| InternVL3-8B | VLM | 0.644 | 0.009 | 1.5% | 1.9% |
| InternVL3.5-8B | VLM | 0.500 | 0.000 | 0% (all answers "1") | 0% |
| DreamSim | metric (human-trained) | 0.660 | - | - | - |
| S_max (orbit statistic) | metric | 0.587 | - | - | - |
| SigLIP2 | metric | 0.630 | - | - | - |
| DINOv2-Large | metric | 0.523 | - | - | - |
| e0 (the paper's routing score) | metric | 0.517 | - | - | - |
| DINOv2 (the paper's metric) | metric | 0.513 | - | - | - |

Co-Instruct (2024, the only open model trained specifically for multi-image
quality comparison) could not be run: its bundled custom modeling code is
incompatible with current transformers (missing-import chain); recorded as
incompatible rather than scored.

Closed API judges (run 2026-08-17, ids gpt-5.6-sol/terra/luna, temperature
0, same rubric; token spend logged per pair in the CSVs): GPT-5.6 cannot
fully disable reasoning, so the arms compare reasoning effort, not its
presence. Effort changes little (Sol 0.42 vs 0.38, Terra and Luna within
noise); capability tier dominates. Sol with high reasoning is the only
judge to reach the panel's own base rate (64.0% declared vs 64.2%) and
exceeds the author's agreement with the consensus (kappa 0.42 vs 0.32)
while remaining below every panel member (0.51-0.69).

**Reasoning mode, open weights.** Qwen3.8-27B is the one open model here
whose reasoning can be switched off on the same weights, so it gives the paired
test the closed APIs cannot. Decoded with the vendor's recommended sampling for
reasoning mode (temperature 1.0, top_p 0.95, top_k 20; greedy is discouraged
there) and a trace of about 1000 tokens per pair, agreement with the panel rises
from kappa 0.168 to 0.268 and recall from 32% to 64%: reasoning flips 136 of the
400 verdicts, 92 towards the panel and 44 away (binomial p = 5e-5). It still does
not pass the best non-reasoning open judge (Gemma 4, kappa 0.312), and the gap to
the weakest panel member (0.51) is untouched.

Readings: scale buys precision without courage (32B flags little but flags
right); reasoning buys courage without sight (MiMo flags like the strictest
human but at near-base-rate precision); only generation change (Qwen3-VL,
Gemma 4) buys real agreement, and even the best judge misses ~44% of
panel-flagged alterations. Quantization is not the bottleneck: the bf16
rerun of Qwen3.8-27B moves kappa by +0.01 while changing 8.5% of its
per-pair answers.

## Notes for reproducers (deviations and pitfalls)

- The loss threshold is refitted inside every split: `harness/fc_routing_bench3.py`
  takes tau as the 95th percentile of the MSE codec's delivered error
  (`rp_pj90`) on that split's design indices, which averages 0.278 over the 40
  splits and flags 19.6% of the 400 panel pairs. The `tau` stored in
  `../data/analysis/gates.json` (0.2876) is a different, earlier quantity: the
  95th percentile of the source-perturbation error over the full corpus, kept
  only as a record of the pilot gates. Do not use it as the loss threshold.
- `benchmark/m13_tau_rule_panel.py` rederives the E7 comparison from the
  shipped tables and labels alone: the per-split tau (mean 0.278), the
  tau-rule flag rate on the 400 panel pairs (19.6% split mean; the panel's
  64.2% is 3.3x that) and the tau-rule kappa vs the panel consensus (-0.01
  split mean, the Table I row). Output: `benchmark/tau_rule_panel_splits.csv`.
- The graded sensitivity loss (0, 0, 0.5, 1) promised in PROTOCOL 5.4 was
  not implemented in the frozen pipeline; the "Fleiss kappa" of Amendment
  3.2 is implemented as pooled pairwise chance-corrected agreement (0.240).
  Both deviations are reported here rather than silently patched: the
  pipeline is frozen.
- `h12_selftest.py` writes its log next to itself and reads the key from a
  hard-coded backup path; third-party reproducers should copy the study
  directory elsewhere before running it, not run it inside a verified tree.
- In `FREEZE.txt` the `r2/` prefix labels files from BOTH author-side
  bundles (`fc-labeling-r2/` and `fc-labeling-remote/`), so some names
  appear twice with different hashes; every collected answer is
  server-stamped with the remote bundle root 36ad92db, which disambiguates.
  Amendment 6 is self-dated 23:09 MSK while the freeze that hashed it ran
  at 23:07:51 MSK: the prose date was written by hand, trust the timestamp.
- Closed-API judges were produced by `benchmark/m5_gpt_judge_mac.py`;
  per-pair token spend is logged in the CSVs.

## Reproducing E7

    python3 h12_panel_analysis.py labels/ labeling_key.csv \
        --deadline 2026-08-16T20:10:00Z --author 2f7d26ac

prints the panel certificate (ship 1.8/7.2/14.7 percent at alpha
0.02/0.05/0.10, marginal risk 0.014/0.042/0.090), QC, agreement, device
views, sensitivity losses, bootstrap and flip curve. The AUROC table of the
paper (e0 0.52 against the panel loss; DreamSim 0.66; SigLIP2 0.63; open VLM
judges up to kappa 0.31, closed API judges up to 0.42) recomputes from `labels/`, `labeling_key.csv` and
the CSVs in `benchmark/`.

## Ethics

Participation was voluntary with recorded consent; answers are pseudonymized
by opaque tokens and the token-to-person mapping exists only offline with the
first author; raters could withdraw with full deletion until the original
deadline. The early close (Amendment 6) was agreed in writing by every
participant who had contributed data.
