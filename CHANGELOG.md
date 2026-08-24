# Changelog

Notable changes to this repository. Dates are the days the work was done; the
paper itself is under review, so nothing here is tagged as a release yet.

## 2026-08-24

### Added

- `data/gallery/08_rate_ladder_codlite.jpg` and
  `data/gallery/09_face_resynthesis_codlite.jpg`: the same image decoded at
  all four CoD-Lite rates (the invented banner text returns to "adidas";
  per-image e0 is strictly decreasing across the four rates for 95.2% of the
  corpus) and the face crop of that ladder (a plausible face is synthesized
  at every rate). Decodes regenerated with the public checkpoints,
  sha256-verified against `data/analysis/checkpoint_hashes_v4.txt`;
  rendering script `harness/fig_ladder_strip.py`.

### Fixed

- Documentation wrongly described the `tau` stored in `data/analysis/gates.json`
  as the paper's loss threshold. The loss threshold is refit inside every
  design split by `harness/fc_routing_bench3.py` (95th percentile of the MSE
  codec's delivered error; split mean 0.278); the stored 0.2876 is the
  pilot-era source-perturbation p95, kept only as a gate record. Corrected in
  `README.md`, `data/README.md` and `study/README_STUDY.md`.
- On the 400 human-study pairs the per-split tau-rule flags 19.6% (split
  mean), not 17.2% (a single full-corpus threshold gives 17.2%): the paper's
  E7 comparison is 64.2% vs 19.6%, a 3.3x ratio. Added
  `study/benchmark/m13_tau_rule_panel.py`, which rederives the split-mean
  flag rate and the tau-rule kappa (-0.01) from the shipped tables and
  labels, and a demo-notebook note separating the tutorial's full-corpus
  threshold from the per-split procedure.
- `study/benchmark/m12_openrouter_finish.py`: machine-specific absolute
  paths replaced with environment-variable overrides.

## 2026-08-18

### Added

- `study/`: the complete pre-registered human adjudication study behind
  experiment E7. Protocol with amendments 1 to 6, the freeze records and their
  root digests, the frozen analysis script and its self-test, the analysis
  report on the real labels, the pseudonymized labels, the sealed answer key
  (published after the analysis lock), and the rating application.
- `study/benchmark/`: the post-lock comparison of automatic judges against the
  panel consensus. Scripts for the embedding metrics, the open vision-language
  models and the closed API judges, with raw model outputs and per-pair token
  spend, plus a paired test of reasoning mode on open weights.
- `data/README.md`: a manifest of every table in `data/`, grouped by experiment,
  with column meanings and the canonical table for each number in the paper.
- `data/analysis/gates.json`: the pre-registered pilot gate outcomes, kept for
  the audit trail (its `tau` field is the pilot-era source-perturbation p95,
  not the paper's loss threshold; see `data/README.md`).
- README section on whether an automatic judge can replace the human panel,
  with the leaderboard of the judges we ran.
- This changelog and `CITATION.cff`.

### Changed

- Repository layout: measurement data now lives under `data/` (`analysis`,
  `runs`, `gallery`, `legacy`, `logs`, `imagelist.txt`), leaving code, notebooks
  and documentation at the top level. All references in the README, the
  reproduction guide and the notebooks were updated, and the notebooks were
  re-executed to confirm the new paths.
- `NOTICE.md`: the human panel data are released under CC BY 4.0, with a note
  that raters are identified only by opaque tokens.
- `data/legacy/` now also holds the pre-v3 routing benches and the pixel-level
  version of E6, both superseded by tables in `data/analysis/`.

## 2026-08-16

### Added

- `demo/`: four executed notebooks that run from the shipped tables with no GPU,
  no checkpoints and no dataset download. They cover the conformal certificate
  and how to certify your own codec, the qualitative strips and the heavy tail,
  the 132-byte error map with a real serialization round trip, and why naive
  per-tier calibration violates alpha on both codec families.

## 2026-08-14

### Added

- Initial contents: the experiment code in `harness/`, per-image measurement
  tables for thirteen codec configurations, the qualitative gallery, the
  reproduction guide with checkpoint hashes and environment freezes, and the
  end-to-end run logs.
