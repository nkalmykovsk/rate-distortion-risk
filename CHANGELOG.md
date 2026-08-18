# Changelog

Notable changes to this repository. Dates are the days the work was done; the
paper itself is under review, so nothing here is tagged as a release yet.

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
  spend.
- `data/README.md`: a manifest of every table in `data/`, grouped by experiment,
  with column meanings and the canonical table for each number in the paper.
- `data/analysis/gates.json`: the pre-registered gate outcomes and the fitted
  threshold tau = 0.2876255, without which the 17.2% harm rate cannot be
  derived from the repository.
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
