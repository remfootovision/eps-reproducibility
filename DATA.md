# Data availability statement

## Summary

The study is built on proprietary association-football match-tracking data owned
by **Footovision**. These raw data (player and ball positions, event streams)
**cannot be redistributed**. To support independent verification we release the
**derived per-shot model outputs** that are sufficient to reproduce every
player-evaluation result in the paper, in a **de-identified** form.

This follows standard practice in sports analytics, where raw provider data
(Opta, StatsBomb, Footovision, …) are licensed and papers release derived
quantities plus code rather than the source feed.

## What is released (in `data/`)

For each shot used in the player-evaluation study:

| Column | Meaning | Nature |
|--------|---------|--------|
| `anon_id` | release-local anonymous player id (`P0001`, `G0001`) | de-identified |
| `player` / `gk` | player name | **public information** |
| `eps` | EPS model output (post-shot scoring probability) | model output |
| `advancedXg` | **provider** pre-shot expected-goals value, used as supplied | provider field |
| `goal` | shot outcome (0/1) | public information |
| `eps_max`, `c1`, `c2`, `eps_knn`, `delta` | derived index inputs | computed |

And the aggregated per-player tables (`*_ratings.csv`, `tram.csv`) with bootstrap
95 % confidence intervals.

**On the pre-shot xG (`advancedXg`).** The pre-shot expected-goals value used as the
chance-quality baseline in the striker ratios is the *data provider's* own pre-shot xG
(Footovision `advancedXg`), taken as supplied; it is **not** a model trained in this work,
so there is no separate pre-shot specification to release. The paper's contribution is the
**post-shot** model, EPS, which *is* fully specified: its shape functions are in `model/`
(runnable via `model/predict_eps.py`), its features and hyperparameters are in the paper's
appendix, and its benchmark and calibration are reproducible via `reproduce_metrics.py`
(including the bin-wise reliability table in `data/calibration_table.csv`).

For the model benchmark (Table 1) we also release `test_predictions.csv`: for each
of the 5,109 held-out test shots, the outcome `goal` and the predicted probability
of every benchmarked model. It contains **no features and no identifiers** (rows are
shuffled), yet it reproduces AUC, ECE, Brier and the calibration figure, since those
depend only on `(probability, outcome)` pairs. This lets the discrimination and
calibration results be checked without access to the proprietary inputs.

## What is withheld

- **Raw tracking / positional data** (coordinates, frames, speeds, goalkeeper
  position) — i.e. the model's input features. None of these appear in any
  released file.
- Footovision's internal player, team and match identifiers.

## De-identification procedure

1. All provider-internal numeric ids are dropped and replaced by sequential,
   release-local anonymous ids. The mapping is not published.
2. No match identifiers are included, so individual games cannot be reconstructed.
3. Player **names are retained**: a player's identity and goal tally are public
   record, and keeping names is what lets a reviewer confirm the published tables.
   The proprietary asset is the *tracking data*, not the identity of the players,
   and the tracking data is not present in this release.

The exact, auditable procedure is the script [`build_release.py`](build_release.py).

## Licence

- **Code** (`*.py`, notebooks): MIT (see `LICENSE`).
- **Released data** (`data/*.csv`): provided solely for **non-commercial academic
  verification** of the accompanying paper. It is derived from proprietary
  Footovision data and must not be redistributed or used commercially.

## Access to more detail

Requests for additional detail needed for peer review (e.g. the trained model
object, or a de-identified feature-level sample for model re-estimation) can be
arranged with the authors under the terms of the data licence; see
[`model/README.md`](model/README.md).
