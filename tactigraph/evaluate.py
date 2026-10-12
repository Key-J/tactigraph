"""Metrics computed from prediction CSVs only (owner: A).

Every model, baselines included, writes its predictions as a CSV with columns
``puzzle_id, y_pred``, one file per run (e.g. ``results/preds/g1_seed0.csv``).
This module reads only those files plus the true ratings, so all methods are
scored identically.

Planned contents:

* RMSE (primary), MAE, Spearman rho, and RMSE by 400-point rating band, for
  the primary (new-puzzle) test set and the in-distribution test set.
* Mean +/- s.d. over three seeds.
* Label-uncertainty diagnostics: RMS(RD), and the RMS rating change between
  snapshots for puzzles settled in both.
* Error breakdowns by rating band, theme and solution length.

Metric tables and figures go under ``results/``.
"""
