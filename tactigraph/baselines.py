"""Non-neural baselines B1 and B2 (owner: A).

Planned contents:

* B1: predict the training-set mean rating.
* B2: LightGBM on hand-crafted features (solution length, material, piece
  counts, legal and forcing moves, solution-move types), plus sums and maxima
  of the main-line node features from ``tactigraph.graphs``: a graph-summary
  baseline that sees the same inputs as the G1 model.

Both write predictions as a CSV with columns ``puzzle_id, y_pred``, one file
per run under ``results/preds/``, exactly like the neural models, so
``tactigraph.evaluate`` scores every method the same way.
"""
