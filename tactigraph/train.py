"""Training loop shared by every neural model (owner: C).

The loop takes ANY ``torch.nn.Module`` plus DataLoaders, so the GNN and the
GlickFormer baseline train with the same optimizer, early stopping and seeds.
That is what makes the "equally tuned" comparison true.

Planned contents:

* Seeding, and ``device = "cuda" if torch.cuda.is_available() else "cpu"``.
* MSE loss on standardized ratings (training mean and s.d.), early stopping on
  validation RMSE.
* Checkpoints under ``checkpoints/`` (gitignored); load them with
  ``torch.load(path, map_location="cpu")``.
* Predictions written as a CSV with columns ``puzzle_id, y_pred``, one file per
  run (e.g. ``results/preds/g1_seed0.csv``), which is all that
  ``tactigraph.evaluate`` reads.
"""
