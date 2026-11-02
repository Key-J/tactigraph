"""Non-neural baselines B1 and B2.

* **B1** predicts the mean rating of the training sample for every puzzle.
  Any useful model must beat it; its error by rating band shows how hard the
  extreme ratings are.
* **B2** (added in a later step) is LightGBM on per-puzzle features.

Both write predictions as a CSV with columns ``puzzle_id, y_pred``, one file
per run under ``results/preds/``, exactly like the neural models, so
``tactigraph.evaluate`` scores every method the same way.

Typical use::

    from tactigraph.data import TRAIN_SAMPLE, VAL_SAMPLE, load_puzzles, select_puzzles
    from tactigraph.baselines import predict_training_mean
    from tactigraph.evaluate import write_predictions

    puzzles = load_puzzles()
    train = select_puzzles(puzzles, "train", n=TRAIN_SAMPLE)
    val = select_puzzles(puzzles, "val", n=VAL_SAMPLE)
    preds = predict_training_mean(train, val)
    write_predictions(preds["puzzle_id"], preds["y_pred"], "results/preds/b1_seed0.csv")

``run.py --model b1`` does exactly this.
"""

import numpy as np
import pandas as pd


def predict_training_mean(train: pd.DataFrame, to_predict: pd.DataFrame) -> pd.DataFrame:
    """Baseline B1: predict the training sample's mean rating for every puzzle.

    Args:
        train: Training puzzles (column ``Rating``).
        to_predict: Puzzles to predict (column ``PuzzleId``).

    Returns:
        DataFrame with columns ``puzzle_id`` and ``y_pred``, one row per
        puzzle of ``to_predict``.
    """
    mean_rating = float(train["Rating"].to_numpy(dtype=float).mean())
    return pd.DataFrame(
        {"puzzle_id": to_predict["PuzzleId"].to_numpy(dtype=str), "y_pred": np.full(len(to_predict), mean_rating)}
    )
