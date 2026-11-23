"""Helpers for the held-out test sets (``run.py --predict-test`` and ``--evaluate-test``).

The two test sets are scored once, at the very end, after every choice is
frozen: the in-distribution test (older puzzles, split like training and
validation) and the new-puzzle test (puzzles that appeared after the
September 2025 snapshot). ``run.py`` predicts them from saved checkpoints
with the same code that made the validation predictions; this module holds
the parts that do not need ``run.py``:

- ``file_fingerprint``: a SHA-256 of each checkpoint, recorded with the test
  predictions so it is clear which weights made them;
- ``prediction_gap``: how far two prediction tables of the same puzzles are
  apart (the check that the test step reproduces the validation predictions);
- ``remove_test_graph_cache``: deletes a test split's graph cache after use
  (the full G2 caches of both test sets would not fit on disk at once), and
  refuses to touch any other cache;
- ``shift_table`` and ``pair_gaps``: the two analyses the report needs beyond
  the usual metrics (does each model follow the new puzzles' lower ratings,
  and do the Maia-2-based models keep their advantage on new puzzles).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

TEST_SPLITS = ("test_indist", "test_new")


def file_fingerprint(path) -> str:
    """Return the SHA-256 of a file, as hex.

    Args:
        path: The file, e.g. ``checkpoints/g1-aggrmax-ema_seed0/best.pt``.

    Returns:
        The 64-character hex digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prediction_gap(new: pd.DataFrame, saved: pd.DataFrame) -> float:
    """Largest absolute difference between two runs' predictions of the same puzzles.

    Args:
        new: Columns ``puzzle_id`` and ``y_pred``.
        saved: The same columns, e.g. from ``tactigraph.evaluate.read_predictions``.

    Returns:
        ``max |new - saved|`` over the puzzles.

    Raises:
        ValueError: If the two tables do not cover exactly the same puzzles.
    """
    a = new.set_index(new["puzzle_id"].astype(str))["y_pred"].astype(float)
    b = saved.set_index(saved["puzzle_id"].astype(str))["y_pred"].astype(float)
    if len(a) != len(b) or set(a.index) != set(b.index):
        raise ValueError(f"the predictions cover different puzzles ({len(a):,} vs {len(b):,} rows)")
    return float(np.abs(a.to_numpy() - b.loc[a.index].to_numpy()).max())


def remove_test_graph_cache(path: Path, split: str) -> list:
    """Delete one test split's graph cache: the single file, or its parts and manifest.

    Only caches of the test splits can be removed; the training and
    validation caches are reused by every run and are never deleted here.

    Args:
        path: The cache path from ``tactigraph.graphs.graph_cache_path`` (the
            single-file name; parts are named ``<stem>.part<k>.pt``).
        split: The split the cache belongs to; must be one of ``TEST_SPLITS``.

    Returns:
        The paths that were deleted.

    Raises:
        ValueError: If ``split`` is not a test split, or ``path`` is not a
            cache of that split.
    """
    path = Path(path)
    if split not in TEST_SPLITS or f"_{split}_" not in path.name:
        raise ValueError(f"refusing to delete {path}: only caches of {TEST_SPLITS} are removed")
    removed = []
    candidates = [path, path.with_suffix(".parts.json"), *path.parent.glob(f"{path.stem}.part*.pt")]
    candidates += list(path.parent.glob(f"{path.stem}.part*.unfinished"))
    for candidate in candidates:
        if candidate.exists():
            candidate.unlink()
            removed.append(candidate)
    return removed


def shift_table(metrics: pd.DataFrame, families: list) -> pd.DataFrame:
    """How far each model's average prediction moves between evaluation sets, against the labels.

    New puzzles are rated about 100 points lower on average than older ones,
    mostly because the puzzle mix changed. A model that reads difficulty from
    the content should follow part of that move; a model that only learned the
    training average would not. Comparing averages is unaffected by a model's
    constant offset (its bias), which cancels in the difference.

    Args:
        metrics: One row per run and evaluation set, with columns ``run``,
            ``split``, ``mean_pred`` and ``mean_true`` (rows of
            ``compute_metrics``); runs of one model share the name before
            ``_seed``.
        families: The models to report, e.g. ``["g2-aggrmax-ema", "b3-ema"]``.

    Returns:
        One row per model with the average prediction on each set
        (``pred_<split>``, averaged over seeds), the label averages
        (``true_<split>``), and ``shift_pred``, ``shift_true`` (test_new minus
        test_indist) and ``followed`` (their ratio: 1 means the model moves
        exactly as the labels do).
    """
    frame = metrics.assign(model=metrics["run"].str.replace(r"_seed\d+$", "", regex=True))
    frame = frame[frame["model"].isin(families)]
    means = frame.groupby(["model", "split"])[["mean_pred", "mean_true"]].mean().unstack("split")
    table = pd.DataFrame(index=pd.Index(families, name="model"))
    for split in means.columns.get_level_values(1).unique():
        table[f"pred_{split}"] = means[("mean_pred", split)]
        table[f"true_{split}"] = means[("mean_true", split)]
    table["shift_pred"] = table["pred_test_new"] - table["pred_test_indist"]
    table["shift_true"] = table["true_test_new"] - table["true_test_indist"]
    table["followed"] = table["shift_pred"] / table["shift_true"]
    return table


def pair_gaps(summary: pd.DataFrame, pairs: list) -> pd.DataFrame:
    """RMSE differences between pairs of models on each evaluation set.

    Used for the check that the Maia-2-based models' advantage is not an
    artefact of Maia-2 having seen the source games: Lichess makes puzzles
    from Lichess games, which Maia-2 may have trained on, but the new puzzles
    come from games that are most likely newer than Maia-2's training data.
    If an advantage holds on the new puzzles, it is not from memorized games.

    Args:
        summary: Columns ``model``, ``split`` and ``rmse_mean`` (one row per
            model and evaluation set).
        pairs: ``(model_a, model_b)`` tuples; the gap is ``a - b`` (negative:
            ``a`` is better).

    Returns:
        One row per pair, with one ``gap_<split>`` column per evaluation set.
    """
    rmse = summary.pivot(index="model", columns="split", values="rmse_mean")
    rows = []
    for a, b in pairs:
        row = {"model_a": a, "model_b": b}
        for split in rmse.columns:
            row[f"gap_{split}"] = rmse.loc[a, split] - rmse.loc[b, split]
        rows.append(row)
    return pd.DataFrame(rows)
