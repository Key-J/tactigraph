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
  and do the Maia-2-based models keep their advantage on new puzzles);
- the analyses pre-registered on 2026-12-04 (PROGRESS, tag ``prereg``), before
  any test score existed: ``average_metrics`` (equal-weight averages of two
  runs and the correlation of their errors), ``pair_gaps_by_stratum`` (pair
  gaps within strata of solution length and mate-or-not, ``puzzle_strata``)
  and ``offset_adjusted_rmse`` (a diagnostic that removes each run's
  validation offset).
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
    from Lichess games, which Maia-2 may have trained on, and the new puzzles'
    games are probably, but not verifiably, newer than Maia-2's training data
    (Lichess game IDs carry no date). An advantage that holds on the new
    puzzles, within strata of solution length and mate-or-not
    (``pair_gaps_by_stratum``), is evidence, not proof, that it does not come
    from memorized games.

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


# ---------------------------------------------------------------------------
# Pre-registered analyses of 2026-12-04 (PROGRESS, tag `prereg`)
# ---------------------------------------------------------------------------

def average_metrics(path_a, path_b, puzzles: pd.DataFrame) -> dict:
    """Score the equal-weight average of two runs' predictions, and how alike their errors are.

    Averaging a graph model with B3 asks whether the two make different
    mistakes: if their errors were the same, the average would be no better
    than either model.

    Args:
        path_a, path_b: Prediction CSVs of the two runs.
        puzzles: The evaluation set (columns ``PuzzleId`` and ``Rating``).

    Returns:
        The ``compute_metrics`` dict of the averaged prediction, plus
        ``error_correlation``: the Pearson correlation of the two runs'
        per-puzzle errors (prediction minus rating).
    """
    from tactigraph.evaluate import align_predictions, compute_metrics, read_predictions

    y_true, a = align_predictions(read_predictions(path_a), puzzles)
    _, b = align_predictions(read_predictions(path_b), puzzles)
    metrics = compute_metrics(y_true, (a + b) / 2)
    metrics["error_correlation"] = float(np.corrcoef(a - y_true, b - y_true)[0, 1])
    return metrics


def offset_adjusted_rmse(rmse: float, bias: float, bias_val: float) -> float:
    """RMSE after removing a run's validation offset from its predictions.

    Each model predicts with a constant offset (its mean error, or bias) that
    it already shows on validation. Subtracting that validation offset from
    every prediction turns the test bias ``b`` into ``b - b_val`` and leaves
    the spread of the errors unchanged, so the RMSE becomes
    ``sqrt(rmse² - b² + (b - b_val)²)``. Used, on both test sets, only as a
    labelled diagnostic for the pair gaps (it matters most on the new
    puzzles, whose labels moved): raw RMSE stays the reported metric.

    Args:
        rmse: The run's RMSE on a test set.
        bias: Its bias on that test set.
        bias_val: Its bias on the validation subsample.

    Returns:
        The offset-adjusted RMSE.
    """
    return float(np.sqrt(max(rmse**2 - bias**2 + (bias - bias_val) ** 2, 0.0)))


def puzzle_strata(puzzles: pd.DataFrame) -> pd.DataFrame:
    """Solution length and mate-or-not of each puzzle: the strata of the pre-registered gap check.

    Args:
        puzzles: Puzzle table rows (columns ``Moves`` and ``Themes``).

    Returns:
        One row per puzzle (same order) with ``plies`` (``"1"``, ``"3"``,
        ``"5"`` or ``"7+"``: solver and opponent moves after the setup move)
        and ``mate`` (``"mate"`` or ``"no mate"``: whether the Lichess themes
        include ``mate``).
    """
    plies = np.array([len(moves.split()) - 1 for moves in puzzles["Moves"]])
    bucket = np.where(plies <= 1, "1", np.where(plies <= 3, "3", np.where(plies <= 5, "5", "7+")))
    mate = ["mate" if "mate" in list(themes) else "no mate" for themes in puzzles["Themes"]]
    return pd.DataFrame({"plies": bucket, "mate": mate})


def pair_gaps_by_stratum(paths, puzzles: pd.DataFrame, pairs, min_count: int = 1000) -> pd.DataFrame:
    """RMSE gaps between pairs of models, overall and within strata of solution length and mate-or-not.

    The new puzzles differ from the older ones in their mix (more one-move
    puzzles and more mates). Comparing two models within strata controls for
    that mix in part. The strata are solution length (``1``, ``3``, ``5``,
    ``7+`` plies), mate or not, and their crossed cells (e.g. 3 plies and a
    mate), each kept only with at least ``min_count`` puzzles. A change in a
    gap that appears in every stratum is less likely to come from the change
    of mix than one seen only in the aggregate; it does not rule out other
    differences between the test sets.

    Args:
        paths: Prediction CSVs, one per run (runs of one model differ only in
            the seed).
        puzzles: The evaluation set (columns ``PuzzleId``, ``Rating``,
            ``Moves``, ``Themes``).
        pairs: ``(model_a, model_b)`` tuples; the gap is ``a - b``.
        min_count: Strata with fewer puzzles are left out (``"all"`` is
            always kept).

    Returns:
        One row per pair and stratum: ``stratum`` (``"all"``, ``"plies=3"``,
        ``"mate=mate"`` or ``"plies=3&mate=mate"``), ``n``, ``model_a``,
        ``model_b``, ``seeds_a``, ``seeds_b``, ``rmse_a`` and ``rmse_b`` (the
        mean of each model's per-seed RMSEs), ``gap`` (``rmse_a - rmse_b``),
        each model's best and worst seed (``rmse_a_min``, ``rmse_a_max``,
        ``rmse_b_min``, ``rmse_b_max``), and ``a_better_every_seed`` /
        ``b_better_every_seed``: the pre-registered claim rule (every seed of
        one model has a lower RMSE than every seed of the other).
    """
    from tactigraph.evaluate import align_predictions, read_predictions, run_family

    errors = {}
    for path in sorted(Path(p) for p in paths):
        y_true, y_pred = align_predictions(read_predictions(path), puzzles)
        errors.setdefault(run_family(path.stem), []).append(y_pred - y_true)
    strata = puzzle_strata(puzzles)
    strata["plies_mate"] = "plies=" + strata["plies"] + "&mate=" + strata["mate"]
    groups = [("all", np.arange(len(puzzles)))]
    for column in ("plies", "mate", "plies_mate"):
        for label, index in sorted(strata.groupby(column).indices.items()):
            if len(index) >= min_count:
                groups.append((label if column == "plies_mate" else f"{column}={label}", index))
    rows = []
    for name, index in groups:
        per_seed = {family: [float(np.sqrt(np.mean(e[index] ** 2))) for e in runs] for family, runs in errors.items()}
        for a, b in pairs:
            if a in per_seed and b in per_seed:
                ra, rb = per_seed[a], per_seed[b]
                rows.append({
                    "stratum": name, "n": len(index), "model_a": a, "model_b": b,
                    "seeds_a": len(ra), "seeds_b": len(rb),
                    "rmse_a": float(np.mean(ra)), "rmse_b": float(np.mean(rb)),
                    "gap": float(np.mean(ra) - np.mean(rb)),
                    "rmse_a_min": min(ra), "rmse_a_max": max(ra), "rmse_b_min": min(rb), "rmse_b_max": max(rb),
                    "a_better_every_seed": max(ra) < min(rb), "b_better_every_seed": max(rb) < min(ra),
                })
    return pd.DataFrame(rows)
