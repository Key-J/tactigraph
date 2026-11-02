"""Metrics computed from prediction CSVs only.

Every model, baselines included, writes its predictions as a CSV with columns
``puzzle_id, y_pred``, one file per run (e.g. ``results/preds/g1_seed0.csv``).
This module defines that format (``write_predictions``, ``read_predictions``)
and scores the files against the true ratings, so all methods are scored by
the same code.

Typical use::

    from tactigraph.data import VAL_SAMPLE, load_puzzles, select_puzzles
    from tactigraph.evaluate import score_run, summarize_runs

    puzzles = load_puzzles()
    val = select_puzzles(puzzles, "val", n=VAL_SAMPLE)   # the 30k tuning subsample
    metrics, bands = score_run("results/preds/b1_seed0.csv", val)
    print(metrics["rmse"], bands)

``run.py --evaluate`` scores every file in ``results/preds/`` this way and
writes the tables under ``results/``.

Metrics: RMSE (primary), MAE, Spearman's rho, the mean error (bias), and the
RMSE by 400-point rating band. Runs of one model that differ only in their
seed (``g1_seed0``, ``g1_seed1``, ...) are summarized as mean and standard
deviation by ``summarize_runs``. ``label_noise_diagnostics`` gives the
label-uncertainty numbers reported next to the results.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PRED_COLUMNS = ["puzzle_id", "y_pred"]

# Rating bands for the error breakdown: 400-point bands, the last one open
# ("2400+"). The lowest band also takes the rare puzzles rated below 400
# (none survive the rating-deviation filter, whose minimum is 423).
BAND_EDGES = (800, 1200, 1600, 2000, 2400)
BAND_LABELS = ("400-800", "800-1200", "1200-1600", "1600-2000", "2000-2400", "2400+")


def write_predictions(puzzle_ids, y_pred, path) -> Path:
    """Write one run's predictions in the shared CSV format.

    Args:
        puzzle_ids: Lichess puzzle IDs, one per prediction.
        y_pred: Predicted ratings, aligned with ``puzzle_ids``.
        path: Output file, e.g. ``results/preds/g1_seed0.csv``; parent
            folders are created.

    Returns:
        The path written.

    Raises:
        ValueError: If the IDs repeat, the lengths differ, or a prediction is
            not a finite number.
    """
    frame = pd.DataFrame({"puzzle_id": np.asarray(puzzle_ids, dtype=str), "y_pred": np.asarray(y_pred, dtype=float)})
    _check_predictions(frame, path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.2f")
    return path


def read_predictions(path) -> pd.DataFrame:
    """Read one run's predictions and check the format.

    Args:
        path: A CSV written by ``write_predictions``.

    Returns:
        DataFrame with columns ``puzzle_id`` (str) and ``y_pred`` (float).

    Raises:
        ValueError: If columns are missing, IDs repeat or a prediction is not
            a finite number.
    """
    frame = pd.read_csv(path, dtype={"puzzle_id": str})
    missing = set(PRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    frame = frame[PRED_COLUMNS]
    _check_predictions(frame, path)
    return frame


def _check_predictions(frame: pd.DataFrame, where) -> None:
    """Raise if a predictions table has repeated IDs or non-finite values.

    Args:
        frame: Table with columns ``puzzle_id`` and ``y_pred``.
        where: File name or description for the error message.
    """
    if frame["puzzle_id"].duplicated().any():
        raise ValueError(f"{where}: {frame['puzzle_id'].duplicated().sum():,} repeated puzzle IDs")
    if not np.isfinite(frame["y_pred"].to_numpy(dtype=float)).all():
        raise ValueError(f"{where}: some predictions are NaN or infinite")


def compute_metrics(y_true, y_pred) -> dict:
    """Score predicted ratings against true ones.

    Args:
        y_true: True ratings.
        y_pred: Predicted ratings, aligned with ``y_true``.

    Returns:
        Dict with ``n``, ``rmse``, ``mae``, ``spearman`` (NaN when the
        predictions are constant, e.g. for B1), ``bias`` (mean of prediction
        minus truth; negative means the model rates puzzles too low),
        ``mean_pred`` and ``mean_true``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_pred - y_true
    constant = np.ptp(y_pred) == 0  # Spearman's rho is undefined for a constant prediction
    return {
        "n": len(y_true),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "spearman": float("nan") if constant else float(spearmanr(y_true, y_pred).statistic),
        "bias": float(error.mean()),
        "mean_pred": float(y_pred.mean()),
        "mean_true": float(y_true.mean()),
    }


def rating_band(ratings) -> pd.Categorical:
    """Assign each rating to its 400-point band (labels in ``BAND_LABELS``).

    Args:
        ratings: True ratings.

    Returns:
        Ordered categorical with one band label per rating.
    """
    codes = np.searchsorted(BAND_EDGES, np.asarray(ratings, dtype=float), side="right")
    return pd.Categorical.from_codes(codes, categories=list(BAND_LABELS), ordered=True)


def rmse_by_group(y_true, y_pred, groups) -> pd.DataFrame:
    """Break the error down by any grouping of the puzzles.

    Args:
        y_true: True ratings.
        y_pred: Predicted ratings, aligned with ``y_true``.
        groups: One group label per puzzle (a rating band, a solution length,
            a theme, ...).

    Returns:
        One row per group (empty groups of a categorical are kept, with
        ``n = 0``), with columns ``n``, ``rmse``, ``mae`` and ``bias``.
    """
    frame = pd.DataFrame({"group": groups, "error": np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)})
    by_group = frame.groupby("group", observed=False)["error"]
    return pd.DataFrame(
        {
            "n": by_group.size(),
            "rmse": by_group.apply(lambda e: np.sqrt(np.mean(e**2)) if len(e) else np.nan),
            "mae": by_group.apply(lambda e: np.mean(np.abs(e)) if len(e) else np.nan),
            "bias": by_group.mean(),
        }
    )


def rmse_by_band(y_true, y_pred) -> pd.DataFrame:
    """RMSE, MAE and bias by 400-point rating band of the true rating.

    Args:
        y_true: True ratings.
        y_pred: Predicted ratings, aligned with ``y_true``.

    Returns:
        One row per band in ``BAND_LABELS`` order, as in ``rmse_by_group``.
    """
    return rmse_by_group(y_true, y_pred, rating_band(y_true))


def align_predictions(predictions: pd.DataFrame, puzzles: pd.DataFrame) -> tuple:
    """Match predictions to the true ratings of an evaluation set.

    A run's file may hold predictions for several evaluation sets; rows for
    puzzles outside ``puzzles`` are ignored. Every puzzle of ``puzzles`` must
    have a prediction, so a model cannot be scored on a convenient subset.

    Args:
        predictions: Table from ``read_predictions``.
        puzzles: The evaluation set, with columns ``PuzzleId`` and ``Rating``
            (e.g. ``select_puzzles(table, "val", n=VAL_SAMPLE)``).

    Returns:
        ``(y_true, y_pred)``: float arrays in the order of ``puzzles``.

    Raises:
        ValueError: If any puzzle of the evaluation set has no prediction.
    """
    ids = puzzles["PuzzleId"].to_numpy(dtype=str)
    y_pred = predictions.set_index("puzzle_id")["y_pred"].reindex(ids).to_numpy(dtype=float)
    missing = np.isnan(y_pred)
    if missing.any():
        raise ValueError(f"{missing.sum():,} of {len(ids):,} puzzles have no prediction (e.g. {ids[missing][0]})")
    return puzzles["Rating"].to_numpy(dtype=float), y_pred


def score_run(path, puzzles: pd.DataFrame) -> tuple:
    """Score one prediction file on one evaluation set.

    Args:
        path: Prediction CSV of one run.
        puzzles: The evaluation set (columns ``PuzzleId`` and ``Rating``).

    Returns:
        ``(metrics, bands)``: the dict from ``compute_metrics`` and the table
        from ``rmse_by_band``.
    """
    y_true, y_pred = align_predictions(read_predictions(path), puzzles)
    return compute_metrics(y_true, y_pred), rmse_by_band(y_true, y_pred)


def run_family(run_name: str) -> str:
    """Strip the seed from a run name: ``"g1_seed2"`` -> ``"g1"``.

    Args:
        run_name: A run name as written by ``run.py`` (the CSV's file stem).

    Returns:
        The name shared by all seeds of the same model.
    """
    return re.sub(r"_seed\d+$", "", run_name)


def summarize_runs(metrics: pd.DataFrame) -> pd.DataFrame:
    """Average the metrics of each model over its seeds.

    Args:
        metrics: One row per run, indexed by run name, with the columns of
            ``compute_metrics``.

    Returns:
        One row per model (run name without the seed) with ``seeds`` (how
        many runs) and the mean and standard deviation of ``rmse``, ``mae``,
        ``spearman`` and ``bias`` (columns such as ``rmse_mean``,
        ``rmse_sd``; the s.d. is NaN for a single run).
    """
    columns = ["rmse", "mae", "spearman", "bias"]
    grouped = metrics[columns].groupby(metrics.index.map(run_family))
    summary = grouped.agg(["mean", "std"])
    summary.columns = [f"{metric}_{'sd' if stat == 'std' else stat}" for metric, stat in summary.columns]
    summary.insert(0, "seeds", grouped.size())
    return summary


def label_noise_diagnostics(puzzles: pd.DataFrame, max_rd: float = 80) -> dict:
    """Measure how noisy the rating labels are, independently of any model.

    No model can be expected to beat the noise in its own labels, so these
    numbers are reported next to the results.

    Args:
        puzzles: Puzzles from ``load_puzzles`` (all of them, or one split),
            with columns ``Rating``, ``RatingDeviation``, ``rating_2025`` and
            ``rd_2025``.
        max_rd: Rating-deviation limit that defines a settled rating.

    Returns:
        Dict with ``rms_rd`` (root-mean-square rating deviation of the puzzles
        with RD at most ``max_rd``), ``n_settled_both`` (puzzles settled in
        both snapshots) and ``rms_change`` (root-mean-square rating change
        between the 2025 and 2026 snapshots among those).
    """
    rd = puzzles["RatingDeviation"].to_numpy(dtype=float)
    kept = rd <= max_rd
    rd_2025 = puzzles["rd_2025"].to_numpy(dtype=float, na_value=np.nan)
    both = kept & (rd_2025 <= max_rd)  # NaN (new puzzles) compares False
    change = puzzles["Rating"].to_numpy(dtype=float)[both] - puzzles["rating_2025"].to_numpy(
        dtype=float, na_value=np.nan
    )[both]
    return {
        "rms_rd": float(np.sqrt(np.mean(rd[kept] ** 2))),
        "n_settled_both": int(both.sum()),
        "rms_change": float(np.sqrt(np.mean(change**2))),
    }
