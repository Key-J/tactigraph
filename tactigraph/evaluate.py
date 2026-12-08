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
writes the tables under ``results/``. Prediction files are not committed, so
each machine holds only its own runs; ``keep_unscored_rows`` and
``keep_unscored_columns`` merge a machine's scores into the shared tables
instead of rewriting them.

Metrics: RMSE (primary), MAE, Spearman's rho, the mean error (bias), and the
RMSE by 400-point rating band. Runs of one model that differ only in their
seed (``g1_seed0``, ``g1_seed1``, ...) are summarized as mean and standard
deviation by ``summarize_runs``; ``score_ensembles`` also scores each such
model's seed ensemble (its runs' predictions averaged per puzzle), reported
as a separate row. ``label_noise_diagnostics`` measures how noisy the
rating labels themselves are (the rating deviation, the rating change between
the two snapshots, and the rating difference between identical puzzles);
``run.py --data`` writes these numbers to ``results/data_label_noise.csv``.

Error analysis (``run.py --analyze``): ``breakdown_table`` compares the
models' RMSE across groups of puzzles (rating band, solution length, the
solver's color, Lichess themes), averaging each model's seeds, and
``plot_band_rmse`` and ``plot_predicted_vs_true`` draw the figures. The
paper-size "report" figures (see ``REPORT_WIDTH``) are drawn at their printed
size as PDFs: ``plot_results_overview`` (learning curve and RMSE by rating
band) and ``plot_model_comparison`` (two models' RMSE by theme and their
per-puzzle errors).
"""

import os
import re
from pathlib import Path

import chess
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator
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
        The path written. The file is written under a temporary name and then
        renamed, so an interrupted write never leaves a short file behind.

    Raises:
        ValueError: If the IDs repeat, the lengths differ, or a prediction is
            not a finite number.
    """
    frame = pd.DataFrame({"puzzle_id": np.asarray(puzzle_ids, dtype=str), "y_pred": np.asarray(y_pred, dtype=float)})
    _check_predictions(frame, path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".unfinished")
    frame.to_csv(unfinished, index=False, float_format="%.2f")
    os.replace(unfinished, path)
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


def ensemble_predictions(paths) -> pd.DataFrame:
    """Average several runs' predictions per puzzle (a seed ensemble).

    Args:
        paths: Prediction CSVs of the runs to average (at least one).

    Returns:
        Table with columns ``puzzle_id`` and ``y_pred`` (the mean over the
        runs), in the order of the first file.

    Raises:
        ValueError: If the files do not predict exactly the same puzzles.
    """
    frames = [read_predictions(path).set_index("puzzle_id")["y_pred"] for path in paths]
    if not frames:
        raise ValueError("no prediction files to average")
    for path, frame in zip(paths[1:], frames[1:]):
        if set(frame.index) != set(frames[0].index):
            raise ValueError(f"{path} does not predict the same puzzles as {paths[0]}")
    mean = pd.concat([frame.reindex(frames[0].index) for frame in frames], axis=1).mean(axis=1)
    return pd.DataFrame({"puzzle_id": mean.index, "y_pred": mean.to_numpy()})


def score_ensembles(paths, puzzles: pd.DataFrame) -> pd.DataFrame:
    """Score the seed ensemble of every model that has at least two seeds.

    Ensembling is reported next to the per-seed mean, never instead of it: the
    ensemble uses several trained models, so it is a different (larger)
    predictor.

    Args:
        paths: Prediction CSVs, one per run (e.g. every file in
            ``results/preds/``).
        puzzles: The evaluation set (columns ``PuzzleId`` and ``Rating``).

    Returns:
        One row per model (run name without the seed) with ``seeds`` and the
        ensemble's ``compute_metrics`` columns; empty if no model has two seeds.
    """
    families = {}
    for path in sorted(Path(p) for p in paths):
        families.setdefault(run_family(path.stem), []).append(path)
    rows = {}
    for family, members in families.items():
        if len(members) >= 2:
            y_true, y_pred = align_predictions(ensemble_predictions(members), puzzles)
            rows[family] = {"seeds": len(members), **compute_metrics(y_true, y_pred)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")


# Prediction files are not committed, so each machine holds only its own runs,
# while the result tables in results/ are shared through git. The three helpers
# below let a rescore update the tables in place: what can be scored here is
# replaced, everything else recorded is kept. (To drop a run from the tables,
# delete its rows, or delete the tables and rescore where every file exists.)


def keep_unscored_rows(recorded, scored: pd.DataFrame, key: str) -> pd.DataFrame:
    """Merge freshly scored rows into a recorded per-run (or per-model) table.

    Rows of runs scored here replace their recorded rows; recorded rows of
    runs whose prediction files are on another machine are kept.

    Args:
        recorded: The table as committed, with ``key`` as a column, or
            ``None`` if there is none yet.
        scored: The rows scored on this machine, with ``key`` as a column.
        key: The column naming the run or model (``"run"`` or ``"model"``).

    Returns:
        The merged table, sorted by ``key``. The sort is stable, so the band
        rows of one run keep their order.
    """
    if recorded is not None and not recorded.empty:
        kept = recorded[~recorded[key].isin(scored[key])]
        scored = pd.concat([kept, scored], ignore_index=True) if not scored.empty else kept
    return scored.sort_values(key, kind="stable").reset_index(drop=True)


def keep_unscored_columns(recorded, scored: pd.DataFrame) -> pd.DataFrame:
    """Merge a fresh ``breakdown_table`` into the recorded one.

    The wide counterpart of ``keep_unscored_rows``: the ``rmse_<model>`` and
    ``bias_<model>`` columns of models analyzed here replace their recorded
    columns; the recorded columns of every other model are kept, matched by
    group.

    Args:
        recorded: The table as committed, indexed by group, or ``None``.
        scored: ``breakdown_table`` of the prediction files on this machine.

    Returns:
        ``scored``'s groups and ``n``, then ``rmse_<model>`` and
        ``bias_<model>`` for every model, models in alphabetical order.
    """
    merged = scored.copy()
    if recorded is not None:
        here = {column.split("_", 1)[1] for column in scored.columns if column != "n"}
        # Match groups by their text: read back from CSV, solution lengths are integers.
        by_group = recorded.set_axis(recorded.index.astype(str))
        groups = scored.index.astype(str)
        for column in recorded.columns:
            if column != "n" and column.split("_", 1)[1] not in here:
                merged[column] = by_group[column].reindex(groups).to_numpy()
    models = sorted({column.split("_", 1)[1] for column in merged.columns if column != "n"})
    return merged[["n"] + [f"{stat}_{model}" for model in models for stat in ("rmse", "bias")]]


def incomplete_models(local_runs, recorded_runs) -> dict:
    """Models with only some of their seeds' prediction files on this machine.

    Their seed ensembles and error breakdowns can't be recomputed here, so
    the recorded ones are kept. (The team runs all seeds of a model on one
    machine, so this should stay empty.)

    Args:
        local_runs: Run names with a prediction file here (``g1_seed0``, ...).
        recorded_runs: Run names already in the recorded tables.

    Returns:
        ``{model: (seeds here, seeds in all)}`` for each such model.
    """
    here = pd.Series([run_family(run) for run in local_runs]).value_counts()
    every = pd.Series([run_family(run) for run in set(local_runs) | set(recorded_runs)]).value_counts()
    return {model: (int(here[model]), int(every[model])) for model in here.index if every[model] > here[model]}


def label_noise_diagnostics(puzzles: pd.DataFrame, max_rd: float = 80) -> dict:
    """Measure how noisy the rating labels are, independently of any model.

    No model can be expected to beat the noise in its own labels, so these
    numbers are reported next to the results (``run.py --data`` writes them
    to ``results/data_label_noise.csv``).

    The duplicate-pair estimate compares puzzles that are the same to a
    solver. The ``group`` column of ``load_puzzles`` joins puzzles that share
    a game or a ``tactigraph.data.duplicate_key`` (the position after the
    setup move and the solution, seen from the solver's side). In this
    snapshot every puzzle comes from its own game, so a group of two or more
    puzzles is a set of such duplicates. Only sets with exactly two kept
    puzzles count: each puzzle is then in at most one pair, so no rating is
    counted twice, whereas taking every pair of a larger set (k puzzles give
    k(k-1)/2 pairs) would let the few largest sets dominate. If both ratings
    of a pair carry independent errors of the same size, their difference
    has twice the variance of one error, so the noise in one rating is the
    RMS difference divided by sqrt(2).

    Args:
        puzzles: Puzzles from ``load_puzzles`` (all of them, or one split),
            with columns ``Rating``, ``RatingDeviation``, ``rating_2025``,
            ``rd_2025`` and ``group``.
        max_rd: Rating-deviation limit that defines a settled rating; the
            puzzles at or below it are the kept ones.

    Returns:
        Dict with ``rms_rd`` (root-mean-square rating deviation of the puzzles
        with RD at most ``max_rd``), ``n_settled_both`` (puzzles settled in
        both snapshots), ``rms_change`` (root-mean-square rating change
        between the 2025 and 2026 snapshots among those),
        ``n_duplicate_pairs`` (duplicate sets with exactly two kept puzzles),
        ``rms_pair_difference`` (root-mean-square difference between the two
        2026 ratings of those pairs; NaN when there is no pair) and
        ``noise_per_rating`` (``rms_pair_difference / sqrt(2)``).
    """
    rd = puzzles["RatingDeviation"].to_numpy(dtype=float)
    kept = rd <= max_rd
    rd_2025 = puzzles["rd_2025"].to_numpy(dtype=float, na_value=np.nan)
    both = kept & (rd_2025 <= max_rd)  # NaN (new puzzles) compares False
    change = puzzles["Rating"].to_numpy(dtype=float)[both] - puzzles["rating_2025"].to_numpy(
        dtype=float, na_value=np.nan
    )[both]

    # Duplicate pairs: sort the kept puzzles by group, then take the groups
    # with exactly two kept members (their two rows are adjacent).
    kept_groups = puzzles["group"].to_numpy()[kept]
    kept_ratings = puzzles["Rating"].to_numpy(dtype=float)[kept]
    order = np.argsort(kept_groups, kind="stable")
    _, first, size = np.unique(kept_groups[order], return_index=True, return_counts=True)
    pair_start = first[size == 2]  # positions in the sorted order
    difference = kept_ratings[order[pair_start]] - kept_ratings[order[pair_start + 1]]
    rms_pair_difference = float(np.sqrt(np.mean(difference**2))) if len(difference) else float("nan")
    return {
        "rms_rd": float(np.sqrt(np.mean(rd[kept] ** 2))),
        "n_settled_both": int(both.sum()),
        "rms_change": float(np.sqrt(np.mean(change**2))),
        "n_duplicate_pairs": int(len(difference)),
        "rms_pair_difference": rms_pair_difference,
        "noise_per_rating": float(rms_pair_difference / np.sqrt(2)),
    }


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------

# Figure styling: chart surface (white, to blend into a printed page), text
# inks, and the validated categorical palette (fixed order, so a model keeps
# its color in every figure).
_SURFACE, _INK, _MUTED, _GRID = "#ffffff", "#0b0b0b", "#52514e", "#e1e0d9"
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def puzzle_groups(puzzles: pd.DataFrame) -> pd.DataFrame:
    """Describe each puzzle by the groupings used in the error analysis.

    Args:
        puzzles: Puzzle table rows (columns ``FEN``, ``Moves``, ``Rating``,
            ``Themes``).

    Returns:
        One row per puzzle (same order) with columns ``band`` (400-point
        rating band), ``solution_plies`` (as text, 9 or more grouped as
        ``"9+"``), ``solver`` (``"White"`` or ``"Black"``: the side that does
        NOT make the setup move) and ``themes`` (list of Lichess themes).
    """
    plies = np.array([len(moves.split()) - 1 for moves in puzzles["Moves"]])
    setup_by_white = np.array([chess.Board(fen).turn == chess.WHITE for fen in puzzles["FEN"]])
    return pd.DataFrame(
        {
            "band": rating_band(puzzles["Rating"].to_numpy(dtype=float)),
            "solution_plies": [str(n) if n < 9 else "9+" for n in plies],
            "solver": np.where(setup_by_white, "Black", "White"),
            "themes": [list(themes) for themes in puzzles["Themes"]],
        }
    )


def breakdown_table(puzzles: pd.DataFrame, prediction_paths, by: str, min_count: int = 1) -> pd.DataFrame:
    """Compare the models' errors across groups of puzzles.

    For every model (runs that differ only in their seed are averaged), the
    RMSE and bias within each group. A puzzle can belong to several groups
    when ``by == "themes"``.

    Args:
        puzzles: The evaluation set (columns ``PuzzleId``, ``Rating``,
            ``FEN``, ``Moves``, ``Themes``).
        prediction_paths: Prediction CSVs, one per run (e.g. all of
            ``results/preds/``).
        by: A column of ``puzzle_groups``: ``"band"``, ``"solution_plies"``,
            ``"solver"`` or ``"themes"``.
        min_count: Leave out groups with fewer puzzles than this.

    Returns:
        One row per group with ``n``, then ``rmse_<model>`` and
        ``bias_<model>`` for each model, sorted by group (themes: by ``n``,
        largest first).
    """
    groups = puzzle_groups(puzzles)
    if by == "themes":
        exploded = groups[["themes"]].reset_index(names="row").explode("themes").dropna()
        rows, labels = exploded["row"].to_numpy(dtype=int), exploded["themes"].to_numpy()
    else:  # .values keeps the rating bands' categorical order
        rows, labels = np.arange(len(puzzles)), groups[by].values
    per_run = {}
    for path in sorted(Path(p) for p in prediction_paths):
        y_true, y_pred = align_predictions(read_predictions(path), puzzles)
        per_run[path.stem] = rmse_by_group(y_true[rows], y_pred[rows], labels)
    table = pd.DataFrame({"n": next(iter(per_run.values()))["n"]})
    for family in sorted({run_family(run) for run in per_run}):
        runs = [table_ for run, table_ in per_run.items() if run_family(run) == family]
        table[f"rmse_{family}"] = pd.concat([t["rmse"] for t in runs], axis=1).mean(axis=1)
        table[f"bias_{family}"] = pd.concat([t["bias"] for t in runs], axis=1).mean(axis=1)
    table = table[table["n"] >= min_count]
    return table.sort_values("n", ascending=False) if by == "themes" else table


def _style(ax) -> None:
    """Recessive axes and grid in the project's figure style."""
    ax.set_facecolor(_SURFACE)
    ax.grid(axis="y", color=_GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=_MUTED, length=0)


def plot_band_rmse(band_table: pd.DataFrame, models: list, path=None, labels=None):
    """Grouped bars: each model's RMSE in each 400-point rating band.

    Args:
        band_table: ``breakdown_table(..., by="band")``.
        models: Model names to draw, in legend order (at most 4, e.g.
            ``["b2", "g1-aggrmax-ema"]``); the i-th model gets the i-th color.
        path: Where to save the PNG; ``None`` does not save.
        labels: Optional ``model -> legend label`` (e.g.
            ``{"g1-aggrmax-ema": "G1"}``); unlisted models show their name in
            capitals.

    Returns:
        The matplotlib ``Figure``.
    """
    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor=_SURFACE, layout="constrained")
    width = 0.8 / len(models)
    x = np.arange(len(band_table))
    for i, (model, color) in enumerate(zip(models, SERIES_COLORS)):
        ax.bar(x + (i - (len(models) - 1) / 2) * width, band_table[f"rmse_{model}"], width * 0.92,
               color=color, label=(labels or {}).get(model, model.upper()))
    ax.set_xticks(x, [f"{band}\n{n:,} puzzles" for band, n in zip(band_table.index, band_table["n"])])
    ax.set_ylabel("RMSE (rating points)", color=_MUTED)
    ax.set_title("Validation RMSE by rating band", loc="left", color=_INK, fontsize=11)
    _style(ax)
    ax.legend(frameon=False, labelcolor=_MUTED, ncol=len(models))
    if path is not None:
        fig.savefig(path, dpi=200, facecolor=_SURFACE)
    return fig


def plot_predicted_vs_true(puzzles: pd.DataFrame, prediction_paths: dict, path=None):
    """Density of predicted against true ratings, one panel per model.

    Args:
        puzzles: The evaluation set (``PuzzleId``, ``Rating``).
        prediction_paths: Model name -> one prediction CSV (e.g. seed 0).
        path: Where to save the PNG; ``None`` does not save.

    Returns:
        The matplotlib ``Figure``.
    """
    fig, axes = plt.subplots(1, len(prediction_paths), figsize=(4.2 * len(prediction_paths), 4),
                             facecolor=_SURFACE, layout="constrained", squeeze=False)
    limits = (400, 2900)
    for ax, (name, pred_path) in zip(axes[0], prediction_paths.items()):
        y_true, y_pred = align_predictions(read_predictions(pred_path), puzzles)
        ax.hexbin(y_true, y_pred, gridsize=45, extent=limits * 2, cmap="Blues", mincnt=1, bins="log")
        ax.plot(limits, limits, color=_MUTED, linewidth=1, linestyle="--")  # perfect prediction
        rmse = compute_metrics(y_true, y_pred)["rmse"]
        ax.set_title(f"{name.upper()}  (RMSE {rmse:.0f})", loc="left", color=_INK, fontsize=11)
        ax.set_xlabel("true rating", color=_MUTED)
        ax.set_ylabel("predicted rating", color=_MUTED)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        _style(ax)
    if path is not None:
        fig.savefig(path, dpi=200, facecolor=_SURFACE)
    return fig


# ---------------------------------------------------------------------------
# Report figures (``run.py --analyze``): "report" figures are sized for a
# paper-style write-up that is not part of this repository; the blog's
# figures are in ``results/figures/blog/``. They are drawn at the printed
# width of that write-up (the NeurIPS text width) with small type, saved as
# vector PDFs. A model keeps one color in every figure: the i-th entry of
# ``models`` gets ``SERIES_COLORS[i]`` and ``_MARKERS[i]``; text stays in the
# ink colors.

REPORT_WIDTH = 5.5  # inches
_FAINT, _AXIS = "#898781", "#c3c2b7"
_MARKERS = ("o", "s", "D", "^")
_BLUES = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")  # one-hue ramp
_REPORT_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.labelcolor": _MUTED,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,  # embed TrueType text, so the PDF stays searchable
}
# Training-set sizes of the learning curve: run-family suffix -> puzzles.
LEARNING_CURVE_SIZES = {"-n30k": 30_000, "": 100_000, "-n300k": 300_000}


def _report_axes(ax, grid_axis: str = "y") -> None:
    """Hairline grid behind the data, bottom and left axes only, no tick marks."""
    ax.set_facecolor(_SURFACE)
    ax.grid(axis=grid_axis, color=_GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(_AXIS)
    ax.tick_params(length=0, pad=2, colors=_FAINT)


def _panel_label(ax, letter: str, x: float = -0.02) -> None:
    """Write ``(a)``, ``(b)`` above the top-left corner of a panel (``x`` in axes fractions)."""
    ax.text(x, 1.04, f"({letter})", transform=ax.transAxes, fontsize=8, fontweight="bold",
            color=_INK, ha="right", va="bottom")


def spread_labels(values, min_gap: float) -> np.ndarray:
    """Move label positions apart until neighbors are at least ``min_gap`` apart.

    Used for direct labels at the ends of lines that finish close together.
    Labels keep their order; a cluster that had to be spread is centered on
    its original mean, so the labels stay next to their lines.

    Args:
        values: The labels' natural positions (e.g. the lines' last values).
        min_gap: Smallest allowed distance between neighboring labels.

    Returns:
        The new positions, in the order of ``values``.
    """
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    placed = values[order].copy()
    clusters = [[i] for i in range(len(placed))]
    merged = True
    while merged:  # merge clusters that would overlap, then lay each one out around its mean
        merged = False
        for k in range(len(clusters) - 1):
            a, b = clusters[k], clusters[k + 1]
            top_a = placed[a].mean() + (len(a) - 1) * min_gap / 2
            bottom_b = placed[b].mean() - (len(b) - 1) * min_gap / 2
            if bottom_b - top_a < min_gap:
                clusters[k] = a + b
                del clusters[k + 1]
                merged = True
                break
        positions = []
        for cluster in clusters:
            center = values[order][cluster].mean()
            positions.extend(center + (np.arange(len(cluster)) - (len(cluster) - 1) / 2) * min_gap)
        placed = np.array(positions)
    result = np.empty_like(placed)
    result[order] = placed
    return result


def plot_results_overview(summary: pd.DataFrame, band_table: pd.DataFrame, models: dict, path=None):
    """Two panels: (a) validation RMSE against training-set size, (b) RMSE by rating band.

    Args:
        summary: ``metrics_val_summary.csv`` indexed by run family (column
            ``rmse_mean``). The same model at another training size is the
            family with a suffix from ``LEARNING_CURVE_SIZES`` (``b2-n30k``);
            sizes a model was not run at are skipped.
        band_table: ``breakdown_table(..., by="band")``, indexed by band.
        models: Run family at the default size -> ``(short label, legend
            label)``, e.g. ``{"g2-aggrmax-ema": ("G2", "G2 (Forcing)")}``; at
            most four, in color order.
        path: Where to save (the format follows the suffix); ``None`` does
            not save.

    Returns:
        The matplotlib ``Figure``.
    """
    with plt.rc_context(_REPORT_RC):
        fig, (curve, bands) = plt.subplots(1, 2, figsize=(REPORT_WIDTH, 2.15), facecolor=_SURFACE,
                                           layout="constrained", gridspec_kw={"width_ratios": [1, 1.7]})
        ends = []
        for (family, (short, label)), color, marker in zip(models.items(), SERIES_COLORS, _MARKERS):
            sizes = [(n, family + suffix) for suffix, n in LEARNING_CURVE_SIZES.items() if family + suffix in summary.index]
            if sizes:
                xs = [n for n, _ in sizes]
                ys = [summary.loc[run, "rmse_mean"] for _, run in sizes]
                curve.plot(xs, ys, color=color, marker=marker, markersize=4.5, markeredgecolor=_SURFACE,
                           markeredgewidth=0.6, zorder=3)
                ends.append((xs[-1], ys[-1], short))
            if f"rmse_{family}" in band_table.columns:
                bands.plot(np.arange(len(band_table)), band_table[f"rmse_{family}"], color=color, marker=marker,
                           markersize=4.5, markeredgecolor=_SURFACE, markeredgewidth=0.6, label=label, zorder=3)
        curve.set_xscale("log")
        curve.set_xticks(list(LEARNING_CURVE_SIZES.values()), [f"{n // 1000}k" for n in LEARNING_CURVE_SIZES.values()])
        curve.minorticks_off()
        curve.set_xlim(min(LEARNING_CURVE_SIZES.values()) * 0.8, max(LEARNING_CURVE_SIZES.values()) * 1.75)
        low, high = curve.get_ylim()
        curve.set_ylim(low - 0.06 * (high - low), high)
        label_y = spread_labels([y for _, y, _ in ends], min_gap=0.075 * (high - low))
        for (x, y, short), y_label in zip(ends, label_y):
            curve.text(x * 1.12, y_label, f"{short} {y:.1f}", va="center", ha="left", fontsize=7, color=_INK)
        curve.set_xlabel("training puzzles")
        curve.set_ylabel("validation RMSE")
        names = ["≥" + band.rstrip("+") if band.endswith("+") else band.replace("-", "–") for band in band_table.index]
        bands.set_xticks(np.arange(len(band_table)), [f"{name}\n{n:,}" for name, n in zip(names, band_table["n"])],
                         fontsize=5.9)
        bands.set_xlabel("rating band (puzzles in the validation subsample)")
        bands.set_ylabel("validation RMSE")
        for ax, letter in ((curve, "a"), (bands, "b")):
            _report_axes(ax)
            _panel_label(ax, letter)
        fig.legend(*bands.get_legend_handles_labels(), loc="outside upper center", ncols=len(models),
                   frameon=False, handlelength=2.2, columnspacing=1.6, labelcolor=_INK)
        if path is not None:
            fig.savefig(path, facecolor=_SURFACE)
    return fig


def theme_label(tag: str) -> str:
    """A Lichess theme tag in words: ``mateIn2`` -> ``mate in 2``, ``backRankMate`` -> ``back-rank mate``.

    Args:
        tag: A theme as Lichess spells it.

    Returns:
        The theme in lower-case words (a few names written out as chess
        players say them).
    """
    special = {
        "backRankMate": "back-rank mate", "oneMove": "one-move puzzle", "long": "long puzzle",
        "veryLong": "very long puzzle", "operaMate": "Opera mate", "pillsburysMate": "Pillsbury's mate",
        "mate": "mate (any)", "masterVsMaster": "master vs. master",
    }
    return special.get(tag, re.sub(r"(?<=[a-z])(?=[A-Z0-9])", " ", tag).lower())


def plot_model_comparison(theme_table: pd.DataFrame, pair: tuple, errors: tuple, names: tuple,
                          pair_more_data=None, per_side: int = 9, path=None):
    """Two panels comparing two models: (a) RMSE difference by theme, (b) per-puzzle errors.

    Args:
        theme_table: ``breakdown_table(..., by="themes")``, indexed by theme.
        pair: The two run families compared by the bars, e.g.
            ``("g2-aggrmax-ema", "b3-ema")``: bars show the first's RMSE
            minus the second's.
        errors: Two arrays of prediction minus rating on the same puzzles
            (for panel b), in the order of ``pair``.
        names: Short names of the two models, e.g. ``("G2", "B3")``; they take
            ``SERIES_COLORS[0]`` and ``SERIES_COLORS[1]``.
        pair_more_data: Optional second pair (e.g. the same models at 300k),
            drawn as open circles on the same themes.
        per_side: How many themes to show where each model leads most.
        path: Where to save; ``None`` does not save.

    Returns:
        The matplotlib ``Figure``.
    """
    first, second = names
    difference = theme_table[f"rmse_{pair[0]}"] - theme_table[f"rmse_{pair[1]}"]
    order = difference.sort_values().index
    shown = list(order[:per_side]) + list(order[-per_side:])
    with plt.rc_context(_REPORT_RC):
        fig, (themes, scatter) = plt.subplots(1, 2, figsize=(REPORT_WIDTH, 2.75), facecolor=_SURFACE,
                                              layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
        y = np.arange(len(shown))[::-1]
        values = difference[shown].to_numpy()
        themes.barh(y, values, color=[SERIES_COLORS[0] if v < 0 else SERIES_COLORS[1] for v in values],
                    height=0.68, zorder=2)
        if pair_more_data is not None:
            more = (theme_table[f"rmse_{pair_more_data[0]}"] - theme_table[f"rmse_{pair_more_data[1]}"])[shown]
            themes.scatter(more, y, s=13, facecolor=_SURFACE, edgecolor=_INK, linewidth=0.7, zorder=3)
        themes.axvline(0, color=_AXIS, linewidth=0.8, zorder=1)
        labels = [f"{theme_label(t)}  ({n:,})" for t, n in zip(shown, theme_table.loc[shown, "n"])]
        themes.set_yticks(y, labels)
        themes.set_xlabel(f"RMSE of {first} minus RMSE of {second}")
        themes.xaxis.set_major_locator(MultipleLocator(25))
        themes.set_ylim(y[-1] - 0.7, y[0] + 1.7)
        left, right = themes.get_xlim()
        themes.text(left, y[0] + 1.1, f"{first} better", color=_MUTED, fontsize=7, ha="left", va="center")
        themes.text(right, y[0] + 1.1, f"{second} better", color=_MUTED, fontsize=7, ha="right", va="center")
        _report_axes(themes, grid_axis="x")
        themes.spines["left"].set_visible(False)
        themes.tick_params(axis="y", colors=_MUTED)

        error_a, error_b = (np.asarray(e, dtype=float) for e in errors)
        limit = 800
        ramp = LinearSegmentedColormap.from_list("blues", _BLUES)
        cells = scatter.hexbin(error_b, error_a, gridsize=34, extent=(-limit, limit, -limit, limit), bins="log",
                               mincnt=1, cmap=ramp, linewidths=0.15, edgecolors=_SURFACE, zorder=2)
        scatter.plot([-limit, limit], [-limit, limit], color=_MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=3)
        rmse = lambda e: float(np.sqrt(np.mean(e**2)))  # noqa: E731
        note = (f"correlation {np.corrcoef(error_a, error_b)[0, 1]:.2f}\n"
                f"RMSE: {first} {rmse(error_a):.1f}, {second} {rmse(error_b):.1f}\n"
                f"average of both {rmse((error_a + error_b) / 2):.1f}")
        scatter.text(-0.95 * limit, 0.93 * limit, note, ha="left", va="top", fontsize=6.8, color=_INK,
                     linespacing=1.35, zorder=4,
                     bbox={"boxstyle": "round,pad=0.3", "facecolor": _SURFACE, "edgecolor": "none", "alpha": 0.88})
        scatter.set_xlim(-limit, limit)
        scatter.set_ylim(-limit, limit)
        scatter.set_aspect("equal")
        ticks = [-limit, -limit // 2, 0, limit // 2, limit]
        scatter.set_xticks(ticks)
        scatter.set_yticks(ticks)
        scatter.set_xlabel(f"{second} error (prediction − rating)")
        scatter.set_ylabel(f"{first} error")
        _report_axes(scatter, grid_axis="both")
        scatter.grid(False)
        bar = plt.colorbar(cells, ax=scatter, shrink=0.62, pad=0.02, aspect=18)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=6.3, colors=_FAINT)
        bar.set_label("puzzles per cell", fontsize=6.5, color=_MUTED)
        _panel_label(themes, "a", x=-0.55)  # left of the theme names
        _panel_label(scatter, "b")
        if path is not None:
            fig.savefig(path, facecolor=_SURFACE)
    return fig
