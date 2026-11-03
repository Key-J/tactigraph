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
as a separate row. ``label_noise_diagnostics`` gives the
label-uncertainty numbers reported next to the results.

Error analysis (``run.py --analyze``): ``breakdown_table`` compares the
models' RMSE across groups of puzzles (rating band, solution length, the
solver's color, Lichess themes), averaging each model's seeds, and
``plot_band_rmse`` and ``plot_predicted_vs_true`` draw the figures.
"""

import re
from pathlib import Path

import chess
import matplotlib.pyplot as plt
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
