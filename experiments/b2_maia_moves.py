"""Do Maia-2's move probabilities explain B3's lead on quiet moves?

Question
--------
The fine-tuned Maia-2 baseline (B3) beats the graph models most clearly on
quiet moves, defensive moves, zugzwang and pawn endgames. If that lead comes
from knowing which moves human players find, then giving the summary-feature
baseline B2 a handful of numbers about exactly that should cut B2's error
mainly on those themes.

Method
------
For every puzzle, frozen Maia-2 gives the log-probability of each move of the
main line (the setup move and the solution; ``tactigraph.hybrid``, the G1
move edges) at each skill level of ``tactigraph.hybrid.SKILL_LEVELS``
(1100, 1500, 1900 Elo). Five features per level are added to B2's features
(``maia_features``):

* the solver's first move, the solver's least likely ("hardest") move and the
  mean over the solver's moves;
* the setup move and the mean over the opponent's moves (setup move included).

LightGBM is trained with B2's tuned settings (``results/tuning/b2_best.json``)
on seeds 0, 1 and 2, and compared with plain B2 (its saved predictions,
``results/preds/b2_seed<k>.csv``: same settings, seeds and samples) overall
and per Lichess theme (themes with at least ``THEME_MIN_COUNT`` validation
puzzles), next to G2 and B3 from ``results/analysis/val_by_themes.csv``.
Per-theme RMSEs of B2 and B2 + Maia-2 are those of the three seeds' averaged
predictions; the G2 and B3 columns are their mean per-seed RMSE (as in
``run.py --analyze``). Only the training sample and the validation subsample
are used; the test sets are never read.

Commands
--------
::

    uv run python experiments/b2_maia_moves.py             # 100k training, 30k validation puzzles
    uv run python experiments/b2_maia_moves.py --dry-run   # 2,000 / 1,000 puzzles on the CPU, writes nothing

The full run needs B2's runs (``run.py --model b2 --seed k`` for k = 0, 1, 2,
which also cache B2's feature tables) and the analysis tables
(``run.py --analyze``). Maia-2's move probabilities are cached under
``cache/maia_moves/`` (the same cache ``run.py --move-maia`` uses); building
them runs Maia-2 and is much faster on a GPU. The dry run checks the plumbing
only: it computes the probabilities of its few puzzles on the CPU, retrains
plain B2 itself, but still reads (or first builds) B2's feature tables of the
full samples.

Output (full run only)
----------------------
``results/experiments/b2_maia_moves.csv``
    One row per feature set (``b2``, ``b2_maia``) and seed: the metrics of
    ``tactigraph.evaluate.compute_metrics`` on the validation subsample.
``results/experiments/b2_maia_moves_themes.csv``
    One row per theme: ``theme, n, b2, b2_maia, change, g2, b3`` (RMSE;
    ``change`` is ``b2_maia - b2``, negative when the probabilities help).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run.py sits at the repository root, outside the package

import run  # noqa: E402
from tactigraph.baselines import build_b2_features, predict_lightgbm, train_lightgbm  # noqa: E402
from tactigraph.evaluate import align_predictions, compute_metrics, read_predictions, rmse_by_group  # noqa: E402
from tactigraph.graphs import graph_positions  # noqa: E402
from tactigraph.hybrid import build_move_probabilities, load_or_build_move_probabilities  # noqa: E402

OUT_DIR = ROOT / "results" / "experiments"
METRICS_PATH = OUT_DIR / "b2_maia_moves.csv"
THEMES_PATH = OUT_DIR / "b2_maia_moves_themes.csv"
THEME_MIN_COUNT = 200  # validation puzzles a theme needs to get a row
SEEDS = (0, 1, 2)
# The dry run: the first puzzles of each sample, one seed, two processes and
# threads (so it can run next to a training job).
DRY_RUN_TRAIN, DRY_RUN_VAL, DRY_RUN_WORKERS = 2_000, 1_000, 2
# Themes printed at the end (the CSV has every theme with enough puzzles).
SHOWN_THEMES = [
    "quietMove", "defensiveMove", "zugzwang", "pawnEndgame", "endgame", "mate", "mateIn2", "mateIn3",
    "sacrifice", "fork", "pin", "attraction", "deflection", "discoveredAttack", "advantage", "crushing",
]
# Columns of results/analysis/val_by_themes.csv shown next to the B2 columns.
REFERENCE_COLUMNS = {"themes": "theme", "rmse_g2-aggrmax-ema": "g2", "rmse_b3-ema": "b3"}
# The main line's moves alternate: setup move (opponent), solver, opponent, ...
# maia_features checks this against the graph builder on the first puzzles.
ALTERNATION_CHECKS = 200


def maia_features(rows: pd.DataFrame, table: dict) -> pd.DataFrame:
    """Per-puzzle summaries of Maia-2's log-probabilities of the main line's moves.

    In the main line the setup move (the opponent's) comes first, then solver
    and opponent moves alternate, so the solver's moves are move edges 1, 3,
    5, ... (checked against ``graph_positions``' move types on the first
    ``ALTERNATION_CHECKS`` puzzles).

    Args:
        rows: The puzzles (``PuzzleId``, ``FEN``, ``Moves``), in the order of ``table``.
        table: Their move log-probabilities for the G1 graphs, from
            ``tactigraph.hybrid.load_or_build_move_probabilities``.

    Returns:
        One row per puzzle (index of ``rows``) with five columns per skill
        level: ``maia<level>_first``, ``_hardest``, ``_mean`` (solver moves),
        ``_setup`` and ``_opponent_mean``.

    Raises:
        AssertionError: If the table belongs to other puzzles, or the moves
            do not alternate as assumed.
    """
    assert table["puzzle_ids"] == rows["PuzzleId"].astype(str).tolist(), "move table of other puzzles"
    log_probs, offsets = table["log_probs"].numpy(), table["offsets"].numpy()
    for i in range(min(ALTERNATION_CHECKS, len(rows))):
        types = graph_positions(rows.iloc[i], "g1")["move_types"][1:]  # one per move; s_-1 has none
        expected = ["opponent" if edge % 2 == 0 else "solution" for edge in range(len(types))]
        assert types == expected, rows.iloc[i]["PuzzleId"]
        assert offsets[i + 1] - offsets[i] == len(types), rows.iloc[i]["PuzzleId"]
    columns = {}
    for j, level in enumerate(table["levels"]):
        first, hardest, mean, setup, opponent = [], [], [], [], []
        for i in range(len(rows)):
            moves = log_probs[offsets[i] : offsets[i + 1], j]
            solver, other = moves[1::2], moves[0::2]
            first.append(solver[0])
            hardest.append(solver.min())
            mean.append(solver.mean())
            setup.append(moves[0])
            opponent.append(other.mean())
        columns |= {
            f"maia{level}_first": first,
            f"maia{level}_hardest": hardest,
            f"maia{level}_mean": mean,
            f"maia{level}_setup": setup,
            f"maia{level}_opponent_mean": opponent,
        }
    return pd.DataFrame(columns, index=rows.index)


def theme_rmse(val: pd.DataFrame, predictions: dict, min_count: int = THEME_MIN_COUNT) -> pd.DataFrame:
    """RMSE per Lichess theme for several sets of predictions (a puzzle counts in each of its themes).

    Args:
        val: The scored puzzles (``Rating``, ``Themes`` as lists of names).
        predictions: ``{column name: predicted ratings}``, aligned with ``val``.
        min_count: Leave out themes with fewer puzzles.

    Returns:
        One row per theme, alphabetically: ``theme``, ``n`` and one RMSE
        column per entry of ``predictions``.
    """
    themes = pd.Series([list(names) for names in val["Themes"].tolist()]).explode().dropna()
    assert (themes.str.len() > 1).all(), "Themes read as characters"
    rows, labels = themes.index.to_numpy(dtype=int), themes.to_numpy()
    y_true = val["Rating"].to_numpy(dtype=float)
    table = None
    for name, y_pred in predictions.items():
        by_theme = rmse_by_group(y_true[rows], np.asarray(y_pred, dtype=float)[rows], labels)
        if table is None:
            table = by_theme[["n"]].copy()
        table[name] = by_theme["rmse"]
    table = table[table["n"] >= min_count]
    return table.rename_axis("theme").reset_index()


def parse_args(argv=None) -> argparse.Namespace:
    """Read the command line (``--dry-run``, ``--workers``)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="a few puzzles on the CPU; writes nothing")
    parser.add_argument("--workers", type=int, default=12, help="processes and LightGBM threads (full run)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    """Run the check and write (full run) or print (dry run) its tables."""
    args = parse_args(argv)
    train, val = run.load_samples(args.workers)
    # B2's features of the full samples (cached by the B2 runs), indexed by puzzle ID.
    X_train = build_b2_features(train, "train", args.workers)
    X_val = build_b2_features(val, "val", args.workers)
    if args.dry_run:
        train, val = train.iloc[:DRY_RUN_TRAIN], val.iloc[:DRY_RUN_VAL]
        X_train, X_val = X_train.iloc[:DRY_RUN_TRAIN], X_val.iloc[:DRY_RUN_VAL]
        tables = [
            build_move_probabilities(rows, "g1", processes=DRY_RUN_WORKERS, device="cpu") for rows in (train, val)
        ]
    else:
        tables = [
            load_or_build_move_probabilities(rows, split, "g1", processes=args.workers)
            for rows, split in ((train, "train"), (val, "val"))
        ]
    assert X_train.index.tolist() == train["PuzzleId"].astype(str).tolist()
    assert X_val.index.tolist() == val["PuzzleId"].astype(str).tolist()
    M_train, M_val = maia_features(train, tables[0]), maia_features(val, tables[1])
    print(M_val.describe().T[["mean", "std", "min", "max"]].round(2).to_string(), flush=True)
    X_train_maia = pd.concat([X_train.reset_index(drop=True), M_train.reset_index(drop=True)], axis=1)
    X_val_maia = pd.concat([X_val.reset_index(drop=True), M_val.reset_index(drop=True)], axis=1)
    y_train, y_val = train["Rating"].to_numpy(dtype=float), val["Rating"].to_numpy(dtype=float)

    params = json.loads((run.TUNING_DIR / "b2_best.json").read_text())
    seeds = SEEDS[:1] if args.dry_run else SEEDS
    threads = DRY_RUN_WORKERS if args.dry_run else args.workers
    predictions = {"b2": [], "b2_maia": []}
    for seed in seeds:
        model = train_lightgbm(X_train_maia, y_train, X_val_maia, y_val, params, seed=seed, threads=threads)
        predictions["b2_maia"].append(predict_lightgbm(model, X_val_maia))
        if args.dry_run:  # plain B2 on the same few puzzles
            plain = train_lightgbm(X_train, y_train, X_val, y_val, params, seed=seed, threads=threads)
            predictions["b2"].append(predict_lightgbm(plain, X_val))
        else:  # the saved B2 runs: same settings, seeds and samples
            saved = read_predictions(run.PREDS_DIR / f"b2_seed{seed}.csv")
            predictions["b2"].append(align_predictions(saved, val)[1])

    metrics = pd.DataFrame(
        [
            {"features": name, "seed": seed, **compute_metrics(y_val, y_pred)}
            for name, runs in predictions.items()
            for seed, y_pred in zip(seeds, runs)
        ]
    )
    summary = metrics.groupby("features", sort=False)["rmse"].agg(["mean", "std"]).fillna(0.0)
    print(" | ".join(f"{name}: RMSE {row['mean']:.1f} ± {row['std']:.1f}" for name, row in summary.iterrows()))

    themes = theme_rmse(val, {name: np.mean(runs, axis=0) for name, runs in predictions.items()})
    themes["change"] = themes["b2_maia"] - themes["b2"]
    if not args.dry_run:
        reference = pd.read_csv(ROOT / "results" / "analysis" / "val_by_themes.csv")
        reference = reference[list(REFERENCE_COLUMNS)].rename(columns=REFERENCE_COLUMNS)
        themes = themes.merge(reference, on="theme", how="left")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(METRICS_PATH, index=False)
        themes.to_csv(THEMES_PATH, index=False)
    shown = themes.head(8) if args.dry_run else themes[themes["theme"].isin(SHOWN_THEMES)]
    print(shown.round(1).to_string(index=False))
    print(f"themes improved most:\n{themes.nsmallest(8, 'change').round(1).to_string(index=False)}")
    print("DRY RUN OK" if args.dry_run else f"wrote {METRICS_PATH} and {THEMES_PATH}")


if __name__ == "__main__":
    main()
