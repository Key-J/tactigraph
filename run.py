"""Entry point for every experiment run.

Examples::

    uv run python run.py --data                    # download, build the splits
    uv run python run.py --describe 00sHx          # print one puzzle's graph in words
    uv run python run.py --model b1                # baseline B1
    uv run python run.py --evaluate                # score every prediction file
    uv run python run.py --model gnn --graph g1 --seed 0
    uv run python run.py --model b3-scratch --seed 0

``--data`` downloads the puzzles and builds the splits (once; later runs
reuse them), then writes the split sizes and rating histograms to
``results/``. Each model run trains on the 100k training sample and writes its
predictions for the 30k validation subsample to
``results/preds/<run name>.csv`` with columns ``puzzle_id, y_pred``.
``--evaluate`` scores every such file with ``tactigraph.evaluate`` and writes
the metric tables to ``results/``. The test sets are scored only once, at the
end of the project, so no command here predicts them yet.
"""

import argparse
import os
from pathlib import Path

import pandas as pd

from tactigraph.baselines import predict_training_mean
from tactigraph.data import (
    TRAIN_SAMPLE,
    VAL_SAMPLE,
    load_puzzles,
    plot_rating_histograms,
    select_puzzles,
    summarize_splits,
)
from tactigraph.evaluate import score_run, summarize_runs, write_predictions

MODEL_CHOICES = ("b1", "b2", "b3", "b3-scratch", "gnn")
# Same as tactigraph.graphs.GRAPH_VARIANTS. Spelled out here because importing
# tactigraph.graphs loads torch, which takes about a minute on some machines;
# commands that need no torch (--data, b1, --evaluate) should not pay for it.
GRAPH_CHOICES = ("g0", "g1", "g2")
RESULTS_DIR = Path(__file__).parent / "results"
PREDS_DIR = RESULTS_DIR / "preds"


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command-line options of a run.

    Args:
        argv: Argument list to parse; ``None`` reads ``sys.argv``.

    Returns:
        The parsed options: ``data``, ``describe``, ``evaluate``, ``model``,
        ``graph``, ``seed`` and ``workers``.
    """
    parser = argparse.ArgumentParser(description="Prepare the data, or train and evaluate one TactiGraph model.")
    parser.add_argument(
        "--data",
        action="store_true",
        help="only prepare the data: download, build the splits, report split sizes and rating histograms",
    )
    parser.add_argument(
        "--describe",
        metavar="PUZZLE_ID",
        help="print the graph of one puzzle (variant from --graph) edge by edge, for checking it by eye",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="score every prediction file in results/preds/ on the validation subsample",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        help=(
            "b1 = training mean, b2 = LightGBM, b3 = fine-tuned Maia-2 + GRU, "
            "b3-scratch = the same network trained from scratch, gnn = relational transformer"
        ),
    )
    parser.add_argument(
        "--graph",
        choices=GRAPH_CHOICES,
        default="g1",
        help="graph input: g0 = setup transition, g1 = + solution line, g2 = + branches (default: g1)",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="processes for CPU-bound steps (default: half the cores)",
    )
    args = parser.parse_args(argv)
    if not (args.data or args.evaluate or args.describe) and args.model is None:
        parser.error("choose a model with --model, or use --data, --describe or --evaluate")
    return args


def get_run_name(args: argparse.Namespace) -> str:
    """Name a run; the name is also the stem of its prediction file.

    Args:
        args: Options from ``parse_args``.

    Returns:
        ``"<graph>_seed<seed>"`` for the GNN (e.g. ``g1_seed0``), otherwise
        ``"<model>_seed<seed>"`` (e.g. ``b2_seed0``).
    """
    prefix = args.graph if args.model == "gnn" else args.model
    return f"{prefix}_seed{args.seed}"


def prepare_data(workers: int) -> None:
    """Build or load the puzzle table, then report on its splits.

    Prints the size of every split before and after the filters, and saves
    that table and the rating histograms under ``results/``.

    Args:
        workers: Processes to use if the split table has to be built.
    """
    puzzles = load_puzzles(processes=workers)
    summary = summarize_splits(puzzles)
    print(summary.to_string())
    summary.to_csv(RESULTS_DIR / "data_split_sizes.csv")
    plot_rating_histograms(puzzles, RESULTS_DIR / "data_rating_histograms.png")
    print(f"split sizes and rating histograms -> {RESULTS_DIR}")


def describe_puzzle(puzzle_id: str, variant: str) -> None:
    """Print one puzzle's board and its graph, edge by edge.

    The board is shown from the solver's side (upper case = solver), as the
    graph sees it. Useful for checking the graph construction by eye.

    Args:
        puzzle_id: A Lichess puzzle ID, e.g. ``"00sHx"``.
        variant: Graph variant, ``"g0"`` or ``"g1"``.
    """
    import chess  # local imports: tactigraph.graphs loads torch (slow)

    from tactigraph.graphs import check_graph, describe_graph, puzzle_to_graph

    puzzles = load_puzzles()
    matches = puzzles[puzzles["PuzzleId"] == puzzle_id]
    if matches.empty:
        raise SystemExit(f"no puzzle with ID {puzzle_id!r}")
    row = matches.iloc[0]
    board = chess.Board(row["FEN"])
    black_solves = board.turn == chess.WHITE  # the FEN's side to move plays the setup move
    print(f"{puzzle_id}: rating {row['Rating']}, split {row['split']}, moves {row['Moves']}")
    print(f"solver: {'Black, so the board is mirrored' if black_solves else 'White'}; s_-1 from the solver's side:")
    print(board.mirror() if black_solves else board)
    graph = puzzle_to_graph(row, variant)
    check_graph(graph, row)
    print(describe_graph(graph))


def load_samples(workers: int) -> tuple:
    """Load the training sample and the validation subsample every model uses.

    Args:
        workers: Processes to use if the split table has to be built.

    Returns:
        ``(train, val)``: the first ``TRAIN_SAMPLE`` training puzzles and the
        first ``VAL_SAMPLE`` validation puzzles that pass the filters (see
        ``tactigraph.data.select_puzzles``).
    """
    puzzles = load_puzzles(processes=workers)
    return select_puzzles(puzzles, "train", n=TRAIN_SAMPLE), select_puzzles(puzzles, "val", n=VAL_SAMPLE)


def evaluate_all(workers: int) -> pd.DataFrame:
    """Score every prediction file in ``results/preds/`` on the validation subsample.

    Writes three tables under ``results/``: ``metrics_val.csv`` (one row per
    run), ``metrics_val_summary.csv`` (mean and s.d. over the seeds of each
    model) and ``metrics_val_bands.csv`` (RMSE by rating band, per run).

    Args:
        workers: Processes to use if the split table has to be built.

    Returns:
        The per-model summary table.
    """
    _, val = load_samples(workers)
    rows, bands = {}, []
    for path in sorted(PREDS_DIR.glob("*.csv")):
        metrics, by_band = score_run(path, val)
        rows[path.stem] = metrics
        bands.append(by_band.reset_index(names="band").assign(run=path.stem))
    if not rows:
        raise SystemExit(f"no prediction files in {PREDS_DIR}")
    metrics = pd.DataFrame.from_dict(rows, orient="index").rename_axis("run")
    summary = summarize_runs(metrics)
    metrics.round(2).to_csv(RESULTS_DIR / "metrics_val.csv")
    summary.round(2).to_csv(RESULTS_DIR / "metrics_val_summary.csv")
    pd.concat(bands)[["run", "band", "n", "rmse", "mae", "bias"]].round(1).to_csv(
        RESULTS_DIR / "metrics_val_bands.csv", index=False
    )
    print(summary.round(1).to_string())
    print(f"metric tables -> {RESULTS_DIR}")
    return summary


def main(argv=None) -> None:
    """Prepare the data, score predictions, or run one experiment.

    Args:
        argv: Argument list to parse; ``None`` reads ``sys.argv``.
    """
    args = parse_args(argv)
    if args.data:
        prepare_data(args.workers)
        return
    if args.evaluate:
        evaluate_all(args.workers)
        return
    if args.describe:
        describe_puzzle(args.describe, args.graph)
        return
    run_name = get_run_name(args)
    preds_path = PREDS_DIR / f"{run_name}.csv"
    print(f"run {run_name}: model={args.model} graph={args.graph} seed={args.seed}")
    if args.model == "b1":
        train, val = load_samples(args.workers)
        preds = predict_training_mean(train, val)
    else:
        raise SystemExit(f"Not implemented yet: --model {args.model}")
    write_predictions(preds["puzzle_id"], preds["y_pred"], preds_path)
    print(f"predictions -> {preds_path}")


if __name__ == "__main__":
    main()
