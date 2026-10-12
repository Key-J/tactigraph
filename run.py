"""Entry point for every experiment run.

Examples::

    uv run python run.py --data
    uv run python run.py --model gnn --graph g1 --seed 0
    uv run python run.py --model b2 --seed 0
    uv run python run.py --model b3-scratch --seed 0

``--data`` downloads the puzzles and builds the splits (once; later runs
reuse them), then writes the split sizes and rating histograms to
``results/``. Each model run writes its predictions to
``results/preds/<run name>.csv`` with columns ``puzzle_id, y_pred``;
``tactigraph.evaluate`` scores those files.
"""

import argparse
import os
from pathlib import Path

from tactigraph.data import load_puzzles, plot_rating_histograms, summarize_splits
from tactigraph.graphs import GRAPH_VARIANTS

MODEL_CHOICES = ("b1", "b2", "b3", "b3-scratch", "gnn")
RESULTS_DIR = Path(__file__).parent / "results"
PREDS_DIR = RESULTS_DIR / "preds"


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command-line options of a run.

    Args:
        argv: Argument list to parse; ``None`` reads ``sys.argv``.

    Returns:
        The parsed options: ``data``, ``model``, ``graph``, ``seed`` and
        ``workers``.
    """
    parser = argparse.ArgumentParser(description="Prepare the data, or train and evaluate one TactiGraph model.")
    parser.add_argument(
        "--data",
        action="store_true",
        help="only prepare the data: download, build the splits, report split sizes and rating histograms",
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
        choices=GRAPH_VARIANTS,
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
    if not args.data and args.model is None:
        parser.error("choose a model with --model, or prepare the data with --data")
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


def main(argv=None) -> None:
    """Prepare the data, or run one experiment and write its predictions.

    Args:
        argv: Argument list to parse; ``None`` reads ``sys.argv``.
    """
    args = parse_args(argv)
    if args.data:
        prepare_data(args.workers)
        return
    run_name = get_run_name(args)
    preds_path = PREDS_DIR / f"{run_name}.csv"
    print(f"run {run_name}: model={args.model} graph={args.graph} seed={args.seed}")
    print(f"predictions -> {preds_path}")
    raise SystemExit("Not implemented yet: no model is wired into run.py.")


if __name__ == "__main__":
    main()
