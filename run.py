"""Entry point for every experiment run.

Examples::

    uv run python run.py --data                    # download, build the splits
    uv run python run.py --describe 00sHx          # print one puzzle's graph in words
    uv run python run.py --pilot                   # graph sizes and speed on 5k puzzles
    uv run python run.py --graphs --graph g1       # build and cache the G1 graphs
    uv run python run.py --model b1                # baseline B1
    uv run python run.py --model b2 --tune         # B2: search LightGBM settings on validation
    uv run python run.py --model b2 --seed 0       # B2 with the chosen settings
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
import json
import os
from pathlib import Path

import pandas as pd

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
# tactigraph.graphs (and tactigraph.baselines, which uses it) loads torch,
# which takes about a minute on some machines; commands that need no torch
# (--data, b1, --evaluate) import those modules only when they run.
GRAPH_CHOICES = ("g0", "g1", "g2")
RESULTS_DIR = Path(__file__).parent / "results"
PREDS_DIR = RESULTS_DIR / "preds"
TUNING_DIR = RESULTS_DIR / "tuning"


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command-line options of a run.

    Args:
        argv: Argument list to parse; ``None`` reads ``sys.argv``.

    Returns:
        The parsed options: ``data``, ``pilot``, ``graphs``, ``describe``,
        ``evaluate``, ``model``, ``graph``, ``tune``, ``seed`` and
        ``workers``.
    """
    parser = argparse.ArgumentParser(description="Prepare the data, or train and evaluate one TactiGraph model.")
    parser.add_argument(
        "--data",
        action="store_true",
        help="only prepare the data: download, build the splits, report split sizes and rating histograms",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="measure graph sizes, build speed and hop distances of G0 and G1 on the first 5k training puzzles",
    )
    parser.add_argument(
        "--graphs",
        action="store_true",
        help="build and cache the graphs (variant from --graph) of the training sample and validation subsample",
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
    parser.add_argument(
        "--tune",
        action="store_true",
        help="with --model b2: search the LightGBM settings on the validation subsample and save the best",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="processes for CPU-bound steps (default: half the cores)",
    )
    args = parser.parse_args(argv)
    if not (args.data or args.pilot or args.graphs or args.evaluate or args.describe) and args.model is None:
        parser.error("choose a model with --model, or use --data, --pilot, --graphs, --describe or --evaluate")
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


# First-run GNN settings (provisional, not tuned yet; see PROGRESS.md). Every
# GNN variant uses the same ones, so they share one hidden width.
GNN_SETTINGS = {
    "hidden": 128,
    "num_layers": 4,  # the pilot found over half of connected piece pairs more than 3 hops apart
    "heads": 4,
    "dropout": 0.1,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 128,
    "max_epochs": 40,
    "patience": 5,
}
LOGS_DIR = RESULTS_DIR / "logs"
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"

PILOT_SIZE = 5_000
# Tuning budget: configurations tried by every model's search (B2 now, the GNN later).
B2_TRIALS = 20


def run_graph_pilot(workers: int) -> None:
    """Measure G0 and G1 graphs on the first 5k training puzzles.

    Writes ``results/pilot_graphs.csv`` (see ``tactigraph.graphs.run_pilot``
    for the statistics) and prints it.

    Args:
        workers: Processes for building the graphs.
    """
    from tactigraph.graphs import run_pilot  # local import: loads torch

    rows = select_puzzles(load_puzzles(processes=workers), "train", n=PILOT_SIZE)
    table = run_pilot(rows, processes=workers)
    table.round(3).to_csv(RESULTS_DIR / "pilot_graphs.csv")
    print(table.round(2).to_string())
    print(f"pilot statistics -> {RESULTS_DIR / 'pilot_graphs.csv'}")


def build_graph_caches(variant: str, workers: int) -> None:
    """Build and cache the graphs every model run will load.

    Covers the training sample and the validation subsample (see
    ``load_samples``); files go under ``cache/graphs/`` (see
    ``tactigraph.graphs.graph_cache_path``). Existing caches are reused.

    Args:
        variant: Graph variant, ``"g0"`` or ``"g1"``.
        workers: Processes for building the graphs.
    """
    import time

    from tactigraph.graphs import graph_cache_path, load_or_build_graphs  # local import: loads torch

    train, val = load_samples(workers)
    for split, rows in (("train", train), ("val", val)):
        start = time.perf_counter()
        graphs = load_or_build_graphs(rows, split, variant, processes=workers)
        path = graph_cache_path(split, len(rows), variant)
        size_gb = path.stat().st_size / 1e9
        print(f"{variant} {split}: {len(graphs):,} graphs, {size_gb:.2f} GB at {path} ({time.perf_counter() - start:.0f} s)")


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


def run_b2(args: argparse.Namespace):
    """Baseline B2: tune LightGBM, or train it with the tuned settings.

    With ``--tune``, tries ``B2_TRIALS`` configurations on the validation
    subsample and writes ``results/tuning/b2_search.csv`` (every trial) and
    ``results/tuning/b2_best.json`` (the chosen settings). Without it, trains
    one model with the saved settings and the given seed.

    Args:
        args: Options from ``parse_args``.

    Returns:
        The predictions for the validation subsample (columns ``puzzle_id``,
        ``y_pred``), or ``None`` after tuning.
    """
    from tactigraph.baselines import build_b2_features, predict_lightgbm, train_lightgbm, tune_lightgbm

    train, val = load_samples(args.workers)
    X_train = build_b2_features(train, "train", args.workers)
    X_val = build_b2_features(val, "val", args.workers)
    y_train, y_val = train["Rating"].to_numpy(dtype=float), val["Rating"].to_numpy(dtype=float)
    best_path = TUNING_DIR / "b2_best.json"
    if args.tune:
        best, results = tune_lightgbm(X_train, y_train, X_val, y_val, trials=B2_TRIALS, threads=args.workers)
        TUNING_DIR.mkdir(parents=True, exist_ok=True)
        results.to_csv(TUNING_DIR / "b2_search.csv", index=False)
        best_path.write_text(json.dumps(best, indent=2) + "\n")
        print(results.head(5).to_string())
        print(f"{len(results)} trials -> {TUNING_DIR / 'b2_search.csv'}; best settings -> {best_path}")
        return None
    if not best_path.exists():
        raise SystemExit(f"{best_path} is missing; run `uv run python run.py --model b2 --tune` first")
    params = json.loads(best_path.read_text())
    model = train_lightgbm(X_train, y_train, X_val, y_val, params, seed=args.seed, threads=args.workers)
    print(f"B2: {X_train.shape[1]} features, {model.best_iteration} trees")
    return pd.DataFrame({"puzzle_id": val["PuzzleId"].to_numpy(dtype=str), "y_pred": predict_lightgbm(model, X_val)})


def run_gnn(args: argparse.Namespace, run_name: str) -> pd.DataFrame:
    """Train the relational graph transformer on one graph variant.

    Loads (or builds) the cached graphs of the training sample and the
    validation subsample, trains with ``GNN_SETTINGS`` and early stopping on
    the validation subsample, saves the best weights to
    ``checkpoints/<run name>/best.pt`` and the per-epoch history to
    ``results/logs/<run name>.csv``.

    Args:
        args: Options from ``parse_args`` (``graph``, ``seed``, ``workers``).
        run_name: Name of the run, e.g. ``g1_seed0``.

    Returns:
        The predictions for the validation subsample (columns ``puzzle_id``,
        ``y_pred``).
    """
    from torch_geometric.loader import DataLoader

    from tactigraph.graphs import load_or_build_graphs
    from tactigraph.model import TactiGraphGNN, count_parameters, feature_statistics
    from tactigraph.train import device, predict, set_seed, train_model

    settings = GNN_SETTINGS
    train, val = load_samples(args.workers)
    train_graphs = load_or_build_graphs(train, "train", args.graph, processes=args.workers)
    val_graphs = load_or_build_graphs(val, "val", args.graph, processes=args.workers)
    ratings = train["Rating"].to_numpy(dtype=float)
    set_seed(args.seed)
    model = TactiGraphGNN(
        hidden=settings["hidden"],
        num_layers=settings["num_layers"],
        heads=settings["heads"],
        dropout=settings["dropout"],
        target_mean=ratings.mean(),
        target_sd=ratings.std(),
        feature_stats=feature_statistics(train_graphs),
    )
    print(f"{run_name}: {count_parameters(model):,} parameters, training on {device}")
    # Batches are assembled in this process (no loader workers). Workers are
    # forked from a process holding several GB, and each one gradually copies
    # that memory as it allocates: with 8 workers a 16 GB machine ran out of
    # memory within two epochs. Loading costs about 40 s per epoch either way.
    train_loader = DataLoader(train_graphs, batch_size=settings["batch_size"], shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=2 * settings["batch_size"])
    history = train_model(
        model,
        train_loader,
        val_loader,
        target_sd=ratings.std(),
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
        max_epochs=settings["max_epochs"],
        patience=settings["patience"],
        checkpoint_path=CHECKPOINT_DIR / run_name / "best.pt",
    )
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    history.to_csv(LOGS_DIR / f"{run_name}.csv", index=False)
    return predict(model, val_loader)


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
    if args.pilot:
        run_graph_pilot(args.workers)
        return
    if args.graphs:
        build_graph_caches(args.graph, args.workers)
        return
    run_name = get_run_name(args)
    preds_path = PREDS_DIR / f"{run_name}.csv"
    print(f"run {run_name}: model={args.model} graph={args.graph} seed={args.seed}")
    if args.model == "b1":
        from tactigraph.baselines import predict_training_mean

        train, val = load_samples(args.workers)
        preds = predict_training_mean(train, val)
    elif args.model == "b2":
        preds = run_b2(args)
        if preds is None:  # --tune only searches the settings
            return
    elif args.model == "gnn":
        preds = run_gnn(args, run_name)
    else:
        raise SystemExit(f"Not implemented yet: --model {args.model}")
    write_predictions(preds["puzzle_id"], preds["y_pred"], preds_path)
    print(f"predictions -> {preds_path}")


if __name__ == "__main__":
    main()
