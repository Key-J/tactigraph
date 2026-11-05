"""Entry point for every experiment run.

Examples::

    uv run python run.py --data                    # download, build the splits
    uv run python run.py --describe 00sHx          # print one puzzle's graph in words
    uv run python run.py --pilot                   # graph sizes and speed on 5k puzzles
    uv run python run.py --graphs --graph g1       # build and cache the G1 graphs
    uv run python run.py --model b1                # baseline B1
    uv run python run.py --model b2 --tune         # B2: search LightGBM settings on validation
    uv run python run.py --model b2 --seed 0       # B2 with the chosen settings
    uv run python run.py --model gnn --tune        # search the GNN settings on G1 (resumable)
    uv run python run.py --evaluate                # score every prediction file
    uv run python run.py --analyze                 # error analysis tables and figures
    uv run python run.py --model gnn --graph g1 --seed 0
    uv run python run.py --model gnn --graph g1 --ablation norule --seed 0   # H1: no rule edges
    uv run python run.py --model gnn --graph g2 --branches random --seed 0   # G2, Random branches
    uv run python run.py --model b3-scratch --seed 0
    uv run python run.py --model gnn --graph g1 --ema --seed 0               # keep an average of the weights
    uv run python run.py --model gnn --graph g2 --train-size 300000 --mmap-graphs --seed 0   # cache larger than RAM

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
from tactigraph.evaluate import (
    align_predictions,
    breakdown_table,
    incomplete_models,
    keep_unscored_columns,
    keep_unscored_rows,
    plot_band_rmse,
    plot_model_comparison,
    plot_predicted_vs_true,
    plot_results_overview,
    read_predictions,
    run_family,
    score_ensembles,
    score_run,
    summarize_runs,
    write_predictions,
)

MODEL_CHOICES = ("b1", "b2", "b3", "b3-scratch", "gnn")
# Same as tactigraph.graphs.GRAPH_VARIANTS. Spelled out here because importing
# tactigraph.graphs (and tactigraph.baselines, which uses it) loads torch,
# which takes about a minute on some machines; commands that need no torch
# (--data, b1, --evaluate) import those modules only when they run.
GRAPH_CHOICES = ("g0", "g1", "g2")
# GNN input ablations (--ablation). H1 (norule) builds graphs without the rule
# edges, keeping every node feature. The others hide one group of node features
# from the model (TactiGraphGNN's masked_features, zeroed after standardization)
# and reuse the standard graphs: nomob the mobility counts, nodeg the
# rule-relation in/out-degrees (the edges stay), notime the time-step column.
ABLATIONS = ("norule", "nomob", "nodeg", "notime")
ABLATION_MASKS = {"nomob": ("mobility",), "nodeg": ("degree",), "notime": ("time_step",)}
# How the GNN builds its position vectors (--position-input; same as
# tactigraph.model.POSITION_INPUTS, spelled out so parsing needs no torch):
# pooled piece nodes (the default), plus frozen Maia-2's embedding of each
# position (hybrid), or Maia-2's embedding alone (maia, the hybrid's control).
# The run name gets -hybrid or -maiaonly after the graph variant.
POSITION_INPUT_CHOICES = ("graph", "hybrid", "maia")
POSITION_INPUT_NAMES = {"hybrid": "hybrid", "maia": "maiaonly"}
# GNN architecture variants (--arch), each one change to the model's settings
# (see tactigraph/model.py); they reuse the settings tuned for G1.
ARCH_VARIANTS = {
    "aggrmean": {"relation_aggr": "mean"},
    "aggrmax": {"relation_aggr": "max"},
    "gatv2": {"conv": "gatv2"},
    "jk": {"jumping_knowledge": True},
    "homogeneous": {"conv": "homogeneous"},  # one attention over all relations (relation type as an edge feature)
}
# Decay of the weight average that --ema keeps (tactigraph.train.WeightAverage):
# about the last 1,000 optimizer steps, 1.3 epochs of the 100k sample at batch size 128.
EMA_DECAY = 0.999

# Models in the band figure of --analyze (val_band_rmse.png), with their legend
# labels: the milestone runs (relations combined by max, weight averaging).
# The order sets the colors, the same as in the report figures below.
BAND_FIGURE_MODELS = {
    "g2-aggrmax-ema": "G2",
    "b3-ema": "B3",
    "g1-aggrmax-ema": "G1",
    "b2": "B2",
}
# The report's figures (--analyze, results/analysis/report_*.pdf): models in
# color order with (short, legend) labels, and the pair compared by theme and
# per puzzle (bars at 100k, circles and the error scatter at 300k).
REPORT_FIGURE_MODELS = {
    "g2-aggrmax-ema": ("G2", "G2 (Forcing)"),
    "b3-ema": ("B3", "B3 (fine-tuned)"),
    "g1-aggrmax-ema": ("G1", "G1"),
    "b2": ("B2", "B2"),
}
REPORT_PAIR = ("g2-aggrmax-ema", "b3-ema")
REPORT_PAIR_NAMES = ("G2", "B3")
REPORT_PAIR_MORE_DATA = ("g2-aggrmax-ema-n300k", "b3-ema-n300k")
RESULTS_DIR = Path(__file__).parent / "results"
PREDS_DIR = RESULTS_DIR / "preds"
TUNING_DIR = RESULTS_DIR / "tuning"


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command-line options of a run.

    Args:
        argv: Argument list to parse; ``None`` reads ``sys.argv``.

    Returns:
        The parsed options: ``data``, ``pilot``, ``graphs``, ``describe``,
        ``evaluate``, ``analyze``, ``figures``, ``model``, ``graph``, ``branches``,
        ``ablation``, ``arch``, ``tune``, ``ema``, ``train_size``,
        ``mmap_graphs``, ``graph_cache_dir``, ``seed`` and ``workers``.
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
        help="measure graph sizes, build speed and hop distances of G0, G1 and G2 on the first 5k training puzzles",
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
        "--analyze",
        action="store_true",
        help="error analysis of every prediction file on the validation subsample (results/analysis/)",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="draw the graph-construction figures for the example puzzle (results/figures/)",
    )
    parser.add_argument(
        "--explain",
        nargs="+",
        metavar="RUN",
        help=(
            "explainability (tactigraph.explain): for each run family (a run name without _seed<k>, e.g. "
            "g2-aggrmax-ema), score every saved seed on the validation subsample with parts of its graph removed "
            "(results/analysis/reliance_<run>.csv); 'b2' gives B2's SHAP values (results/analysis/b2_shap.csv)"
        ),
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
        "--branches",
        choices=("forcing", "random", "allreplies"),
        default="forcing",
        help=(
            "with --graph g2: how the alternatives at the solver's decisions are chosen (default: forcing); "
            "allreplies = forcing, plus every opponent reply when there are at most 6"
        ),
    )
    parser.add_argument(
        "--ablation",
        choices=ABLATIONS,
        help=(
            "GNN input ablation: norule = H1, no attacks/defends/x-ray edges (node features kept); "
            "nomob / nodeg / notime = the model does not see the mobility / rule-degree / time-step "
            "features (graphs unchanged)"
        ),
    )
    parser.add_argument(
        "--arch",
        choices=list(ARCH_VARIANTS),
        help=(
            "GNN architecture variant: aggrmean / aggrmax = mean / max instead of sum over relations, "
            "gatv2 = GATv2 attention per relation, jk = jumping-knowledge readout, "
            "homogeneous = one attention over all relations, the relation type as an edge feature"
        ),
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help=(
            "with --model b2, gnn (G1), b3 or b3-scratch: search the settings (B3: the learning rate) "
            "on the validation subsample and save the best (results/tuning/)"
        ),
    )
    parser.add_argument(
        "--ema",
        action="store_true",
        help=(
            "with --model gnn, b3 or b3-scratch: validate, early-stop and predict with an exponential "
            f"moving average of the weights (decay {EMA_DECAY}); runs are named e.g. g1-ema_seed0"
        ),
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=TRAIN_SAMPLE,
        metavar="N",
        help=(
            f"training puzzles (default: {TRAIN_SAMPLE:,}); every size is a nested sample, the first N "
            "of a fixed shuffle, and a non-default size adds -n<size> to the run name (e.g. g1-n300k_seed0)"
        ),
    )
    parser.add_argument(
        "--mmap-graphs",
        action="store_true",
        help=(
            "with --model gnn or --graphs: memory-map the graph caches instead of reading them into memory, "
            "for caches larger than RAM; same results; Linux only (forked loader workers)"
        ),
    )
    parser.add_argument(
        "--graph-cache-dir",
        type=Path,
        metavar="DIR",
        help=(
            "with --model gnn or --graphs: root folder of the graph caches (default: cache/graphs/); "
            "under WSL, a folder on the Linux file system makes --mmap-graphs fast"
        ),
    )
    parser.add_argument(
        "--position-input",
        choices=POSITION_INPUT_CHOICES,
        default="graph",
        help=(
            "with --model gnn: how each position vector is made: graph = pooled piece nodes (default); "
            "hybrid = plus frozen Maia-2's embedding of the position (tactigraph.hybrid); "
            "maia = Maia-2's embedding only, no message passing (the hybrid's control)"
        ),
    )
    parser.add_argument(
        "--move-maia",
        action="store_true",
        help=(
            "with --model gnn: add Maia-2's log-probability of each move at skill 1100/1500/1900 to the move "
            "edges' features (tactigraph.hybrid); run names get -maiamoves"
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="processes for CPU-bound steps (default: half the cores)",
    )
    args = parser.parse_args(argv)
    standalone = (
        args.data
        or args.pilot
        or args.graphs
        or args.evaluate
        or args.analyze
        or args.figures
        or args.describe
        or args.explain
    )
    if not standalone and args.model is None:
        parser.error("choose a model with --model, or a standalone step such as --data or --evaluate (see --help)")
    if args.ema and (args.model not in ("gnn", "b3", "b3-scratch") or args.tune):
        parser.error("--ema applies to training runs of --model gnn, b3 or b3-scratch (not to b1, b2 or --tune)")
    if args.train_size <= 0:
        parser.error("--train-size must be positive")
    if args.train_size != TRAIN_SAMPLE and (args.tune or (standalone and not args.graphs)):
        parser.error("--train-size applies to training runs and --graphs (searches stay on the default sample)")
    if (args.mmap_graphs or args.graph_cache_dir) and not (args.model == "gnn" or args.graphs):
        parser.error("--mmap-graphs and --graph-cache-dir apply to --model gnn and --graphs")
    if args.position_input != "graph" and (args.model != "gnn" or args.tune or args.mmap_graphs):
        parser.error("--position-input applies to training runs of --model gnn (not to --tune or --mmap-graphs)")
    if args.branches != "forcing" and args.graph != "g2":
        # otherwise ignored, and the run would be named (and overwrite) the plain G0/G1 run
        parser.error("--branches applies to --graph g2")
    if args.ablation and not (args.model == "gnn" or args.graphs):
        parser.error("--ablation applies to --model gnn and --graphs")
    if args.move_maia and (args.model != "gnn" or args.tune or args.mmap_graphs):
        parser.error("--move-maia applies to training runs of --model gnn (not to --tune or --mmap-graphs)")
    if args.move_maia and (args.position_input == "maia" or args.arch == "homogeneous"):
        parser.error("--move-maia needs piece message passing with per-relation convolutions")
    if args.ablation and args.position_input == "maia":
        parser.error("--ablation changes the piece graph, which --position-input maia does not use")
    return args


def get_run_name(args: argparse.Namespace) -> str:
    """Name a run; the name is also the stem of its prediction file.

    Args:
        args: Options from ``parse_args``.

    Returns:
        ``"<graph>_seed<seed>"`` for the GNN (e.g. ``g1_seed0``), with the
        ablation, architecture variant, non-default G2 branch policy or
        position input added when there is one (``g1-norule_seed0``,
        ``g1-aggrmean_seed0``, ``g2-random_seed0``, ``g2-hybrid_seed0``), otherwise ``"<model>_seed<seed>"`` (e.g.
        ``b2_seed0``). ``--ema`` adds ``-ema`` (``g1-ema_seed0``,
        ``b3-ema_seed0``), and a ``--train-size`` other than ``TRAIN_SAMPLE``
        adds it last (``g1-aggrmax-ema-n300k_seed0``, ``b2-n30k_seed0``).
    """
    if args.model == "gnn":
        prefix = args.graph
        if args.graph == "g2" and args.branches != "forcing":
            prefix += f"-{args.branches}"
        if args.position_input != "graph":
            prefix += f"-{POSITION_INPUT_NAMES[args.position_input]}"
        if args.move_maia:
            prefix += "-maiamoves"
        if args.ablation:
            prefix += f"-{args.ablation}"
        if args.arch:
            prefix += f"-{args.arch}"
    else:
        prefix = args.model
    if args.ema:
        prefix += "-ema"
    if args.train_size != TRAIN_SAMPLE:
        prefix += f"-n{sample_size_label(args.train_size)}"
    return f"{prefix}_seed{args.seed}"


def sample_size_label(n: int) -> str:
    """Write a sample size compactly for run names: 30000 -> ``"30k"``, 1000000 -> ``"1m"``, 12345 -> ``"12345"``.

    Args:
        n: Number of puzzles.

    Returns:
        The label.
    """
    if n % 1_000_000 == 0:
        return f"{n // 1_000_000}m"
    if n % 1_000 == 0:
        return f"{n // 1_000}k"
    return str(n)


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
    figure = plot_rating_histograms(puzzles, RESULTS_DIR / "data_rating_histograms.png")
    figure.savefig(RESULTS_DIR / "data_rating_histograms.pdf", facecolor="white")  # vector, for the report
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


# First-run GNN settings, used until a search has written
# results/tuning/gnn_best.json (see gnn_settings). Every GNN variant uses the
# same settings, so they share one hidden width.
GNN_SETTINGS = {
    "hidden": 128,
    "num_layers": 4,  # the pilot found over half of connected piece pairs more than 3 hops apart
    "heads": 4,
    "dropout": 0.1,
    "feed_forward": False,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "schedule": "none",
    "batch_size": 128,
    "max_epochs": 40,
    "patience": 5,
    # Architecture: the proposal's model (see ARCH_VARIANTS for the variants).
    "relation_aggr": "sum",
    "conv": "transformer",
    "jumping_knowledge": False,
    "masked_features": [],  # --ablation nomob / nodeg / notime (see ABLATION_MASKS)
    "position_input": "graph",  # --position-input (see POSITION_INPUT_CHOICES)
    "move_maia_levels": 0,  # --move-maia sets the number of Maia-2 skill levels
    "ema_decay": None,  # --ema sets EMA_DECAY
}
# The GNN search (run.py --model gnn --tune): tuned on G1, and the winner is
# reused for every GNN variant (decided 2026-11-01). The grid leans towards
# regularization because the first G1 run overfit after 7 epochs.
GNN_SEARCH_SPACE = {
    "dropout": [0.1, 0.2, 0.3],
    "weight_decay": [1e-4, 1e-3, 1e-2],
    "lr": [3e-4, 1e-3],
    "schedule": ["none", "cosine"],
    "hidden": [64, 128, 192],
    "num_layers": [3, 4],
    "feed_forward": [False, True],
}
GNN_SEARCH_MAX_EPOCHS = 30  # per trial, with early stopping (patience 5)
GNN_BEST_PATH = RESULTS_DIR / "tuning" / "gnn_best.json"
LOADER_WORKERS = 4  # processes assembling GNN batches (about 24 s of work per epoch)
LOGS_DIR = RESULTS_DIR / "logs"
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"

PILOT_SIZE = 5_000
# Tuning budget: the number of configurations every model's search tries
# (B2's LightGBM and the GNN), so all compared models are tuned equally.
TUNING_BUDGET = 20


def run_graph_pilot(workers: int) -> None:
    """Measure G0, G1 and G2 (Forcing) graphs on the first 5k training puzzles.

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


def ablation_switches(ablation, branches: str = "forcing") -> dict:
    """Keyword arguments of the graph builder for ``--ablation`` and ``--branches``.

    Only H1 (``norule``) changes the graphs. The feature ablations
    (``ABLATION_MASKS``: ``nomob``, ``nodeg``, ``notime``) use the standard
    graphs and hide columns inside the model instead (see ``run_gnn``), so
    they need no cache of their own. (Before 2026-11-05 ``nomob`` built
    graphs with zeroed mobility columns; the model saw the same thing.)

    Args:
        ablation: ``None`` or an ``--ablation`` value (``ABLATIONS``).
        branches: G2's branch policy, ``"forcing"``, ``"random"`` or ``"allreplies"``.

    Returns:
        ``{"mobility": True, "with_rule_edges": ..., "branch_policy": ...}``
        for ``tactigraph.graphs.load_or_build_graphs``.
    """
    return {"mobility": True, "with_rule_edges": ablation != "norule", "branch_policy": branches}


def graph_storage(args: argparse.Namespace) -> dict:
    """Where the graph caches live and how they are read (``--graph-cache-dir``, ``--mmap-graphs``).

    Prints the choice when it is not the default, and warns when memory-mapped
    caches sit under ``/mnt/``, a Windows drive in WSL, where mapped reads are
    slow.

    Args:
        args: Options from ``parse_args``.

    Returns:
        Keyword arguments for ``tactigraph.graphs.load_or_build_graphs``:
        ``mmap``, and ``cache_dir`` when one was given.
    """
    storage = {"mmap": args.mmap_graphs}
    if args.graph_cache_dir is not None:
        storage["cache_dir"] = args.graph_cache_dir.expanduser().resolve()
    if args.mmap_graphs or args.graph_cache_dir is not None:
        # the default root is tactigraph.graphs.CACHE_DIR (not imported here: it loads torch)
        root = storage.get("cache_dir", Path(__file__).resolve().parent / "cache" / "graphs")
        how = "memory-mapped" if args.mmap_graphs else "read into memory"
        print(f"graph caches: {root} ({how})", flush=True)
        if args.mmap_graphs and str(root).startswith("/mnt/"):
            print("warning: memory-mapped caches under /mnt/ are slow in WSL; use --graph-cache-dir", flush=True)
    return storage


def build_graph_caches(
    variant: str,
    workers: int,
    ablation=None,
    branches: str = "forcing",
    train_size: int = TRAIN_SAMPLE,
    storage: dict = None,
) -> None:
    """Build and cache the graphs every model run will load.

    Covers the training sample and the validation subsample (see
    ``load_samples``); files go under ``cache/graphs/`` or the folder given
    with ``--graph-cache-dir`` (see ``tactigraph.graphs.graph_cache_path``).
    Existing caches are reused.

    Args:
        variant: Graph variant, ``"g0"``, ``"g1"`` or ``"g2"``.
        workers: Processes for building the graphs.
        ablation: ``None``, or an ``--ablation`` value for an ablated variant.
        branches: G2's branch policy.
        train_size: Number of training puzzles (``--train-size``).
        storage: Keyword arguments from ``graph_storage`` (cache folder and
            memory-mapping); ``None`` for the defaults. With ``--mmap-graphs``
            the check after building reads almost nothing into memory.
    """
    import time

    from tactigraph.graphs import CACHE_DIR, graph_cache_path, load_or_build_graphs  # local import: loads torch

    storage = storage or {}
    train, val = load_samples(workers, train_size)
    for split, rows in (("train", train), ("val", val)):
        start = time.perf_counter()
        switches = ablation_switches(ablation, branches)
        graphs = load_or_build_graphs(rows, split, variant, processes=workers, **switches, **storage)
        count = len(graphs)
        del graphs  # free the training graphs before the validation ones are built
        path = graph_cache_path(split, len(rows), variant, cache_dir=storage.get("cache_dir", CACHE_DIR), **switches)
        # A cache is one file, or (G2 and every newer cache) parts named <stem>.part<k>.pt.
        files = [path] if path.exists() else sorted(path.parent.glob(f"{path.stem}.part*.pt"))
        size_gb = sum(file.stat().st_size for file in files) / 1e9
        seconds = time.perf_counter() - start
        where = path if path.exists() else f"{path.parent / path.stem}.part*.pt ({len(files)} parts)"
        print(f"{variant} {split}: {count:,} graphs, {size_gb:.2f} GB at {where} ({seconds:.0f} s)")


def load_samples(workers: int, train_size: int = TRAIN_SAMPLE) -> tuple:
    """Load the training sample and the validation subsample every model uses.

    Args:
        workers: Processes to use if the split table has to be built.
        train_size: Number of training puzzles (``--train-size``). Samples
            are nested: the first 30k puzzles of the 100k sample are the 30k
            sample, and so on, while the validation subsample never changes.

    Returns:
        ``(train, val)``: the first ``train_size`` training puzzles and the
        first ``VAL_SAMPLE`` validation puzzles that pass the filters (see
        ``tactigraph.data.select_puzzles``).
    """
    puzzles = load_puzzles(processes=workers)
    return select_puzzles(puzzles, "train", n=train_size), select_puzzles(puzzles, "val", n=VAL_SAMPLE)


def run_b2(args: argparse.Namespace):
    """Baseline B2: tune LightGBM, or train it with the tuned settings.

    With ``--tune``, tries ``TUNING_BUDGET`` configurations on the validation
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

    train, val = load_samples(args.workers, args.train_size)
    X_train = build_b2_features(train, "train", args.workers)
    X_val = build_b2_features(val, "val", args.workers)
    y_train, y_val = train["Rating"].to_numpy(dtype=float), val["Rating"].to_numpy(dtype=float)
    best_path = TUNING_DIR / "b2_best.json"
    if args.tune:
        best, results = tune_lightgbm(
            X_train, y_train, X_val, y_val, trials=TUNING_BUDGET, threads=args.workers
        )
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


def gnn_settings() -> tuple:
    """The settings a GNN run uses: the search's winner if it exists, else the first-run ones.

    Returns:
        ``(settings, source)``: the settings dict (``GNN_SETTINGS`` with the
        tuned values from ``results/tuning/gnn_best.json`` laid over it) and a
        short description of where they came from.
    """
    if GNN_BEST_PATH.exists():
        tuned = json.loads(GNN_BEST_PATH.read_text())
        return {**GNN_SETTINGS, **tuned}, f"tuned ({GNN_BEST_PATH.name})"
    return dict(GNN_SETTINGS), "first-run defaults (no search results yet)"


def load_graph_samples(
    variant: str,
    workers: int,
    ablation=None,
    branches: str = "forcing",
    train_size: int = TRAIN_SAMPLE,
    storage: dict = None,
) -> tuple:
    """Load the cached graphs of the training sample and validation subsample.

    Args:
        variant: Graph variant, ``"g0"`` or ``"g1"``.
        workers: Processes for building the graphs if a cache is missing.
        ablation: ``None``, or an ``--ablation`` value for an ablated variant.
        branches: G2's branch policy.
        train_size: Number of training puzzles (``--train-size``).
        storage: Keyword arguments from ``graph_storage`` (cache folder and
            memory-mapping); ``None`` for the defaults.

    Returns:
        ``(train_graphs, val_graphs, ratings)``: two ``PuzzleGraphs``
        datasets and the training ratings (NumPy array), which set the
        model's target mean and scale.
    """
    from tactigraph.graphs import load_or_build_graphs  # local import: loads torch

    storage = storage or {}
    train, val = load_samples(workers, train_size)
    switches = ablation_switches(ablation, branches)
    train_graphs = load_or_build_graphs(train, "train", variant, processes=workers, **switches, **storage)
    val_graphs = load_or_build_graphs(val, "val", variant, processes=workers, **switches, **storage)
    return train_graphs, val_graphs, train["Rating"].to_numpy(dtype=float)


def build_gnn(
    settings: dict, target_mean: float = 0.0, target_sd: float = 1.0, feature_stats=None, move_maia_stats=None
):
    """Build the relational graph transformer that a run's settings describe.

    Every place that makes a GNN from settings (training here, and reloading a
    checkpoint from its ``settings.json``) goes through this function, so the
    architecture variant, the masked input features and the position input
    are never dropped. Settings saved before an option existed get its
    default (e.g. no masked features).

    Args:
        settings: A dict with the keys of ``GNN_SETTINGS`` (e.g. from
            ``checkpoints/<run>/settings.json``).
        target_mean: Training mean of the ratings (when loading a checkpoint
            any value will do: the checkpoint holds the real one).
        target_sd: Training standard deviation of the ratings.
        feature_stats: ``feature_statistics`` of the training graphs, or
            ``None`` when the weights come from a checkpoint (which holds them).
        move_maia_stats: ``(mean, std)`` of the training move log-probabilities
            (``--move-maia``), or ``None`` when loading a checkpoint.

    Returns:
        A ``tactigraph.model.TactiGraphGNN`` on the CPU.
    """
    from tactigraph.model import TactiGraphGNN

    return TactiGraphGNN(
        hidden=settings["hidden"],
        num_layers=settings["num_layers"],
        heads=settings["heads"],
        dropout=settings["dropout"],
        feed_forward=settings["feed_forward"],
        relation_aggr=settings["relation_aggr"],
        conv=settings["conv"],
        jumping_knowledge=settings["jumping_knowledge"],
        masked_features=tuple(settings.get("masked_features", ())),
        position_input=settings.get("position_input", "graph"),
        move_maia_levels=settings.get("move_maia_levels", 0),
        move_maia_stats=move_maia_stats,
        target_mean=target_mean,
        target_sd=target_sd,
        feature_stats=feature_stats,
    )


def train_gnn(
    settings: dict, train_graphs, val_graphs, ratings, seed: int, checkpoint_path=None, move_maia_stats=None
) -> tuple:
    """Build and train one relational graph transformer.

    Args:
        settings: A dict with the keys of ``GNN_SETTINGS``.
        train_graphs: Training graphs (``PuzzleGraphs``).
        val_graphs: Validation graphs, used for early stopping.
        ratings: Training ratings, for the target mean and s.d.
        seed: Random seed (weight initialization, batch order, dropout).
        checkpoint_path: Where to save the best weights; ``None`` keeps them
            in memory only (used by the search).
        move_maia_stats: ``(mean, std)`` of the training move log-probabilities,
            for ``--move-maia`` runs.

    Returns:
        ``(model, history, val_loader)``: the model holding its best epoch's
        weights, the per-epoch history from ``train_model``, and the
        validation loader (for predictions).
    """
    from torch_geometric.loader import DataLoader

    from tactigraph.model import count_parameters, feature_statistics
    from tactigraph.train import device, set_seed, train_model

    set_seed(seed)
    model = build_gnn(settings, ratings.mean(), ratings.std(), feature_statistics(train_graphs), move_maia_stats)
    print(f"{count_parameters(model):,} parameters, training on {device}", flush=True)
    # Four loader workers assemble batches while the GPU trains. This is safe
    # for memory only because PuzzleGraphs.get does not cache graphs (PyG's
    # default does, and every worker then filled its own copy of the dataset).
    # Workers are forked, so with --mmap-graphs they share the mapped cache.
    loader_options = dict(num_workers=LOADER_WORKERS, persistent_workers=True)
    train_loader = DataLoader(train_graphs, batch_size=settings["batch_size"], shuffle=True, **loader_options)
    val_loader = DataLoader(val_graphs, batch_size=2 * settings["batch_size"], **loader_options)
    history = train_model(
        model,
        train_loader,
        val_loader,
        target_sd=ratings.std(),
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
        max_epochs=settings["max_epochs"],
        patience=settings["patience"],
        schedule=settings["schedule"],
        ema_decay=settings["ema_decay"],
        checkpoint_path=checkpoint_path,
    )
    return model, history, val_loader


def run_gnn(args: argparse.Namespace, run_name: str) -> pd.DataFrame:
    """Train the relational graph transformer on one graph variant.

    Uses the settings from ``gnn_settings`` (the search's winner once it
    exists), trains with early stopping on the validation subsample, saves the
    best weights and the settings to ``checkpoints/<run name>/`` and the
    per-epoch history to ``results/logs/<run name>.csv``.

    Args:
        args: Options from ``parse_args`` (``graph``, ``seed``, ``workers``).
        run_name: Name of the run, e.g. ``g1_seed0``.

    Returns:
        The predictions for the validation subsample (columns ``puzzle_id``,
        ``y_pred``).
    """
    from tactigraph.train import predict

    settings, source = gnn_settings()
    if args.arch:  # one architecture change on top of the (tuned) settings
        settings = {**settings, **ARCH_VARIANTS[args.arch]}
        source += f" + --arch {args.arch}"
    if args.ema:
        settings = {**settings, "ema_decay": EMA_DECAY}
        source += " + --ema"
    if args.ablation in ABLATION_MASKS:  # hide these node features from the model
        settings = {**settings, "masked_features": list(ABLATION_MASKS[args.ablation])}
        source += f" + --ablation {args.ablation}"
    if args.position_input != "graph":
        settings = {**settings, "position_input": args.position_input}
        source += f" + --position-input {args.position_input}"
    move_tables = move_stats = None
    if args.move_maia:
        from tactigraph.hybrid import SKILL_LEVELS

        settings = {**settings, "move_maia_levels": len(SKILL_LEVELS), "move_maia_elo": list(SKILL_LEVELS)}
        source += " + --move-maia"
        move_tables = maia_move_tables(args)
        train_log_probs = move_tables[0]["log_probs"].float()
        move_stats = (train_log_probs.mean(0), train_log_probs.std(0))
    print(f"{run_name}: settings {source}: {settings}", flush=True)
    # Maia-2 embeddings first: building them before the graphs are in memory keeps the peak low.
    tables = maia_embedding_tables(args) if args.position_input != "graph" else None
    train_graphs, val_graphs, ratings = load_graph_samples(
        args.graph, args.workers, args.ablation, args.branches, args.train_size, graph_storage(args)
    )
    if tables is not None:  # attach frozen Maia-2's embedding of every position node
        from tactigraph.hybrid import WithPositionEmbeddings

        train_graphs, val_graphs = WithPositionEmbeddings(train_graphs, tables[0]), WithPositionEmbeddings(
            val_graphs, tables[1]
        )
    if move_tables is not None:  # attach Maia-2's move probabilities to every move edge
        from tactigraph.hybrid import WithMoveProbabilities

        train_graphs = WithMoveProbabilities(train_graphs, move_tables[0])
        val_graphs = WithMoveProbabilities(val_graphs, move_tables[1])
    checkpoint_path = CHECKPOINT_DIR / run_name / "best.pt"
    model, history, val_loader = train_gnn(
        settings, train_graphs, val_graphs, ratings, args.seed, checkpoint_path, move_maia_stats=move_stats
    )
    (checkpoint_path.parent / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    history.to_csv(LOGS_DIR / f"{run_name}.csv", index=False)
    return predict(model, val_loader)


def maia_embedding_tables(args: argparse.Namespace) -> tuple:
    """Frozen Maia-2's embedding of every position node, for the training sample and the validation subsample.

    Computed once per sample with the pretrained backbone and cached under
    ``cache/maia_positions/`` (see ``tactigraph.hybrid``); the first build
    for the 100k G2 training sample takes about 20 minutes. ``run_gnn`` calls
    this before loading the graphs, to keep peak memory low, and then wraps
    the graphs with ``tactigraph.hybrid.WithPositionEmbeddings``.

    Args:
        args: Options from ``parse_args`` (``graph``, ``branches``,
            ``train_size``, ``workers``).

    Returns:
        ``(train_table, val_table)``, dicts from
        ``tactigraph.hybrid.load_or_build_position_embeddings``.
    """
    from tactigraph.hybrid import load_or_build_position_embeddings

    train, val = load_samples(args.workers, args.train_size)
    return tuple(
        load_or_build_position_embeddings(rows, split, args.graph, args.branches, processes=args.workers)
        for rows, split in ((train, "train"), (val, "val"))
    )


def maia_move_tables(args: argparse.Namespace) -> tuple:
    """Maia-2's log-probability of every move edge's move, for the training sample and the validation subsample.

    Computed once per sample (``tactigraph.hybrid.load_or_build_move_probabilities``,
    cached under ``cache/maia_moves/``) at the skill levels of
    ``tactigraph.hybrid.SKILL_LEVELS``, for the graph variant and branch
    policy of the run.

    Args:
        args: Options from ``parse_args`` (``graph``, ``branches``,
            ``train_size``, ``workers``).

    Returns:
        ``(train_table, val_table)``.
    """
    from tactigraph.hybrid import load_or_build_move_probabilities

    train, val = load_samples(args.workers, args.train_size)
    return tuple(
        load_or_build_move_probabilities(rows, split, args.graph, args.branches, processes=args.workers)
        for rows, split in ((train, "train"), (val, "val"))
    )


def tune_gnn(args: argparse.Namespace) -> None:
    """Search the GNN settings on G1: ``TUNING_BUDGET`` configurations, resumable.

    The configurations are drawn by ``sample_configurations`` from
    ``GNN_SEARCH_SPACE`` (search seed 0). Each is trained once, with seed 0,
    for at most ``GNN_SEARCH_MAX_EPOCHS`` epochs with early stopping on the
    validation subsample. Every finished trial is appended at once to
    ``results/tuning/gnn_search.csv`` (its history to
    ``results/tuning/gnn_trials/trial_<k>.csv``), and a rerun skips the
    trials already there, so an interrupted search loses at most one trial.
    When all trials are done, the best configuration (lowest validation RMSE)
    is written to ``results/tuning/gnn_best.json``, which every later GNN run
    uses.

    Args:
        args: Options from ``parse_args``; the search runs on G1 only.
    """
    import time

    import torch

    from tactigraph.model import count_parameters
    from tactigraph.train import append_trial, finished_trials, sample_configurations

    if args.graph != "g1" or args.ablation or args.arch:
        raise SystemExit("the GNN search runs on G1 (no ablation or variant); its result is reused for every GNN")
    search_path = TUNING_DIR / "gnn_search.csv"
    configurations = sample_configurations(GNN_SEARCH_SPACE, TUNING_BUDGET, seed=0)
    done = finished_trials(search_path)
    print(f"GNN search: {len(configurations)} configurations, {len(done)} already finished", flush=True)
    if len(done) < len(configurations):
        (TUNING_DIR / "gnn_trials").mkdir(parents=True, exist_ok=True)
        train_graphs, val_graphs, ratings = load_graph_samples("g1", args.workers, storage=graph_storage(args))
        for trial, configuration in enumerate(configurations):
            if trial in done:
                continue
            settings = {**GNN_SETTINGS, **configuration, "max_epochs": GNN_SEARCH_MAX_EPOCHS}
            print(f"trial {trial}: {configuration}", flush=True)
            start = time.perf_counter()
            model, history, _ = train_gnn(settings, train_graphs, val_graphs, ratings, seed=0)
            best = history.loc[history["val_rmse"].idxmin()]
            append_trial(
                search_path,
                {
                    "trial": trial,
                    **configuration,
                    "val_rmse": round(float(best["val_rmse"]), 2),
                    "best_epoch": int(best["epoch"]),
                    "epochs": len(history),
                    "minutes": round((time.perf_counter() - start) / 60, 1),
                    "parameters": count_parameters(model),
                },
            )
            history.to_csv(TUNING_DIR / "gnn_trials" / f"trial_{trial:02d}.csv", index=False)
            del model
            torch.cuda.empty_cache()
    results = pd.read_csv(search_path).sort_values("val_rmse")
    best_trial = int(results.iloc[0]["trial"])
    GNN_BEST_PATH.write_text(json.dumps(configurations[best_trial], indent=2) + "\n")
    print(results.head(5).to_string(index=False))
    print(f"best: trial {best_trial} -> {GNN_BEST_PATH}")


# First-run B3 settings (provisional), used until a B3 search has written
# results/tuning/<model>_best.json. The loop budget matches the GNN search (at
# most 30 epochs, patience 5); fine-tuning starts at Maia-2's own training
# learning rate, the from-scratch control at a higher one.
B3_SETTINGS = {
    "lr": {"b3": 1e-4, "b3-scratch": 3e-4},
    "weight_decay": 1e-5,
    "dropout": 0.1,
    "aux_weight": 0.1,
    "gru_hidden": 512,
    "batch_size": 128,
    "max_epochs": 30,
    "patience": 5,
    "schedule": "none",
    "ema_decay": None,  # --ema sets EMA_DECAY
}
# B3's search (run.py --model b3|b3-scratch --tune; decided 2026-11-04): the
# learning rate only, the setting that matters most when fine-tuning (at 1e-4
# the fine-tuned runs peaked by epoch 3 and predicted 47 points too low on
# average); the other settings stay as in B3_SETTINGS. Each variant has its own
# grid around its first-run value, since fine-tuning a pretrained network wants
# smaller steps than training from scratch. Trials train with the weight average
# (EMA_DECAY), as the final runs do, and stop after B3_SEARCH_PATIENCE epochs
# without improvement (the final runs keep B3_SETTINGS' patience of 5).
B3_LR_GRID = {"b3": [1e-5, 3e-5, 1e-4], "b3-scratch": [1e-4, 3e-4, 1e-3]}
B3_SEARCH_PATIENCE = 3


def b3_settings(model: str) -> tuple:
    """The settings a B3 run uses: its search's winner if it exists, else the first-run ones.

    Args:
        model: ``"b3"`` or ``"b3-scratch"``.

    Returns:
        ``(settings, source)``: the settings dict and where it came from.
    """
    settings = {**B3_SETTINGS, "lr": B3_SETTINGS["lr"][model]}
    best_path = TUNING_DIR / f"{model}_best.json"
    if best_path.exists():
        return {**settings, **json.loads(best_path.read_text())}, f"tuned ({best_path.name})"
    return settings, "first-run defaults (no search results yet)"


def train_b3(settings: dict, model_name: str, train, val, seed: int, checkpoint_path=None) -> tuple:
    """Build and train one B3 network (Maia-2 + bidirectional GRU).

    Args:
        settings: A dict with the keys of ``B3_SETTINGS`` (``lr`` a number).
        model_name: ``"b3"`` (start from the pretrained weights) or
            ``"b3-scratch"``.
        train: Training puzzles (rows of the puzzle table).
        val: Validation puzzles, used for early stopping.
        seed: Random seed.
        checkpoint_path: Where to save the best weights; ``None`` keeps them
            in memory only (used by the search).

    Returns:
        ``(model, history, val_loader)``.
    """
    from tactigraph.maia import MaiaGRU, MaiaPuzzles, maia_loader
    from tactigraph.model import count_parameters
    from tactigraph.train import device, set_seed, train_model

    ratings = train["Rating"].to_numpy(dtype=float)
    train_loader = maia_loader(MaiaPuzzles(train), settings["batch_size"], shuffle=True, workers=LOADER_WORKERS)
    val_loader = maia_loader(MaiaPuzzles(val), 2 * settings["batch_size"], workers=LOADER_WORKERS)
    set_seed(seed)
    model = MaiaGRU(
        pretrained=model_name == "b3",
        target_mean=ratings.mean(),
        target_sd=ratings.std(),
        gru_hidden=settings["gru_hidden"],
        dropout=settings["dropout"],
        aux_weight=settings["aux_weight"],
    )
    print(f"{count_parameters(model):,} parameters, training on {device}", flush=True)
    history = train_model(
        model,
        train_loader,
        val_loader,
        target_sd=ratings.std(),
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
        max_epochs=settings["max_epochs"],
        patience=settings["patience"],
        schedule=settings["schedule"],
        ema_decay=settings["ema_decay"],
        checkpoint_path=checkpoint_path,
    )
    return model, history, val_loader


def run_b3(args: argparse.Namespace, run_name: str) -> pd.DataFrame:
    """Baseline B3: Maia-2 + bidirectional GRU, fine-tuned (``b3``) or from scratch (``b3-scratch``).

    Trains with the shared loop (``tactigraph.train.train_model``), the
    model's auxiliary Maia-2 cross-entropy added to the loss, early stopping
    on the validation subsample, with the settings from ``b3_settings``.
    Saves the best weights and the settings to ``checkpoints/<run name>/``
    and the per-epoch history to ``results/logs/<run name>.csv``.

    Args:
        args: Options from ``parse_args`` (``model``, ``seed``, ``workers``).
        run_name: Name of the run, e.g. ``b3_seed0``.

    Returns:
        The predictions for the validation subsample (columns ``puzzle_id``,
        ``y_pred``).
    """
    from tactigraph.train import predict

    settings, source = b3_settings(args.model)
    if args.ema:
        settings = {**settings, "ema_decay": EMA_DECAY}
        source += " + --ema"
    print(f"{run_name}: settings {source}: {settings}", flush=True)
    train, val = load_samples(args.workers, args.train_size)
    checkpoint_path = CHECKPOINT_DIR / run_name / "best.pt"
    model, history, val_loader = train_b3(settings, args.model, train, val, args.seed, checkpoint_path)
    (checkpoint_path.parent / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    history.to_csv(LOGS_DIR / f"{run_name}.csv", index=False)
    return predict(model, val_loader)


def tune_b3(args: argparse.Namespace) -> None:
    """Search B3's learning rate (``b3`` or ``b3-scratch``) over ``B3_LR_GRID``, resumable.

    Works like ``tune_gnn``: each learning rate is trained once with seed 0,
    the weight average and early stopping (``B3_SEARCH_PATIENCE``) on the
    validation subsample, from the first-run settings otherwise; every
    finished trial is appended at once to ``results/tuning/<model>_search.csv``
    (history in ``results/tuning/<model>_trials/``), a rerun skips finished
    trials, and the winner is written to ``results/tuning/<model>_best.json``,
    which later B3 runs use (``b3_settings``).

    Args:
        args: Options from ``parse_args`` (``model``, ``workers``).
    """
    import time

    import torch

    from tactigraph.model import count_parameters
    from tactigraph.train import append_trial, finished_trials

    search_path = TUNING_DIR / f"{args.model}_search.csv"
    configurations = [{"lr": lr} for lr in B3_LR_GRID[args.model]]
    done = finished_trials(search_path)
    print(f"{args.model} search: {len(configurations)} configurations, {len(done)} already finished", flush=True)
    if len(done) < len(configurations):
        (TUNING_DIR / f"{args.model}_trials").mkdir(parents=True, exist_ok=True)
        train, val = load_samples(args.workers)
        # the first-run settings, trained as the final runs are but with a shorter patience
        base = {**B3_SETTINGS, "ema_decay": EMA_DECAY, "patience": B3_SEARCH_PATIENCE}
        for trial, configuration in enumerate(configurations):
            if trial in done:
                continue
            settings = {**base, **configuration}
            print(f"trial {trial}: {configuration}", flush=True)
            start = time.perf_counter()
            model, history, _ = train_b3(settings, args.model, train, val, seed=0)
            best = history.loc[history["val_rmse"].idxmin()]
            append_trial(
                search_path,
                {
                    "trial": trial,
                    **configuration,
                    "val_rmse": round(float(best["val_rmse"]), 2),
                    "best_epoch": int(best["epoch"]),
                    "epochs": len(history),
                    "minutes": round((time.perf_counter() - start) / 60, 1),
                    "parameters": count_parameters(model),
                },
            )
            history.to_csv(TUNING_DIR / f"{args.model}_trials" / f"trial_{trial:02d}.csv", index=False)
            del model
            torch.cuda.empty_cache()
    results = pd.read_csv(search_path).sort_values("val_rmse")
    best_trial = int(results.iloc[0]["trial"])
    (TUNING_DIR / f"{args.model}_best.json").write_text(json.dumps(configurations[best_trial], indent=2) + "\n")
    print(results.head(5).to_string(index=False))


def _recorded_table(name: str):
    """A result table under ``results/`` as last written, or ``None`` if there is none."""
    path = RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def evaluate_all(workers: int) -> pd.DataFrame:
    """Score every prediction file in ``results/preds/`` on the validation subsample.

    Writes four tables under ``results/``: ``metrics_val.csv`` (one row per
    run), ``metrics_val_summary.csv`` (mean and s.d. over the seeds of each
    model), ``metrics_val_ensembles.csv`` (each model with two or more seeds,
    its seeds' predictions averaged per puzzle) and ``metrics_val_bands.csv``
    (RMSE by rating band, per run).

    The tables are shared through git but prediction files are not, so the
    tables are updated, not rewritten: runs with a prediction file here are
    (re)scored, and the recorded rows of runs scored on another machine are
    kept (``evaluate.keep_unscored_rows``). The summary is recomputed from
    all per-run rows, rounded as written, so it comes out the same on every
    machine. A model with only some of its seeds here keeps its recorded
    ensemble.

    Args:
        workers: Processes to use if the split table has to be built.

    Returns:
        The per-model summary table.
    """
    paths = sorted(PREDS_DIR.glob("*.csv"))
    if not paths:
        raise SystemExit(f"no prediction files in {PREDS_DIR}")
    _, val = load_samples(workers)
    rows, bands = {}, []
    for path in paths:
        metrics, by_band = score_run(path, val)
        rows[path.stem] = metrics
        bands.append(by_band.reset_index(names="band").assign(run=path.stem))
    scored = pd.DataFrame.from_dict(rows, orient="index").rename_axis("run").reset_index().round(4)
    metrics = keep_unscored_rows(_recorded_table("metrics_val.csv"), scored, "run").set_index("run")
    partial = incomplete_models([path.stem for path in paths], metrics.index)
    for model, (here, every) in partial.items():
        print(f"note: only {here} of {model}'s {every} seeds have prediction files here; its recorded ensemble is kept")
    summary = summarize_runs(metrics)
    ensembles = score_ensembles([path for path in paths if run_family(path.stem) not in partial], val)
    ensembles = keep_unscored_rows(_recorded_table("metrics_val_ensembles.csv"), ensembles.reset_index(), "model")
    ensembles = ensembles.set_index("model")
    bands = pd.concat(bands)[["run", "band", "n", "rmse", "mae", "bias"]].round(1)
    bands = keep_unscored_rows(_recorded_table("metrics_val_bands.csv"), bands, "run")
    metrics.to_csv(RESULTS_DIR / "metrics_val.csv")
    summary.round(2).to_csv(RESULTS_DIR / "metrics_val_summary.csv")
    ensembles.round(2).to_csv(RESULTS_DIR / "metrics_val_ensembles.csv")
    bands.to_csv(RESULTS_DIR / "metrics_val_bands.csv", index=False)
    print(summary.round(1).to_string())
    if not ensembles.empty:
        print("\nseed ensembles (predictions averaged per puzzle):")
        print(ensembles.round(1).to_string())
    print(f"metric tables -> {RESULTS_DIR}")
    return summary


ANALYSIS_DIR = RESULTS_DIR / "analysis"


FIGURES_DIR = RESULTS_DIR / "figures"


def draw_figures() -> None:
    """Draw the figures that explain the graph construction (``tactigraph.figures``).

    Writes PDF and PNG versions to ``results/figures/``: the positions of G0,
    G1 and G2 for the example puzzle, the rule edges inside one position, and
    the whole G1 graph over time. Each is computed from the graph builder, so
    rerunning this after a builder change keeps the figures in step.
    """
    from tactigraph.figures import make_figures  # local import: loads torch and matplotlib

    for path in make_figures(FIGURES_DIR):
        print(f"figure -> {path}")


def analyze_validation(workers: int) -> None:
    """Break every model's validation error down by group of puzzles, with figures.

    Uses every prediction file in ``results/preds/`` (seeds of one model are
    averaged). Writes to ``results/analysis/``:

    * ``val_by_band.csv``, ``val_by_solution_plies.csv``, ``val_by_solver.csv``
      and ``val_by_themes.csv`` (themes with at least 200 puzzles): the number
      of puzzles and each model's RMSE and bias per group;
    * ``val_band_rmse.png`` (RMSE by rating band for the models in
      ``BAND_FIGURE_MODELS``) and ``val_pred_vs_true.png`` (predicted
      against true rating for B2 and G1, seed 0);
    * the report's figures, at their printed size: ``report_results.pdf``
      (learning curve and RMSE by rating band for ``REPORT_FIGURE_MODELS``,
      from ``metrics_val_summary.csv``, so run ``--evaluate`` first) and
      ``report_g2_vs_b3.pdf`` (``REPORT_PAIR``'s RMSE difference by theme,
      and the per-puzzle errors of ``REPORT_PAIR_MORE_DATA``, which needs
      those two runs' seed-0 prediction files here).

    Like ``evaluate_all``, this updates the shared tables instead of
    rewriting them: the columns of models with prediction files here are
    recomputed, the recorded columns of other models are kept
    (``evaluate.keep_unscored_columns``), and the band figure is drawn from
    the merged table. A model with only some of its seeds here (judged
    against ``metrics_val.csv``, so run ``--evaluate`` first) keeps its
    recorded columns. The scatter figure needs B2's and G1's seed-0 files and
    is otherwise left as it is.

    Args:
        workers: Processes to use if the split table has to be built.
    """
    recorded = _recorded_table("metrics_val.csv")
    partial = incomplete_models(
        [path.stem for path in PREDS_DIR.glob("*.csv")], [] if recorded is None else recorded["run"]
    )
    paths = sorted(path for path in PREDS_DIR.glob("*.csv") if run_family(path.stem) not in partial)
    for model, (here, every) in partial.items():
        print(f"note: only {here} of {model}'s {every} seeds have prediction files here; its recorded columns are kept")
    if not paths:
        raise SystemExit(f"no model has all its prediction files in {PREDS_DIR}")
    _, val = load_samples(workers)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    for by, min_count in (("band", 1), ("solution_plies", 1), ("solver", 1), ("themes", 200)):
        path = ANALYSIS_DIR / f"val_by_{by}.csv"
        recorded = pd.read_csv(path, index_col=0) if path.exists() else None
        tables[by] = keep_unscored_columns(recorded, breakdown_table(val, paths, by, min_count))
        tables[by].round(1).to_csv(path, index_label=by)
    models = [m for m in BAND_FIGURE_MODELS if f"rmse_{m}" in tables["band"].columns]
    plot_band_rmse(tables["band"], models, ANALYSIS_DIR / "val_band_rmse.png", labels=BAND_FIGURE_MODELS)
    seed0 = {m: PREDS_DIR / f"{m}_seed0.csv" for m in ("b2", "g1") if (PREDS_DIR / f"{m}_seed0.csv").exists()}
    if len(seed0) == 2:
        plot_predicted_vs_true(val, seed0, ANALYSIS_DIR / "val_pred_vs_true.png")
    else:
        print("val_pred_vs_true.png left as it is: it needs b2_seed0.csv and g1_seed0.csv here")
    summary = _recorded_table("metrics_val_summary.csv")
    if summary is not None:
        plot_results_overview(summary.set_index("run"), tables["band"], REPORT_FIGURE_MODELS,
                              ANALYSIS_DIR / "report_results.pdf")
    pair_files = [PREDS_DIR / f"{family}_seed0.csv" for family in REPORT_PAIR_MORE_DATA]
    if all(path.exists() for path in pair_files):
        errors = []
        for path in pair_files:  # prediction minus rating, puzzle by puzzle
            y_true, y_pred = align_predictions(read_predictions(path), val)
            errors.append(y_pred - y_true)
        plot_model_comparison(tables["themes"], REPORT_PAIR, errors, REPORT_PAIR_NAMES,
                              pair_more_data=REPORT_PAIR_MORE_DATA, path=ANALYSIS_DIR / "report_g2_vs_b3.pdf")
    else:
        print(f"report_g2_vs_b3.pdf left as it is: it needs {', '.join(path.name for path in pair_files)} here")
    print(tables["band"].round(1).to_string())
    print(f"analysis tables and figures -> {ANALYSIS_DIR}")


def family_inputs(family: str) -> dict:
    """The graphs a GNN run family was trained on, read from its name.

    Args:
        family: A run name without ``_seed<k>``, e.g. ``g2-random-aggrmax-ema``.

    Returns:
        ``{"variant": ..., "branches": ..., "ablation": ...}``: the graph
        variant, G2's branch policy and ``"norule"`` for H1 (the only
        ablation that changes the graphs; the feature masks and the position
        input come from the run's ``settings.json``).

    Raises:
        SystemExit: If the name does not start with a graph variant.
    """
    tokens = family.split("-")
    if tokens[0] not in GRAPH_CHOICES:
        raise SystemExit(f"{family}: a GNN run family starts with one of {GRAPH_CHOICES}")
    return {
        "variant": tokens[0],
        "branches": next((policy for policy in ("random", "allreplies") if policy in tokens), "forcing"),
        "ablation": "norule" if "norule" in tokens else None,
    }


def explain_runs(families: list, workers: int) -> None:
    """Explainability for saved runs (``--explain``): GNN reliance, or B2's SHAP values.

    For a GNN family, every checkpoint ``checkpoints/<family>_seed<k>/`` is
    rebuilt from its ``settings.json`` (``build_gnn``) and scored on the
    validation subsample under the conditions of
    ``tactigraph.explain.relation_reliance`` (G2 families also on the G1
    graphs of the same puzzles, i.e. without branches). The intact model must
    reproduce the run's validation RMSE in ``results/metrics_val.csv``
    (within 0.05), or the step stops. Writes
    ``results/analysis/reliance_<family>.csv`` (one row per seed and
    condition) and prints the mean and s.d. over seeds. ``b2`` retrains B2's
    seed 0 with its tuned settings, checks it reproduces the saved
    predictions, and writes ``results/analysis/b2_shap.csv``.

    Args:
        families: Run families, e.g. ``["g2-aggrmax-ema", "b2"]``.
        workers: Processes for loading or building caches.
    """
    import torch

    from tactigraph.explain import relation_reliance
    from tactigraph.graphs import load_or_build_graphs
    from tactigraph.train import device

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    _, val = load_samples(workers)
    metrics_path = RESULTS_DIR / "metrics_val.csv"
    recorded_rmse = pd.read_csv(metrics_path).set_index("run")["rmse"].to_dict() if metrics_path.exists() else {}
    for family in families:
        if family == "b2":
            explain_b2(workers)
            continue
        checkpoints = sorted(CHECKPOINT_DIR.glob(f"{family}_seed*/best.pt"))
        if not checkpoints:
            raise SystemExit(f"no checkpoints/{family}_seed*/best.pt")
        inputs = family_inputs(family)
        switches = ablation_switches(inputs["ablation"], inputs["branches"])
        graphs = load_or_build_graphs(val, "val", inputs["variant"], processes=workers, **switches)
        g1_graphs = None
        if inputs["variant"] == "g2":  # the same puzzles without branches (G2's main line is G1's graph)
            g1_graphs = load_or_build_graphs(val, "val", "g1", processes=workers, **switches)
        tables = []
        for checkpoint in checkpoints:
            settings = json.loads((checkpoint.parent / "settings.json").read_text())
            model = build_gnn(settings)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
            model.to(device)
            scored, branchless = graphs, g1_graphs
            if model.position_input != "graph":
                from tactigraph.hybrid import WithPositionEmbeddings, load_or_build_position_embeddings

                table = load_or_build_position_embeddings(val, "val", inputs["variant"], inputs["branches"], workers)
                scored = WithPositionEmbeddings(graphs, table)
                if g1_graphs is not None:
                    g1_table = load_or_build_position_embeddings(val, "val", "g1", processes=workers)
                    branchless = WithPositionEmbeddings(g1_graphs, g1_table)
            if model.move_maia_levels:  # the run's Maia-2 move probabilities on every move edge
                from tactigraph.hybrid import WithMoveProbabilities, load_or_build_move_probabilities

                moves = load_or_build_move_probabilities(val, "val", inputs["variant"], inputs["branches"], workers)
                scored = WithMoveProbabilities(scored, moves)
                if branchless is not None:
                    g1_moves = load_or_build_move_probabilities(val, "val", "g1", processes=workers)
                    branchless = WithMoveProbabilities(branchless, g1_moves)
            result = relation_reliance(model, scored, branchless, num_workers=4)
            result.insert(0, "run", checkpoint.parent.name)
            # The intact model must reproduce the run's recorded validation RMSE.
            recorded = recorded_rmse.get(checkpoint.parent.name)
            intact = float(result.loc[result["condition"] == "nothing removed", "rmse"].iloc[0])
            if recorded is not None and abs(intact - recorded) > 0.05:
                raise SystemExit(f"{checkpoint.parent.name}: rebuilt model scores {intact:.2f}, recorded {recorded:.2f}")
            tables.append(result)
            print(result.round(1).to_string(index=False), flush=True)
            del model
        out = pd.concat(tables, ignore_index=True)
        path = ANALYSIS_DIR / f"reliance_{family}.csv"
        out.to_csv(path, index=False)
        summary = out.groupby("condition", sort=False)[["rmse", "increase"]].agg(["mean", "std"]).round(1)
        print(f"{family}: mean (s.d.) over {len(checkpoints)} seeds -> {path}\n{summary.to_string()}", flush=True)


def explain_b2(workers: int) -> None:
    """B2's SHAP values on the validation subsample (``--explain b2``).

    Retrains seed 0 with the tuned settings (``results/tuning/b2_best.json``;
    LightGBM is deterministic for a given seed), checks its predictions equal
    ``results/preds/b2_seed0.csv``, and writes the mean absolute SHAP value of
    every feature to ``results/analysis/b2_shap.csv``.

    Args:
        workers: Threads for LightGBM and processes for the feature cache.

    Raises:
        SystemExit: If the retrained model does not reproduce the saved predictions.
    """
    import numpy as np

    from tactigraph.baselines import build_b2_features, predict_lightgbm, train_lightgbm
    from tactigraph.explain import shap_importance

    train, val = load_samples(workers)
    X_train, X_val = build_b2_features(train, "train", workers), build_b2_features(val, "val", workers)
    y_train, y_val = train["Rating"].to_numpy(dtype=float), val["Rating"].to_numpy(dtype=float)
    params = json.loads((TUNING_DIR / "b2_best.json").read_text())
    model = train_lightgbm(X_train, y_train, X_val, y_val, params, seed=0, threads=workers)
    saved = pd.read_csv(PREDS_DIR / "b2_seed0.csv", dtype={"puzzle_id": str}).set_index("puzzle_id")
    saved = saved.loc[val["PuzzleId"].astype(str), "y_pred"].to_numpy()  # in the validation order
    gap = float(np.abs(predict_lightgbm(model, X_val) - saved).max())
    if gap > 0.01:  # the CSV keeps two decimals
        raise SystemExit(f"retrained B2 differs from results/preds/b2_seed0.csv by up to {gap:.3f}")
    table = shap_importance(model, X_val)
    path = ANALYSIS_DIR / "b2_shap.csv"
    table.to_csv(path, index=False)
    print(f"B2 SHAP (reproduces b2_seed0 within {gap:.4f}) -> {path}\n{table.head(20).round(1).to_string(index=False)}")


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
    if args.analyze:
        analyze_validation(args.workers)
        return
    if args.figures:
        draw_figures()
        return
    if args.explain:
        explain_runs(args.explain, args.workers)
        return
    if args.describe:
        describe_puzzle(args.describe, args.graph)
        return
    if args.pilot:
        run_graph_pilot(args.workers)
        return
    if args.graphs:
        build_graph_caches(
            args.graph, args.workers, args.ablation, args.branches, args.train_size, graph_storage(args)
        )
        return
    run_name = get_run_name(args)
    preds_path = PREDS_DIR / f"{run_name}.csv"
    print(f"run {run_name}: model={args.model} graph={args.graph} seed={args.seed} train_size={args.train_size:,}")
    if args.model == "b1":
        from tactigraph.baselines import predict_training_mean

        train, val = load_samples(args.workers, args.train_size)
        preds = predict_training_mean(train, val)
    elif args.model == "b2":
        preds = run_b2(args)
        if preds is None:  # --tune only searches the settings
            return
    elif args.model == "gnn":
        if args.tune:  # --tune only searches the settings
            tune_gnn(args)
            return
        preds = run_gnn(args, run_name)
    elif args.model in ("b3", "b3-scratch"):
        if args.tune:  # --tune only searches the settings
            tune_b3(args)
            return
        preds = run_b3(args, run_name)
    else:
        raise SystemExit(f"Not implemented yet: --model {args.model}")
    write_predictions(preds["puzzle_id"], preds["y_pred"], preds_path)
    print(f"predictions -> {preds_path}")


if __name__ == "__main__":
    main()
