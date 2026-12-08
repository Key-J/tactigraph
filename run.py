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
    uv run python run.py --predict-test --check-on-val --mmap-graphs --graph-cache-dir ~/caches   # check on validation
    uv run python run.py --predict-test --mmap-graphs --graph-cache-dir ~/caches  # once, at the end: the test sets
    uv run python run.py --evaluate-test               # once, after that: score them

``--data`` downloads the puzzles and builds the splits (once; later runs
reuse them), then writes the split sizes, the rating histograms and the
label-noise estimates to ``results/``. Each model run trains on the 100k
training sample and writes its predictions for the 30k validation subsample to
``results/preds/<run name>.csv`` with columns ``puzzle_id, y_pred``.
``--evaluate`` scores every such file with ``tactigraph.evaluate`` and writes
the metric tables to ``results/``. The two held-out test sets are scored only
once, at the end of the project: ``--predict-test`` predicts them with every
run of ``TEST_MODELS`` (into ``results/preds_test/``, without computing any
metric), and ``--evaluate-test`` scores those predictions once.
"""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import pandas as pd

from tactigraph.data import (
    MAX_RATING_DEVIATION,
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
    label_noise_diagnostics,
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
# Explorations on top of G2 + move probabilities (--exp; run after the test
# step, validation only; results in PROGRESS.md, 2026-12-05). Each is one change: settings laid
# over the run's settings, and/or how the Maia-2 move table is built. Run names
# get -x<name> after -maiamoves.
EXPERIMENTS = {
    "lr3e-4": {"settings": {"lr": 3e-4}},
    "summary": {"settings": {"maia_summary": True}},  # puzzle-level summary of the move probabilities
    "policy": {"policy": True},  # entropy, margin and rank of each move in Maia-2's distribution
    "elo2300": {"levels": (1100, 1500, 1900, 2300)},  # one more skill level, Maia-2's top bucket
}

# Decay of the weight average that --ema keeps (tactigraph.train.WeightAverage):
# about the last 1,000 optimizer steps, 1.3 epochs of the 100k sample at batch size 128.
EMA_DECAY = 0.999

# Models in the band figure of --analyze (val_band_rmse.png), with their legend
# labels: the main reported runs (relations combined by max, weight averaging).
# The order sets the colors, the same as in the paper-size figures below.
BAND_FIGURE_MODELS = {
    "g2-aggrmax-ema": "G2",
    "b3-ema": "B3",
    "g1-aggrmax-ema": "G1",
    "b2": "B2",
}
# The paper-size "report" figures (--analyze, results/analysis/report_*.pdf;
# see REPORT_WIDTH in tactigraph.evaluate): models in color order with
# (short, legend) labels, and the pair compared by theme and per puzzle (bars
# at 100k, circles and the error scatter at 300k).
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

# The runs scored on the held-out test sets (decided 2026-11-18, PROGRESS): the
# main models of both families at 100k, three seeds each, and the 300k runs.
# Every one is predicted on both test sets, and nothing else is.
TEST_MODELS = {
    "b1": (0,),
    "b2": (0, 1, 2),
    "g0-aggrmax-ema": (0, 1, 2),
    "g1-aggrmax-ema": (0, 1, 2),
    "g2-aggrmax-ema": (0, 1, 2),
    "b3-ema": (0, 1, 2),
    "g1-maiamoves-aggrmax-ema": (0, 1, 2),
    "g2-maiamoves-aggrmax-ema": (0, 1, 2),
    "b2-n300k": (0, 1, 2),
    "g1-aggrmax-ema-n300k": (0,),
    "g2-aggrmax-ema-n300k": (0,),
    "b3-ema-n300k": (0, 1, 2),
    "g2-maiamoves-aggrmax-ema-n300k": (0, 1, 2),
}
# Model pairs for the check that the Maia-2-based models keep their advantage on
# new puzzles (tactigraph.heldout.pair_gaps): the gap is the first model's RMSE
# minus the second's, on each test set.
TEST_PAIRS = (
    ("b3-ema", "g2-aggrmax-ema"),
    ("g2-maiamoves-aggrmax-ema", "g2-aggrmax-ema"),
    ("g2-maiamoves-aggrmax-ema", "b3-ema"),
    ("g2-maiamoves-aggrmax-ema-n300k", "b3-ema-n300k"),
)
# Equal-weight averages of a graph model and B3, pre-registered on 2026-12-04
# (PROGRESS, tag `prereg`): (model_a, model_b, seeds), each seed k of model_a
# averaged with seed k of model_b. G2 + B3 at 300k (seed 0) is the validation
# result 194.9; scored on validation and on both test sets by --evaluate-test
# (tactigraph.heldout.average_metrics).
TEST_AVERAGES = (
    ("g2-aggrmax-ema-n300k", "b3-ema-n300k", (0,)),
    ("g2-aggrmax-ema", "b3-ema", (0, 1, 2)),
    ("g2-maiamoves-aggrmax-ema", "b3-ema", (0, 1, 2)),
    ("g2-maiamoves-aggrmax-ema-n300k", "b3-ema-n300k", (0, 1, 2)),
)
TEST_THEME_MIN_COUNT = 1000  # themes (and pair-gap strata) need this many test puzzles
TEST_PREDS_DIR = RESULTS_DIR / "preds_test"
PREDICTION_TOLERANCE = 0.01  # B2 retrained on the CPU: exact up to the files' two decimals
# A checkpoint reloaded for the test step must reproduce its validation
# predictions within this many rating points. GPU arithmetic moves them by a few
# hundredths to a few tenths (cuDNN may use TF32 in Maia-2's convolutions,
# kernels depend on the batch size, and some runs were trained on another GPU);
# a wrong input, a misaligned table or a wrong checkpoint moves them by tens of
# points. Raised from 0.5 on 2026-12-04: the first full check had every GNN
# within 0.006 and B1/B2 within 0.005, but four B3 runs trained on another
# GPU at 0.55-0.58.
CHECKPOINT_TOLERANCE = 1.0


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command-line options of a run.

    Args:
        argv: Argument list to parse; ``None`` reads ``sys.argv``.

    Returns:
        The parsed options, one attribute per flag, named after the flag with
        its dashes turned into underscores (``--move-maia`` ->
        ``args.move_maia``); ``--help`` lists them all.
    """
    parser = argparse.ArgumentParser(description="Prepare the data, or train and evaluate one TactiGraph model.")
    parser.add_argument(
        "--data",
        action="store_true",
        help=(
            "only prepare the data: download, build the splits, report split sizes, rating histograms "
            "and label noise"
        ),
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
        help="print the graph of one puzzle (variant from --graph; G2 with its Forcing branches) edge by edge,"
        " for checking it by eye",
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
        "--demo",
        action="store_true",
        help=(
            "a quick end-to-end check on a CPU: B1 and a small G1 trained on the 1,000 bundled puzzles in "
            "demo/puzzles.csv, scored on 300 more (needs no download and no GPU)"
        ),
    )
    parser.add_argument(
        "--rebuild-sample",
        action="store_true",
        help="with --demo: rewrite demo/puzzles.csv from the data (needs --data first)",
    )
    parser.add_argument(
        "--blog-figures",
        action="store_true",
        help=(
            "draw the blog post's figures (results/figures/blog/): diagrams, code output and charts from the "
            "committed result tables; the test-set charts once the test sets are scored"
        ),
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
    parser.add_argument(
        "--exp",
        choices=tuple(EXPERIMENTS),
        help="with --model gnn --move-maia: one exploration of EXPERIMENTS (validation only); run names get -x<name>",
    )
    parser.add_argument(
        "--predict-test",
        action="store_true",
        help=(
            "once, at the very end: predict both held-out test sets with every run of TEST_MODELS, from their "
            "checkpoints (B2 is retrained and checked first) -> results/preds_test/<split>/<run>.csv; "
            "computes no metric; resumable (existing files are kept)"
        ),
    )
    parser.add_argument(
        "--check-on-val",
        action="store_true",
        help=(
            "with --predict-test: run the whole step on the validation subsample instead, and stop unless every "
            "run reproduces its saved predictions (touches no test puzzle)"
        ),
    )
    parser.add_argument(
        "--keep-test-caches",
        action="store_true",
        help=(
            "with --predict-test: keep the test sets' graph caches (by default each is deleted once its models "
            "are done; the two G2 caches alone need about 43 GB)"
        ),
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help=(
            "once, after --predict-test: score the test predictions -> results/metrics_test*.csv and "
            "results/analysis/test_*.csv (the analyses pre-registered on 2026-12-04); refuses to score a second time"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        metavar="DIR",
        help=(
            "with --evaluate-test: write the tables under DIR instead of results/, e.g. to re-score the released "
            "test predictions and compare with the committed tables"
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
        or args.blog_figures
        or args.demo
        or args.describe
        or args.explain
        or args.predict_test
        or args.evaluate_test
    )
    if not standalone and args.model is None:
        parser.error("choose a model with --model, or a standalone step such as --data or --evaluate (see --help)")
    if args.ema and (args.model not in ("gnn", "b3", "b3-scratch") or args.tune):
        parser.error("--ema applies to training runs of --model gnn, b3 or b3-scratch (not to b1, b2 or --tune)")
    if args.train_size <= 0:
        parser.error("--train-size must be positive")
    if args.train_size != TRAIN_SAMPLE and (args.tune or (standalone and not args.graphs)):
        parser.error("--train-size applies to training runs and --graphs (searches stay on the default sample)")
    if (args.mmap_graphs or args.graph_cache_dir) and not (args.model == "gnn" or args.graphs or args.predict_test):
        parser.error("--mmap-graphs and --graph-cache-dir apply to --model gnn, --graphs and --predict-test")
    if (args.check_on_val or args.keep_test_caches) and not args.predict_test:
        parser.error("--check-on-val and --keep-test-caches apply to --predict-test")
    if args.predict_test and args.evaluate_test:
        parser.error("run --predict-test first and --evaluate-test after it, as two steps")
    if args.rebuild_sample and not args.demo:
        parser.error("--rebuild-sample applies to --demo")
    if args.out_dir is not None and not args.evaluate_test:
        parser.error("--out-dir applies to --evaluate-test")
    if (args.out_dir is not None and args.out_dir.resolve() != RESULTS_DIR.resolve()
            and not (RESULTS_DIR / "metrics_test.csv").exists()):
        parser.error("--out-dir re-scores the test sets after the official scoring: results/metrics_test.csv must exist")
    if args.predict_test and not args.mmap_graphs:
        parser.error("--predict-test needs --mmap-graphs: the test sets' graph caches are larger than memory")
    if args.position_input != "graph" and (args.model != "gnn" or args.tune or args.mmap_graphs):
        parser.error("--position-input applies to training runs of --model gnn (not to --tune or --mmap-graphs)")
    if args.branches != "forcing" and args.graph != "g2":
        # otherwise ignored, and the run would be named (and overwrite) the plain G0/G1 run
        parser.error("--branches applies to --graph g2")
    if args.describe and args.branches != "forcing":
        parser.error("--describe shows G2 with its Forcing branches; --branches does not apply")
    if args.ablation and not (args.model == "gnn" or args.graphs):
        parser.error("--ablation applies to --model gnn and --graphs")
    if args.move_maia and (args.model != "gnn" or args.tune):
        parser.error("--move-maia applies to training runs of --model gnn (not to --tune)")
    if args.move_maia and (args.position_input == "maia" or args.arch == "homogeneous"):
        parser.error("--move-maia needs piece message passing with per-relation convolutions")
    if args.exp and not (args.model == "gnn" and args.move_maia and not args.tune):
        parser.error("--exp applies to training runs of --model gnn with --move-maia")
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
        ``--move-maia`` adds ``-maiamoves`` after the graph, and ``--exp``
        adds ``-x<name>`` right after it
        (``g2-maiamoves-xpolicy-aggrmax-ema-n30k_seed0``).
    """
    if args.model == "gnn":
        prefix = args.graph
        if args.graph == "g2" and args.branches != "forcing":
            prefix += f"-{args.branches}"
        if args.position_input != "graph":
            prefix += f"-{POSITION_INPUT_NAMES[args.position_input]}"
        if args.move_maia:
            prefix += "-maiamoves"
        if getattr(args, "exp", None):
            prefix += f"-x{args.exp}"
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


# What each row of results/data_label_noise.csv (written by --data) measures;
# the numbers come from tactigraph.evaluate.label_noise_diagnostics. A puzzle
# is kept when its rating deviation is at most MAX_RATING_DEVIATION, the
# filter every model's data goes through.
LABEL_NOISE_MEANINGS = {
    "max_rd": "rating-deviation limit: a puzzle is kept (its rating is settled) when its RD is at most this",
    "rms_rd": "root-mean-square rating deviation of the kept puzzles (2026 snapshot)",
    "n_settled_both": "kept puzzles whose 2025 rating was settled too (2025 RD at most the limit)",
    "rms_change": "root-mean-square change of those puzzles' ratings from the 2025 to the 2026 snapshot",
    "n_duplicate_pairs": (
        "pairs of identical puzzles: duplicate sets (same position after the setup move and same solution, "
        "seen from the solver's side) with exactly two kept puzzles"
    ),
    "rms_pair_difference": "root-mean-square difference between the two 2026 ratings of such a pair",
    "noise_per_rating": (
        "rms_pair_difference / sqrt(2): the noise in one rating, if both ratings of a pair carry "
        "independent errors of the same size"
    ),
}


def prepare_data(workers: int) -> None:
    """Build or load the puzzle table, then report on its splits and labels.

    Prints and saves under ``results/``: the size of every split before and
    after the filters (``data_split_sizes.csv``), the rating histograms
    (``data_rating_histograms.png`` and ``.pdf``), and how noisy the rating
    labels are (``data_label_noise.csv``: the RD limit ``max_rd``, then one
    row per quantity of ``label_noise_diagnostics``, each with its value and
    the meaning given in ``LABEL_NOISE_MEANINGS``).

    Args:
        workers: Processes to use if the split table has to be built.
    """
    puzzles = load_puzzles(processes=workers)
    summary = summarize_splits(puzzles)
    print(summary.to_string())
    summary.to_csv(RESULTS_DIR / "data_split_sizes.csv")
    figure = plot_rating_histograms(puzzles, RESULTS_DIR / "data_rating_histograms.png")
    figure.savefig(RESULTS_DIR / "data_rating_histograms.pdf", facecolor="white")  # vector, paper-size
    noise = {"max_rd": MAX_RATING_DEVIATION, **label_noise_diagnostics(puzzles, MAX_RATING_DEVIATION)}
    values = [round(value, 1) if isinstance(value, float) else value for value in noise.values()]
    table = pd.DataFrame(
        {
            "quantity": list(noise),
            "value": pd.Series(values, dtype=object),  # object dtype keeps the counts integers
            "meaning": [LABEL_NOISE_MEANINGS[name] for name in noise],
        }
    )
    print(table[["quantity", "value"]].to_string(index=False))
    table.to_csv(RESULTS_DIR / "data_label_noise.csv", index=False)
    print(f"split sizes, rating histograms and label noise -> {RESULTS_DIR}")


def describe_puzzle(puzzle_id: str, variant: str) -> None:
    """Print one puzzle's board and its graph, edge by edge.

    The board is shown from the solver's side (upper case = solver), as the
    graph sees it. Useful for checking the graph construction by eye.

    Args:
        puzzle_id: A Lichess puzzle ID, e.g. ``"00sHx"``.
        variant: Graph variant, ``"g0"``, ``"g1"`` or ``"g2"`` (G2 is shown
            with its default Forcing branches; ``--branches`` is not used here).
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
    # Architecture: the model of eq. (1) in tactigraph.model (see ARCH_VARIANTS for the variants).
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
        variant: Graph variant, ``"g0"``, ``"g1"`` or ``"g2"``.
        workers: Processes for building the graphs if a cache is missing.
        ablation: ``None``, or an ``--ablation`` value for an ablated variant.
        branches: G2's branch policy.
        train_size: Number of training puzzles (``--train-size``).
        storage: Keyword arguments from ``graph_storage`` (cache folder and
            memory-mapping); ``None`` for the defaults.

    Returns:
        ``(train_graphs, val_graphs, ratings)``: two ``PuzzleGraphs`` or
        ``PuzzleGraphParts`` datasets (the latter for caches saved in parts)
        and the training ratings (NumPy array), which set the model's target
        mean and scale.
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
        maia_summary_levels=len(settings.get("move_maia_elo", ())) if settings.get("maia_summary") else 0,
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
        train_graphs: Training graphs: a ``PuzzleGraphs`` or ``PuzzleGraphParts``
            dataset, possibly wrapped by ``tactigraph.hybrid.WithPositionEmbeddings``
            or ``WithMoveProbabilities``.
        val_graphs: Validation graphs (same kind as ``train_graphs``), used for
            early stopping.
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

        experiment = EXPERIMENTS.get(getattr(args, "exp", None) or "", {})
        levels = tuple(experiment.get("levels", SKILL_LEVELS))
        policy = bool(experiment.get("policy", False))
        # the default runs call it exactly as before the explorations existed
        default = levels == tuple(SKILL_LEVELS) and not policy
        move_tables = maia_move_tables(args) if default else maia_move_tables(args, levels, policy)
        settings = {
            **settings,
            "move_maia_levels": int(move_tables[0]["log_probs"].size(1)),  # columns: log-probs (+ policy statistics)
            "move_maia_elo": list(levels),
            **({"move_maia_policy": True} if policy else {}),  # default runs keep their settings.json unchanged
            **experiment.get("settings", {}),
        }
        source += " + --move-maia" + (f" + --exp {args.exp}" if getattr(args, "exp", None) else "")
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


def maia_move_tables(args: argparse.Namespace, levels: tuple | None = None, policy: bool = False) -> tuple:
    """Maia-2's log-probability of every move edge's move, for the training sample and the validation subsample.

    Computed once per sample (``tactigraph.hybrid.load_or_build_move_probabilities``,
    cached under ``cache/maia_moves/``) at ``levels`` (default
    ``tactigraph.hybrid.SKILL_LEVELS``), with the policy statistics when
    ``policy``, for the graph variant and branch policy of the run.

    Args:
        args: Options from ``parse_args`` (``graph``, ``branches``,
            ``train_size``, ``workers``).
        levels: Skill levels (default ``tactigraph.hybrid.SKILL_LEVELS``).
        policy: Also keep Maia-2's policy statistics (``--exp policy``).

    Returns:
        ``(train_table, val_table)``.
    """
    from tactigraph.hybrid import SKILL_LEVELS, load_or_build_move_probabilities

    levels = SKILL_LEVELS if levels is None else tuple(levels)
    train, val = load_samples(args.workers, args.train_size)
    return tuple(
        load_or_build_move_probabilities(
            rows, split, args.graph, args.branches, processes=args.workers, levels=levels, policy=policy
        )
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


def draw_blog_figures() -> None:
    """``--blog-figures``: draw every figure of the blog post into ``results/figures/blog/``.

    The diagrams, the re-rendered graph figures and the code-output images
    come from ``tactigraph.blog_diagrams`` (CPU only; one model is built to
    read its settings and parameter count). The charts come from
    ``tactigraph.blog_figures``, read from the result tables in ``results/``,
    so rerunning this after ``--evaluate``, ``--analyze`` or
    ``--evaluate-test`` keeps the figures in step with the tables. Every PNG
    is 1,400 px wide, the size Medium shows at twice its column width.
    """
    from tactigraph.blog_diagrams import make_blog_diagrams  # local imports: load torch and matplotlib
    from tactigraph.blog_figures import make_blog_figures

    out_dir = FIGURES_DIR / "blog"
    for path in make_blog_diagrams(out_dir) + make_blog_figures(out_dir, RESULTS_DIR):
        print(f"figure -> {path}")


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
    * the paper-size figures, at their printed size (``evaluate.REPORT_WIDTH``):
      ``report_results.pdf`` (learning curve and RMSE by rating band for
      ``REPORT_FIGURE_MODELS``, from ``metrics_val_summary.csv``, so run
      ``--evaluate`` first) and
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


# ---------------------------------------------------------------------------
# Held-out test sets: predicted and scored once, at the very end
# ---------------------------------------------------------------------------

# Size of one cached graph, in bytes (measured on the compact caches of
# 2026-11: G2 Forcing 53 KB, G1 14 KB; G0 from its single-file cache), with a
# margin. Used to refuse a test-set run that would fill the disk halfway.
GRAPH_BYTES_PER_PUZZLE = {"g0": 12_000, "g1": 16_000, "g2": 56_000}
TEST_CHECK_REPORT = "test_step_check.csv"  # in results/analysis/, from --check-on-val
TEST_CHECK_RECORD = "test_step_check.json"  # its outcome, commit and runs; --predict-test requires it


def heldout_run_names() -> list:
    """Every run scored on the test sets (``TEST_MODELS``), in a fixed order.

    Returns:
        Run names such as ``g1-aggrmax-ema_seed0``.
    """
    return [f"{family}_seed{seed}" for family, seeds in TEST_MODELS.items() for seed in seeds]


def run_train_size(run_name: str) -> int:
    """The training-sample size a run was trained on, read from its name.

    Args:
        run_name: e.g. ``b2-n300k_seed1`` (300,000) or ``b2_seed1`` (the default size).

    Returns:
        The number of training puzzles.
    """
    match = re.search(r"-n(\d+)(k?)$", run_family(run_name))
    if match is None:
        return TRAIN_SAMPLE
    return int(match.group(1)) * (1000 if match.group(2) else 1)


def model_kind(run_name: str) -> str:
    """What a run is, for the test step: ``"b1"``, ``"b2"``, ``"b3"``, or its graph variant.

    Args:
        run_name: e.g. ``b3-ema_seed0`` or ``g2-maiamoves-aggrmax-ema-n300k_seed2``.

    Returns:
        ``"b1"``, ``"b2"``, ``"b3"`` (fine-tuned B3), or ``"g0"``/``"g1"``/``"g2"``.

    Raises:
        SystemExit: For a run the test step does not handle (B3 from scratch,
            ablations, other branch policies or Maia-2 position embeddings,
            none of which is on the list).
    """
    family = run_family(run_name)
    head = family.split("-")[0]
    if head in ("b1", "b2") or (head == "b3" and "scratch" not in family):
        return head
    inputs = family_inputs(family)
    if inputs["ablation"] is not None or inputs["branches"] != "forcing":
        raise SystemExit(f"{run_name}: the test step handles the plain G0/G1/G2 Forcing graphs only")
    if any(name in family.split("-") for name in POSITION_INPUT_NAMES.values()):
        raise SystemExit(f"{run_name}: the test step does not attach Maia-2 position embeddings")
    return inputs["variant"]


def load_checkpoint(run_name: str, checkpoint_dir=CHECKPOINT_DIR) -> tuple:
    """Rebuild a saved GNN or B3 run from ``<checkpoint_dir>/<run>/`` (settings and best weights).

    The weights hold everything a prediction needs (target mean and scale,
    feature statistics), so no training data is read.

    Args:
        run_name: A GNN or fine-tuned B3 run.
        checkpoint_dir: Root folder of the checkpoints.

    Returns:
        ``(model, settings)``: the model on the CPU in evaluation mode, and its
        settings dict.

    Raises:
        SystemExit: For a GNN that needs Maia-2 position embeddings (not
            supported by the test step).
    """
    import torch

    folder = Path(checkpoint_dir) / run_name
    settings = json.loads((folder / "settings.json").read_text())
    if model_kind(run_name) == "b3":
        from tactigraph.maia import MaiaGRU

        # pretrained=False: the backbone's weights come from the checkpoint, not a download
        model = MaiaGRU(
            pretrained=False,
            gru_hidden=settings["gru_hidden"],
            dropout=settings["dropout"],
            aux_weight=settings["aux_weight"],
        )
    else:
        if settings.get("position_input", "graph") != "graph":
            raise SystemExit(f"{run_name}: the test step does not attach Maia-2 position embeddings")
        model = build_gnn(settings)
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu"))
    return model.eval(), settings


def train_b2_for_test(run_names: list, workers: int, reference_dir=PREDS_DIR) -> dict:
    """Retrain the B2 runs with their tuned settings, each checked against its saved predictions.

    B2's LightGBM models were not saved, but training is deterministic for a
    given seed and thread count, so each run is retrained (with
    ``results/tuning/b2_best.json`` and its training-sample size) and must
    reproduce its validation predictions in ``reference_dir`` before it may
    predict a test set. Its training features come from the caches the
    original runs used.

    Args:
        run_names: B2 runs, e.g. ``["b2_seed0", "b2-n300k_seed2"]``.
        workers: Threads for LightGBM and processes for the feature caches
            (use the default, as the B2 runs did).
        reference_dir: Folder of the saved validation predictions.

    Returns:
        ``{run name: trained model}``.

    Raises:
        SystemExit: If a retrained model differs from its saved predictions by
            more than ``PREDICTION_TOLERANCE``.
    """
    from tactigraph.baselines import build_b2_features, predict_lightgbm, train_lightgbm
    from tactigraph.heldout import prediction_gap

    params = json.loads((TUNING_DIR / "b2_best.json").read_text())
    models = {}
    for size in sorted({run_train_size(name) for name in run_names}):
        train, val = load_samples(workers, size)
        X_train, X_val = build_b2_features(train, "train", workers), build_b2_features(val, "val", workers)
        y_train, y_val = train["Rating"].to_numpy(dtype=float), val["Rating"].to_numpy(dtype=float)
        for name in (name for name in run_names if run_train_size(name) == size):
            seed = int(name.rsplit("_seed", 1)[1])
            model = train_lightgbm(X_train, y_train, X_val, y_val, params, seed=seed, threads=workers)
            again = pd.DataFrame({"puzzle_id": val["PuzzleId"].astype(str), "y_pred": predict_lightgbm(model, X_val)})
            gap = prediction_gap(again, read_predictions(Path(reference_dir) / f"{name}.csv"))
            if gap > PREDICTION_TOLERANCE:
                raise SystemExit(f"{name}: retrained B2 differs from its saved predictions by up to {gap:.3f}")
            print(f"{name}: retrained, reproduces its validation predictions within {gap:.4f}", flush=True)
            models[name] = model
    return models


def predict_test_sets(
    splits: dict,
    run_names: list,
    out_dir=None,
    checkpoint_dir=CHECKPOINT_DIR,
    storage: dict = None,
    workers: int = 1,
    keep_caches: bool = False,
    b2_models: dict = None,
    move_cache_dir=None,
    feature_cache_dir=None,
) -> tuple:
    """Predict every run on every evaluation set, with the code that made the validation predictions.

    Per evaluation set, the runs go in this order: B1 (the training mean); B3
    (straight from the puzzles); then one graph variant at a time (G0, G1,
    G2): its graphs are built or loaded once (``load_or_build_graphs`` with
    ``storage``), B2 reads its node summaries from the G1 graphs, every
    checkpoint of that variant predicts them (with Maia-2's move
    probabilities attached for ``--move-maia`` runs), and then, for a test
    split, the variant's cache is deleted unless ``keep_caches`` (also when
    every run of the variant was already done, so a resumed run never leaves
    a large cache behind). Runs whose prediction file already exists in
    ``out_dir`` are skipped, so the step can be resumed.

    Args:
        splits: ``{split name: puzzles}``, e.g. ``{"test_new": rows}``; rows
            from ``select_puzzles`` (columns ``PuzzleId``, ``FEN``, ``Moves``).
        run_names: Runs to predict (see ``model_kind``).
        out_dir: Folder for ``<split>/<run>.csv``; ``None`` writes nothing and
            returns the predictions instead (the validation check).
        checkpoint_dir: Root folder of the checkpoints.
        storage: ``cache_dir`` and ``mmap`` for the graph caches (from
            ``graph_storage``).
        workers: Processes for building graphs and features.
        keep_caches: Keep the test splits' graph caches.
        b2_models: ``{run: model}`` from ``train_b2_for_test``, for the B2 runs.
        move_cache_dir: Folder for the move-probability tables; ``None`` keeps
            ``tactigraph.hybrid``'s default.
        feature_cache_dir: Folder for B2's feature tables; ``None`` keeps
            ``tactigraph.baselines``' default.

    Returns:
        ``(predictions, timings)``: ``{split: {run: DataFrame}}`` when
        ``out_dir`` is ``None`` (otherwise ``{split: {}}``: the files hold
        them), and one dict per run and split with the seconds its prediction
        took.
    """
    import gc

    import torch
    from torch_geometric.loader import DataLoader

    from tactigraph.baselines import build_b2_features, predict_lightgbm, predict_training_mean
    from tactigraph.graphs import CACHE_DIR, graph_cache_path, load_or_build_graphs
    from tactigraph.heldout import TEST_SPLITS, remove_test_graph_cache
    from tactigraph.hybrid import WithMoveProbabilities, load_or_build_move_probabilities
    from tactigraph.maia import MaiaPuzzles, maia_loader
    from tactigraph.train import device, predict

    storage = storage or {}
    move_kwargs = {"cache_dir": move_cache_dir} if move_cache_dir is not None else {}
    feature_kwargs = {"feature_cache_dir": feature_cache_dir} if feature_cache_dir is not None else {}
    kinds = {name: model_kind(name) for name in run_names}
    predictions, timings = {}, []
    for split, rows in splits.items():
        predictions[split] = {}

        def pending(kind: str) -> list:
            """Runs of this kind still to predict on this split.

            All of them when ``out_dir`` is ``None``, otherwise those with no
            prediction file yet.
            """
            names = [name for name in run_names if kinds[name] == kind]
            return [name for name in names if out_dir is None or not (Path(out_dir) / split / f"{name}.csv").exists()]

        def keep(name: str, frame: pd.DataFrame, started: float) -> None:
            """Record one run's predictions on this split (in memory, or as a file) and the time they took."""
            timings.append({"split": split, "run": name, "seconds": round(time.time() - started, 1)})
            if out_dir is None:
                predictions[split][name] = frame
            else:
                write_predictions(frame["puzzle_id"], frame["y_pred"], Path(out_dir) / split / f"{name}.csv")
            print(f"{split} {name}: {len(frame):,} predictions ({timings[-1]['seconds']:.0f} s)", flush=True)

        for name in pending("b1"):
            started = time.time()
            train, _ = load_samples(workers, run_train_size(name))
            keep(name, predict_training_mean(train, rows), started)
        for name in pending("b3"):
            started = time.time()
            model, settings = load_checkpoint(name, checkpoint_dir)
            loader = maia_loader(MaiaPuzzles(rows), 2 * settings["batch_size"], workers=LOADER_WORKERS)
            keep(name, predict(model.to(device), loader), started)
            del model, loader
        for variant in GRAPH_CHOICES:
            names = pending(variant)
            b2_names = pending("b2") if variant == "g1" else []
            if names or b2_names:
                graphs = load_or_build_graphs(rows, split, variant, processes=workers, **storage)
                if b2_names:  # B2's node summaries come from these G1 graphs
                    started = time.time()
                    features = build_b2_features(rows, split, workers, graph_kwargs=storage, **feature_kwargs)
                    ids = rows["PuzzleId"].astype(str).to_numpy()
                    for name in b2_names:
                        y_pred = predict_lightgbm(b2_models[name], features)
                        keep(name, pd.DataFrame({"puzzle_id": ids, "y_pred": y_pred}), started)
                        started = time.time()
                    del features
                moves = None
                for name in names:
                    started = time.time()
                    model, settings = load_checkpoint(name, checkpoint_dir)
                    dataset = graphs
                    if model.move_maia_levels:  # the run's Maia-2 move probabilities on every move edge
                        if moves is None:
                            moves = load_or_build_move_probabilities(rows, split, variant, processes=workers, **move_kwargs)
                        dataset = WithMoveProbabilities(graphs, moves)
                    loader = DataLoader(dataset, batch_size=2 * settings["batch_size"], num_workers=LOADER_WORKERS)
                    keep(name, predict(model.to(device), loader), started)
                    del model, loader, dataset
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                # Drop every reference to the memory-mapped parts before deleting them: Linux frees a
                # deleted file's space only once nothing maps it any more.
                del graphs, moves
                gc.collect()
            if split in TEST_SPLITS and not keep_caches:
                path = graph_cache_path(split, len(rows), variant, cache_dir=storage.get("cache_dir", CACHE_DIR))
                removed = remove_test_graph_cache(path, split)
                if removed:
                    print(f"{split} {variant}: deleted its graph cache ({len(removed)} files)", flush=True)
    return predictions, timings


def git_state() -> dict:
    """The commit the code runs from, and whether the code differs from it.

    Only code counts (``run.py``, ``tactigraph/``, ``pyproject.toml``,
    ``uv.lock``), including new untracked files there; result tables change
    during a batch and do not.

    Returns:
        ``{"commit": <hash or "unknown">, "code_changes": bool or None}``.
    """
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True)
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", "run.py", "tactigraph", "pyproject.toml", "uv.lock"],
            cwd=here,
            capture_output=True,
            text=True,
            check=True,
        )
        return {"commit": commit.stdout.strip(), "code_changes": bool(status.stdout.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "code_changes": None}


def heldout_fingerprints(run_names: list) -> dict:
    """SHA-256 of everything the test predictions depend on besides the code.

    Args:
        run_names: The runs of the test step.

    Returns:
        ``{path relative to the repo: SHA-256}`` for every checkpoint, B2's
        settings and B2's reference predictions (which its retraining must
        reproduce).
    """
    from tactigraph.heldout import file_fingerprint

    here = Path(__file__).resolve().parent
    paths = [CHECKPOINT_DIR / name / "best.pt" for name in run_names if model_kind(name) not in ("b1", "b2")]
    if any(model_kind(name) == "b2" for name in run_names):
        paths.append(TUNING_DIR / "b2_best.json")
        paths += [PREDS_DIR / f"{name}.csv" for name in run_names if model_kind(name) == "b2"]
    return {str(path.resolve().relative_to(here)): file_fingerprint(path) for path in paths}


def check_free_disk(splits: dict, storage: dict, keep_caches: bool) -> None:
    """Refuse to start a test-set run that would run out of disk for its graph caches.

    Args:
        splits: ``{split: puzzles}``.
        storage: Graph-cache options (``cache_dir``).
        keep_caches: Whether the caches are kept (then they all add up).

    Raises:
        SystemExit: If the cache folder's free space is below the estimate
            (``GRAPH_BYTES_PER_PUZZLE``) plus 2 GB.
    """
    import shutil

    from tactigraph.graphs import CACHE_DIR

    root = Path(storage.get("cache_dir", CACHE_DIR))
    root.mkdir(parents=True, exist_ok=True)
    sizes = [len(rows) * per for rows in splits.values() for per in GRAPH_BYTES_PER_PUZZLE.values()]
    needed = (sum(sizes) if keep_caches else max(sizes)) + 2 * 1024**3
    free = shutil.disk_usage(root).free
    if free < needed:
        raise SystemExit(f"{root}: {free / 1024**3:.0f} GB free, the test caches need about {needed / 1024**3:.0f} GB")
    print(f"graph caches at {root}: {free / 1024**3:.0f} GB free, about {needed / 1024**3:.0f} GB needed", flush=True)


def run_predict_test(args: argparse.Namespace) -> None:
    """``--predict-test``: predict both test sets with every run of ``TEST_MODELS`` (once).

    With ``--check-on-val`` the whole step runs on the validation subsample
    instead, and every builder runs from scratch: graph caches, move
    probabilities and B2's features go to an empty folder next to the graph
    caches (deleted afterwards), exactly as they will for the test sets. No
    test puzzle is read and nothing is written to ``results/preds_test/``.
    Every run must reproduce its saved predictions (B1 and B2 within
    ``PREDICTION_TOLERANCE``, checkpoints within ``CHECKPOINT_TOLERANCE``);
    the gaps and timings go to ``results/analysis/test_step_check.csv`` and
    the outcome, commit and runs to ``test_step_check.json``.

    Without it, the step refuses to start unless that check passed for the
    same runs on the commit the code is at now, with no uncommitted code
    changes then or now; unless every checkpoint and B2 reference file is
    present; and unless the disk can hold the graph caches. The predictions
    go to ``results/preds_test/<split>/<run>.csv`` with a ``manifest.json``
    (commit, start and end times, test-set sizes, SHA-256 of every
    checkpoint and B2 input); a resumed run must find the same fingerprints.

    Args:
        args: Options from ``parse_args`` (``check_on_val``,
            ``keep_test_caches``, ``mmap_graphs``, ``graph_cache_dir``,
            ``workers``).

    Raises:
        SystemExit: If a requirement is not met, or a run fails the check.
    """
    import shutil

    from tactigraph.graphs import CACHE_DIR
    from tactigraph.heldout import TEST_SPLITS, prediction_gap

    names = heldout_run_names()
    state = git_state()
    record_path = ANALYSIS_DIR / TEST_CHECK_RECORD
    if not args.check_on_val:
        record = json.loads(record_path.read_text()) if record_path.exists() else {}
        problems = []
        if not record.get("passed"):
            problems.append("--check-on-val has not passed")
        if record.get("runs") != names:
            problems.append("the check covered other runs")
        if record.get("commit") != state["commit"] or record.get("code_changes") or state["code_changes"]:
            problems.append("the check must run on the committed code the test step runs on (commit first)")
        if problems:
            raise SystemExit(f"refusing to predict the test sets ({record_path}): " + "; ".join(problems))
    missing = [
        f"checkpoints/{name}/best.pt"
        for name in names
        if model_kind(name) not in ("b1", "b2") and not (CHECKPOINT_DIR / name / "best.pt").exists()
    ]
    needs_reference = names if args.check_on_val else [name for name in names if model_kind(name) == "b2"]
    missing += [f"results/preds/{name}.csv" for name in needs_reference if not (PREDS_DIR / f"{name}.csv").exists()]
    if missing:
        raise SystemExit("missing, so the test step cannot start: " + ", ".join(missing))
    storage = graph_storage(args)
    if args.check_on_val:
        b2_models = train_b2_for_test([name for name in names if model_kind(name) == "b2"], args.workers)
        started = time.time()
        _, val = load_samples(args.workers)
        scratch = Path(storage.get("cache_dir", CACHE_DIR)) / f"check_on_val_{time.strftime('%Y%m%d_%H%M%S')}"
        try:
            predictions, timings = predict_test_sets(
                {"val": val},
                names,
                None,
                storage={**storage, "cache_dir": scratch / "graphs"},
                workers=args.workers,
                b2_models=b2_models,
                move_cache_dir=scratch / "moves",
                feature_cache_dir=scratch / "features",
            )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        seconds = {row["run"]: row["seconds"] for row in timings}
        report = pd.DataFrame(
            [
                {
                    "run": name,
                    "max_gap": round(prediction_gap(predictions["val"][name], read_predictions(PREDS_DIR / f"{name}.csv")), 4),
                    "tolerance": PREDICTION_TOLERANCE if model_kind(name) in ("b1", "b2") else CHECKPOINT_TOLERANCE,
                    "seconds": seconds[name],
                }
                for name in names
            ]
        )
        report["ok"] = report["max_gap"] <= report["tolerance"]
        passed = bool(report["ok"].all())
        ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
        report.to_csv(ANALYSIS_DIR / TEST_CHECK_REPORT, index=False)
        minutes = (time.time() - started) / 60
        record = {**state, "passed": passed, "runs": names, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes": round(minutes)}
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        print(report.to_string(index=False))
        print(f"whole step on {len(val):,} validation puzzles, every input rebuilt: {minutes:.0f} min")
        if not passed:
            raise SystemExit(f"{(~report['ok']).sum()} runs do not reproduce their validation predictions")
        print("check passed: every run reproduces its validation predictions (see the tolerance column)")
        return
    puzzles = load_puzzles(processes=args.workers)
    splits = {split: select_puzzles(puzzles, split) for split in TEST_SPLITS}
    del puzzles
    check_free_disk(splits, storage, args.keep_test_caches)
    manifest = {
        **state,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_sets": {split: len(rows) for split, rows in splits.items()},
        "fingerprints": heldout_fingerprints(names),
    }
    TEST_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = TEST_PREDS_DIR / "manifest.json"
    if manifest_path.exists():  # resuming: same inputs, and keep the first start time
        earlier = json.loads(manifest_path.read_text())
        if earlier.get("fingerprints") != manifest["fingerprints"] or earlier.get("commit") != manifest["commit"]:
            raise SystemExit(f"{manifest_path}: an earlier run used other checkpoints or code; not mixing them")
        manifest["started"] = earlier.get("started", manifest["started"])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    b2_models = train_b2_for_test([name for name in names if model_kind(name) == "b2"], args.workers)
    predict_test_sets(
        splits,
        names,
        TEST_PREDS_DIR,
        storage=storage,
        workers=args.workers,
        keep_caches=args.keep_test_caches,
        b2_models=b2_models,
    )
    for split, rows in splits.items():  # every file complete before the step counts as done
        for name in names:
            frame = read_predictions(TEST_PREDS_DIR / split / f"{name}.csv")
            if len(frame) != len(rows):
                raise SystemExit(f"{split}/{name}.csv has {len(frame):,} rows, expected {len(rows):,}")
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"test predictions -> {TEST_PREDS_DIR} ({len(names)} runs x {len(splits)} test sets)")


def prediction_averages(path_of, puzzles: pd.DataFrame) -> pd.DataFrame:
    """Score the pre-registered equal-weight averages (``TEST_AVERAGES``) on one evaluation set.

    Args:
        path_of: A function from a run name (e.g. ``b3-ema_seed1``) to its
            prediction CSV, or ``None`` when that file is not available; pairs
            with a missing file are skipped.
        puzzles: The evaluation set (columns ``PuzzleId`` and ``Rating``).

    Returns:
        One row per pair and seed: ``model_a``, ``model_b``, ``seed``, the
        ``compute_metrics`` columns of the averaged prediction and
        ``error_correlation`` (``tactigraph.heldout.average_metrics``).
    """
    from tactigraph.heldout import average_metrics

    rows = []
    for model_a, model_b, seeds in TEST_AVERAGES:
        for seed in seeds:
            path_a, path_b = path_of(f"{model_a}_seed{seed}"), path_of(f"{model_b}_seed{seed}")
            if path_a is not None and path_b is not None:
                rows.append({"model_a": model_a, "model_b": model_b, "seed": seed, **average_metrics(path_a, path_b, puzzles)})
    return pd.DataFrame(rows)


def evaluate_test_sets(
    preds_dir=TEST_PREDS_DIR, out_dir=RESULTS_DIR, workers: int = 1, run_names=None, val_metrics=None, val_preds_dir=PREDS_DIR
) -> pd.DataFrame:
    """``--evaluate-test``: score the test predictions, once, with the analyses pre-registered on 2026-12-04.

    Everything that could stop the scoring is checked before any test file is
    read: the prediction step finished (its manifest), every prediction file
    exists, every run has a validation bias, and (when scoring the full
    ``TEST_MODELS``) every pre-registered average and pair is present. Every
    table is then computed before anything is written, and
    ``metrics_test.csv`` is written last and atomically: its presence marks
    the test sets as scored, so a failure leaves no partial scoring behind.
    Under ``out_dir``:

    * ``metrics_test_summary.csv``: mean and s.d. over seeds, per model and test set;
    * ``metrics_test_bands.csv``: RMSE per 400-point band, per run and test set;
    * ``metrics_test_ensembles.csv``: each model's seed ensemble (its seeds'
      predictions averaged per puzzle), per test set, reported on its own;
    * ``analysis/test_averages.csv`` and ``analysis/val_averages.csv``: the
      equal-weight averages of ``TEST_AVERAGES`` (seed k with seed k) and
      their members' error correlation, on each test set and on the
      validation subsample (from ``val_preds_dir``; pairs whose validation
      files are missing are skipped with a note);
    * ``analysis/<split>_by_themes.csv`` (themes with at least
      ``TEST_THEME_MIN_COUNT`` puzzles) and ``<split>_by_solution_plies.csv``:
      each model's RMSE and bias per group, as ``val_by_*.csv`` for validation;
    * ``analysis/test_shift.csv`` (``tactigraph.heldout.shift_table``);
    * ``analysis/test_pairs.csv`` (``pair_gaps`` for ``TEST_PAIRS``),
      ``analysis/test_pairs_by_stratum.csv`` (``pair_gaps_by_stratum``:
      overall and per stratum, with the per-seed claim rule) and
      ``analysis/test_pairs_adjusted.csv`` (the raw gaps next to the gaps
      after removing each run's validation offset, ``offset_adjusted_rmse``:
      a labelled diagnostic, not the reported metric);
    * ``metrics_test.csv``: one row per run and test set (last).

    Args:
        preds_dir: Folder with ``<split>/<run>.csv`` and ``manifest.json`` from
            ``--predict-test``.
        out_dir: Where the tables go (``results/``, or another folder to
            re-score after the official scoring).
        workers: Processes to use if the split table has to be built.
        run_names: Runs to score; ``None`` means every run of ``TEST_MODELS``.
        val_metrics: ``metrics_val.csv`` with each run's validation bias, for
            the offset-adjusted gaps; ``None`` means ``results/metrics_val.csv``.
        val_preds_dir: Folder with the validation prediction files, for the
            validation averages.

    Returns:
        The summary table.

    Raises:
        SystemExit: If the test sets were already scored (``metrics_test.csv``
            exists in ``out_dir``), the prediction step did not finish, a
            prediction file or a validation bias is missing, or a
            pre-registered average or pair has no runs.
    """
    from tactigraph.heldout import TEST_SPLITS, offset_adjusted_rmse, pair_gaps, pair_gaps_by_stratum, shift_table

    out_dir, preds_dir, val_preds_dir = Path(out_dir), Path(preds_dir), Path(val_preds_dir)
    target = out_dir / "metrics_test.csv"
    if target.exists():
        raise SystemExit(f"{target} exists: the test sets are scored once (delete it only to redo a failed scoring)")
    manifest = preds_dir / "manifest.json"
    if not manifest.exists() or "finished" not in json.loads(manifest.read_text()):
        raise SystemExit(f"{manifest} is missing or has no 'finished' time: let --predict-test run to the end first")
    names = run_names or heldout_run_names()
    missing = [f"{split}/{name}.csv" for split in TEST_SPLITS for name in names if not (preds_dir / split / f"{name}.csv").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} test prediction files are missing, e.g. {missing[0]}; run --predict-test")
    if run_names is None:  # every pre-registered average and pair must be scored
        declared = [f"{model}_seed{seed}" for a, b, seeds in TEST_AVERAGES for model in (a, b) for seed in seeds]
        declared += [f"{model}_seed0" for pair in TEST_PAIRS for model in pair]
        absent = sorted(set(declared) - set(names))
        if absent:
            raise SystemExit(f"pre-registered runs missing from TEST_MODELS: {', '.join(absent)}")
    val_bias = pd.read_csv(val_metrics or RESULTS_DIR / "metrics_val.csv").set_index("run")["bias"]
    no_bias = sorted(set(names) - set(val_bias.index))
    if no_bias:
        raise SystemExit(f"no validation bias for {', '.join(no_bias)} in metrics_val.csv (needed for the adjusted gaps)")
    families = list(dict.fromkeys(run_family(name) for name in names))
    pairs = [pair for pair in TEST_PAIRS if set(pair) <= set(families)]

    puzzles = load_puzzles(processes=workers)
    val_averages = prediction_averages(
        lambda name: val_preds_dir / f"{name}.csv" if (val_preds_dir / f"{name}.csv").exists() else None,
        select_puzzles(puzzles, "val", n=VAL_SAMPLE),
    )
    if len(val_averages) < sum(len(seeds) for *_, seeds in TEST_AVERAGES):
        print(f"note: validation averages for {len(val_averages)} of the pre-registered pairs (prediction files missing in {val_preds_dir})")
    rows, bands, ensembles, averages, strata, breakdowns = [], [], [], [], [], {}
    for split in TEST_SPLITS:
        evaluation_set = select_puzzles(puzzles, split)
        paths = [preds_dir / split / f"{name}.csv" for name in names]
        for name, path in zip(names, paths):
            metrics, by_band = score_run(path, evaluation_set)
            rows.append({"run": name, "split": split, **metrics})
            bands.append(by_band.reset_index(names="band").assign(run=name, split=split))
        ensembles.append(score_ensembles(paths, evaluation_set).reset_index().assign(split=split))
        averages.append(
            prediction_averages(lambda name: preds_dir / split / f"{name}.csv" if name in names else None, evaluation_set)
            .assign(split=split)
        )
        breakdowns[f"{split}_by_themes.csv"] = breakdown_table(evaluation_set, paths, "themes", TEST_THEME_MIN_COUNT)
        breakdowns[f"{split}_by_solution_plies.csv"] = breakdown_table(evaluation_set, paths, "solution_plies")
        strata.append(pair_gaps_by_stratum(paths, evaluation_set, pairs, TEST_THEME_MIN_COUNT).assign(split=split))
    del puzzles
    metrics = pd.DataFrame(rows)
    summary = pd.concat(
        [summarize_runs(metrics[metrics["split"] == split].set_index("run")).assign(split=split) for split in TEST_SPLITS]
    )
    summary = summary.rename_axis("model").reset_index()
    shift = shift_table(metrics, families)
    shift = shift.round(1).assign(followed=shift["followed"].round(3))
    gaps = pair_gaps(summary, pairs).round(1)
    # Diagnostic: the same gaps after removing each run's validation offset (its validation bias).
    adjusted = metrics.copy()
    adjusted["rmse_adjusted"] = [
        offset_adjusted_rmse(rmse, bias, val_bias[run]) for run, rmse, bias in adjusted[["run", "rmse", "bias"]].itertuples(index=False)
    ]
    adjusted["model"] = adjusted["run"].map(run_family)
    adjusted_mean = adjusted.groupby(["model", "split"])["rmse_adjusted"].mean().unstack("split")
    adjusted_gaps = pd.DataFrame(
        [
            {"model_a": a, "model_b": b, **{f"adj_gap_{split}": adjusted_mean.loc[a, split] - adjusted_mean.loc[b, split] for split in TEST_SPLITS}}
            for a, b in pairs
        ],
        columns=["model_a", "model_b"] + [f"adj_gap_{split}" for split in TEST_SPLITS],
    )
    if not gaps.empty:  # the raw gaps next to the adjusted ones
        adjusted_gaps = gaps.merge(adjusted_gaps, on=["model_a", "model_b"], how="left")
    adjusted_gaps = adjusted_gaps.round(1)
    ensembles = pd.concat(ensembles, ignore_index=True)
    averages = pd.concat(averages, ignore_index=True)
    strata = pd.concat(strata, ignore_index=True)

    (out_dir / "analysis").mkdir(parents=True, exist_ok=True)
    summary.round(2).to_csv(out_dir / "metrics_test_summary.csv", index=False)
    pd.concat(bands)[["run", "split", "band", "n", "rmse", "mae", "bias"]].round(1).to_csv(
        out_dir / "metrics_test_bands.csv", index=False
    )
    ensembles.round(2).to_csv(out_dir / "metrics_test_ensembles.csv", index=False)
    averages.round(4).to_csv(out_dir / "analysis" / "test_averages.csv", index=False)
    val_averages.round(4).to_csv(out_dir / "analysis" / "val_averages.csv", index=False)
    for name, table in breakdowns.items():
        table.round(1).to_csv(out_dir / "analysis" / name, index_label=name.split("_by_")[1][: -len(".csv")])
    shift.to_csv(out_dir / "analysis" / "test_shift.csv")
    gaps.to_csv(out_dir / "analysis" / "test_pairs.csv", index=False)
    strata.round(2).to_csv(out_dir / "analysis" / "test_pairs_by_stratum.csv", index=False)
    adjusted_gaps.to_csv(out_dir / "analysis" / "test_pairs_adjusted.csv", index=False)
    unfinished = target.with_name(target.name + ".unfinished")  # last, and atomic: it marks the test sets as scored
    metrics.round(4).to_csv(unfinished, index=False)
    os.replace(unfinished, target)
    print(summary.pivot(index="model", columns="split", values="rmse_mean").round(1).to_string())
    print(f"test metric tables -> {out_dir}")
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
    if args.analyze:
        analyze_validation(args.workers)
        return
    if args.figures:
        draw_figures()
        return
    if args.blog_figures:
        draw_blog_figures()
        return
    if args.demo:
        from tactigraph.demo import make_demo_sample, run_demo  # local import: loads torch only when needed

        if args.rebuild_sample:
            make_demo_sample(load_puzzles(processes=args.workers))
        run_demo(seed=args.seed)
        return
    if args.explain:
        explain_runs(args.explain, args.workers)
        return
    if args.predict_test:
        run_predict_test(args)
        return
    if args.evaluate_test:
        evaluate_test_sets(out_dir=args.out_dir or RESULTS_DIR, workers=args.workers)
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
    else:  # unreachable: argparse limits --model to MODEL_CHOICES, all handled above
        raise SystemExit(f"unknown --model {args.model}")
    write_predictions(preds["puzzle_id"], preds["y_pred"], preds_path)
    print(f"predictions -> {preds_path}")


if __name__ == "__main__":
    main()
