"""Entry point for every experiment run.

Examples::

    uv run python run.py --model gnn --graph g1 --seed 0
    uv run python run.py --model b2 --seed 0
    uv run python run.py --model b3-scratch --seed 0

Each run writes its predictions to ``results/preds/<run name>.csv`` with
columns ``puzzle_id, y_pred``; ``tactigraph.evaluate`` scores those files.
"""

import argparse
from pathlib import Path

from tactigraph.graphs import GRAPH_VARIANTS

MODEL_CHOICES = ("b1", "b2", "b3", "b3-scratch", "gnn")
PREDS_DIR = Path(__file__).parent / "results" / "preds"


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command-line options of a run.

    Args:
        argv: Argument list to parse; ``None`` reads ``sys.argv``.

    Returns:
        The parsed options: ``model``, ``graph`` and ``seed``.
    """
    parser = argparse.ArgumentParser(description="Train and evaluate one TactiGraph model.")
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        required=True,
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
    return parser.parse_args(argv)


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


def main(argv=None) -> None:
    """Run one experiment: build the data, train the model, write predictions.

    Args:
        argv: Argument list to parse; ``None`` reads ``sys.argv``.
    """
    args = parse_args(argv)
    run_name = get_run_name(args)
    preds_path = PREDS_DIR / f"{run_name}.csv"
    print(f"run {run_name}: model={args.model} graph={args.graph} seed={args.seed}")
    print(f"predictions -> {preds_path}")
    raise SystemExit("Not implemented yet: no model is wired into run.py.")


if __name__ == "__main__":
    main()
