"""Is the models' average offset (bias) a property of the trained models or of the data?

Question
--------
On the validation subsample the trained models rate puzzles too low on
average (a negative mean signed error). If a model has the same offset on
puzzles it was trained on, the offset belongs to the trained model, and a
correction measured on training data would be legitimate, with no retraining.
If the offset appears on validation puzzles only, something differs between
the pipelines and must be investigated.

Method
------
Each saved checkpoint in ``GNN_RUNS`` and ``B3_RUNS`` predicts, in
evaluation mode, the 30k validation subsample and the first ``TRAIN_SUBSET``
puzzles of the training sample. Samples are nested, so those training
puzzles are inside every run's training sample (30k, 100k or 300k). The
script reports the mean signed error (prediction minus rating) and the RMSE
on each.

B3 runs Maia-2, which has BatchNorm layers. For B3 the script also
re-estimates every BatchNorm's running statistics on ``BATCHNORM_BATCHES``
shuffled training batches with the final weights (dropout off,
``recompute_batchnorm``) and scores again, to see how much of B3's offset
comes from statistics gathered while the weights were still changing.

Command
-------
::

    uv run python experiments/bias_check.py

It needs the runs' checkpoints under ``checkpoints/<run>/`` (``best.pt``
and ``settings.json``), and builds any missing G1 and G2 graph caches of the
100k training sample and the validation subsample. It reads only the
training sample and the validation subsample; the test sets are never read.
Run it on a GPU when no other job is using it.

Output
------
``results/experiments/bias_check.csv``
    One row per run, condition (``as trained`` or ``BatchNorm recomputed``)
    and split (``val`` or ``train30k``), with ``bias`` and ``rmse``. The
    script also prints the table with the two splits side by side.
"""

import argparse
import gc
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run.py sits at the repository root, outside the package

import run  # noqa: E402
from tactigraph.evaluate import align_predictions, compute_metrics  # noqa: E402
from tactigraph.graphs import load_or_build_graphs  # noqa: E402
from tactigraph.maia import MaiaPuzzles, maia_loader  # noqa: E402
from tactigraph.train import device, predict, set_seed  # noqa: E402

OUT_PATH = ROOT / "results" / "experiments" / "bias_check.csv"
TRAIN_SUBSET = 30_000  # first puzzles of the training sample, inside every run's training sample
# The checkpoints scored, by graph variant (the variant's graph caches are loaded once per group).
GNN_RUNS = {
    "g2": ["g2-aggrmax-ema-n300k_seed0", "g2-aggrmax-ema_seed0", "g2-aggrmax-ema_seed1", "g2-aggrmax-ema_seed2"],
    "g1": ["g1-aggrmax-ema-n300k_seed0", "g1-aggrmax-ema-n30k_seed0", "g1-aggrmax_seed0", "g1-aggrmax_seed1"],
}
B3_RUNS = ["b3-ema-n300k_seed0"]
PREDICT_BATCH_SIZE = 256
# BatchNorm re-estimation: B3's training batch size, and enough batches for
# stable statistics; the seed fixes which batches are drawn.
BATCHNORM_BATCH_SIZE = 128
BATCHNORM_BATCHES = 200
BATCHNORM_SEED = 0


def bias_and_rmse(predictions: pd.DataFrame, rows: pd.DataFrame) -> tuple:
    """Mean signed error and RMSE of predictions against the rows' ratings.

    Args:
        predictions: Columns ``puzzle_id`` and ``y_pred`` (from ``predict``).
        rows: The scored puzzles (``PuzzleId``, ``Rating``); every one must
            have a prediction.

    Returns:
        ``(bias, rmse)`` in rating points; a negative bias means the model
        rates the puzzles too low.
    """
    metrics = compute_metrics(*align_predictions(predictions, rows))
    return metrics["bias"], metrics["rmse"]


def recompute_batchnorm(model: torch.nn.Module, loader, batches: int = BATCHNORM_BATCHES) -> None:
    """Re-estimate every BatchNorm's running statistics on training batches, with dropout off.

    The statistics are reset and then averaged with equal weight over the
    batches (``momentum=None``); every other layer stays in evaluation mode,
    and no weight changes.

    Args:
        model: A model with BatchNorm layers (B3).
        loader: Shuffled training batches.
        batches: How many batches to average over.
    """
    model.eval()
    norms = [module for module in model.modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)]
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None  # cumulative average over the batches below
        norm.train()
    seen = 0
    with torch.no_grad():
        for batch in loader:
            if seen == batches:
                break
            model(batch.to(device))
            seen += 1
    model.eval()
    print(f"  recomputed {len(norms)} BatchNorm layers on {seen} batches", flush=True)


def score(run_name: str, condition: str, split: str, predictions: pd.DataFrame, rows: pd.DataFrame) -> dict:
    """Score one run on one set of puzzles, print the line and return it as a table row.

    Args:
        run_name: The checkpoint's run name.
        condition: ``"as trained"`` or ``"BatchNorm recomputed"``.
        split: ``"val"`` or ``"train30k"``.
        predictions: The run's predictions for ``rows``.
        rows: The scored puzzles.

    Returns:
        ``{"run", "condition", "split", "bias", "rmse"}``.
    """
    bias, rmse = bias_and_rmse(predictions, rows)
    print(f"{run_name:32s} {condition:20s} {split:9s} bias {bias:+7.1f}  RMSE {rmse:6.1f}", flush=True)
    return {"run": run_name, "condition": condition, "split": split, "bias": bias, "rmse": rmse}


def parse_args(argv=None) -> argparse.Namespace:
    """Read the command line (``--workers``)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=12, help="processes for building missing graph caches")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    """Score every checkpoint on validation and training puzzles; write and print the table."""
    args = parse_args(argv)
    train, val = run.load_samples(args.workers)  # the 100k training sample and the validation subsample
    train_subset = train.iloc[:TRAIN_SUBSET]
    rows = []

    for variant, run_names in GNN_RUNS.items():
        train_graphs = load_or_build_graphs(train, "train", variant, processes=args.workers)
        val_graphs = load_or_build_graphs(val, "val", variant, processes=args.workers)
        loader_options = dict(batch_size=PREDICT_BATCH_SIZE, num_workers=run.LOADER_WORKERS)
        loaders = {
            "val": (DataLoader(val_graphs, **loader_options), val),
            "train30k": (DataLoader(Subset(train_graphs, range(TRAIN_SUBSET)), **loader_options), train_subset),
        }
        for run_name in run_names:
            model, _ = run.load_checkpoint(run_name)
            model.to(device)
            for split, (loader, split_rows) in loaders.items():
                rows.append(score(run_name, "as trained", split, predict(model, loader), split_rows))
            del model
        del train_graphs, val_graphs, loaders
        gc.collect()

    val_loader = maia_loader(MaiaPuzzles(val), PREDICT_BATCH_SIZE, workers=run.LOADER_WORKERS)
    train_loader = maia_loader(MaiaPuzzles(train_subset), PREDICT_BATCH_SIZE, workers=run.LOADER_WORKERS)
    shuffled_loader = maia_loader(
        MaiaPuzzles(train_subset), BATCHNORM_BATCH_SIZE, shuffle=True, workers=run.LOADER_WORKERS
    )
    for run_name in B3_RUNS:
        model, _ = run.load_checkpoint(run_name)  # the whole model, Maia-2 included, from the checkpoint
        model.to(device)
        for condition in ("as trained", "BatchNorm recomputed"):
            if condition == "BatchNorm recomputed":
                set_seed(BATCHNORM_SEED)
                recompute_batchnorm(model, shuffled_loader)
            for split, loader, split_rows in (("val", val_loader, val), ("train30k", train_loader, train_subset)):
                rows.append(score(run_name, condition, split, predict(model, loader), split_rows))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT_PATH, index=False)
    print(table.pivot_table(index=["run", "condition"], columns="split", values=["bias", "rmse"]).round(1).to_string())
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
