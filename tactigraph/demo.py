"""A quick end-to-end check on the CPU, with puzzles that ship with the repository.

The full experiments need the 1.4 GB download, graph caches and hours of GPU
time. This demo needs none of them: ``demo/puzzles.csv`` holds 1,300 Lichess
puzzles (``DEMO_TRAIN`` training and ``DEMO_VAL`` validation puzzles, drawn
from the project's own training sample and validation subsample, see
``make_demo_sample``), and ``run_demo`` runs the whole pipeline on them in a
few minutes on a CPU:

1. read the puzzles (``read_demo_sample``);
2. B1, the training mean, scored on the validation puzzles;
3. build the G1 graph of every puzzle with ``tactigraph.graphs.puzzle_to_graph``;
4. train a small G1 model (``DEMO_SETTINGS``: the reported models'
   architecture, ``TactiGraphGNN`` with relations combined by max and an
   average of the weights, at a smaller width) with the project's own
   training loop, ``tactigraph.train.train_model``;
5. predict the validation puzzles and score both models with
   ``tactigraph.evaluate.compute_metrics``, the function that scores every
   reported run.

Run it with::

    uv run python run.py --demo

It is a smoke test, not a result: with 1,000 training puzzles the model
learns little (the reported runs use ``TRAIN_SAMPLE`` = 100,000). It checks
that data, graphs, model, training loop and metrics fit together.

To keep it portable, the demo builds graphs in this process (no worker pool,
no cache, ``DataLoader`` with ``num_workers=0``), runs on the CPU even when a
GPU is present, and never imports LightGBM (which needs ``libomp`` on macOS),
so B2 is left out.

The sample file is made once, from the full data, by ``make_demo_sample``
(``run.py --demo --rebuild-sample`` calls ``make_demo_sample(load_puzzles())``).
Importing this module is cheap: everything that needs torch is imported
inside ``run_demo``.
"""

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tactigraph.data import TRAIN_SAMPLE, select_puzzles
from tactigraph.evaluate import align_predictions, compute_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_SAMPLE = REPO_ROOT / "demo" / "puzzles.csv"
# The first puzzles of the training sample and of the validation subsample
# (samples are nested, so these lie inside the 100k and the 30k every model uses).
DEMO_TRAIN = 1_000
DEMO_VAL = 300
# Columns of the sample file: what puzzle_to_graph needs (PuzzleId, FEN,
# Moves, Rating), the themes for error analysis, and the split.
DEMO_COLUMNS = ("PuzzleId", "split", "Rating", "FEN", "Moves", "Themes")

# The demo's G1 model and its training. The architecture is that of the
# reported models (the "-aggrmax-ema" runs: relations combined by max, an
# exponential moving average of the weights), at the smallest sensible size:
# hidden width 64 and 3 layers instead of the tuned 192 and 3. Learning rate
# and weight decay are run.py's first-run defaults. 8 epochs of 1,000 puzzles
# in batches of 32 are 256 optimizer steps.
DEMO_SETTINGS = {
    "hidden": 64,
    "num_layers": 3,
    "heads": 4,
    "dropout": 0.1,
    "feed_forward": False,
    "relation_aggr": "max",
    "ema_decay": 0.999,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 32,
}
DEMO_EPOCHS = 8
DEMO_DEVICE = "cpu"  # the demo must behave the same on every machine


def _theme_text(themes) -> str:
    """Join one puzzle's themes into a space-separated string.

    Args:
        themes: A list or array of theme names (as ``load_puzzles`` returns
            them), a string that is already joined, or ``None``.

    Returns:
        The themes separated by single spaces (empty if there are none).
    """
    if themes is None:
        return ""
    if isinstance(themes, str):
        return themes
    return " ".join(str(theme) for theme in themes)


def make_demo_sample(
    puzzles: pd.DataFrame, path=DEMO_SAMPLE, train_size: int = DEMO_TRAIN, val_size: int = DEMO_VAL
) -> pd.DataFrame:
    """Write the demo's puzzles: the first training and validation puzzles of the project's samples.

    ``select_puzzles`` returns the puzzles that pass the filters in their
    fixed sampling order, so its first ``train_size`` training puzzles are the
    first puzzles of the 100k training sample, and its first ``val_size``
    validation puzzles are the first of the 30k validation subsample.

    Args:
        puzzles: The puzzle table as ``tactigraph.data.load_puzzles`` returns
            it (Lichess columns plus ``split`` and ``sample_rank``).
        path: Where to write the CSV.
        train_size: Number of training puzzles.
        val_size: Number of validation puzzles.

    Returns:
        The table written: one row per puzzle, training puzzles first, with
        the columns ``DEMO_COLUMNS`` (``Themes`` as a space-separated string).
    """
    parts = []
    for split, n in (("train", train_size), ("val", val_size)):
        rows = select_puzzles(puzzles, split, n=n)
        parts.append(
            pd.DataFrame(
                {
                    "PuzzleId": rows["PuzzleId"].to_numpy(dtype=str),
                    "split": split,
                    "Rating": rows["Rating"].to_numpy(dtype=int),
                    "FEN": rows["FEN"].to_numpy(dtype=str),
                    "Moves": rows["Moves"].to_numpy(dtype=str),
                    "Themes": [_theme_text(themes) for themes in rows["Themes"].tolist()],
                }
            )
        )
    table = pd.concat(parts, ignore_index=True)[list(DEMO_COLUMNS)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def read_demo_sample(path=DEMO_SAMPLE) -> tuple:
    """Read the demo's puzzles back as a training and a validation table.

    Args:
        path: A CSV written by ``make_demo_sample``.

    Returns:
        ``(train, val)``: puzzle tables in the file's order, with the columns
        of ``DEMO_COLUMNS`` and ``Themes`` as lists of theme names (as in
        ``load_puzzles``), each with a fresh 0..n-1 index.

    Raises:
        ValueError: If a column is missing or either split is empty.
    """
    # Read every column as text first (keep_default_na=False keeps a puzzle
    # without themes as "" instead of NaN), then convert the rating.
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(set(DEMO_COLUMNS) - set(table.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    table["Rating"] = table["Rating"].astype(int)
    table["Themes"] = [text.split() for text in table["Themes"]]
    train = table[table["split"] == "train"].reset_index(drop=True)
    val = table[table["split"] == "val"].reset_index(drop=True)
    if train.empty or val.empty:
        raise ValueError(f"{path}: needs both training and validation puzzles")
    return train, val


def _print_results(results: dict, train_size: int) -> None:
    """Print the demo's results table, headed by what the numbers mean.

    Args:
        results: ``{model name: metrics}`` with the keys of ``compute_metrics``
            plus ``seconds``.
        train_size: Number of training puzzles the models saw.
    """
    print(
        f"\nSmoke test on {train_size:,} training puzzles: it checks that the pipeline runs end to end; "
        f"the reported results use {TRAIN_SAMPLE:,} (README)."
    )
    print(f"{'model':6s} {'RMSE':>7s} {'MAE':>7s} {'Spearman':>9s} {'seconds':>8s}")
    for name, metrics in results.items():
        spearman = "n/a" if np.isnan(metrics["spearman"]) else f"{metrics['spearman']:.3f}"  # B1 is constant
        print(
            f"{name.upper():6s} {metrics['rmse']:7.1f} {metrics['mae']:7.1f} {spearman:>9s} {metrics['seconds']:8.1f}"
        )


def run_demo(path=DEMO_SAMPLE, threads: int = 4, seed: int = 0, epochs: int = DEMO_EPOCHS) -> dict:
    """Run B1 and a small G1 model end to end on the demo puzzles, on the CPU.

    Builds every graph in this process, trains with ``train_model`` (early
    stopping is switched off: every epoch runs, and the best epoch's weights
    are kept), predicts the validation puzzles and prints a table of RMSE,
    MAE, Spearman's rho and the seconds each model took (for G1: building
    the graphs, training and predicting).

    Args:
        path: The demo sample (``make_demo_sample``).
        threads: CPU threads torch may use (restored afterwards).
        seed: Random seed of the G1 model (initialization, batch order, dropout).
        epochs: Training epochs, each ``DEMO_TRAIN / batch_size`` (rounded
            up) optimizer steps. The default gives 256 steps; the test suite
            uses 1.

    Returns:
        ``{"b1": metrics, "g1": metrics}``, each the dict of
        ``tactigraph.evaluate.compute_metrics`` on the validation puzzles plus
        ``seconds``; G1's also has ``parameters`` (the reported count, see
        ``tactigraph.model.count_parameters``).
    """
    # Local imports: these modules load torch, which takes a while to import.
    import torch
    from torch_geometric.data import InMemoryDataset
    from torch_geometric.loader import DataLoader

    from tactigraph.graphs import PuzzleGraphs, build_graphs
    from tactigraph.model import TactiGraphGNN, count_parameters, feature_statistics
    from tactigraph.train import predict, set_seed, train_model

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        train, val = read_demo_sample(path)
        ratings = train["Rating"].to_numpy(dtype=float)
        results = {}

        # B1: the training mean for every puzzle (computed here, because
        # tactigraph.baselines imports LightGBM).
        start = time.perf_counter()
        b1 = pd.DataFrame({"puzzle_id": val["PuzzleId"], "y_pred": np.full(len(val), ratings.mean())})
        results["b1"] = {**compute_metrics(*align_predictions(b1, val)), "seconds": time.perf_counter() - start}

        # G1: build the graphs, train, predict.
        start = time.perf_counter()
        settings = DEMO_SETTINGS
        with tempfile.TemporaryDirectory() as folder:
            # The graphs pass through a temporary file so that training reads
            # them through PuzzleGraphs, the dataset class of the real runs.
            datasets = {}
            for split, rows in (("train", train), ("val", val)):
                graph_file = Path(folder) / f"{split}.pt"
                InMemoryDataset.save(build_graphs(rows, "g1", processes=1), str(graph_file))
                datasets[split] = PuzzleGraphs(graph_file)
            set_seed(seed)
            model = TactiGraphGNN(
                hidden=settings["hidden"],
                num_layers=settings["num_layers"],
                heads=settings["heads"],
                dropout=settings["dropout"],
                feed_forward=settings["feed_forward"],
                relation_aggr=settings["relation_aggr"],
                target_mean=ratings.mean(),
                target_sd=ratings.std(),
                feature_stats=feature_statistics(datasets["train"]),
            )
            print(f"G1: {count_parameters(model):,} parameters, {epochs} epochs on the CPU", flush=True)
            train_loader = DataLoader(datasets["train"], batch_size=settings["batch_size"], shuffle=True, num_workers=0)
            val_loader = DataLoader(datasets["val"], batch_size=2 * settings["batch_size"], num_workers=0)
            train_model(
                model,
                train_loader,
                val_loader,
                target_sd=ratings.std(),
                lr=settings["lr"],
                weight_decay=settings["weight_decay"],
                max_epochs=epochs,
                patience=epochs,  # never stop early
                ema_decay=settings["ema_decay"],
                checkpoint_path=Path(folder) / "best.pt",
                device=DEMO_DEVICE,
            )
            g1 = predict(model, val_loader, device=DEMO_DEVICE)
        results["g1"] = {
            **compute_metrics(*align_predictions(g1, val)),
            "seconds": time.perf_counter() - start,
            "parameters": count_parameters(model),
        }
        _print_results(results, len(train))
        return results
    finally:
        torch.set_num_threads(previous_threads)
