"""Tests for the command line in ``run.py``: run names and the training-sample size.

Run names are the stems of the prediction files, so ``evaluate.py`` groups a
model's seeds by them; a new option must leave every existing name unchanged.
Run with ``uv run pytest``.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run.py sits at the repo root
import run  # noqa: E402


def test_default_sample_size_keeps_the_existing_run_names():
    """Without --train-size the names are exactly those of the milestone runs."""
    assert run.get_run_name(run.parse_args(["--model", "gnn", "--graph", "g1", "--arch", "aggrmax", "--ema"])) == (
        "g1-aggrmax-ema_seed0"
    )
    assert run.get_run_name(run.parse_args(["--model", "b2", "--seed", "2"])) == "b2_seed2"
    explicit = run.parse_args(["--model", "gnn", "--train-size", str(run.TRAIN_SAMPLE)])
    assert run.get_run_name(explicit) == "g1_seed0"


def test_other_sample_sizes_are_added_last_to_the_run_name():
    """A non-default size follows every other part of the name, before the seed."""
    args = run.parse_args(
        ["--model", "gnn", "--graph", "g1", "--arch", "aggrmax", "--ema", "--train-size", "300000"]
    )
    assert run.get_run_name(args) == "g1-aggrmax-ema-n300k_seed0"
    args = run.parse_args(["--model", "b2", "--train-size", "30000", "--seed", "1"])
    assert run.get_run_name(args) == "b2-n30k_seed1"


def test_sample_size_labels():
    """Round sizes are abbreviated; others are written out."""
    assert run.sample_size_label(30_000) == "30k"
    assert run.sample_size_label(1_000_000) == "1m"
    assert run.sample_size_label(12_345) == "12345"


@pytest.mark.parametrize(
    "argv",
    [
        ["--model", "gnn", "--tune", "--train-size", "300000"],  # searches stay on the default sample
        ["--evaluate", "--train-size", "300000"],
        ["--model", "gnn", "--train-size", "0"],
        ["--model", "b2", "--mmap-graphs"],  # graph-cache options are for GNN runs and --graphs
        ["--evaluate", "--graph-cache-dir", "elsewhere"],
    ],
)
def test_options_are_refused_where_they_do_not_apply(argv):
    """--train-size is for training runs and --graphs only, and must be positive; the cache options likewise."""
    with pytest.raises(SystemExit):
        run.parse_args(argv)


def test_cache_options_change_where_graphs_are_read_not_the_run(tmp_path):
    """--mmap-graphs and --graph-cache-dir leave the run name alone and reach the cache loader."""
    argv = ["--model", "gnn", "--graph", "g2", "--train-size", "300000", "--mmap-graphs"]
    args = run.parse_args(argv + ["--graph-cache-dir", str(tmp_path)])
    assert run.get_run_name(args) == "g2-n300k_seed0"
    assert run.graph_storage(args) == {"mmap": True, "cache_dir": tmp_path.resolve()}
    assert run.graph_storage(run.parse_args(["--model", "gnn"])) == {"mmap": False}
    assert run.parse_args(["--graphs", "--graph", "g2", "--mmap-graphs"]).mmap_graphs


def test_training_samples_are_nested():
    """The first n puzzles of a larger training sample are exactly the smaller sample."""
    from tactigraph.data import get_split_path, load_puzzles, select_puzzles

    if not get_split_path().exists():
        pytest.skip("no split table; run `uv run python run.py --data` first")
    puzzles = load_puzzles()
    small = select_puzzles(puzzles, "train", n=30_000)["PuzzleId"].tolist()
    large = select_puzzles(puzzles, "train", n=100_000)["PuzzleId"].tolist()
    assert large[:30_000] == small


def test_b3_search_tries_its_learning_rates_with_the_weight_average(tmp_path, monkeypatch):
    """The B3 search trains each learning rate of its grid once (EMA, short patience), resumes, and saves the best."""
    import pandas as pd
    import torch

    calls = []

    def fake_train_b3(settings, model_name, train, val, seed, checkpoint_path=None):
        calls.append(settings)
        rmse = {1e-5: 230.0, 3e-5: 225.0, 1e-4: 228.0}[settings["lr"]]  # 3e-5 is best
        history = pd.DataFrame({"epoch": [1, 2], "val_rmse": [rmse + 5, rmse]})
        return torch.nn.Linear(1, 1), history, None

    monkeypatch.setattr(run, "train_b3", fake_train_b3)
    monkeypatch.setattr(run, "load_samples", lambda workers, train_size=run.TRAIN_SAMPLE: (None, None))
    monkeypatch.setattr(run, "TUNING_DIR", tmp_path)
    args = run.parse_args(["--model", "b3", "--tune"])
    run.tune_b3(args)
    assert [settings["lr"] for settings in calls] == run.B3_LR_GRID["b3"]
    assert all(s["ema_decay"] == run.EMA_DECAY and s["patience"] == run.B3_SEARCH_PATIENCE for s in calls)
    assert json.loads((tmp_path / "b3_best.json").read_text()) == {"lr": 3e-5}
    run.tune_b3(args)  # every trial is recorded, so a rerun trains nothing
    assert len(calls) == 3


def test_b3_learning_rate_grids_contain_the_first_run_values():
    """Each variant's grid includes the learning rate its untuned runs used, and the grids differ."""
    for model in ("b3", "b3-scratch"):
        assert run.B3_SETTINGS["lr"][model] in run.B3_LR_GRID[model]
    assert run.B3_LR_GRID["b3"] != run.B3_LR_GRID["b3-scratch"]
