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
    """Without --train-size the names are exactly those of the reported 100k runs."""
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
        """Stand-in for ``train_b3``: record the settings, return a fixed history for each learning rate."""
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


def test_feature_ablations_are_named_like_h1_and_use_the_standard_graphs():
    """nomob/nodeg/notime take their place in the run name; only norule changes the graphs."""
    for ablation in ("nomob", "nodeg", "notime", "norule"):
        args = run.parse_args(["--model", "gnn", "--graph", "g1", "--ablation", ablation, "--arch", "aggrmax", "--ema"])
        assert run.get_run_name(args) == f"g1-{ablation}-aggrmax-ema_seed0"
    for ablation in (None, "nomob", "nodeg", "notime"):
        assert run.ablation_switches(ablation) == {"mobility": True, "with_rule_edges": True, "branch_policy": "forcing"}
    assert run.ablation_switches("norule")["with_rule_edges"] is False
    assert set(run.ABLATION_MASKS) == set(run.ABLATIONS) - {"norule"}


def test_feature_ablations_reach_the_model_settings(tmp_path, monkeypatch):
    """run_gnn hands the masked feature groups to the model and records them in settings.json."""
    import pandas as pd
    import torch

    import tactigraph.train

    seen = {}

    def fake_train_gnn(settings, train_graphs, val_graphs, ratings, seed, checkpoint_path=None, move_maia_stats=None):
        """Stand-in for ``train_gnn``: record the settings, return a dummy model and history."""
        seen["settings"] = settings
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        return torch.nn.Linear(1, 1), pd.DataFrame({"epoch": [1], "val_rmse": [250.0]}), None

    monkeypatch.setattr(run, "train_gnn", fake_train_gnn)
    monkeypatch.setattr(run, "load_graph_samples", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(run, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(run, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(tactigraph.train, "predict", lambda model, loader: pd.DataFrame())
    expected = {"nodeg": ["degree"], "notime": ["time_step"], "nomob": ["mobility"], "norule": [], None: []}
    for ablation, masked in expected.items():
        argv = ["--model", "gnn", "--graph", "g1", "--arch", "aggrmax", "--ema"]
        args = run.parse_args(argv + (["--ablation", ablation] if ablation else []))
        name = run.get_run_name(args)
        run.run_gnn(args, name)
        assert seen["settings"]["masked_features"] == masked, ablation
        saved = json.loads((tmp_path / "checkpoints" / name / "settings.json").read_text())
        assert saved["masked_features"] == masked and saved["relation_aggr"] == "max", ablation


@pytest.mark.parametrize(
    "argv",
    [
        ["--model", "b2", "--ablation", "nodeg"],  # ablations change the GNN's inputs only
        ["--model", "gnn", "--position-input", "maia", "--ablation", "nodeg"],  # no piece graph to ablate
        ["--model", "b3", "--position-input", "hybrid"],
        ["--model", "gnn", "--tune", "--position-input", "hybrid"],
        ["--describe", "00sHx", "--graph", "g2", "--branches", "random"],  # --describe shows Forcing branches
    ],
)
def test_combinations_that_would_do_nothing_are_refused(argv):
    """An option that would be silently ignored is an error instead."""
    with pytest.raises(SystemExit):
        run.parse_args(argv)


def test_position_inputs_are_named_after_the_graph_variant():
    """--position-input hybrid / maia add -hybrid / -maiaonly; the default adds nothing."""
    base = ["--model", "gnn", "--graph", "g2", "--arch", "aggrmax", "--ema"]
    assert run.get_run_name(run.parse_args(base + ["--position-input", "hybrid"])) == "g2-hybrid-aggrmax-ema_seed0"
    assert run.get_run_name(run.parse_args(base + ["--position-input", "maia"])) == "g2-maiaonly-aggrmax-ema_seed0"
    assert run.get_run_name(run.parse_args(base)) == "g2-aggrmax-ema_seed0"


def test_build_gnn_keeps_every_option_of_the_settings():
    """A model rebuilt from settings.json has the mask and the position input of the run."""
    settings = {**run.GNN_SETTINGS, "masked_features": ["degree"], "position_input": "hybrid", "relation_aggr": "max"}
    model = run.build_gnn(settings)
    assert model.position_input == "hybrid" and model.position_proj is not None
    assert model.node_mask[24:30].eq(0).all() and model.node_mask.sum() == 35 - 6
    old = {key: value for key, value in run.GNN_SETTINGS.items() if key not in ("masked_features", "position_input")}
    plain = run.build_gnn(old)  # settings saved before these options existed
    assert plain.position_input == "graph" and plain.node_mask.eq(1).all()


def test_homogeneous_architecture_is_named_like_the_others():
    """--arch homogeneous sets conv and names the run g1-homogeneous-ema_seed0."""
    args = run.parse_args(["--model", "gnn", "--graph", "g1", "--arch", "homogeneous", "--ema"])
    assert run.get_run_name(args) == "g1-homogeneous-ema_seed0"
    assert run.ARCH_VARIANTS["homogeneous"] == {"conv": "homogeneous"}


def test_branch_policies_need_g2():
    """A branch policy without --graph g2 would be ignored and overwrite the plain G1 run: refused."""
    for policy in ("random", "allreplies"):
        with pytest.raises(SystemExit):
            run.parse_args(["--model", "gnn", "--branches", policy])  # --graph defaults to g1
        args = run.parse_args(["--model", "gnn", "--graph", "g2", "--branches", policy, "--arch", "aggrmax", "--ema"])
        assert run.get_run_name(args) == f"g2-{policy}-aggrmax-ema_seed0"


def test_move_maia_option_naming_refusals_and_settings(tmp_path, monkeypatch):
    """--move-maia names runs -maiamoves, is refused where it cannot work, and reaches the model settings."""
    import pandas as pd
    import torch

    import tactigraph.hybrid
    import tactigraph.train

    base = ["--model", "gnn", "--graph", "g2", "--arch", "aggrmax", "--ema", "--move-maia"]
    assert run.get_run_name(run.parse_args(base)) == "g2-maiamoves-aggrmax-ema_seed0"
    mapped = run.parse_args(base + ["--train-size", "300000", "--mmap-graphs"])  # the 300k G2 cache is memory-mapped
    assert mapped.mmap_graphs and run.get_run_name(mapped) == "g2-maiamoves-aggrmax-ema-n300k_seed0"
    with pytest.raises(SystemExit):  # position embeddings stay refused there (12 GB for 300k G2)
        run.parse_args(["--model", "gnn", "--graph", "g2", "--position-input", "hybrid", "--mmap-graphs"])
    for extra in (["--position-input", "maia"], ["--tune"]):
        with pytest.raises(SystemExit):
            run.parse_args(base + extra)
    with pytest.raises(SystemExit):
        run.parse_args(["--model", "gnn", "--arch", "homogeneous", "--move-maia"])
    with pytest.raises(SystemExit):
        run.parse_args(["--model", "b2", "--move-maia"])
    seen = {}
    table = {"log_probs": torch.tensor([[-1.0, -2.0, -3.0], [-3.0, -2.0, -1.0]])}

    def fake_train_gnn(settings, train_graphs, val_graphs, ratings, seed, checkpoint_path=None, move_maia_stats=None):
        """Stand-in for ``train_gnn``: record the settings, move statistics and training data; return a dummy model."""
        seen.update(settings=settings, stats=move_maia_stats, train=train_graphs)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        return torch.nn.Linear(1, 1), pd.DataFrame({"epoch": [1]}), None

    monkeypatch.setattr(run, "train_gnn", fake_train_gnn)
    monkeypatch.setattr(run, "maia_move_tables", lambda args: (table, table))
    monkeypatch.setattr(run, "load_graph_samples", lambda *a, **k: ("train graphs", "val graphs", None))
    monkeypatch.setattr(tactigraph.hybrid, "WithMoveProbabilities", lambda graphs, table: ("wrapped", graphs))
    monkeypatch.setattr(run, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(run, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(tactigraph.train, "predict", lambda model, loader: pd.DataFrame())
    args = run.parse_args(base)
    run.run_gnn(args, run.get_run_name(args))
    assert seen["settings"]["move_maia_levels"] == 3
    assert seen["train"] == ("wrapped", "train graphs")
    assert torch.allclose(seen["stats"][0], torch.tensor([-2.0, -2.0, -2.0]))
    model = run.build_gnn(seen["settings"])  # a checkpoint's settings rebuild the same model shape
    assert model.move_maia_levels == 3
