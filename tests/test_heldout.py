"""Tests for the held-out test-set step (``run.py --predict-test`` / ``--evaluate-test``).

The step must predict exactly the models decided for the test sets, with the
same code path as the validation predictions, delete only test-set caches,
and refuse to score the test sets twice. The end-to-end test runs the whole
prediction pipeline on a few *validation* puzzles with throwaway checkpoints
(random weights), under a test-set name so the cache handling is exercised,
and compares every run with a direct prediction; no test-set puzzle is read.
Run with ``uv run pytest``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run.py sits at the repo root
import run  # noqa: E402
from tactigraph.heldout import (  # noqa: E402
    TEST_SPLITS,
    file_fingerprint,
    pair_gaps,
    prediction_gap,
    remove_test_graph_cache,
    shift_table,
)


def test_the_test_list_is_the_one_decided_on_11_18():
    """33 runs: the main models at 100k (B1 one, the rest three seeds) and the 300k runs."""
    names = run.heldout_run_names()
    assert len(names) == 33 and len(set(names)) == 33
    families = {run.run_family(name) for name in names}
    assert families == {
        "b1", "b2", "g0-aggrmax-ema", "g1-aggrmax-ema", "g2-aggrmax-ema", "b3-ema",
        "g1-maiamoves-aggrmax-ema", "g2-maiamoves-aggrmax-ema",
        "b2-n300k", "g1-aggrmax-ema-n300k", "g2-aggrmax-ema-n300k", "b3-ema-n300k", "g2-maiamoves-aggrmax-ema-n300k",
    }
    assert "g1-aggrmax-ema-n300k_seed0" in names and "g1-aggrmax-ema-n300k_seed1" not in names


def test_run_kinds_and_training_sizes():
    """Names map to the right predictor and training-sample size; unsupported runs are refused."""
    assert [run.model_kind(n) for n in ("b1_seed0", "b2-n300k_seed2", "b3-ema_seed1", "g0-aggrmax-ema_seed0")] == [
        "b1", "b2", "b3", "g0",
    ]
    assert run.model_kind("g2-maiamoves-aggrmax-ema-n300k_seed2") == "g2"
    assert run.run_train_size("b2_seed0") == run.TRAIN_SAMPLE
    assert run.run_train_size("b2-n300k_seed1") == 300_000
    assert run.run_train_size("b3-ema-n30k_seed0") == 30_000
    for unsupported in ("b3-scratch-ema_seed0", "g1-norule-aggrmax-ema_seed0", "g2-random-aggrmax-ema_seed0"):
        with pytest.raises(SystemExit):
            run.model_kind(unsupported)


def test_remove_test_graph_cache_only_touches_test_splits(tmp_path):
    """Parts, manifest and single files of a test cache go; other caches and splits stay."""
    keep = [tmp_path / "g2_val_30000.part0.pt", tmp_path / "g2_train_300000.part0.pt", tmp_path / "g2_test_indist_5.pt"]
    gone = [tmp_path / "g2_test_new_5.part0.pt", tmp_path / "g2_test_new_5.part1.pt", tmp_path / "g2_test_new_5.parts.json"]
    for path in keep + gone:
        path.write_text("x")
    removed = remove_test_graph_cache(tmp_path / "g2_test_new_5.pt", "test_new")
    assert sorted(removed) == sorted(gone)
    assert all(path.exists() for path in keep) and not any(path.exists() for path in gone)
    with pytest.raises(ValueError):
        remove_test_graph_cache(tmp_path / "g2_val_30000.pt", "val")
    with pytest.raises(ValueError):  # the name must belong to the split it claims
        remove_test_graph_cache(tmp_path / "g2_val_30000.pt", "test_new")


def test_prediction_gap_and_fingerprint(tmp_path):
    """The gap is the largest absolute difference; different puzzle sets are an error."""
    a = pd.DataFrame({"puzzle_id": ["x", "y", "z"], "y_pred": [1500.0, 1200.0, 900.0]})
    b = pd.DataFrame({"puzzle_id": ["z", "x", "y"], "y_pred": [900.004, 1500.0, 1199.99]})
    assert prediction_gap(a, b) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        prediction_gap(a, b.iloc[:2])
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")  # SHA-256 of "abc", from the standard's test vectors
    assert file_fingerprint(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_shift_table_and_pair_gaps_by_hand():
    """Averages over seeds; shifts are new minus in-distribution; gaps are a minus b."""
    metrics = pd.DataFrame(
        [
            {"run": "m_seed0", "split": "test_indist", "mean_pred": 1540.0, "mean_true": 1550.0},
            {"run": "m_seed1", "split": "test_indist", "mean_pred": 1544.0, "mean_true": 1550.0},
            {"run": "m_seed0", "split": "test_new", "mean_pred": 1480.0, "mean_true": 1450.0},
            {"run": "m_seed1", "split": "test_new", "mean_pred": 1484.0, "mean_true": 1450.0},
        ]
    )
    table = shift_table(metrics, ["m"])
    assert table.loc["m", "pred_test_indist"] == 1542.0 and table.loc["m", "pred_test_new"] == 1482.0
    assert table.loc["m", "shift_pred"] == -60.0 and table.loc["m", "shift_true"] == -100.0
    assert table.loc["m", "followed"] == pytest.approx(0.6)
    summary = pd.DataFrame(
        [
            {"model": "a", "split": "test_indist", "rmse_mean": 200.0},
            {"model": "b", "split": "test_indist", "rmse_mean": 210.0},
            {"model": "a", "split": "test_new", "rmse_mean": 220.0},
            {"model": "b", "split": "test_new", "rmse_mean": 225.0},
        ]
    )
    gaps = pair_gaps(summary, [("a", "b")])
    assert gaps.loc[0, "gap_test_indist"] == -10.0 and gaps.loc[0, "gap_test_new"] == -5.0


def test_evaluate_refuses_a_second_scoring_and_missing_files(tmp_path):
    """The test sets are scored once: an existing metrics file, or a missing prediction file, stops it."""
    (tmp_path / "metrics_test.csv").write_text("run\n")
    with pytest.raises(SystemExit, match="scored once"):
        run.evaluate_test_sets(tmp_path / "preds", tmp_path)
    (tmp_path / "metrics_test.csv").unlink()
    with pytest.raises(SystemExit, match="missing"):
        run.evaluate_test_sets(tmp_path / "preds", tmp_path, run_names=["b1_seed0"])


def _validation_puzzles(n: int) -> pd.DataFrame:
    """The first n puzzles of the validation subsample (never test puzzles), or skip without data."""
    from tactigraph.data import get_split_path, load_puzzles, select_puzzles

    if not get_split_path().exists():
        pytest.skip("no split table; run `uv run python run.py --data` first")
    return select_puzzles(load_puzzles(), "val", n=n)


def _save_checkpoint(folder: Path, model: torch.nn.Module, settings: dict) -> None:
    """Write a throwaway checkpoint in the layout of ``checkpoints/<run>/``."""
    folder.mkdir(parents=True)
    torch.save(model.state_dict(), folder / "best.pt")
    (folder / "settings.json").write_text(json.dumps(settings))


def test_the_pipeline_matches_direct_predictions_and_cleans_up(tmp_path):
    """Every kind of run, predicted through the test step, equals a direct prediction of the same puzzles.

    B1, G1, B3 and (with Maia-2's weights) G2 + move probabilities, on 24
    validation puzzles named as the new-puzzle test set; afterwards the test
    split's graph caches are gone, and a second call predicts nothing (resume).
    """
    from torch_geometric.loader import DataLoader

    from tactigraph.baselines import predict_training_mean
    from tactigraph.graphs import load_or_build_graphs
    from tactigraph.hybrid import SKILL_LEVELS, WithMoveProbabilities, load_or_build_move_probabilities
    from tactigraph.maia import MAIA_WEIGHTS_DIR, MaiaGRU, MaiaPuzzles, maia_loader
    from tactigraph.train import device, predict, set_seed

    rows = _validation_puzzles(24)
    checkpoints, cache, moves_cache = tmp_path / "checkpoints", tmp_path / "graphs", tmp_path / "moves"
    set_seed(0)
    gnn_settings = {**run.gnn_settings()[0], **run.ARCH_VARIANTS["aggrmax"], "ema_decay": run.EMA_DECAY}
    _save_checkpoint(checkpoints / "g1-aggrmax-ema_seed0", run.build_gnn(gnn_settings, 1500.0, 400.0), gnn_settings)
    b3_settings = {**run.b3_settings("b3")[0], "ema_decay": run.EMA_DECAY}
    b3 = MaiaGRU(pretrained=False, target_mean=1500.0, target_sd=400.0, gru_hidden=b3_settings["gru_hidden"],
                 dropout=b3_settings["dropout"], aux_weight=b3_settings["aux_weight"])
    _save_checkpoint(checkpoints / "b3-ema_seed0", b3, b3_settings)
    names = ["b1_seed0", "g1-aggrmax-ema_seed0", "b3-ema_seed0"]
    with_moves = (MAIA_WEIGHTS_DIR / "rapid_model.pt").exists()
    if with_moves:  # needs Maia-2's pretrained weights to compute the move probabilities
        mv_settings = {**gnn_settings, "move_maia_levels": len(SKILL_LEVELS), "move_maia_elo": list(SKILL_LEVELS)}
        stats = (torch.full((len(SKILL_LEVELS),), -2.0), torch.full((len(SKILL_LEVELS),), 1.5))
        _save_checkpoint(checkpoints / "g2-maiamoves-aggrmax-ema_seed0",
                         run.build_gnn(mv_settings, 1500.0, 400.0, move_maia_stats=stats), mv_settings)
        names.append("g2-maiamoves-aggrmax-ema_seed0")

    out = tmp_path / "preds_test"
    storage = {"cache_dir": cache, "mmap": False}
    predictions, timings = run.predict_test_sets(
        {"test_new": rows}, names, out, checkpoint_dir=checkpoints, storage=storage, move_cache_dir=moves_cache
    )
    assert predictions["test_new"] == {} and len(timings) == len(names)  # with out_dir, the files hold them
    got = {name: pd.read_csv(out / "test_new" / f"{name}.csv", dtype={"puzzle_id": str}) for name in names}

    # Direct predictions of the same puzzles, with other batch sizes and no loader workers.
    train, _ = run.load_samples(workers=1)
    direct = {"b1_seed0": predict_training_mean(train, rows)}
    model, _ = run.load_checkpoint("g1-aggrmax-ema_seed0", checkpoints)
    model = model.to(device)
    g1 = load_or_build_graphs(rows, "direct", "g1", cache_dir=tmp_path / "direct")
    direct["g1-aggrmax-ema_seed0"] = predict(model, DataLoader(g1, batch_size=7))
    model, _ = run.load_checkpoint("b3-ema_seed0", checkpoints)
    model = model.to(device)
    direct["b3-ema_seed0"] = predict(model, maia_loader(MaiaPuzzles(rows), 5, workers=0))
    if with_moves:
        model, _ = run.load_checkpoint("g2-maiamoves-aggrmax-ema_seed0", checkpoints)
        model = model.to(device)
        g2 = load_or_build_graphs(rows, "direct", "g2", cache_dir=tmp_path / "direct")
        table = load_or_build_move_probabilities(rows, "direct", "g2", processes=1, cache_dir=tmp_path / "direct_moves")
        direct["g2-maiamoves-aggrmax-ema_seed0"] = predict(model, DataLoader(WithMoveProbabilities(g2, table), batch_size=5))
    for name in names:
        # B3's convolutions may run in TF32 on the GPU, so its outputs move by hundredths with the
        # batch size; everything else matches to float precision.
        tolerance = 0.1 if run.model_kind(name) == "b3" else 1e-3
        assert got[name]["puzzle_id"].tolist() == rows["PuzzleId"].astype(str).tolist(), name
        assert prediction_gap(got[name], direct[name]) <= tolerance + 0.005, name  # files keep two decimals
    assert np.ptp(got["g1-aggrmax-ema_seed0"]["y_pred"]) > 0  # a real model output, not a constant

    # The test split's graph caches were deleted; a second call finds everything done.
    assert not [p for p in cache.rglob("*") if p.is_file() and "_test_new_" in p.name]
    again, _ = run.predict_test_sets(
        {"test_new": rows}, names, out, checkpoint_dir=checkpoints, storage=storage, move_cache_dir=moves_cache
    )
    assert again["test_new"] == {}
    assert not [p for p in cache.rglob("*") if p.is_file()]  # nothing was rebuilt

    # A test cache left behind (e.g. by an interrupted run) is removed even when every run is done.
    from tactigraph.graphs import graph_cache_path

    leftover = graph_cache_path("test_new", len(rows), "g2", cache_dir=cache)
    leftover.parent.mkdir(parents=True, exist_ok=True)
    part = leftover.with_name(f"{leftover.stem}.part0.pt")
    part.write_text("x")
    run.predict_test_sets(
        {"test_new": rows}, names, out, checkpoint_dir=checkpoints, storage=storage, move_cache_dir=moves_cache
    )
    assert not part.exists()
    assert set(TEST_SPLITS) == {"test_indist", "test_new"}


def test_predict_test_needs_mmap_and_a_passing_check(tmp_path, monkeypatch):
    """The real run needs --mmap-graphs and a passing --check-on-val on the same committed code."""
    with pytest.raises(SystemExit):
        run.parse_args(["--predict-test"])
    args = run.parse_args(["--predict-test", "--mmap-graphs", "--graph-cache-dir", str(tmp_path / "graphs")])
    monkeypatch.setattr(run, "ANALYSIS_DIR", tmp_path)
    with pytest.raises(SystemExit, match="check-on-val has not passed"):
        run.run_predict_test(args)
    record = {**run.git_state(), "passed": True, "runs": run.heldout_run_names()[:-1]}
    (tmp_path / run.TEST_CHECK_RECORD).write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="other runs"):
        run.run_predict_test(args)


def test_prediction_files_are_written_whole(tmp_path):
    """Predictions go to a temporary name first, so no partial file is ever left under the real name."""
    from tactigraph.evaluate import read_predictions, write_predictions

    path = write_predictions(["a", "b"], [1500.0, 1200.0], tmp_path / "x" / "run_seed0.csv")
    assert read_predictions(path)["y_pred"].tolist() == [1500.0, 1200.0]
    assert [p.name for p in path.parent.iterdir()] == ["run_seed0.csv"]
    with pytest.raises(ValueError):  # a bad table is refused before anything is written
        write_predictions(["a", "a"], [1.0, 2.0], tmp_path / "y" / "run_seed0.csv")
    assert not (tmp_path / "y").exists()
