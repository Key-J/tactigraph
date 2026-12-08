"""Tests for the test-set analyses pre-registered on 2026-12-04 (tag ``prereg``).

Torch-free on purpose, so they can run while a GPU job is busy: the averages
of two runs, the offset-adjusted RMSE, the strata of the pair-gap check, the
pre-registered lists, the ``--out-dir`` rule, and full ``evaluate_test_sets``
rehearsals on synthetic puzzles (no test label is ever read): every table is
written, its numbers match a direct numpy computation, ``metrics_test.csv``
comes last, and a failure writes nothing. Run with ``uv run pytest``.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run.py sits at the repo root
import run  # noqa: E402
from tactigraph.heldout import average_metrics, offset_adjusted_rmse, pair_gaps_by_stratum, puzzle_strata  # noqa: E402

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_these_analyses_do_not_import_torch():
    """run.py and tactigraph.heldout load without torch (checked in a fresh interpreter)."""
    code = "import sys; sys.path.insert(0, %r); import run, tactigraph.heldout; print('torch' in sys.modules)" % str(ROOT)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_pre_registered_lists():
    """The averages are the pre-registered ones, and every run they and the pairs need is scored."""
    assert run.TEST_AVERAGES == (
        ("g2-aggrmax-ema-n300k", "b3-ema-n300k", (0,)),
        ("g2-aggrmax-ema", "b3-ema", (0, 1, 2)),
        ("g2-maiamoves-aggrmax-ema", "b3-ema", (0, 1, 2)),
        ("g2-maiamoves-aggrmax-ema-n300k", "b3-ema-n300k", (0, 1, 2)),
    )
    names = set(run.heldout_run_names())
    assert {f"{m}_seed{s}" for a, b, seeds in run.TEST_AVERAGES for m in (a, b) for s in seeds} <= names
    assert {f"{m}_seed0" for pair in run.TEST_PAIRS for m in pair} <= names
    assert run.TEST_THEME_MIN_COUNT == 1000


def _preds(tmp_path, name, ids, values):
    """Write a prediction CSV ``<name>.csv`` with these puzzle IDs and predictions; return its path."""
    path = tmp_path / f"{name}.csv"
    pd.DataFrame({"puzzle_id": ids, "y_pred": values}).to_csv(path, index=False)
    return path


def test_average_metrics_by_hand(tmp_path):
    """Opposite errors cancel in the average, and their correlation is -1 (files in different orders)."""
    puzzles = pd.DataFrame({"PuzzleId": ["p", "q", "r", "s"], "Rating": [1100.0, 1100.0, 1100.0, 1300.0]})
    a = _preds(tmp_path, "a_seed0", ["p", "q", "r", "s"], [1000.0, 1100.0, 1200.0, 1300.0])
    b = _preds(tmp_path, "b_seed0", ["s", "r", "q", "p"], [1300.0, 1000.0, 1100.0, 1200.0])
    metrics = average_metrics(a, b, puzzles)
    assert metrics["rmse"] == pytest.approx(0.0) and metrics["bias"] == pytest.approx(0.0)
    assert metrics["error_correlation"] == pytest.approx(-1.0)


def test_offset_adjusted_rmse_by_hand():
    """RMSE 5 with bias 3 has an error spread of 4: removing the full offset leaves 4, none leaves 5."""
    assert offset_adjusted_rmse(5.0, 3.0, 3.0) == pytest.approx(4.0)
    assert offset_adjusted_rmse(5.0, 3.0, 0.0) == pytest.approx(5.0)
    assert offset_adjusted_rmse(5.0, 3.0, 6.0) == pytest.approx(5.0)  # the offset overshoots by 3
    assert offset_adjusted_rmse(5.0, 3.0, 1.0) == pytest.approx(np.sqrt(16 + 4))  # not sqrt(16 + 1)


def test_puzzle_strata():
    """Plies after the setup move are bucketed as 1/3/5/7+; mate comes from the themes."""
    puzzles = pd.DataFrame({
        "Moves": ["a b", "a b c d", "a b c d e f", "a b c d e f g h", "a b c d e f g h i j"],
        "Themes": [["mate", "short"], ["fork"], ["mateIn3"], ["mate"], []],
    })
    strata = puzzle_strata(puzzles)
    assert strata["plies"].tolist() == ["1", "3", "5", "7+", "7+"]
    assert strata["mate"].tolist() == ["mate", "no mate", "no mate", "mate", "no mate"]


def test_pair_gaps_by_stratum_by_hand(tmp_path):
    """Seeds are averaged as RMSEs (not pooled, not ensembled); strata, crossed cells and the claim rule."""
    puzzles = pd.DataFrame({
        "PuzzleId": ["p", "q", "r", "s"], "Rating": [1000.0] * 4,
        "Moves": ["a b", "a b", "a b c d", "a b c d"], "Themes": [["mate"], ["mate"], [], []],
    })
    paths = [
        _preds(tmp_path, "ma_seed0", ["p", "q", "r", "s"], [1010.0, 990.0, 1030.0, 970.0]),  # errors 10, -10 | 30, -30
        _preds(tmp_path, "ma_seed1", ["s", "r", "q", "p"], [1000.0, 1000.0, 1030.0, 1030.0]),  # errors 30, 30 | 0, 0
        _preds(tmp_path, "mb_seed0", ["p", "q", "r", "s"], [1020.0, 980.0, 1000.0, 1000.0]),  # errors 20, -20 | 0, 0
    ]
    table = pair_gaps_by_stratum(paths, puzzles, [("ma", "mb")], min_count=2).set_index("stratum")
    # plies=1: ma's seeds have RMSE 10 and 30 -> mean 20 (pooled would be 22.36, the ensemble 15.81); mb 20.
    assert table.loc["plies=1", "rmse_a"] == pytest.approx(20.0) and table.loc["plies=1", "gap"] == pytest.approx(0.0)
    assert table.loc["plies=1", "seeds_a"] == 2 and table.loc["plies=1", "rmse_a_max"] == pytest.approx(30.0)
    assert not table.loc["plies=1", "a_better_every_seed"] and not table.loc["plies=1", "b_better_every_seed"]
    # plies=3: ma 30 and 0 -> 15; mb 0 -> gap +15; mb's only seed beats only one of ma's.
    assert table.loc["plies=3", "gap"] == pytest.approx(15.0) and not table.loc["plies=3", "b_better_every_seed"]
    # The crossed cells equal the marginals here (all 1-ply puzzles are mates).
    assert table.loc["plies=1&mate=mate", "gap"] == pytest.approx(table.loc["mate=mate", "gap"])
    # Overall: ma sqrt((100+100+900+900)/4)=22.36 and sqrt((900+900)/4)=21.21; mb sqrt(800/4)=14.14.
    assert table.loc["all", "rmse_a"] == pytest.approx((np.sqrt(500) + np.sqrt(450)) / 2)
    assert table.loc["all", "b_better_every_seed"]
    small = pair_gaps_by_stratum(paths, puzzles, [("ma", "mb")], min_count=3)
    assert small["stratum"].tolist() == ["all"]  # "all" is always kept


def _synthetic_puzzles(n_per_split=40):
    """A puzzle table with ``n_per_split`` puzzles in each of four splits (1 to 7 solution plies, random ratings)."""
    rng = np.random.default_rng(0)
    rows = []
    for split in ("test_indist", "test_new", "val", "train"):
        for k in range(n_per_split):
            plies = [1, 3, 5, 7][k % 4]
            rows.append({
                "PuzzleId": f"{split}-{k}", "split": split, "FEN": START,
                "Moves": " ".join(["e2e4"] * (plies + 1)), "Rating": float(rng.integers(600, 2400)),
                "RatingDeviation": 70.0, "NbPlays": 100, "sample_rank": float(rng.random()),
                "Themes": ["mate", "short"] if k % 3 == 0 else ["fork"],
            })
    return pd.DataFrame(rows)


NAMES = ["b1_seed0", "g2-aggrmax-ema_seed0", "b3-ema_seed0", "b3-ema_seed1",
         "g2-maiamoves-aggrmax-ema_seed0", "g2-maiamoves-aggrmax-ema_seed1"]
VAL_BIAS = [0.0, -20.0, -45.0, -44.0, 3.0, 4.0]


def _rehearsal_inputs(tmp_path, monkeypatch):
    """Synthetic puzzles, shuffled test and validation predictions, a finished manifest and validation biases."""
    puzzles = _synthetic_puzzles()
    monkeypatch.setattr(run, "load_puzzles", lambda **kwargs: puzzles)
    monkeypatch.setattr(run, "TEST_THEME_MIN_COUNT", 5)
    monkeypatch.setattr(run, "VAL_SAMPLE", 40)  # the whole synthetic validation set
    rng = np.random.default_rng(1)
    for split in ("test_indist", "test_new", "val"):
        rows = puzzles[puzzles["split"] == split]
        folder = tmp_path / ("val_preds" if split == "val" else f"preds/{split}")
        folder.mkdir(parents=True)
        for name, bias in zip(NAMES, VAL_BIAS):
            frame = pd.DataFrame({"puzzle_id": rows["PuzzleId"], "y_pred": rows["Rating"] + bias + rng.normal(0, 150, len(rows))})
            frame.sample(frac=1, random_state=len(name)).to_csv(folder / f"{name}.csv", index=False)  # out of order
    (tmp_path / "preds" / "manifest.json").write_text(json.dumps({"finished": "now"}))
    val_metrics = tmp_path / "metrics_val.csv"
    pd.DataFrame({"run": NAMES, "bias": VAL_BIAS}).to_csv(val_metrics, index=False)
    return puzzles, val_metrics


def _errors(tmp_path, puzzles, folder, name):
    """Prediction minus rating per puzzle, in the puzzle table's order (computed independently)."""
    preds = pd.read_csv(tmp_path / folder / f"{name}.csv").set_index("puzzle_id")["y_pred"]
    return preds.loc[puzzles["PuzzleId"]].to_numpy() - puzzles["Rating"].to_numpy()


def test_evaluate_test_sets_rehearsal(tmp_path, monkeypatch):
    """On synthetic puzzles: every table is written, metrics_test.csv last, and the numbers match numpy."""
    puzzles, val_metrics = _rehearsal_inputs(tmp_path, monkeypatch)
    out = tmp_path / "out"
    run.evaluate_test_sets(tmp_path / "preds", out, run_names=NAMES, val_metrics=val_metrics, val_preds_dir=tmp_path / "val_preds")
    expected = ["metrics_test_summary.csv", "metrics_test_bands.csv", "metrics_test_ensembles.csv",
                "analysis/test_averages.csv", "analysis/val_averages.csv", "analysis/test_new_by_themes.csv",
                "analysis/test_indist_by_solution_plies.csv", "analysis/test_shift.csv", "analysis/test_pairs.csv",
                "analysis/test_pairs_by_stratum.csv", "analysis/test_pairs_adjusted.csv", "metrics_test.csv"]
    for name in expected:
        assert (out / name).exists(), name
    assert not list(out.rglob("*.unfinished"))
    last = (out / "metrics_test.csv").stat().st_mtime_ns
    assert all((out / name).stat().st_mtime_ns <= last for name in expected)

    new = puzzles[puzzles["split"] == "test_new"].reset_index(drop=True)
    e_b3 = _errors(tmp_path, new, "preds/test_new", "b3-ema_seed1")
    metrics = pd.read_csv(out / "metrics_test.csv").set_index(["run", "split"])
    assert metrics.loc[("b3-ema_seed1", "test_new"), "rmse"] == pytest.approx(np.sqrt(np.mean(e_b3**2)), abs=1e-3)

    e_mv = _errors(tmp_path, new, "preds/test_new", "g2-maiamoves-aggrmax-ema_seed1")
    averages = pd.read_csv(out / "analysis" / "test_averages.csv")
    row = averages[(averages["model_a"] == "g2-maiamoves-aggrmax-ema") & (averages["seed"] == 1) & (averages["split"] == "test_new")]
    assert row["rmse"].item() == pytest.approx(np.sqrt(np.mean(((e_mv + e_b3) / 2) ** 2)), abs=1e-3)
    assert row["error_correlation"].item() == pytest.approx(np.corrcoef(e_mv, e_b3)[0, 1], abs=1e-3)
    assert set(zip(averages["model_a"], averages["seed"])) == {
        ("g2-aggrmax-ema", 0), ("g2-maiamoves-aggrmax-ema", 0), ("g2-maiamoves-aggrmax-ema", 1)}
    assert len(pd.read_csv(out / "analysis" / "val_averages.csv")) == 3

    strata = pd.read_csv(out / "analysis" / "test_pairs_by_stratum.csv")
    one_ply = (new["Moves"].str.split().str.len() - 1 == 1).to_numpy()
    e_mv0 = _errors(tmp_path, new, "preds/test_new", "g2-maiamoves-aggrmax-ema_seed0")
    e_b30 = _errors(tmp_path, new, "preds/test_new", "b3-ema_seed0")
    rms = lambda e: np.sqrt(np.mean(e**2))  # noqa: E731
    gap = (rms(e_mv0[one_ply]) + rms(e_mv[one_ply])) / 2 - (rms(e_b30[one_ply]) + rms(e_b3[one_ply])) / 2
    row = strata[(strata["split"] == "test_new") & (strata["stratum"] == "plies=1") & (strata["model_b"] == "b3-ema")]
    assert row["gap"].item() == pytest.approx(gap, abs=0.01)
    assert {"all", "mate=mate", "plies=3&mate=no mate"} <= set(strata["stratum"])

    adjusted = pd.read_csv(out / "analysis" / "test_pairs_adjusted.csv").set_index(["model_a", "model_b"])
    adj = lambda e, b_val: rms(e - b_val)  # noqa: E731  (the validation bias subtracted from every prediction)
    expected_gap = (adj(e_mv0, 3.0) + adj(e_mv, 4.0)) / 2 - (adj(e_b30, -45.0) + adj(e_b3, -44.0)) / 2
    assert adjusted.loc[("g2-maiamoves-aggrmax-ema", "b3-ema"), "adj_gap_test_new"] == pytest.approx(expected_gap, abs=0.06)
    assert {"gap_test_new", "adj_gap_test_new"} <= set(adjusted.columns) and len(adjusted) == 3

    ensembles = pd.read_csv(out / "metrics_test_ensembles.csv")
    assert set(ensembles["model"]) == {"b3-ema", "g2-maiamoves-aggrmax-ema"}
    with pytest.raises(SystemExit, match="scored once"):  # and only once
        run.evaluate_test_sets(tmp_path / "preds", out, run_names=NAMES, val_metrics=val_metrics, val_preds_dir=tmp_path / "val_preds")


def test_evaluate_test_sets_writes_nothing_when_a_computation_fails(tmp_path, monkeypatch):
    """Every table is computed before the first write: a failure leaves no partial scoring behind."""
    _, val_metrics = _rehearsal_inputs(tmp_path, monkeypatch)
    import tactigraph.heldout as heldout

    def broken(*args, **kwargs):
        """Stand-in for ``shift_table`` that always fails."""
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(heldout, "shift_table", broken)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="simulated"):
        run.evaluate_test_sets(tmp_path / "preds", out, run_names=NAMES, val_metrics=val_metrics, val_preds_dir=tmp_path / "val_preds")
    assert not out.exists() or not any(out.rglob("*"))


def test_evaluate_test_sets_checks_its_inputs_before_reading_test_files(tmp_path, monkeypatch):
    """An unfinished prediction step or a run without a validation bias stops the scoring up front."""
    _, val_metrics = _rehearsal_inputs(tmp_path, monkeypatch)
    out = tmp_path / "out"
    pd.DataFrame({"run": NAMES[:-1], "bias": VAL_BIAS[:-1]}).to_csv(tmp_path / "partial.csv", index=False)
    with pytest.raises(SystemExit, match="no validation bias"):
        run.evaluate_test_sets(tmp_path / "preds", out, run_names=NAMES, val_metrics=tmp_path / "partial.csv")
    (tmp_path / "preds" / "manifest.json").write_text(json.dumps({"started": "now"}))
    with pytest.raises(SystemExit, match="finished"):
        run.evaluate_test_sets(tmp_path / "preds", out, run_names=NAMES, val_metrics=val_metrics)
    assert not out.exists()


def test_out_dir_needs_the_official_scoring_first(tmp_path, monkeypatch):
    """--out-dir re-scores only after results/metrics_test.csv exists, and only with --evaluate-test."""
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    with pytest.raises(SystemExit):
        run.parse_args(["--evaluate-test", "--out-dir", str(tmp_path / "rescore")])
    with pytest.raises(SystemExit):
        run.parse_args(["--evaluate", "--out-dir", str(tmp_path / "rescore")])
    (tmp_path / "metrics_test.csv").write_text("run\n")
    assert run.parse_args(["--evaluate-test", "--out-dir", str(tmp_path / "rescore")]).out_dir == tmp_path / "rescore"


def test_prediction_averages_skips_missing_pairs(tmp_path):
    """Only pairs whose two files exist are scored (as on a machine with part of the runs)."""
    puzzles = pd.DataFrame({"PuzzleId": ["p", "q"], "Rating": [1000.0, 2000.0]})
    files = {name: _preds(tmp_path, name, ["p", "q"], [1100.0, 1900.0])
             for name in ("g2-aggrmax-ema_seed1", "b3-ema_seed1", "b3-ema_seed2")}
    table = run.prediction_averages(files.get, puzzles)
    assert table[["model_a", "model_b", "seed"]].values.tolist() == [["g2-aggrmax-ema", "b3-ema", 1]]
    assert table["rmse"].iloc[0] == pytest.approx(100.0)
