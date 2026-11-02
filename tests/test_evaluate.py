"""Tests for ``tactigraph.evaluate``: metrics, rating bands and the CSV format.

Run with ``uv run pytest``.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from tactigraph.evaluate import (
    BAND_LABELS,
    align_predictions,
    compute_metrics,
    rating_band,
    read_predictions,
    rmse_by_band,
    summarize_runs,
    write_predictions,
)


def test_metrics_match_direct_computation():
    """RMSE, MAE, Spearman and bias equal a direct numpy/scipy computation."""
    rng = np.random.default_rng(0)
    y_true = rng.uniform(400, 2800, 500)
    y_pred = y_true + rng.normal(0, 200, 500)
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["n"] == 500
    assert metrics["rmse"] == pytest.approx(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    assert metrics["mae"] == pytest.approx(np.mean(np.abs(y_pred - y_true)))
    assert metrics["spearman"] == pytest.approx(spearmanr(y_true, y_pred).statistic)
    assert metrics["bias"] == pytest.approx(np.mean(y_pred - y_true))


def test_constant_prediction_has_undefined_spearman_and_rmse_equal_to_spread():
    """For B1-style constant predictions, RMSE is the RMS deviation from that constant."""
    y_true = np.array([1000.0, 1500.0, 2000.0])
    metrics = compute_metrics(y_true, np.full(3, 1500.0))
    assert np.isnan(metrics["spearman"])
    assert metrics["rmse"] == pytest.approx(np.sqrt((500**2 + 0 + 500**2) / 3))


def test_rating_bands_and_edges():
    """Band edges go to the upper band; the lowest and highest bands are open."""
    bands = rating_band([399, 423, 799.9, 800, 1599, 1600, 2399, 2400, 3300])
    assert list(bands) == [
        "400-800", "400-800", "400-800", "800-1200", "1200-1600", "1600-2000", "2000-2400", "2400+", "2400+",
    ]
    table = rmse_by_band([500, 900, 2500], [600, 900, 2500])
    assert list(table.index) == list(BAND_LABELS)
    assert table.loc["400-800", "rmse"] == pytest.approx(100)
    assert table.loc["1600-2000", "n"] == 0


def test_prediction_file_round_trip(tmp_path):
    """write_predictions -> read_predictions keeps IDs and values."""
    path = write_predictions(["00a1B", "00a2C"], [1500.123, 1700.0], tmp_path / "preds" / "x_seed0.csv")
    frame = read_predictions(path)
    assert list(frame["puzzle_id"]) == ["00a1B", "00a2C"]
    assert frame["y_pred"].tolist() == pytest.approx([1500.12, 1700.0])


def test_bad_prediction_files_are_rejected(tmp_path):
    """Repeated IDs and NaN predictions raise instead of being scored."""
    with pytest.raises(ValueError, match="repeated"):
        write_predictions(["a", "a"], [1.0, 2.0], tmp_path / "dup.csv")
    with pytest.raises(ValueError, match="NaN"):
        write_predictions(["a", "b"], [1.0, float("nan")], tmp_path / "nan.csv")


def test_alignment_requires_every_puzzle_and_ignores_extras():
    """Predictions are reordered to the evaluation set; missing ones raise."""
    puzzles = pd.DataFrame({"PuzzleId": ["b", "a"], "Rating": [1200, 1800]})
    preds = pd.DataFrame({"puzzle_id": ["a", "b", "zz"], "y_pred": [1700.0, 1300.0, 0.0]})
    y_true, y_pred = align_predictions(preds, puzzles)
    assert y_true.tolist() == [1200, 1800] and y_pred.tolist() == [1300, 1700]
    with pytest.raises(ValueError, match="no prediction"):
        align_predictions(preds[preds["puzzle_id"] != "a"], puzzles)


def test_summarize_runs_groups_seeds():
    """Runs that differ only in the seed are averaged into one row."""
    metrics = pd.DataFrame(
        {"rmse": [300.0, 310.0, 400.0], "mae": [1.0, 1.0, 1.0], "spearman": [0.5, 0.7, np.nan], "bias": [0, 0, 0]},
        index=["g1_seed0", "g1_seed1", "b1_seed0"],
    )
    summary = summarize_runs(metrics)
    assert summary.loc["g1", "seeds"] == 2
    assert summary.loc["g1", "rmse_mean"] == pytest.approx(305)
    assert summary.loc["g1", "rmse_sd"] == pytest.approx(np.std([300, 310], ddof=1))
    assert summary.loc["b1", "seeds"] == 1
