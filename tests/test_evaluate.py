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
    plot_band_rmse,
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


def test_breakdown_table_groups_and_averages_seeds(tmp_path):
    """Per-group RMSE averages a model's seeds; themes may put a puzzle in several groups."""
    from tactigraph.evaluate import breakdown_table

    fen_black_solves = "4k3/8/8/8/8/8/8/4K3 w - - 0 1"  # White makes the setup move
    fen_white_solves = "4k3/8/8/8/8/8/8/4K3 b - - 0 1"
    puzzles = pd.DataFrame(
        {
            "PuzzleId": ["a", "b", "c"],
            "Rating": [700.0, 1500.0, 2500.0],
            "FEN": [fen_black_solves, fen_white_solves, fen_white_solves],
            "Moves": ["e1e2 e8e7", "e8e7 e1e2", "e8e7 e1e2 e7e8 e2e1"],
            "Themes": [["mate", "short"], ["short"], ["long"]],
        }
    )
    write_predictions(["a", "b", "c"], [800.0, 1500.0, 2300.0], tmp_path / "m_seed0.csv")  # errors 100, 0, -200
    write_predictions(["a", "b", "c"], [600.0, 1500.0, 2500.0], tmp_path / "m_seed1.csv")  # errors -100, 0, 0
    paths = sorted(tmp_path.glob("*.csv"))
    by_band = breakdown_table(puzzles, paths, "band")
    assert list(by_band.index) == ["400-800", "1200-1600", "2400+"]  # band order kept, empty bands dropped
    assert by_band.loc["400-800", "rmse_m"] == pytest.approx(100)  # mean of the two seeds' RMSE
    assert by_band.loc["2400+", "rmse_m"] == pytest.approx(100)  # (200 + 0) / 2
    by_solver = breakdown_table(puzzles, paths, "solver")
    assert by_solver.loc["Black", "n"] == 1 and by_solver.loc["White", "n"] == 2
    by_length = breakdown_table(puzzles, paths, "solution_plies")
    assert by_length.loc["1", "n"] == 2 and by_length.loc["3", "n"] == 1
    by_theme = breakdown_table(puzzles, paths, "themes")
    assert by_theme.loc["short", "n"] == 2 and by_theme.index[0] == "short"  # largest first


def test_seed_ensembles_average_predictions_per_puzzle(tmp_path):
    """score_ensembles averages each model's seeds per puzzle; single-seed models are left out."""
    from tactigraph.evaluate import ensemble_predictions, score_ensembles

    puzzles = pd.DataFrame({"PuzzleId": ["a", "b"], "Rating": [1000.0, 2000.0]})
    write_predictions(["a", "b"], [1100.0, 1900.0], tmp_path / "m_seed0.csv")  # errors +100, -100
    write_predictions(["b", "a"], [2100.0, 900.0], tmp_path / "m_seed1.csv")  # errors -100, +100, other order
    write_predictions(["a", "b"], [1500.0, 1500.0], tmp_path / "solo_seed0.csv")
    paths = sorted(tmp_path.glob("*.csv"))
    averaged = ensemble_predictions(paths[:2])
    assert list(averaged["puzzle_id"]) == ["a", "b"] and averaged["y_pred"].tolist() == [1000.0, 2000.0]
    table = score_ensembles(paths, puzzles)
    assert list(table.index) == ["m"] and table.loc["m", "seeds"] == 2
    assert table.loc["m", "rmse"] == pytest.approx(0.0)  # the seeds' errors cancel
    write_predictions(["a"], [1000.0], tmp_path / "x_seed0.csv")
    with pytest.raises(ValueError, match="same puzzles"):
        ensemble_predictions([paths[0], tmp_path / "x_seed0.csv"])


def test_rescoring_keeps_the_rows_of_runs_scored_elsewhere():
    """Runs scored here replace their recorded rows; other recorded rows stay, band order kept."""
    from tactigraph.evaluate import keep_unscored_rows

    recorded = pd.DataFrame({"run": ["b1_seed0", "g1_seed0"], "rmse": [394.0, 255.0]})
    scored = pd.DataFrame({"run": ["g2_seed0", "g1_seed0"], "rmse": [232.0, 250.0]})
    merged = keep_unscored_rows(recorded, scored, "run")
    assert merged["run"].tolist() == ["b1_seed0", "g1_seed0", "g2_seed0"]
    assert merged["rmse"].tolist() == [394.0, 250.0, 232.0]  # g1 rescored, b1 kept
    assert keep_unscored_rows(None, scored, "run")["run"].tolist() == ["g1_seed0", "g2_seed0"]
    assert keep_unscored_rows(recorded, scored.iloc[:0], "run").equals(recorded)  # nothing scored here
    bands = pd.DataFrame({"run": ["g1_seed0"] * 2 + ["b1_seed0"] * 2, "band": ["400-800", "2400+"] * 2})
    merged_bands = keep_unscored_rows(bands.iloc[2:], bands.iloc[:2], "run")
    assert merged_bands["band"].tolist() == ["400-800", "2400+", "400-800", "2400+"]  # stable within a run


def test_reanalysis_keeps_the_columns_of_models_analyzed_elsewhere():
    """Models analyzed here replace their columns; other models' columns stay, matched by group."""
    from tactigraph.evaluate import keep_unscored_columns

    recorded = pd.DataFrame(  # as read back from CSV: solution lengths become integers
        {"n": [5, 7], "rmse_b1": [1.0, 2.0], "bias_b1": [0.1, 0.2], "rmse_g1": [3.0, 4.0], "bias_g1": [0.3, 0.4]},
        index=pd.Index([1, 3], name="solution_plies"),
    )
    scored = pd.DataFrame(
        {"n": [7, 5], "rmse_g1": [8.0, 9.0], "bias_g1": [0.8, 0.9], "rmse_a": [5.0, 6.0], "bias_a": [0.5, 0.6]},
        index=pd.Index(["3", "1"]),
    )
    merged = keep_unscored_columns(recorded, scored)
    assert list(merged.columns) == ["n", "rmse_a", "bias_a", "rmse_b1", "bias_b1", "rmse_g1", "bias_g1"]
    assert merged["rmse_b1"].tolist() == [2.0, 1.0]  # kept, matched to groups "3" and "1"
    assert merged["rmse_g1"].tolist() == [8.0, 9.0]  # recomputed here
    assert list(keep_unscored_columns(None, scored).columns) == ["n", "rmse_a", "bias_a", "rmse_g1", "bias_g1"]


def test_models_with_seeds_on_another_machine_are_flagged():
    """A model counts as incomplete when the recorded tables hold seeds whose files are not here."""
    from tactigraph.evaluate import incomplete_models

    recorded = ["b1_seed0", "g1_seed0", "g1_seed1"]
    assert incomplete_models(["g1_seed0"], recorded) == {"g1": (1, 2)}
    assert incomplete_models(["g1_seed0", "g1_seed1"], recorded) == {}
    assert incomplete_models(["g2_seed0", "g2_seed1"], recorded) == {}  # new model, all seeds here


def test_label_noise_counts_only_duplicate_sets_with_two_kept_puzzles():
    """Hand-computed label noise: RMS(RD), the 2025 -> 2026 change and the duplicate-pair estimate."""
    from tactigraph.evaluate import label_noise_diagnostics

    nan = float("nan")
    puzzles = pd.DataFrame(  # rows of one duplicate set are not adjacent, as in the real table
        {
            "group": [1, 3, 2, 1, 2, 3, 2, 3, 4, 4, 5, 6],
            "Rating": [1000, 1200, 1500, 1100, 2500, 1300, 1800, 1400, 900, 950, 2000, 600],
            "RatingDeviation": [70, 75, 80, 60, 120, 75, 50, 75, 70, 200, 65, 300],
            "rating_2025": [1000, nan, 1450, 1060, 2400, nan, 1830, nan, 880, nan, nan, nan],
            "rd_2025": [60, nan, 90, 70, 50, nan, 80, nan, 75, nan, nan, nan],
        }
    )
    noise = label_noise_diagnostics(puzzles, max_rd=80)
    # Kept (RD <= 80): every row but 4, 9 and 11.
    assert noise["rms_rd"] == pytest.approx(np.sqrt(np.mean(np.square([70, 75, 80, 60, 75, 50, 75, 70, 65]))))
    # Settled in both snapshots: rows 0, 3, 6 and 8 (row 2's 2025 RD is 90; row 4 is not kept now).
    assert noise["n_settled_both"] == 4
    assert noise["rms_change"] == pytest.approx(np.sqrt((0**2 + 40**2 + 30**2 + 20**2) / 4))
    # Pairs: set 1 (1000, 1100) and set 2, whose third puzzle is not kept (1500, 1800). Set 3 has
    # three kept puzzles, set 4 only one, and sets 5 and 6 are single puzzles: none of them counts.
    assert noise["n_duplicate_pairs"] == 2
    assert noise["rms_pair_difference"] == pytest.approx(np.sqrt((100**2 + 300**2) / 2))
    assert noise["noise_per_rating"] == pytest.approx(np.sqrt((100**2 + 300**2) / 4))
    # load_puzzles returns pyarrow-backed columns: same numbers.
    assert label_noise_diagnostics(puzzles.convert_dtypes(dtype_backend="pyarrow"), max_rd=80) == pytest.approx(noise)
    # No pair at all: the count is 0 and the RMS values are undefined.
    single = label_noise_diagnostics(puzzles[puzzles["group"] >= 4], max_rd=80)
    assert single["n_duplicate_pairs"] == 0
    assert np.isnan(single["rms_pair_difference"]) and np.isnan(single["noise_per_rating"])


def test_band_figure_uses_given_legend_labels():
    """``labels`` renames models in the legend; unlisted models show their name in capitals."""
    band = pd.DataFrame(
        {"n": [10, 20], "rmse_b2": [300.0, 250.0], "rmse_g1-aggrmax-ema": [280.0, 240.0]},
        index=pd.Index(["400-800", "800-1200"], name="band"),
    )
    fig = plot_band_rmse(band, ["b2", "g1-aggrmax-ema"], labels={"g1-aggrmax-ema": "G1"})
    legend = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert legend == ["B2", "G1"]


def test_spread_labels_keeps_order_and_minimum_gap():
    """Close label positions are pushed apart around their mean; distant ones stay put."""
    from tactigraph.evaluate import spread_labels

    placed = spread_labels([213.0, 276.3, 214.7, 228.8], min_gap=6.0)
    assert placed[1] == 276.3 and placed[3] == 228.8  # far from every other label
    assert placed[2] - placed[0] == pytest.approx(6.0)  # 213.0 and 214.7 pushed apart, order kept
    assert (placed[0] + placed[2]) / 2 == pytest.approx((213.0 + 214.7) / 2)
    assert spread_labels([], min_gap=1.0).size == 0


def test_theme_labels_read_as_words():
    """Lichess's camel-case theme tags become words."""
    from tactigraph.evaluate import theme_label

    assert theme_label("mateIn2") == "mate in 2"
    assert theme_label("backRankMate") == "back-rank mate"
    assert theme_label("quietMove") == "quiet move"
    assert theme_label("zugzwang") == "zugzwang"


def test_results_overview_draws_every_size_and_band(tmp_path):
    """The learning curve uses the sizes a model was run at; the band panel draws every model given."""
    from tactigraph.evaluate import plot_results_overview

    summary = pd.DataFrame(
        {"rmse_mean": [287.3, 281.2, 276.3, 246.0, 228.8]},
        index=pd.Index(["b2-n30k", "b2", "b2-n300k", "g1", "g1-n300k"], name="run"),
    )
    band = pd.DataFrame(
        {"n": [400, 9000, 300], "rmse_b2": [370.0, 230.0, 570.0], "rmse_g1": [300.0, 210.0, 520.0]},
        index=pd.Index(["400-800", "1200-1600", "2400+"], name="band"),
    )
    models = {"g1": ("G1", "G1 (solution line)"), "b2": ("B2", "B2")}
    fig = plot_results_overview(summary, band, models, tmp_path / "overview.pdf")
    curve, bands = fig.axes[:2]
    assert [len(line.get_xdata()) for line in curve.get_lines()] == [2, 3]  # G1 at 100k and 300k, B2 at all three
    assert {text.get_text() for text in curve.texts} >= {"G1 228.8", "B2 276.3"}
    assert len(bands.get_lines()) == 2
    assert bands.get_xticklabels()[-1].get_text().startswith("≥2400")
    assert (tmp_path / "overview.pdf").stat().st_size > 0


def test_model_comparison_shows_both_sides(tmp_path):
    """The theme panel shows the themes where each model leads most, the first model's leads on top."""
    from tactigraph.evaluate import plot_model_comparison

    themes = pd.DataFrame(
        {"n": [500, 400, 300, 250, 220, 210], "rmse_a": [200.0, 210, 230, 240, 260, 300],
         "rmse_b": [220.0, 215, 229, 230, 240, 250], "rmse_a2": [190.0, 200, 220, 235, 250, 280],
         "rmse_b2": [215.0, 210, 221, 228, 235, 240]},
        index=pd.Index(["mateIn2", "fork", "pin", "skewer", "quietMove", "zugzwang"], name="themes"),
    )
    rng = np.random.default_rng(0)
    errors = (rng.normal(0, 200, 1000), rng.normal(0, 200, 1000))
    fig = plot_model_comparison(themes, ("a", "b"), errors, ("A", "B"), pair_more_data=("a2", "b2"),
                                per_side=2, path=tmp_path / "pair.pdf")
    labels = [label.get_text().split("  ")[0] for label in fig.axes[0].get_yticklabels()]
    # differences a - b: mateIn2 -20, fork -5, pin +1, skewer +10, quietMove +20, zugzwang +50
    assert labels == ["mate in 2", "fork", "quiet move", "zugzwang"]
    assert (tmp_path / "pair.pdf").stat().st_size > 0
