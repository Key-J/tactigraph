"""Tests for ``tactigraph.demo``: the demo sample and the CPU smoke test.

``make_demo_sample`` is tested on a small synthetic puzzle table (pandas
only). The shipped ``demo/puzzles.csv`` is checked for its size and splits,
and the demo itself runs end to end on it for one epoch, in a fresh Python
process as ``run.py --demo`` would run it (which also leaves this process's
torch thread settings alone). No data download is needed.
Run with ``uv run pytest``.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd

from tactigraph.data import MAX_RATING_DEVIATION
from tactigraph.demo import DEMO_COLUMNS, DEMO_SAMPLE, DEMO_TRAIN, DEMO_VAL, make_demo_sample, read_demo_sample

REPO_ROOT = Path(__file__).resolve().parents[1]
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def synthetic_puzzles() -> pd.DataFrame:
    """A puzzle table shaped like ``load_puzzles``' output: 24 puzzles in four splits.

    Sampling ranks run backwards (the last row is drawn first), and the two
    first-drawn training puzzles have a rating deviation above the filter, so
    a correct sample skips them. Extra columns stand for the Lichess columns
    the sample must leave out.
    """
    count = 24
    splits = ["train", "val", "test_indist", "test_new"] * (count // 4)
    rd = [MAX_RATING_DEVIATION] * count
    rd[count - 4] = rd[count - 8] = MAX_RATING_DEVIATION + 10  # the two lowest-ranked training puzzles
    return pd.DataFrame(
        {
            "PuzzleId": [f"p{i:02d}" for i in range(count)],
            "GameId": [f"game{i:04d}/white#10" for i in range(count)],
            "FEN": START,
            "Moves": "e2e4 e7e5 g1f3",
            "Rating": [1000 + 10 * i for i in range(count)],
            "RatingDeviation": rd,
            "Popularity": 90,
            "NbPlays": 500,
            "Themes": [["opening", "short"] if i % 3 else [] for i in range(count)],
            "split": splits,
            "sample_rank": list(range(count - 1, -1, -1)),
        }
    )


def test_demo_sample_takes_the_first_eligible_puzzles_of_each_split(tmp_path):
    """Training and validation puzzles come in sampling order, filtered, with only the needed columns."""
    puzzles = synthetic_puzzles()
    path = tmp_path / "demo" / "puzzles.csv"
    table = make_demo_sample(puzzles, path, train_size=3, val_size=2)
    assert list(table.columns) == list(DEMO_COLUMNS)
    eligible = puzzles[puzzles["RatingDeviation"] <= MAX_RATING_DEVIATION].sort_values("sample_rank")
    expected_train = eligible[eligible["split"] == "train"]["PuzzleId"].head(3).tolist()
    expected_val = eligible[eligible["split"] == "val"]["PuzzleId"].head(2).tolist()
    assert expected_train == ["p12", "p08", "p04"]  # p20 and p16 are drawn first but fail the filter
    assert expected_val == ["p21", "p17"]
    assert table["PuzzleId"].tolist() == expected_train + expected_val
    assert table["split"].tolist() == ["train"] * 3 + ["val"] * 2
    assert table.loc[0, "Themes"] == "" and table.loc[1, "Themes"] == "opening short"  # p12 has no themes


def test_demo_sample_reads_back_as_written(tmp_path):
    """The CSV round-trips: IDs, ratings and moves as strings and ints, themes back as lists."""
    puzzles = synthetic_puzzles()
    path = tmp_path / "puzzles.csv"
    make_demo_sample(puzzles, path, train_size=3, val_size=2)
    train, val = read_demo_sample(path)
    assert (len(train), len(val)) == (3, 2)
    original = puzzles.set_index("PuzzleId")
    for rows in (train, val):
        for _, row in rows.iterrows():
            assert row["Rating"] == original.loc[row["PuzzleId"], "Rating"]
            assert row["Moves"] == original.loc[row["PuzzleId"], "Moves"]
            assert row["Themes"] == original.loc[row["PuzzleId"], "Themes"]


def test_shipped_demo_sample_has_both_splits_and_no_repeats():
    """``demo/puzzles.csv`` holds DEMO_TRAIN training and DEMO_VAL validation puzzles, all different."""
    train, val = read_demo_sample(DEMO_SAMPLE)
    assert (len(train), len(val)) == (DEMO_TRAIN, DEMO_VAL)
    ids = pd.concat([train["PuzzleId"], val["PuzzleId"]])
    assert ids.is_unique
    assert all(len(theme) > 1 for themes in val["Themes"] for theme in themes)  # words, not characters


def test_demo_runs_end_to_end(tmp_path):
    """One epoch of the demo gives finite metrics for B1 and G1 on every validation puzzle."""
    out = tmp_path / "metrics.json"
    code = (
        "import json, pathlib, sys\n"
        "from tactigraph.demo import run_demo\n"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps(run_demo(threads=2, epochs=1)))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(out)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=900
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert "Smoke test on" in done.stdout
    metrics = json.loads(out.read_text())
    for model in ("b1", "g1"):
        assert metrics[model]["n"] == DEMO_VAL
        assert math.isfinite(metrics[model]["rmse"]) and math.isfinite(metrics[model]["mae"])
    assert math.isfinite(metrics["g1"]["spearman"])  # B1's is undefined: its prediction is constant
    assert metrics["g1"]["parameters"] > 0
