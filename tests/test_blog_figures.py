"""Tests for the blog's figures (``run.py --blog-figures``).

The charts (``tactigraph.blog_figures``) are drawn from the committed result
tables, without torch; the diagrams (``tactigraph.blog_diagrams``) build one
graph and one model on the CPU. Every PNG must be 1,400 px wide, the width
Medium shows at twice its column. Run with ``uv run pytest``.
"""

import subprocess
import sys
from pathlib import Path

import matplotlib.image as mpimg
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BLOG_WIDTH_PX = 1400


def test_charts_do_not_import_torch():
    """The chart module loads without torch (checked in a fresh interpreter)."""
    code = "import sys; sys.path.insert(0, %r); import tactigraph.blog_figures; print('torch' in sys.modules)" % str(ROOT)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_charts_from_the_committed_tables(tmp_path):
    """Every validation chart is drawn, 1,400 px wide; test charts only once their tables exist."""
    from tactigraph.blog_figures import make_blog_figures

    paths = make_blog_figures(tmp_path, RESULTS)
    names = {Path(path).name for path in paths}
    assert {"12_main_results.png", "13_ablations.png", "14_architectures.png", "17_themes.png",
            "18_bands.png", "19_learning_curve.png", "20_reliance.png"} <= names
    assert ("21_test_results.png" in names) == (RESULTS / "metrics_test_summary.csv").exists()
    for path in paths:
        assert mpimg.imread(path).shape[1] == BLOG_WIDTH_PX, path


def test_diagrams(tmp_path):
    """The diagrams, re-rendered graph figures and code-output images are drawn, 1,400 px wide."""
    pytest.importorskip("torch_geometric")
    from tactigraph.blog_diagrams import make_blog_diagrams

    paths = make_blog_diagrams(tmp_path)
    names = {Path(path).name for path in paths}
    assert {"01_puzzle.png", "02_pipeline.png", "09_message_passing.png", "11_model.png"} <= names
    for path in paths:
        if Path(path).suffix == ".png":
            assert mpimg.imread(path).shape[1] == BLOG_WIDTH_PX, path
