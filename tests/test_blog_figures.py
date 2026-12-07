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
    assert ("21_test_results.png" in names) == (RESULTS / "metrics_test.csv").exists()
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


def test_message_reach():
    """24's k-hop sets: both computations agree, grow with k, and follow the graph's edges.

    ``message_reach`` raises if its breadth-first search and its boolean
    matrix powers disagree; here the sets are also checked against the
    definition (a node at distance k has an edge into a node at distance
    k - 1 and none into a closer one) and against the counts the blog quotes.
    """
    pytest.importorskip("torch_geometric")
    import chess

    from tactigraph.blog_diagrams import REACH_PIECE, draw_message_reach, message_edges, message_reach
    from tactigraph.figures import EXAMPLE_PUZZLE
    from tactigraph.graphs import EDGE_TYPES, decode_nodes, puzzle_to_graph

    data = puzzle_to_graph(EXAMPLE_PUZZLE, "g1")
    nodes = decode_nodes(data)
    focus = next(i for i, node in enumerate(nodes)
                 if node[0] == REACH_PIECE["time_step"] + 1 and node[1] == REACH_PIECE["square"])
    assert nodes[focus][2] == chess.KNIGHT and nodes[focus][1] == chess.F7
    edges = message_edges(data)
    assert len(EDGE_TYPES) == 10 and all((t, s) in edges for s, t in edges)  # the rev_ relations make it two-way
    distance = message_reach(data, focus, 6)
    assert distance[focus] == 0
    for node, hops in distance.items():
        if node == focus:
            continue
        targets = {distance.get(t) for s, t in edges if s == node}
        assert hops - 1 in targets and not any(d is not None and d < hops - 1 for d in targets)
    counts = [sum(d <= k for d in distance.values()) for k in range(4)]
    assert counts == [1, 4, 15, 27]  # the numbers quoted with figure 24 (of 43 piece copies)
    assert len(nodes) == 43
    assert {i: d for i, d in distance.items() if d <= 3} == message_reach(data, focus, 3)

    import matplotlib.pyplot as plt
    figs, drawn_counts = draw_message_reach(max_hops=3)
    for fig in figs:
        plt.close(fig)
    assert drawn_counts == counts
