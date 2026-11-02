"""Tests for ``tactigraph.figures``: the graph-construction figures draw from the real graph.

Run with ``uv run pytest``.
"""

import matplotlib.pyplot as plt

from tactigraph.figures import EXAMPLE_PUZZLE, _piece_groups, make_figures
from tactigraph.graphs import decode_nodes, puzzle_to_graph


def test_make_figures_writes_every_file(tmp_path):
    """All three figures are written as non-empty PDF and PNG files."""
    paths = make_figures(tmp_path)
    assert len(paths) == 6
    assert {path.suffix for path in paths} == {".pdf", ".png"}
    assert all(path.stat().st_size > 1000 for path in paths)
    plt.close("all")


def test_identity_edges_group_copies_into_pieces():
    """Following identity edges groups the example's G1 nodes into its 9 pieces, one copy per position."""
    data = puzzle_to_graph(EXAMPLE_PUZZLE, "g1")
    nodes = decode_nodes(data)
    groups = _piece_groups(data, len(nodes))
    assert len(set(groups)) == 9  # Kg1, Pg2, Ph2, Qe6, Nh6 against kg8, rf8, pg7, ph7
    for group in set(groups):
        positions = [nodes[i][0] for i in range(len(nodes)) if groups[i] == group]
        assert len(positions) == len(set(positions))  # never two copies in one position
        types = {nodes[i][2] for i in range(len(nodes)) if groups[i] == group}
        assert len(types) == 1  # a piece keeps its type (no promotion in this puzzle)
