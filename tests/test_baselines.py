"""Tests for ``tactigraph.baselines``: B1 and B2's hand-crafted features.

The expected values for the Fig. 1 puzzle (see ``tests/test_graphs.py``) were
worked out by hand from the board. Run with ``uv run pytest``.
"""

import chess
import pandas as pd
import torch
from torch_geometric.data import InMemoryDataset

from test_graphs import FIG1, mirror_row
from tactigraph.baselines import node_feature_summary, predict_training_mean, puzzle_features
from tactigraph.graphs import NODE_SLICES, PIECE, PuzzleGraphs, puzzle_to_graph


def test_b1_predicts_the_training_mean():
    """B1 gives every puzzle the training sample's mean rating."""
    train = pd.DataFrame({"Rating": [1000, 2000]})
    val = pd.DataFrame({"PuzzleId": ["a", "b", "c"]})
    preds = predict_training_mean(train, val)
    assert list(preds["puzzle_id"]) == ["a", "b", "c"]
    assert (preds["y_pred"] == 1500).all()


def test_fig1_hand_crafted_features():
    """Qg8+ Rxg8 Nf7#: two checking solver moves, a queen sacrifice, a smothered mate."""
    f = puzzle_features((FIG1["FEN"], FIG1["Moves"]))
    assert f["solution_plies"] == 3 and f["solver_moves"] == 2
    assert f["sol_checks"] == 2 and f["sol_captures"] == 0 and f["sol_quiet"] == 0
    assert f["opp_captures"] == 1 and f["opp_captured_value"] == 9  # ...Rxg8 takes the queen
    assert f["first_check"] == 1 and f["first_piece_queen"] == 1
    assert f["ends_in_mate"] == 1
    # White Q + N + 2 pawns = 14 against Black R + 2 pawns = 7; after the line: N + 2P = 5 against 7.
    assert (f["material_solver"], f["material_opponent"], f["final_balance"]) == (14, 7, -2)
    assert f["pieces"] == 9
    # At s_0 White has exactly two checks, Qg8+ and Nf7+ (Fig. 1's caption), and
    # no captures; Black (as if to move) has one, ...Rf1+.
    assert f["s0_checking"] == 2 and f["s0_captures"] == 0 and f["s0_opp_checking"] == 1
    board = chess.Board(FIG1["FEN"])
    board.push_uci("g8h8")
    assert f["s0_legal"] == board.legal_moves.count()
    # Second decision (s_2): Nf7# is the only check, Nxg8 the only capture.
    assert f["decision_checking_max"] == 2 and f["decision_captures_mean"] == 0.5


def test_features_are_mirror_invariant():
    """A Black-to-solve twin gets the same features (solver view)."""
    twin = mirror_row(FIG1)
    assert puzzle_features((FIG1["FEN"], FIG1["Moves"])) == puzzle_features((twin["FEN"], twin["Moves"]))


def test_node_feature_summary_sums_and_maxima(tmp_path):
    """Sums and maxima per graph equal a direct computation on each graph's nodes."""
    rows = [FIG1, {**FIG1, "PuzzleId": "fig1-g0-twin"}]
    graphs = [puzzle_to_graph(rows[0], "g1"), puzzle_to_graph(rows[1], "g0")]
    path = tmp_path / "graphs.pt"
    InMemoryDataset.save(graphs, str(path))
    summary = node_feature_summary(PuzzleGraphs(path))
    assert list(summary.index) == ["fig1", "fig1-g0-twin"]
    for graph, (_, row) in zip(graphs, summary.iterrows()):
        x = graph[PIECE].x
        sums, maxima = row.to_numpy()[: x.size(1)], row.to_numpy()[x.size(1):]
        assert torch.allclose(torch.tensor(sums, dtype=torch.float), x.sum(0))
        assert torch.allclose(torch.tensor(maxima, dtype=torch.float), x.max(0).values)
    # e.g. the total legal-move count over all of G1's piece copies
    legal = NODE_SLICES["mobility"].start
    assert summary.loc["fig1", "sum_legal_moves"] == graphs[0][PIECE].x[:, legal].sum()
