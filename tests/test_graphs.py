"""Tests for the graph builder in ``tactigraph.graphs``.

A wrong edge rule would silently corrupt every experiment, so the builder is
checked several independent ways:

* the example puzzle (a smothered mate, the blog's first figure; called
  "Fig. 1" in these tests), with every edge of every position written out by
  hand below;
* small constructed puzzles for castling, en passant and promotion;
* mirror invariance: a puzzle and its color-mirrored twin give identical
  tensors;
* G0 equals G1 restricted to its first two positions;
* on real puzzles: ``check_graph`` (board and move round trips, degrees,
  reverse edges, two-hop identity, mobility totals) and a comparison with
  ``reference_rule_edges``, a deliberately simple re-implementation of the
  attack, defend and x-ray rules from plain board geometry that does not use
  python-chess's attack tables.

Run with ``uv run pytest``. The real-puzzle tests need the data
(``run.py --data``) and are skipped without it; set the environment variable
``TACTIGRAPH_TEST_PUZZLES`` to check more puzzles than the default 300 (the
pre-cache gate runs them on the 5k pilot).
"""

import os

import chess
import pytest
import torch

from tactigraph.data import mirror_uci
from tactigraph.graphs import (
    EDGE_TYPES,
    MOVE_TYPES,
    NODE_SLICES,
    PIECE,
    POSITION,
    RULE_RELATIONS,
    check_graph,
    decode_nodes,
    describe_graph,
    node_name,
    puzzle_to_graph,
)

# The example puzzle ("Fig. 1" in these tests; the blog's first figure):
# Black, in double check from Qe6 and Nh6 (after White's Nf7-h6), plays the
# setup move ...Kh8; then the smothered mate Qg8+ Rxg8 Nf7#.
FIG1 = {
    "PuzzleId": "fig1",
    "FEN": "5rk1/6pp/4Q2N/8/8/8/6PP/6K1 b - - 0 1",
    "Moves": "g8h8 e6g8 f8g8 h6f7",
    "Rating": 1500,
}

# Every rule edge of every position of FIG1, worked out by hand from the
# boards (upper case = solver = White here, lower case = opponent).
FIG1_RULE_EDGES = {
    # s_-1: Black to move, Kg8 in double check.
    -1: {
        "attacks": {("Qe6", "kg8"), ("Nh6", "kg8"), ("pg7", "Nh6")},
        "defends": {("Qe6", "Nh6"), ("Kg1", "Pg2"), ("Kg1", "Ph2"), ("kg8", "rf8"), ("kg8", "pg7"), ("kg8", "ph7")},
        "xray": set(),
    },
    # s_0: after ...Kh8. The rook does not "defend" its king, and its line
    # east ends at its own king, so no x-ray.
    0: {
        "attacks": {("pg7", "Nh6")},
        "defends": {("Qe6", "Nh6"), ("Kg1", "Pg2"), ("Kg1", "Ph2"), ("kh8", "pg7"), ("kh8", "ph7")},
        "xray": set(),
    },
    # s_1: after Qg8+. The queen attacks four pieces and x-rays through g7 to
    # White's own pawn on g2; the rook's x-ray through g8 would hit its own
    # king, which is excluded.
    1: {
        "attacks": {
            ("Qg8", "rf8"), ("Qg8", "pg7"), ("Qg8", "kh8"), ("Qg8", "ph7"),
            ("kh8", "Qg8"), ("rf8", "Qg8"), ("pg7", "Nh6"),
        },
        "defends": {("Nh6", "Qg8"), ("Kg1", "Pg2"), ("Kg1", "Ph2"), ("kh8", "pg7"), ("kh8", "ph7")},
        "xray": {("Qg8", "Pg2")},
    },
    # s_2: after ...Rxg8.
    2: {
        "attacks": {("Nh6", "rg8"), ("pg7", "Nh6")},
        "defends": {
            ("Kg1", "Pg2"), ("Kg1", "Ph2"), ("kh8", "rg8"), ("kh8", "pg7"), ("kh8", "ph7"), ("rg8", "pg7"),
        },
        "xray": {("rg8", "Pg2")},
    },
    # s_3: after Nf7#. The g7 pawn no longer attacks anything.
    3: {
        "attacks": {("Nf7", "kh8")},
        "defends": {
            ("Kg1", "Pg2"), ("Kg1", "Ph2"), ("kh8", "rg8"), ("kh8", "pg7"), ("kh8", "ph7"), ("rg8", "pg7"),
        },
        "xray": {("rg8", "Pg2")},
    },
}

# FIG1's move edges by hand: (time step before, from, to, type, capture,
# captured value, check, mate, material balance after the move). Material:
# White Q+N+2P = 14 vs Black R+2P = 7 until the queen is captured.
FIG1_MOVES = [
    (-1, "kg8", "kh8", "opponent", 0, 0, 0, 0, +7),
    (0, "Qe6", "Qg8", "solution", 0, 0, 1, 0, +7),
    (1, "rf8", "rg8", "opponent", 1, 9, 0, 0, -2),
    (2, "Nh6", "Nf7", "solution", 0, 0, 1, 1, -2),
]


def edges_by_position(graph) -> dict:
    """Decode a graph's rule edges into {time step: {relation: {(name, name)}}}."""
    nodes = decode_nodes(graph)
    result = {}
    for rel in RULE_RELATIONS:
        for source, target in graph[PIECE, rel, PIECE].edge_index.t().tolist():
            step = nodes[source][0] - 1
            result.setdefault(step, {r: set() for r in RULE_RELATIONS})[rel].add(
                (node_name(nodes[source]), node_name(nodes[target]))
            )
    return result


def mirror_row(row: dict) -> dict:
    """Return the color-mirrored twin of a puzzle (the other side solves)."""
    return {
        **row,
        "FEN": chess.Board(row["FEN"]).mirror().fen(),
        "Moves": " ".join(mirror_uci(move) for move in row["Moves"].split()),
    }


def assert_same_graph(a, b) -> None:
    """Assert two graphs have identical tensors (puzzle IDs may differ)."""
    assert torch.equal(a[PIECE].x, b[PIECE].x)
    assert a[POSITION].num_nodes == b[POSITION].num_nodes
    for edge_type in EDGE_TYPES + [(PIECE, "in", POSITION)]:
        assert torch.equal(a[edge_type].edge_index, b[edge_type].edge_index), edge_type
        if edge_type != (PIECE, "in", POSITION):
            assert torch.equal(a[edge_type].edge_attr, b[edge_type].edge_attr), edge_type
    assert torch.equal(a.y, b.y)


# ---------------------------------------------------------------------------
# Fig. 1, by hand
# ---------------------------------------------------------------------------


def test_fig1_is_a_unique_mate_in_two():
    """The completed Fig. 1 puzzle is legal, and Qg8+ is its only mate in two."""
    board = chess.Board(FIG1["FEN"])
    assert board.is_valid()
    board.push_uci("g8h8")
    mates = []
    for first in list(board.legal_moves):
        board.push(first)
        replies = list(board.legal_moves)
        forced = bool(replies) and all(
            any(_mates(board, reply, second) for second in _after(board, reply).legal_moves) for reply in replies
        )
        if board.is_checkmate() or forced:
            mates.append(first.uci())
        board.pop()
    assert mates == ["e6g8"]


def _after(board, move):
    """Copy of the board after a move."""
    copy = board.copy(stack=False)
    copy.push(move)
    return copy


def _mates(board, reply, second) -> bool:
    """Whether reply, then second, ends in checkmate."""
    after = _after(_after(board, reply), second)
    return after.is_checkmate()


def test_fig1_rule_edges_match_the_hand_derivation():
    """Every attack, defend and x-ray edge of every position is as worked out by hand."""
    graph = puzzle_to_graph(FIG1, "g1")
    assert edges_by_position(graph) == FIG1_RULE_EDGES


def test_fig1_offsets_are_target_minus_source():
    """Qe6 -> Nh6 has offset (+3, 0); its reverse edge has (-3, 0)."""
    graph = puzzle_to_graph(FIG1, "g1")
    nodes = decode_nodes(graph)
    names = [(node[0] - 1, node_name(node)) for node in nodes]
    forward = graph[PIECE, "defends", PIECE]
    for (source, target), attr in zip(forward.edge_index.t().tolist(), forward.edge_attr.tolist()):
        if names[source] == (0, "Qe6") and names[target] == (0, "Nh6"):
            assert attr == [3.0, 0.0]
    reverse = graph[PIECE, "rev_defends", PIECE]
    pairs = {tuple(pair): attr for pair, attr in zip(reverse.edge_index.t().tolist(), reverse.edge_attr.tolist())}
    q, n = names.index((0, "Qe6")), names.index((0, "Nh6"))
    assert pairs[(n, q)] == [-3.0, 0.0]


def test_fig1_moves_match_the_hand_derivation():
    """The four move edges carry the right squares, types and flags."""
    graph = puzzle_to_graph(FIG1, "g1")
    nodes = decode_nodes(graph)
    store = graph[PIECE, "move", PIECE]
    found = []
    for (source, target), attr in zip(store.edge_index.t().tolist(), store.edge_attr.tolist()):
        kind = MOVE_TYPES[attr[: len(MOVE_TYPES)].index(1.0)]
        found.append(
            (nodes[source][0] - 1, node_name(nodes[source]), node_name(nodes[target]), kind, *map(int, attr[4:]))
        )
    assert found == FIG1_MOVES


def test_fig1_identity_edges():
    """Pieces present throughout get 4 next-copy links + 2 hub links; the queen (captured) gets 2."""
    graph = puzzle_to_graph(FIG1, "g1")
    nodes = decode_nodes(graph)
    store = graph[PIECE, "identity", PIECE]
    assert store.edge_index.size(1) == 8 * 6 + 2
    links = {
        (nodes[s][0] - 1, nodes[t][0] - 1, node_name(nodes[s]), node_name(nodes[t])): gap[0]
        for (s, t), gap in zip(store.edge_index.t().tolist(), store.edge_attr.tolist())
    }
    assert links[(-1, 0, "Qe6", "Qe6")] == 1 and links[(0, 1, "Qe6", "Qg8")] == 1
    assert links[(0, 2, "Nh6", "Nh6")] == 2 and links[(0, 3, "Nh6", "Nf7")] == 3  # hub links from s_0
    assert links[(1, 2, "rf8", "rg8")] == 1
    assert not any(step_from == -1 and step_to > 0 for step_from, step_to, _, _ in links)  # no hub from s_-1


def test_fig1_node_features():
    """Spot-check node features: time steps, values, degrees and mobility."""
    graph = puzzle_to_graph(FIG1, "g1")
    nodes = decode_nodes(graph)
    x = graph[PIECE].x
    index = {(node[0] - 1, node_name(node)): i for i, node in enumerate(nodes)}
    queen = x[index[0, "Qe6"]]
    assert queen[NODE_SLICES["time_step"]].item() == 0
    assert queen[NODE_SLICES["value"]].item() == 9
    # Qe6 at s_0: out-degree 1 under defends (Nh6), nothing else.
    assert queen[NODE_SLICES["degree"]].tolist() == [0, 0, 0, 1, 0, 0]
    # The mated king at s_3 has no legal moves. The mating knight, counted as if
    # it were White's turn, has 5: h6, g5, e5, d6, d8 (taking the king on h8
    # is not counted).
    assert x[index[3, "kh8"]][NODE_SLICES["mobility"]].tolist() == [0, 0, 0]
    assert x[index[3, "Nf7"]][NODE_SLICES["mobility"]][0].item() == 5
    check_graph(graph, FIG1)


def test_g0_is_g1_restricted_to_the_setup_transition():
    """G0 holds exactly G1's s_-1 and s_0 nodes, features and edges between them."""
    g0, g1 = puzzle_to_graph(FIG1, "g0"), puzzle_to_graph(FIG1, "g1")
    keep = g1[PIECE, "in", POSITION].edge_index[1] <= 1
    assert torch.equal(g0[PIECE].x, g1[PIECE].x[keep])
    num = int(keep.sum())
    for edge_type in EDGE_TYPES:
        index, attr = g1[edge_type].edge_index, g1[edge_type].edge_attr
        inside = (index < num).all(0)
        assert torch.equal(g0[edge_type].edge_index, index[:, inside]), edge_type
        assert torch.equal(g0[edge_type].edge_attr, attr[inside]), edge_type
    check_graph(g0, FIG1)


def test_describe_graph_mentions_the_key_edges():
    """The readable listing names pieces and squares as a person would."""
    text = describe_graph(puzzle_to_graph(FIG1, "g1"))
    assert "s0  Qe6 -defends-> Nh6" in text.replace("        ", "")
    assert "Qe6 -move-> Qg8  solution, check" in text


# ---------------------------------------------------------------------------
# Special moves and mirroring
# ---------------------------------------------------------------------------

CASTLING = {"PuzzleId": "castle", "FEN": "3k4/8/8/8/8/8/8/R3K2R b KQ - 0 1", "Moves": "d8c7 e1g1", "Rating": 1000}
EN_PASSANT = {"PuzzleId": "ep", "FEN": "4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", "Moves": "d7d5 e5d6", "Rating": 1000}
PROMOTION = {"PuzzleId": "promo", "FEN": "4k3/1P6/8/8/8/8/8/4K3 b - - 0 1", "Moves": "e8d7 b7b8q", "Rating": 1000}


def _named_moves(graph) -> list:
    """Move edges as (from name, to name)."""
    nodes = decode_nodes(graph)
    return [(node_name(nodes[s]), node_name(nodes[t])) for s, t in graph[PIECE, "move", PIECE].edge_index.t().tolist()]


def _identity_links(graph) -> set:
    """Identity edges as (step, name) -> (step, name) pairs."""
    nodes = decode_nodes(graph)
    return {
        ((nodes[s][0] - 1, node_name(nodes[s])), (nodes[t][0] - 1, node_name(nodes[t])))
        for s, t in graph[PIECE, "identity", PIECE].edge_index.t().tolist()
    }


def test_castling_moves_the_rook_along_its_identity_edge():
    """O-O: one move edge (the king's); the h1 rook's next copy is on f1."""
    graph = puzzle_to_graph(CASTLING, "g1")
    assert _named_moves(graph) == [("kd8", "kc7"), ("Ke1", "Kg1")]
    links = _identity_links(graph)
    assert ((0, "Rh1"), (1, "Rf1")) in links
    assert ((0, "Ra1"), (1, "Ra1")) in links
    check_graph(graph, CASTLING)


def test_en_passant_removes_the_right_pawn():
    """exd6 e.p.: the d5 pawn disappears, the capture flag and value are set."""
    graph = puzzle_to_graph(EN_PASSANT, "g1")
    nodes = decode_nodes(graph)
    assert {node_name(n) for n in nodes if n[0] == 2} == {"Ke1", "ke8", "Pd6"}
    attr = graph[PIECE, "move", PIECE].edge_attr[1].tolist()
    assert attr[4:6] == [1.0, 1.0]  # capture, captured value 1
    check_graph(graph, EN_PASSANT)


def test_promotion_keeps_the_pawns_identity():
    """b8=Q: the pawn's copy at s_0 is linked to a queen at s_1."""
    graph = puzzle_to_graph(PROMOTION, "g1")
    assert ((0, "Pb7"), (1, "Qb8")) in _identity_links(graph)
    assert _named_moves(graph)[-1] == ("Pb7", "Qb8")
    check_graph(graph, PROMOTION)


@pytest.mark.parametrize("row", [FIG1, CASTLING, EN_PASSANT, PROMOTION], ids=lambda r: r["PuzzleId"])
def test_mirrored_twin_gives_the_identical_graph(row):
    """A Black-to-solve puzzle is mirrored before building, so twins match exactly."""
    twin = mirror_row(row)
    assert chess.Board(twin["FEN"]).turn != chess.Board(row["FEN"]).turn
    assert_same_graph(puzzle_to_graph(row, "g1"), puzzle_to_graph(twin, "g1"))
    check_graph(puzzle_to_graph(twin, "g1"), twin)


def test_mobility_switch_only_zeroes_the_mobility_columns():
    """mobility=False keeps the width and every other column."""
    with_mobility = puzzle_to_graph(FIG1, "g1")
    without = puzzle_to_graph(FIG1, "g1", mobility=False)
    columns = torch.ones(with_mobility[PIECE].x.size(1), dtype=torch.bool)
    columns[NODE_SLICES["mobility"]] = False
    assert torch.equal(with_mobility[PIECE].x[:, columns], without[PIECE].x[:, columns])
    assert without[PIECE].x[:, NODE_SLICES["mobility"]].abs().sum() == 0


def _mobility_by_name(graph, step: int) -> dict:
    """Mobility (legal, safe, checking) of every piece at one time step, by name."""
    nodes = decode_nodes(graph)
    x = graph[PIECE].x
    return {
        node_name(node): tuple(int(v) for v in x[i, NODE_SLICES["mobility"]].tolist())
        for i, node in enumerate(nodes)
        if node[0] - 1 == step
    }


def test_checking_moves_count_only_new_checks():
    """When the side to move is in check, the other side's moves that merely leave it standing are not checks.

    At Fig. 1's s_1 Black is in check from Qg8. Counted as if it were White's
    turn, the king and pawns cannot give a new check, the knight only with
    Nf7+, and the queen keeps checking from 3 of its squares (Qxf8, Qxg7, Qxh7).
    """
    mobility = _mobility_by_name(puzzle_to_graph(FIG1, "g1"), step=1)
    assert {name: m[2] for name, m in mobility.items() if name[0].isupper()} == {
        "Kg1": 0, "Pg2": 0, "Ph2": 0, "Nh6": 1, "Qg8": 3,
    }
    # A reviewer's minimal case: after b8=N+ (check), White's king has three
    # moves and none of them gives a new check.
    row = {"PuzzleId": "knightcheck", "FEN": "8/1P6/8/2k5/8/8/8/K7 b - - 0 1", "Moves": "c5c6 b7b8n", "Rating": 1000}
    graph = puzzle_to_graph(row, "g1")
    assert _mobility_by_name(graph, step=1)["Ka1"] == (3, 3, 0)
    check_graph(graph, row)


def test_h1_drops_rule_edges_and_keeps_every_feature():
    """H1 (with_rule_edges=False): empty attacks/defends/xray, identical nodes and temporal edges."""
    g1 = puzzle_to_graph(FIG1, "g1")
    h1 = puzzle_to_graph(FIG1, "g1", with_rule_edges=False)
    assert torch.equal(g1[PIECE].x, h1[PIECE].x)  # degrees included
    for edge_type in EDGE_TYPES:
        relation = edge_type[1].removeprefix("rev_")
        if relation in RULE_RELATIONS:
            assert h1[edge_type].edge_index.shape == (2, 0) and h1[edge_type].edge_attr.size(0) == 0
        else:
            assert torch.equal(g1[edge_type].edge_index, h1[edge_type].edge_index)
            assert torch.equal(g1[edge_type].edge_attr, h1[edge_type].edge_attr)
    check_graph(h1, FIG1, with_rule_edges=False)
    with pytest.raises(AssertionError):
        check_graph(h1, FIG1)  # as a full G1 graph it is wrong: its degrees count missing edges


def test_ablations_get_their_own_cache_files():
    """The ablation switches are part of the cache file name."""
    from tactigraph.graphs import graph_cache_path

    names = {
        graph_cache_path("train", 10, "g1").name,
        graph_cache_path("train", 10, "g1", mobility=False).name,
        graph_cache_path("train", 10, "g1", with_rule_edges=False).name,
    }
    assert names == {"g1_train_10.pt", "g1_nomob_train_10.pt", "g1_norule_train_10.pt"}


# ---------------------------------------------------------------------------
# G2: branches at the solver's decisions
# ---------------------------------------------------------------------------

# Fig. 1's branches under the Forcing policy, worked out by hand (solver view):
# at s_0 the only non-solution check is Nf7+ (no captures exist); its replies
# are ...Rxf7 (a capture) and ...Kg8. At s_2, Nf7# is the solution (and mates),
# so the only candidate is the capture Nxg8; its replies are ...Kxg8 (a
# capture) and, first in UCI order among the quiet moves, ...g7-g5.
# Tuples: (parent position, move, move type, time step).
FIG1_FORCING_BRANCHES = [
    (1, "h6f7", "alternative", 1),
    (5, "f8f7", "reply", 2),
    (5, "h8g8", "reply", 2),
    (3, "h6g8", "alternative", 3),
    (8, "h8g8", "reply", 4),
    (8, "g7g5", "reply", 4),
]


def _branches(positions: dict) -> list:
    """The branch positions of a graph_positions result, as comparable tuples."""
    return [
        (positions["parents"][c], positions["moves"][c].uci(), positions["move_types"][c], positions["time_steps"][c])
        for c in range(positions["num_main"], len(positions["boards"]))
    ]


def test_fig1_forcing_branches_match_the_hand_derivation():
    """The Forcing policy picks exactly the branches worked out by hand for Fig. 1."""
    from tactigraph.graphs import graph_positions

    positions = graph_positions(FIG1, "g2")
    assert positions["num_main"] == 5
    assert _branches(positions) == FIG1_FORCING_BRANCHES
    graph = puzzle_to_graph(FIG1, "g2")
    assert graph[POSITION].is_branch.tolist() == [False] * 5 + [True] * 6
    check_graph(graph, FIG1)


@pytest.mark.parametrize("row", [FIG1, CASTLING, EN_PASSANT, PROMOTION], ids=lambda r: r["PuzzleId"])
def test_g2_main_line_is_exactly_g1(row):
    """Branches are appended: G2's main-line nodes, features and edges equal G1's."""
    g1, g2 = puzzle_to_graph(row, "g1"), puzzle_to_graph(row, "g2")
    n = g1[PIECE].num_nodes
    assert torch.equal(g2[PIECE].x[:n], g1[PIECE].x)
    for edge_type in EDGE_TYPES:
        index, attr = g2[edge_type].edge_index, g2[edge_type].edge_attr
        inside = (index < n).all(0)
        assert torch.equal(index[:, inside], g1[edge_type].edge_index), edge_type
        assert torch.equal(attr[inside], g1[edge_type].edge_attr), edge_type


def test_mating_alternatives_and_the_solution_are_never_branches():
    """With two mating moves available, neither the solution nor the other mate is a wrong alternative."""
    from tactigraph.graphs import graph_positions

    # After ...Kh8, both Ra8# (the solution) and Rb8# mate; nothing else checks or captures.
    row = {"PuzzleId": "twomates", "FEN": "6k1/6pp/8/8/8/8/5PPP/RR4K1 b - - 0 1", "Moves": "g8h8 a1a8", "Rating": 800}
    for policy in ("forcing", "random"):
        positions = graph_positions(row, "g2", policy)
        assert all(move not in ("a1a8", "b1b8") for _, move, _, _ in _branches(positions)), policy
    assert _branches(graph_positions(row, "g2", "forcing")) == []  # no check or capture left to pick
    check_graph(puzzle_to_graph(row, "g2"), row)


def test_random_branches_are_reproducible_and_match_forcing_counts():
    """Random picks as many alternatives per decision as Forcing, the same ones every time."""
    from tactigraph.graphs import graph_positions

    forcing = graph_positions(FIG1, "g2", "forcing")
    random_a, random_b = graph_positions(FIG1, "g2", "random"), graph_positions(FIG1, "g2", "random")
    assert _branches(random_a) == _branches(random_b)

    def alternatives_per_decision(positions):
        """The parent position of every alternative, sorted (one entry per alternative)."""
        return sorted(parent for parent, _, kind, _ in _branches(positions) if kind == "alternative")

    assert alternatives_per_decision(random_a) == alternatives_per_decision(forcing) == [1, 3]
    graph = puzzle_to_graph(FIG1, "g2", branch_policy="random")
    check_graph(graph, FIG1, branch_policy="random")


def test_compact_storage_round_trips_exactly(tmp_path):
    """compact_graph + PuzzleGraphs.get give back exactly the original float32/int64 graph."""
    from torch_geometric.data import InMemoryDataset

    from tactigraph.graphs import PuzzleGraphs, compact_graph

    originals = [puzzle_to_graph(FIG1, "g2"), puzzle_to_graph(PROMOTION, "g1")]
    path = tmp_path / "compact.pt"
    InMemoryDataset.save([compact_graph(puzzle_to_graph(r, v)) for r, v in ((FIG1, "g2"), (PROMOTION, "g1"))],
                         str(path))
    dataset = PuzzleGraphs(path)
    assert dataset._data[PIECE].x.dtype == torch.float16  # stored compactly
    for i, original in enumerate(originals):
        restored = dataset[i]
        assert restored[PIECE].x.dtype == torch.float32
        assert_same_graph(original, restored)


def test_cache_built_in_parts(tmp_path, monkeypatch):
    """A cache larger than CACHE_PART_SIZE is saved in parts and reads back in order, exactly."""
    import pandas as pd
    from torch_geometric.loader import DataLoader

    import tactigraph.graphs as graphs_module
    from tactigraph.graphs import PuzzleGraphParts, load_or_build_graphs
    from tactigraph.model import feature_statistics

    monkeypatch.setattr(graphs_module, "CACHE_PART_SIZE", 2)
    torch.ones(1_000_000).sum()  # start the OpenMP thread pool first, as a training process would have
    rows = pd.DataFrame([FIG1, CASTLING, EN_PASSANT, PROMOTION, mirror_row({**FIG1, "PuzzleId": "fig1b"})])
    dataset = load_or_build_graphs(rows, "test", "g2", cache_dir=tmp_path)
    assert isinstance(dataset, PuzzleGraphParts) and len(dataset.parts) == 3
    assert dataset.puzzle_ids == list(rows["PuzzleId"])
    for i, (_, row) in enumerate(rows.iterrows()):
        assert_same_graph(dataset[i], puzzle_to_graph(row, "g2"))
    again = load_or_build_graphs(rows, "test", "g2", cache_dir=tmp_path)  # read from the parts
    assert again.puzzle_ids == dataset.puzzle_ids
    batch = next(iter(DataLoader(dataset, batch_size=5)))
    assert batch.num_graphs == 5
    stats = feature_statistics(dataset)
    assert stats["node"][0].shape == (dataset[0][PIECE].x.size(1),)


def test_memory_mapped_cache_reads_exactly_the_same(tmp_path, monkeypatch):
    """A memory-mapped cache gives the same graphs, batches (forked workers) and statistics as an in-memory one."""
    import pickle

    import pandas as pd
    from torch_geometric.loader import DataLoader

    import tactigraph.graphs as graphs_module
    from tactigraph.graphs import load_or_build_graphs
    from tactigraph.model import feature_statistics

    monkeypatch.setattr(graphs_module, "CACHE_PART_SIZE", 2)
    torch.ones(1_000_000).sum()  # start the OpenMP thread pool first, as a training process would have
    rows = pd.DataFrame([FIG1, CASTLING, EN_PASSANT, PROMOTION, mirror_row({**FIG1, "PuzzleId": "fig1b"})])
    in_memory = load_or_build_graphs(rows, "test", "g2", cache_dir=tmp_path)
    mapped = load_or_build_graphs(rows, "test", "g2", cache_dir=tmp_path, mmap=True)
    assert all(part.mapped for part in mapped.parts) and not any(part.mapped for part in in_memory.parts)
    assert mapped.puzzle_ids == in_memory.puzzle_ids
    for i in range(len(rows)):
        assert_same_graph(mapped[i], in_memory[i])
    loaders = [DataLoader(d, batch_size=2, num_workers=2, multiprocessing_context="fork") for d in (mapped, in_memory)]
    for batch_mapped, batch_in_memory in zip(*loaders, strict=True):
        assert_same_graph(batch_mapped, batch_in_memory)

    # The statistics agree with each other and with stacking every row in float32 (the former method).
    stats_mapped, stats_in_memory = feature_statistics(mapped), feature_statistics(in_memory)
    blocks = [part._data for part in in_memory.parts]
    stacked = {"node": torch.cat([b[PIECE].x.float() for b in blocks])}
    stacked.update({et: torch.cat([b[et].edge_attr.float() for b in blocks]) for et in EDGE_TYPES})
    for key, values in stacked.items():
        assert torch.equal(stats_mapped[key][0], stats_in_memory[key][0])
        assert torch.equal(stats_mapped[key][1], stats_in_memory[key][1])
        old_std = values.std(dim=0)
        assert torch.allclose(stats_mapped[key][0], values.mean(dim=0), rtol=1e-5, atol=1e-6), key
        assert torch.allclose(stats_mapped[key][1], torch.where(old_std > 1e-6, old_std, 1.0), rtol=1e-5), key

    # Spawned workers would receive the dataset pickled: refused when mapped, unchanged otherwise.
    with pytest.raises(RuntimeError, match="forked"):
        pickle.dumps(mapped)
    restored = pickle.loads(pickle.dumps(in_memory.parts[0]))
    assert_same_graph(restored[1], in_memory[1])


def test_failed_cache_part_raises_and_leaves_no_cache(tmp_path, monkeypatch):
    """If building a part fails (in its child process), loading raises and no part or manifest is left."""
    import pandas as pd

    import tactigraph.graphs as graphs_module
    from tactigraph.graphs import load_or_build_graphs

    def broken_build(*args, **kwargs):
        """Stand-in for ``build_graphs`` that always fails."""
        raise ValueError("simulated failure")

    monkeypatch.setattr(graphs_module, "build_graphs", broken_build)
    rows = pd.DataFrame([FIG1])
    with pytest.raises(RuntimeError, match="failed"):
        load_or_build_graphs(rows, "test", "g2", cache_dir=tmp_path)
    assert not list(tmp_path.rglob("*.pt")) and not list(tmp_path.rglob("*.parts.json"))


# ---------------------------------------------------------------------------
# Real puzzles: round trips and an independent re-implementation of the rules
# ---------------------------------------------------------------------------

KNIGHT_STEPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
KING_STEPS = [(df, dr) for df in (-1, 0, 1) for dr in (-1, 0, 1) if (df, dr) != (0, 0)]
LINES = {
    "rook": [(1, 0), (-1, 0), (0, 1), (0, -1)],
    "bishop": [(1, 1), (1, -1), (-1, 1), (-1, -1)],
}
LINES["queen"] = LINES["rook"] + LINES["bishop"]


def reference_rule_edges(pieces: dict) -> dict:
    """Attack, defend and x-ray edges from plain board geometry.

    Written independently of the builder: it uses only (file, rank)
    arithmetic, no python-chess attack tables.

    Args:
        pieces: {(file, rank): (type name, is_white)} for one position.

    Returns:
        {relation: {((file, rank), (file, rank))}}.
    """
    edges = {"attacks": set(), "defends": set(), "xray": set()}

    def classify(source, target):
        """Record source -> target as an attack (other side) or a defence (own side, not a king)."""
        mine, other = pieces[source], pieces[target]
        if other[1] != mine[1]:
            edges["attacks"].add((source, target))
        elif other[0] != "king":
            edges["defends"].add((source, target))

    for (file, rank), (kind, white) in pieces.items():
        if kind in ("knight", "king", "pawn"):
            steps = {
                "knight": KNIGHT_STEPS,
                "king": KING_STEPS,
                "pawn": [(-1, 1), (1, 1)] if white else [(-1, -1), (1, -1)],
            }[kind]
            for df, dr in steps:
                target = (file + df, rank + dr)
                if target in pieces:
                    classify((file, rank), target)
            continue
        for df, dr in LINES[kind]:
            met = []
            f, r = file + df, rank + dr
            while 0 <= f < 8 and 0 <= r < 8 and len(met) < 2:
                if (f, r) in pieces:
                    met.append((f, r))
                f, r = f + df, r + dr
            if met:
                classify((file, rank), met[0])
            if len(met) == 2 and pieces[met[1]] != ("king", white):
                edges["xray"].add(((file, rank), met[1]))
    return edges


def _real_puzzles():
    """A nested sample of real training puzzles, or skip if the data is absent."""
    try:
        from tactigraph.data import get_split_path, load_puzzles, select_puzzles
    except ImportError:  # pragma: no cover
        pytest.skip("tactigraph.data unavailable")
    if not get_split_path().exists():
        pytest.skip("no split table; run `uv run python run.py --data` first")
    n = int(os.environ.get("TACTIGRAPH_TEST_PUZZLES", "300"))
    return select_puzzles(load_puzzles(), "train", n=n)


@pytest.fixture(scope="module")
def real_puzzles():
    """Real puzzles shared by the tests below."""
    return _real_puzzles()


def test_real_puzzles_pass_all_checks(real_puzzles):
    """check_graph (round trips, degrees, reverses, two hops, mobility) on real G0 and G1 graphs."""
    for _, row in real_puzzles.iterrows():
        check_graph(puzzle_to_graph(row, "g1"), row)
        check_graph(puzzle_to_graph(row, "g0"), row)
        check_graph(puzzle_to_graph(row, "g1", with_rule_edges=False), row, with_rule_edges=False)
        check_graph(puzzle_to_graph(row, "g2"), row)
        check_graph(puzzle_to_graph(row, "g2", branch_policy="random"), row, branch_policy="random")


def test_real_puzzles_match_the_reference_rules(real_puzzles):
    """The builder's rule edges equal the independent geometric re-implementation."""
    names = ("pawn", "knight", "bishop", "rook", "queen", "king")
    for _, row in real_puzzles.iterrows():
        graph = puzzle_to_graph(row, "g1")
        nodes = decode_nodes(graph)
        built = {}
        for rel in RULE_RELATIONS:
            for s, t in graph[PIECE, rel, PIECE].edge_index.t().tolist():
                key = nodes[s][0]
                built.setdefault(key, {r: set() for r in RULE_RELATIONS})[rel].add(
                    ((nodes[s][1] % 8, nodes[s][1] // 8), (nodes[t][1] % 8, nodes[t][1] // 8))
                )
        for position in sorted({node[0] for node in nodes}):
            pieces = {
                (square % 8, square // 8): (names[piece_type - 1], is_solver)
                for p, square, piece_type, is_solver in nodes
                if p == position
            }
            expected = reference_rule_edges(pieces)
            got = built.get(position, {r: set() for r in RULE_RELATIONS})
            assert got == expected, f"{row['PuzzleId']} position {position}"


def test_real_puzzles_are_mirror_invariant(real_puzzles):
    """Every real puzzle's color-mirrored twin gives the identical graph."""
    for _, row in real_puzzles.iterrows():
        row = dict(row)
        assert_same_graph(puzzle_to_graph(row, "g1"), puzzle_to_graph(mirror_row(row), "g1"))


# Fig. 1 under "allreplies", worked out by hand. After Nf7+ (position 5) Black
# has exactly two legal moves, ...Rxf7 and ...Kg8 (the queen's line to g8 is
# blocked by the knight), the same two Forcing keeps. After the recapture Nxg8
# (position 8) Black has five: ...Kxg8 (a capture, so first), then the quiet
# pawn moves in UCI order, g7-g5, g7-g6, h7-h5, h7-h6; all five are kept.
FIG1_ALLREPLIES_BRANCHES = [
    (1, "h6f7", "alternative", 1),
    (5, "f8f7", "reply", 2),
    (5, "h8g8", "reply", 2),
    (3, "h6g8", "alternative", 3),
    (8, "h8g8", "reply", 4),
    (8, "g7g5", "reply", 4),
    (8, "g7g6", "reply", 4),
    (8, "h7h5", "reply", 4),
    (8, "h7h6", "reply", 4),
]


def test_fig1_allreplies_branches_match_the_hand_derivation():
    """The all-replies policy keeps Forcing's alternatives and shows every reply when there are few."""
    from tactigraph.graphs import graph_positions

    positions = graph_positions(FIG1, "g2", "allreplies")
    assert positions["num_main"] == 5
    assert _branches(positions) == FIG1_ALLREPLIES_BRANCHES
    graph = puzzle_to_graph(FIG1, "g2", branch_policy="allreplies")
    assert graph[POSITION].is_branch.tolist() == [False] * 5 + [True] * 9
    check_graph(graph, FIG1, branch_policy="allreplies")


def test_reply_moves_keeps_two_unless_told_and_few():
    """Three legal replies: two by default or with all_up_to=2; all three (in UCI order) with all_up_to >= 3."""
    import chess

    from tactigraph.graphs import reply_moves

    board = chess.Board("k7/8/8/8/8/8/8/K7 b - - 0 1")  # bare kings: Black's king on a8 has 3 moves
    assert len(reply_moves(board)) == 2
    assert len(reply_moves(board, all_up_to=6)) == 3
    assert [m.uci() for m in reply_moves(board, all_up_to=3)] == ["a8a7", "a8b7", "a8b8"]
    assert len(reply_moves(board, all_up_to=2)) == 2


def test_check_graph_catches_a_wrong_reply_count(monkeypatch):
    """Plant a bug: reply_moves ignores the all-replies rule, so builder and check_graph agree on every
    position, and only check 6b, which counts the legal moves itself, can notice (2 replies, 5 legal)."""
    import tactigraph.graphs as graphs

    original = graphs.reply_moves
    monkeypatch.setattr(graphs, "reply_moves", lambda board, all_up_to=0: original(board))
    graph = puzzle_to_graph(FIG1, "g2", branch_policy="allreplies")
    with pytest.raises(AssertionError, match="replies to position 8, expected 5"):
        check_graph(graph, FIG1, branch_policy="allreplies")
