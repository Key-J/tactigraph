"""Tests for ``tactigraph.hybrid``: Maia-2 embeddings on the graph's position nodes.

The alignment between embeddings and position nodes is what can silently go
wrong, so these tests check it from several sides: the boards against
positions derived by hand for Fig. 1, the boards against the graph's own piece
nodes, the per-item checks of ``WithPositionEmbeddings``, batching, and (with
the pretrained weights) equality with the embeddings B3 computes for the same
positions. Run with ``uv run pytest``.
"""

import multiprocessing

import chess
import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader

from test_graphs import FIG1
from tactigraph.graphs import POSITION, decode_nodes, graph_positions, make_dummy_graph, puzzle_to_graph
from tactigraph.hybrid import (
    MAIA_EMBEDDING_DIM,
    WithPositionEmbeddings,
    _encode_puzzles,
    _in_order,
    embed_boards,
    maia_view,
    position_boards,
    position_embedding_path,
)
from tactigraph.maia import MAIA_WEIGHTS_DIR, MaiaGRU, MaiaPuzzles, maia_backbone, maia_loader
from tactigraph.model import TactiGraphGNN

torch.set_num_threads(4)
HAVE_WEIGHTS = (MAIA_WEIGHTS_DIR / "rapid_model.pt").exists()
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="pretrained Maia-2 weights not downloaded")

# Fig. 1 (White solves, so the solver view is the original board). Worked out by
# hand: Black is to move at s_-1 (...Kh8 to come), s_1 (after Qg8+) and s_3
# (after Nf7#), so those reach Maia-2 mirrored (ranks flipped, colors swapped);
# s_0 and s_2 have White to move and are shown as they are. Piece placements:
FIG1_MAIA_PLACEMENTS = [
    "6k1/6pp/8/8/8/4q2n/6PP/5RK1",  # s_-1 mirrored (original 5rk1/6pp/4Q2N/8/8/8/6PP/6K1, Black to move)
    "5r1k/6pp/4Q2N/8/8/8/6PP/6K1",  # s_0 as is (after ...Kh8)
    "6k1/6pp/8/8/8/7n/6PP/5RqK",  # s_1 mirrored (original 5rQk/6pp/7N/8/8/8/6PP/6K1)
    "6rk/6pp/7N/8/8/8/6PP/6K1",  # s_2 as is (after ...Rxg8)
    "6k1/6pp/8/8/8/8/5nPP/6RK",  # s_3 mirrored (original 6rk/5Npp/8/8/8/8/6PP/6K1)
]


def test_maia_view_puts_white_to_move():
    """A Black-to-move board is mirrored; a White-to-move board is returned unchanged."""
    white = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    black = chess.Board("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1")
    assert maia_view(white).fen() == white.fen()
    assert maia_view(black).turn == chess.WHITE
    assert maia_view(black).board_fen() == "4k3/4p3/8/8/8/8/8/4K3"


def test_en_passant_square_only_when_the_capture_is_legal():
    """As in FEN (and B3): after e2-e4 with no black pawn able to take, no en passant square;
    with a black pawn on d4 it stays, mirrored to e6 since Black is to move."""
    no_taker = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    no_taker.push_uci("e2e4")
    assert no_taker.ep_square == chess.E3  # python-chess sets it after every double push
    assert maia_view(no_taker).ep_square is None
    taker = chess.Board("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1")
    taker.push_uci("e2e4")
    assert maia_view(taker).ep_square == chess.E6


def test_fig1_boards_match_the_hand_derivation():
    """G1: five positions, oriented as worked out by hand; G2 adds its six branch positions, all White to move."""
    g1 = position_boards(FIG1, "g1")
    assert [board.board_fen() for board in g1] == FIG1_MAIA_PLACEMENTS
    g2 = position_boards(FIG1, "g2")
    assert len(g2) == 11 and [b.board_fen() for b in g2[:5]] == FIG1_MAIA_PLACEMENTS
    assert all(board.turn == chess.WHITE for board in g2)
    # Branches (see test_graphs.FIG1_FORCING_BRANCHES): after Nf7+ Black is to
    # move (mirrored), after its two replies White is (as is); likewise Nxg8.
    after_nf7 = chess.Board("5r1k/5Npp/4Q3/8/8/8/6PP/6K1")  # Fig. 1 s_0 with Nh6-f7+ played (queen still on e6)
    assert g2[5].board_fen() == after_nf7.mirror().board_fen()
    assert g2[6].board_fen() == "7k/5rpp/4Q3/8/8/8/6PP/6K1"  # ...Rxf7, White to move: as is


@pytest.mark.parametrize("variant", ["g0", "g1", "g2"])
def test_boards_agree_with_the_graph_piece_nodes(variant):
    """Un-mirroring each embedded board gives exactly the pieces the graph holds at that position node."""
    graph = puzzle_to_graph(FIG1, variant)
    boards = position_boards(FIG1, variant)
    solver_view = graph_positions(FIG1, variant)["boards"]
    assert len(boards) == graph[POSITION].num_nodes
    nodes = decode_nodes(graph)
    for index, (board, original) in enumerate(zip(boards, solver_view)):
        unmirrored = board.mirror() if original.turn == chess.BLACK else board
        pieces = {(square, piece.piece_type, piece.color == chess.WHITE) for square, piece in unmirrored.piece_map().items()}
        in_graph = {(square, piece_type, is_solver) for position, square, piece_type, is_solver in nodes if position == index}
        assert pieces == in_graph, index


def test_encoding_is_exact_and_ordered():
    """Workers return 0/1 planes as uint8, every position of every puzzle, in order."""
    rows = [FIG1, {**FIG1, "PuzzleId": "fig1b"}]
    boards, counts = _encode_puzzles((rows, "g2", "forcing"))
    assert counts == [11, 11] and boards.shape == (22, 18, 8, 8) and boards.dtype == np.uint8
    assert set(np.unique(boards)) <= {0, 1}
    assert np.array_equal(boards[:11], boards[11:])  # same puzzle twice -> same encoding


def _table(graphs: list, counts: list) -> dict:
    """A synthetic embedding table: puzzle i's positions hold the value i in every column."""
    offsets = torch.zeros(len(counts) + 1, dtype=torch.long)
    offsets[1:] = torch.tensor(counts).cumsum(0)
    embeddings = torch.cat([torch.full((c, MAIA_EMBEDDING_DIM), float(i)) for i, c in enumerate(counts)]).half()
    return {"embeddings": embeddings, "offsets": offsets, "puzzle_ids": [g.puzzle_id for g in graphs]}


def test_wrapper_attaches_each_puzzles_rows_and_batches_them_in_order():
    """Each graph gets its own rows; a batch stacks them in position-node order."""
    graphs = [make_dummy_graph("g2", seed=i) for i in range(5)]
    counts = [int(g[POSITION].num_nodes) for g in graphs]
    dataset = WithPositionEmbeddings(graphs, _table(graphs, counts))
    assert torch.equal(dataset[3][POSITION].maia[:, 0], torch.full((counts[3],), 3.0).half())
    batch = next(iter(DataLoader(dataset, batch_size=5)))
    expected = torch.cat([torch.full((c,), float(i)) for i, c in enumerate(counts)])
    assert torch.equal(batch[POSITION].maia[:, 0].float(), expected)
    assert torch.equal(batch[POSITION].batch, torch.repeat_interleave(torch.arange(5), torch.tensor(counts)))


def test_wrapper_refuses_misaligned_tables():
    """A wrong puzzle, a wrong position count or a wrong length raises instead of training on wrong inputs."""
    graphs = [make_dummy_graph("g2", seed=i) for i in range(3)]
    counts = [int(g[POSITION].num_nodes) for g in graphs]
    swapped = _table(graphs, counts)
    swapped["puzzle_ids"] = swapped["puzzle_ids"][::-1]
    with pytest.raises(RuntimeError, match="embeddings are for"):
        WithPositionEmbeddings(graphs, swapped)[0]
    short = _table(graphs, [counts[0] - 1] + counts[1:])
    with pytest.raises(RuntimeError, match="position nodes"):
        WithPositionEmbeddings(graphs, short)[0]
    with pytest.raises(ValueError):
        WithPositionEmbeddings(graphs[:2], _table(graphs, counts))


def test_cache_names_follow_the_graph_caches():
    """Variant, non-default branch policy, split and size are in the name; the folder holds the versions."""
    path = position_embedding_path("train", 100_000, "g2", "random", cache_dir="x")
    assert path.name == "g2_random_train_100000.pt" and path.parent.name.endswith("_maia1_elo1500")
    assert position_embedding_path("val", 30_000, "g2", cache_dir="x").name == "g2_val_30000.pt"


def _with_random_maia(graphs: list) -> list:
    """Give every graph's position nodes random float16 Maia-2 embeddings (seeded by its index); return the graphs."""
    for i, graph in enumerate(graphs):
        generator = torch.Generator().manual_seed(i)
        graph[POSITION].maia = torch.randn(graph[POSITION].num_nodes, MAIA_EMBEDDING_DIM, generator=generator).half()
    return graphs


def test_hybrid_and_maia_only_models_train_and_use_the_embeddings():
    """Both modes give one rating per graph and gradients; the embeddings change their output; the
    maia-only model has no message passing; the default model ignores the embeddings."""
    batch = next(iter(DataLoader(_with_random_maia([make_dummy_graph("g2", seed=i) for i in range(4)]), batch_size=4)))
    for mode in ("hybrid", "maia"):
        torch.manual_seed(0)
        model = TactiGraphGNN(hidden=32, num_layers=2, heads=4, dropout=0.0, position_input=mode).eval()
        out = model(batch)
        assert out.shape == (4,) and torch.isfinite(out).all(), mode
        out.sum().backward()
        assert model.position_proj[0].weight.grad is not None, mode
        changed = batch.clone()
        changed[POSITION].maia = changed[POSITION].maia + 1.0
        assert not torch.allclose(model(changed), out.detach()), mode
    maia_only = TactiGraphGNN(hidden=32, num_layers=2, heads=4, position_input="maia")
    assert maia_only.encoder is None and len(maia_only.layers) == 0 and maia_only.piece_pool is None
    plain = TactiGraphGNN(hidden=32, num_layers=2, heads=4, dropout=0.0).eval()
    without = next(iter(DataLoader([make_dummy_graph("g2", seed=i) for i in range(4)], batch_size=4)))
    assert torch.allclose(plain(batch), plain(without))
    with pytest.raises(ValueError):
        TactiGraphGNN(position_input="maia_only")


@needs_weights
def test_main_line_embeddings_equal_b3s_for_the_same_positions():
    """Orientation check: for the positions B3 reads (each position before its move), our frozen
    embeddings equal the output of B3's pretrained backbone's last LayerNorm."""
    torch.manual_seed(0)
    b3 = MaiaGRU(pretrained=True).eval()
    batch = next(iter(maia_loader(MaiaPuzzles(pd.DataFrame([FIG1])), batch_size=1, workers=0)))
    with torch.no_grad():
        b3(batch)
    theirs = b3._embedding  # [4, 1024]: s_-1, s_0, s_1, s_2
    boards, _ = _encode_puzzles(([FIG1], "g1", "forcing"))
    ours = embed_boards(maia_backbone(pretrained=True).eval(), boards, device="cpu")  # [5, 1024]: s_-1 ... s_3
    assert ours.shape == (5, MAIA_EMBEDDING_DIM)
    assert torch.allclose(ours[:4].float(), theirs, atol=2e-2, rtol=1e-2)
    assert (ours[:4].float() - theirs).abs().max() < 2e-2


@needs_weights
def test_fig1_move_probabilities_match_the_2026_10_12_check():
    """Move edges of Fig. 1's G2 graph, in order: setup ...Kh8, Qg8+, ...Rxg8, Nf7#, then the alternative
    Nf7+ (branch). Checked on 2026-10-12 with maia2 itself: Qg8+ 45% at 1100 and 84% at 1900; the tempting
    Nf7+ 32% and 11%."""
    from tactigraph.hybrid import _encode_moves, move_log_probabilities

    boards, move_index, legal, counts = _encode_moves(([FIG1], "g2", "forcing"))
    assert counts == [10]  # 11 positions, one move into each but s_-1
    probs = move_log_probabilities(maia_backbone(pretrained=True).eval(), boards, move_index, legal, "cpu",
                                   levels=(1100, 1900)).exp()
    assert probs[1].tolist() == pytest.approx([0.45, 0.84], abs=0.01)  # Qg8+ from s_0
    assert probs[4].tolist() == pytest.approx([0.32, 0.11], abs=0.01)  # Nf7+, the first branch


@needs_weights
def test_move_probabilities_equal_maia2s_own_inference():
    """Every move of Fig. 1's G2 graph, the opponent's (Black to move) included: our masked log-softmax
    equals maia2.inference.inference_each on the same position, at three levels."""
    from maia2.inference import inference_each, prepare

    from tactigraph.hybrid import _encode_moves, move_log_probabilities

    backbone = maia_backbone(pretrained=True).eval()
    boards, move_index, legal, _ = _encode_moves(([FIG1], "g2", "forcing"))
    ours = move_log_probabilities(backbone, boards, move_index, legal, "cpu", levels=(1100, 1500, 1900)).exp()
    positions = graph_positions(FIG1, "g2")
    prepared = prepare()
    for edge, child in enumerate(range(1, len(positions["boards"]))):
        board = positions["boards"][positions["parents"][child]]
        move = positions["moves"][child].uci()
        for column, elo in enumerate((1100, 1500, 1900)):
            theirs, _ = inference_each(backbone, prepared, board.fen(), elo, elo)  # mirrors Black itself
            assert ours[edge, column].item() == pytest.approx(theirs[move], abs=1e-4), (child, elo)


# ---------------------------------------------------------------------------
# Move probabilities on the move edges (WithMoveProbabilities, --move-maia)
# ---------------------------------------------------------------------------


def _move_table(graphs: list, levels: int = 3) -> dict:
    """A synthetic move table: graph i's move edge j holds (i, j, -1)."""
    counts = [int(g["piece", "move", "piece"].edge_index.size(1)) for g in graphs]
    offsets = torch.zeros(len(counts) + 1, dtype=torch.long)
    offsets[1:] = torch.tensor(counts).cumsum(0)
    rows = [torch.tensor([[float(i), float(j), -1.0][:levels] for j in range(c)]).reshape(c, levels) for i, c in enumerate(counts)]
    return {"log_probs": torch.cat(rows), "offsets": offsets, "puzzle_ids": [g.puzzle_id for g in graphs]}


@needs_weights
def test_fig1_move_edges_carry_their_own_moves_probabilities():
    """Identify edges by their decoded squares and positions: Qg8+ (e6 -> g8 from s_0) carries 45%/84% at
    1100/1900, the alternative Nf7+ (h6 -> f7 from s_0) 32%/11% (the 2026-10-12 check); reverses match."""
    from tactigraph.hybrid import MOVE_EDGE, REV_MOVE_EDGE, WithMoveProbabilities, build_move_probabilities

    graph = puzzle_to_graph(FIG1, "g2")
    table = build_move_probabilities(pd.DataFrame([FIG1]), "g2", processes=1, device="cpu")
    data = WithMoveProbabilities([graph], table)[0]
    nodes = decode_nodes(data)
    source, target = data[MOVE_EDGE].edge_index
    probs = data[MOVE_EDGE].maia.exp()
    found = {}
    for k in range(source.numel()):
        (pos_s, sq_s, _, _), (_, sq_t, _, _) = nodes[int(source[k])], nodes[int(target[k])]
        found[(pos_s, chess.square_name(sq_s), chess.square_name(sq_t))] = probs[k]
    assert found[(1, "e6", "g8")][[0, 2]].tolist() == pytest.approx([0.45, 0.84], abs=0.01)  # Qg8+
    assert found[(1, "h6", "f7")][[0, 2]].tolist() == pytest.approx([0.32, 0.11], abs=0.01)  # Nf7+ (branch)
    assert torch.equal(data[REV_MOVE_EDGE].edge_index, data[MOVE_EDGE].edge_index.flip(0))
    assert torch.equal(data[REV_MOVE_EDGE].maia, data[MOVE_EDGE].maia)


def test_move_probabilities_batch_with_their_edges():
    """In a batch, every move edge's row belongs to its own graph and its own edge, in order."""
    from tactigraph.hybrid import MOVE_EDGE, WithMoveProbabilities

    graphs = [make_dummy_graph("g2", seed=i) for i in range(5)]
    dataset = WithMoveProbabilities(graphs, _move_table(graphs))
    batch = next(iter(DataLoader(dataset, batch_size=5)))
    counts = [int(g[MOVE_EDGE].edge_index.size(1)) for g in graphs]
    expected_graph = torch.repeat_interleave(torch.arange(5), torch.tensor(counts)).float()
    expected_edge = torch.cat([torch.arange(c) for c in counts]).float()
    assert torch.equal(batch[MOVE_EDGE].maia[:, 0], expected_graph)
    assert torch.equal(batch[MOVE_EDGE].maia[:, 1], expected_edge)
    assert batch[MOVE_EDGE].maia.size(0) == batch[MOVE_EDGE].edge_index.size(1)


def test_move_wrapper_refuses_misaligned_tables():
    """A wrong puzzle, a wrong move count or a wrong length raises."""
    from tactigraph.hybrid import WithMoveProbabilities

    graphs = [make_dummy_graph("g2", seed=i) for i in range(3)]
    swapped = _move_table(graphs)
    swapped["puzzle_ids"] = swapped["puzzle_ids"][::-1]
    with pytest.raises(RuntimeError, match="move probabilities are for"):
        WithMoveProbabilities(graphs, swapped)[0]
    short = _move_table(graphs)
    short["offsets"] = short["offsets"].clone()
    short["offsets"][1] -= 1
    with pytest.raises(RuntimeError, match="move edges"):
        WithMoveProbabilities(graphs, short)[0]
    with pytest.raises(ValueError):
        WithMoveProbabilities(graphs[:2], _move_table(graphs))


def test_move_probability_model_uses_them_and_leaves_the_default_alone():
    """With move_maia_levels=3 the move convolutions read 12 edge columns and the probabilities change the
    output; the default model is unchanged; combinations without per-relation message passing are refused."""
    from tactigraph.hybrid import WithMoveProbabilities
    from tactigraph.model import MOVE_RELATIONS, count_parameters

    graphs = [make_dummy_graph("g2", seed=i) for i in range(4)]
    batch = next(iter(DataLoader(WithMoveProbabilities(graphs, _move_table(graphs)), batch_size=4)))
    torch.manual_seed(0)
    model = TactiGraphGNN(hidden=32, num_layers=2, heads=4, dropout=0.0, move_maia_levels=3,
                          move_maia_stats=(torch.zeros(3), torch.ones(3))).eval()
    conv = model.layers[0].conv.convs
    for edge_type in MOVE_RELATIONS:
        assert conv[edge_type].lin_edge.weight.shape[1] == 9 + 3  # 9 move features + 3 probabilities
    out = model(batch)
    assert out.shape == (4,) and torch.isfinite(out).all()
    out.sum().backward()
    changed = batch.clone()
    for edge_type in MOVE_RELATIONS:
        changed[edge_type].maia = changed[edge_type].maia + 3.0
    assert not torch.allclose(model(changed), out.detach())
    assert count_parameters(TactiGraphGNN(hidden=128, num_layers=4, heads=4)) == 2_201_601
    assert "move_maia_mean" not in TactiGraphGNN(hidden=16, num_layers=1, heads=2).state_dict()
    for bad in ({"position_input": "maia"}, {"conv": "homogeneous"}):
        with pytest.raises(ValueError):
            TactiGraphGNN(hidden=16, num_layers=1, heads=2, move_maia_levels=3, **bad)


class _CountingPool:
    """A stand-in for a worker pool that runs jobs at once and counts how many are submitted but not yet taken."""

    def __init__(self):
        """Start with no jobs in flight."""
        self.in_flight, self.most_in_flight = 0, 0

    def apply_async(self, function, args):
        """Run the job now and count it in flight until its result is taken."""
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        pool, value = self, function(*args)

        class Result:
            """The job's result, taken with ``get`` like a ``multiprocessing`` ``AsyncResult``."""

            def get(self):
                """Return the job's value and count it as taken."""
                pool.in_flight -= 1
                return value

        return Result()


def test_in_order_keeps_the_order_and_bounds_the_jobs_in_flight():
    """_in_order yields every result in job order and never has more than `ahead` jobs submitted and untaken."""
    pool = _CountingPool()
    assert list(_in_order(pool, lambda x: x * x, list(range(10)), ahead=3)) == [x * x for x in range(10)]
    assert pool.most_in_flight == 3 and pool.in_flight == 0
    pool = _CountingPool()
    assert list(_in_order(pool, abs, [-2, 1], ahead=0)) == [2, 1]  # ahead below 1 means one at a time
    assert pool.most_in_flight == 1
    with multiprocessing.get_context("fork").Pool(2) as real_pool:  # a real pool, results in job order
        assert list(_in_order(real_pool, abs, [-5, 4, -3, 2, -1], ahead=2)) == [5, 4, 3, 2, 1]

