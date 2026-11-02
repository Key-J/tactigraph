"""Tests for baseline B3 (``tactigraph.maia``): Maia-2's inputs must be exactly Maia-2's own.

B3 is only a fair baseline if Maia-2 sees each position the way it was
trained to: from the side to move, mirrored when Black is to move. These
tests compare our encoding with the ``maia2`` package's own preprocessing,
reproduce the move probabilities checked on 2026-10-12, and check that
batching does not change predictions. Tests that need the pretrained weights
(``cache/maia2/rapid_model.pt``) are skipped when they are absent. Run with
``uv run pytest``.
"""

import chess
import pytest
import torch
from maia2.inference import inference_each, prepare, preprocessing
from maia2.utils import map_to_category

from test_graphs import FIG1, mirror_row
from tactigraph.maia import (
    ELO_DICT,
    MAIA_WEIGHTS_DIR,
    MOVE_INDEX,
    SIDE_INFO_DIM,
    MaiaBatch,
    MaiaGRU,
    MaiaPuzzles,
    encode_position,
    maia_line,
)

torch.set_num_threads(4)  # keep CPU tests light

HAVE_WEIGHTS = (MAIA_WEIGHTS_DIR / "rapid_model.pt").exists()
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="pretrained Maia-2 weights not downloaded")


def _real_line(fen: str, moves: str) -> list:
    """The real-orientation (FEN, move) pairs of a puzzle's line."""
    board, line = chess.Board(fen), []
    for uci in moves.split():
        line.append((board.fen(), uci))
        board.push_uci(uci)
    return line


def test_line_mirrors_exactly_the_black_to_move_positions():
    """Fig. 1: s_-1 (Black to move) is mirrored with its move; s_0 (White to move) is not."""
    line = maia_line(FIG1["FEN"], FIG1["Moves"])
    assert len(line) == 4
    first_fen, first_move = line[0]
    assert chess.Board(first_fen).turn == chess.WHITE  # always from the side to move
    assert first_move == "g1h1"  # ...Kg8-h8, mirrored
    assert chess.Board(first_fen) == chess.Board(FIG1["FEN"]).mirror()
    assert line[1][1] == "e6g8"  # Qg8+, White to move, not mirrored
    for fen, move in line:
        assert chess.Move.from_uci(move) in chess.Board(fen).legal_moves


@pytest.mark.parametrize("row", [FIG1, mirror_row(FIG1)], ids=["white-solves", "black-solves"])
def test_encoding_equals_maia2_preprocessing(row):
    """Board tensors and legal-move masks equal maia2.inference.preprocessing on the real FENs."""
    all_moves_dict, elo_dict, _ = prepare()
    for (real_fen, _), (fen, move) in zip(_real_line(row["FEN"], row["Moves"]), maia_line(row["FEN"], row["Moves"])):
        board, move_index, side_info = encode_position(fen, move)
        their_board, _, _, their_legal = preprocessing(real_fen, 1500, 1500, elo_dict, all_moves_dict)
        assert torch.equal(board, their_board)
        assert torch.equal(side_info[-len(MOVE_INDEX):], their_legal)  # side info ends with the legal moves
        assert side_info.shape == (SIDE_INFO_DIM,)
        assert their_legal[move_index] == 1  # the move played is legal in Maia-2's own encoding


def test_mirrored_twin_gets_identical_inputs():
    """A puzzle and its color-mirrored twin give Maia-2 identical tensors (move counters aside)."""
    twin = mirror_row(FIG1)
    ours, theirs = maia_line(FIG1["FEN"], FIG1["Moves"]), maia_line(twin["FEN"], twin["Moves"])
    assert len(ours) == len(theirs)
    for (fen, move), (twin_fen, twin_move) in zip(ours, theirs):
        board, move_index, side_info = encode_position(fen, move)
        twin_board, twin_index, twin_side_info = encode_position(twin_fen, twin_move)
        assert torch.equal(board, twin_board) and move_index == twin_index
        assert torch.equal(side_info, twin_side_info)


@needs_weights
def test_move_probabilities_match_maia2_and_the_2026_10_12_check():
    """At Fig. 1's s_0, our forward pass gives maia2's own probabilities: Qg8+ 45% at 1100, 84% at 1900."""
    prepared = prepare()
    model = MaiaGRU(pretrained=True)
    model.eval()
    fen, move = maia_line(FIG1["FEN"], FIG1["Moves"])[1]
    board, _, side_info = encode_position(fen, move)
    legal = side_info[-len(MOVE_INDEX):].bool()
    for elo, expected in ((1100, 0.45), (1900, 0.84)):
        their_probs, _ = inference_each(model.maia, prepared, fen, elo, elo)
        category = torch.tensor([map_to_category(elo, ELO_DICT)])
        with torch.no_grad():
            logits, _, _ = model.maia(board.unsqueeze(0), category, category)
        ours = logits[0].masked_fill(~legal, float("-inf")).softmax(-1)[MOVE_INDEX["e6g8"]].item()
        assert their_probs["e6g8"] == pytest.approx(ours, abs=1e-4)
        assert ours == pytest.approx(expected, abs=0.01)


def test_batching_does_not_change_predictions():
    """In eval mode, a puzzle's rating is the same alone or in a batch with others of other lengths."""
    import pandas as pd

    rows = pd.DataFrame(
        [
            {**FIG1, "PuzzleId": "fig1"},
            {"PuzzleId": "promo", "FEN": "4k3/1P6/8/8/8/8/8/4K3 b - - 0 1", "Moves": "e8d7 b7b8q", "Rating": 900},
        ]
    )
    dataset = MaiaPuzzles(rows)
    torch.manual_seed(0)
    model = MaiaGRU(pretrained=False, target_mean=1500, target_sd=400)
    model.eval()
    with torch.no_grad():
        together, auxiliary = model(MaiaBatch([dataset[0], dataset[1]]))
        alone = torch.cat([model(MaiaBatch([dataset[i]]))[0] for i in range(2)])
    assert torch.allclose(together, alone, atol=1e-3)
    assert torch.isfinite(auxiliary)


def test_forward_and_backward_from_scratch():
    """The from-scratch model trains: finite outputs and gradients everywhere that is used."""
    import pandas as pd

    rows = pd.DataFrame([{**FIG1, "PuzzleId": "fig1"}])
    batch = MaiaBatch([MaiaPuzzles(rows)[0]])
    torch.manual_seed(0)
    model = MaiaGRU(pretrained=False, target_mean=1500, target_sd=400)
    ratings, auxiliary = model(batch)
    (ratings.sum() + auxiliary).backward()
    assert ratings.shape == (1,) and torch.isfinite(ratings).all()
    assert model.head.weight.grad is not None and model.maia.chess_cnn is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.maia.parameters())
