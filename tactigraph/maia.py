"""Baseline B3: the Maia-2 + GRU network at the core of the 2025 contest winner.

Maia-2 (Tang et al., NeurIPS 2024) is a 23.3M-parameter model of human chess
moves. Björkqvist's winning entry in the FedCSIS 2025 puzzle-difficulty
challenge fine-tunes it and reads the positions of a puzzle with a
bidirectional GRU. We keep that core and leave out his engine features,
hand-crafted features and ensemble.

The network is run two ways on our splits:

* Fine-tuned from the pretrained Maia-2 weights (``run.py --model b3``): a
  strong pretrained reference, our implementation of the core of the 2025
  puzzle-rating contest winner's model. It starts from a model that has learned from a
  very large corpus of human games, so it is not a like-for-like comparison
  with the GNN.
* Trained from scratch (``run.py --model b3-scratch``): the non-graph control,
  with the same data as the GNN and no pretraining. Its inputs are the same
  line of moves, but not identical to G1's: it sees each position before its
  move (never the position after the last move) and no explicit capture,
  check or mate flags, as in the original architecture.

Typical use::

    from tactigraph.maia import MaiaGRU, MaiaPuzzles, maia_loader

    train_set = MaiaPuzzles(train)                       # rows from select_puzzles
    model = MaiaGRU(pretrained=True, target_mean=1548.0, target_sd=395.0)
    batch = next(iter(maia_loader(train_set, batch_size=128)))
    ratings, auxiliary_loss = model(batch)

How a puzzle is presented
-------------------------
Every position of the puzzle's line from which a move is played (s_-1 with
the setup move, then s_0, s_1, ... with the solution moves), in order, all of
them (``MAX_POSITIONS`` = ``None``; the longest line has 34 moves). Each position is shown to Maia-2 exactly as Maia-2
was trained: from the side to move, mirrored when Black is to move (the move
too), as an 18-plane board tensor (``maia2.utils.board_to_tensor``). Maia-2's
skill inputs are set to one constant level (``SKILL_ELO``), because the solver
is unknown.

For every position the GRU receives, concatenated (as in the paper):

1. Maia-2's 1024-dimensional position embedding (the output of ``last_ln``);
2. the cross-entropy of Maia-2's move head against the move actually played,
   and the binary cross-entropy of its auxiliary head against that move's
   side information (moving and captured piece, check, from- and
   to-squares, legal moves): how surprised a model of human play is by the
   move. Both are Maia-2's own training losses: the move cross-entropy is
   over all 1,880 moves (not only the legal ones), and the side-information
   cross-entropy is a mean over its 2,021 targets, 1,880 of which are the
   legal-move mask, which depends on the position rather than the move;
3. an embedding of the move played, from a 2-layer MLP.

The GRU (2 layers, bidirectional, hidden size 512) reads the positions in
order; its final states feed a linear head that predicts the standardized
rating, ``y_hat = mu + s_y * head(...)``, like the GNN. Training adds
``AUX_WEIGHT`` times the sum of those two cross-entropies (averaged over the
batch's positions) to the loss, i.e. a small multiple of Maia-2's own
training loss without its value term. This is the paper's auxiliary term,
which keeps Maia-2's move predictions from drifting while it is fine-tuned;
it also gives B3 extra supervision from the solution moves that the GNN does
not get. There is no inverse-rating-deviation weighting (both decided
2026-11-01).

The model trains through the shared loop in ``tactigraph.train`` (the model
returns ``(ratings, auxiliary_loss)``, which the loop understands) and writes
the same prediction CSV as every other model.

Notes on the ``maia2`` package (0.11.0, MIT license):

* It declares ``torch<2.9`` and Python ``<3.13``, so ``pyproject.toml`` adds it
  with ``override-dependencies = ["torch==2.11.0"]`` under ``[tool.uv]``; it
  runs correctly under our pins (checked 2026-10-12, identical predictions).
* ``maia2.model.from_pretrained`` downloads a 280 MB weights file from Google
  Drive (checked against its sha256) into ``cache/maia2/``.
* Maia-2 was not trained on the first 10 plies of a game, so its outputs on
  opening positions are unreliable.
"""

from importlib.resources import as_file, files
from pathlib import Path

import chess
import torch
import torch.nn.functional as F
from maia2.main import MAIA2Model
from maia2.model import from_pretrained
from maia2.utils import (
    board_to_tensor,
    create_elo_dict,
    get_all_possible_moves,
    get_side_info,
    map_to_category,
    mirror_move,
    parse_args,
)
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

# Positions per puzzle given to the GRU; None = the whole line, like G1 (a cap
# of 10 would cut 0.4% of puzzles short).
MAX_POSITIONS = None
# Maia-2's skill inputs (both players), one constant level: the solver is unknown.
SKILL_ELO = 1500
# Weight of the auxiliary cross-entropy term in the training loss.
AUX_WEIGHT = 0.1
MAIA_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "cache" / "maia2"

ALL_MOVES = get_all_possible_moves()
MOVE_INDEX = {move: i for i, move in enumerate(ALL_MOVES)}
ELO_DICT = create_elo_dict()
SKILL_CATEGORY = map_to_category(SKILL_ELO, ELO_DICT)
SIDE_INFO_DIM = 6 + 6 + 1 + 64 + 64 + len(ALL_MOVES)  # width of Maia-2's auxiliary target


def maia_line(fen: str, moves: str) -> list:
    """The positions of a puzzle as Maia-2 sees them, each with the move played.

    Args:
        fen: The puzzle's FEN (before the setup move).
        moves: The puzzle's moves in UCI, space-separated (setup move first).

    Returns:
        One pair ``(fen, move)`` per move of the line (at most
        ``MAX_POSITIONS`` if that is set), in order: the position
        from the side to move (mirrored when Black is to move, as Maia-2 does)
        and the move played from it in the same orientation.

    Raises:
        ValueError: If a move is illegal.
    """
    board = chess.Board(fen)
    line = []
    for uci in moves.split()[:MAX_POSITIONS]:  # [:None] keeps the whole line
        move = chess.Move.from_uci(uci)
        if not board.is_legal(move):
            raise ValueError(f"illegal move {uci} in {board.fen()}")
        if board.turn == chess.WHITE:
            line.append((board.fen(), uci))
        else:  # Maia-2 always sees the side to move as White
            line.append((board.mirror().fen(), mirror_move(uci)))
        board.push(move)
    return line


def encode_position(fen: str, move: str) -> tuple:
    """Maia-2's inputs and targets for one position (already from the side to move).

    Args:
        fen: The position, side to move = White (see ``maia_line``).
        move: The move played, in UCI, same orientation.

    Returns:
        ``(board, move_index, side_info)``: float tensor [18, 8, 8] from
        ``board_to_tensor``; the move's index in Maia-2's move list; and the
        float tensor [SIDE_INFO_DIM] of ``maia2.utils.get_side_info``.
    """
    board = chess.Board(fen)
    # maia2's get_side_info treats any "e1g1"/"e1c1" move as castling, so a
    # rook or queen making that move gets the castling rook's squares too
    # (0.09% of positions). Maia-2 was trained with the same targets, so B3
    # keeps them.
    _, side_info = get_side_info(board, move, MOVE_INDEX)
    return board_to_tensor(board), MOVE_INDEX[move], side_info


class MaiaPuzzles(torch.utils.data.Dataset):
    """Puzzles prepared for B3: each item is one puzzle's encoded positions.

    The lines (``maia_line``) are computed once here; the tensors are built
    when an item is read (in DataLoader workers), which keeps memory small.

    Args:
        rows: Puzzle table (e.g. from ``select_puzzles``) with columns
            ``PuzzleId``, ``FEN``, ``Moves`` and ``Rating``.
    """

    def __init__(self, rows):
        """Compute every puzzle's line and keep the ratings and IDs."""
        self.lines = [maia_line(fen, moves) for fen, moves in zip(rows["FEN"], rows["Moves"])]
        self.ratings = torch.tensor(rows["Rating"].to_numpy(dtype=float), dtype=torch.float)
        self.puzzle_ids = rows["PuzzleId"].astype(str).tolist()

    def __len__(self) -> int:
        """Number of puzzles."""
        return len(self.lines)

    def __getitem__(self, idx: int) -> dict:
        """One puzzle: stacked position tensors, its rating and ID."""
        boards, move_indices, side_infos = zip(*(encode_position(fen, move) for fen, move in self.lines[idx]))
        return {
            "boards": torch.stack(boards),
            "move_index": torch.tensor(move_indices),
            "side_info": torch.stack(side_infos),
            "y": self.ratings[idx],
            "puzzle_id": self.puzzle_ids[idx],
        }


class MaiaBatch:
    """A batch of puzzles for ``MaiaGRU``: all positions stacked, plus where each belongs.

    Attributes:
        boards: Float tensor [P, 18, 8, 8], every position of every puzzle.
        move_index: Long tensor [P], the move played from each position.
        side_info: Float tensor [P, SIDE_INFO_DIM], Maia-2's auxiliary targets.
        lengths: Long tensor [B], positions per puzzle (positions of a puzzle
            are consecutive, in order).
        y: Float tensor [B], the ratings.
        puzzle_id: List of B puzzle IDs.
    """

    def __init__(self, items: list):
        """Collate a list of ``MaiaPuzzles`` items (used as the DataLoader's ``collate_fn``)."""
        self.boards = torch.cat([item["boards"] for item in items])
        self.move_index = torch.cat([item["move_index"] for item in items])
        self.side_info = torch.cat([item["side_info"] for item in items])
        self.lengths = torch.tensor([len(item["move_index"]) for item in items])
        self.y = torch.stack([item["y"] for item in items])
        self.puzzle_id = [item["puzzle_id"] for item in items]

    def to(self, device):
        """Move the tensors to a device (in place); returns the batch."""
        for name in ("boards", "move_index", "side_info", "y"):
            setattr(self, name, getattr(self, name).to(device, non_blocking=True))
        return self  # lengths stay on the CPU, as pack_padded_sequence wants


def maia_loader(dataset: MaiaPuzzles, batch_size: int, shuffle: bool = False, workers: int = 4):
    """A DataLoader that yields ``MaiaBatch`` objects.

    Args:
        dataset: A ``MaiaPuzzles`` dataset.
        batch_size: Puzzles per batch.
        shuffle: Shuffle every epoch (training).
        workers: Loader worker processes (board encoding is CPU work).

    Returns:
        A ``torch.utils.data.DataLoader``.
    """
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=MaiaBatch,
        num_workers=workers,
        persistent_workers=workers > 0,
    )


def maia_backbone(pretrained: bool) -> MAIA2Model:
    """Maia-2's network: the pretrained "rapid" weights, or the same architecture freshly initialized.

    Args:
        pretrained: Load the published weights (downloaded once into
            ``cache/maia2/``); ``False`` gives a randomly initialized model
            (the from-scratch control).

    Returns:
        A ``maia2.main.MAIA2Model`` on the CPU.
    """
    if pretrained:
        MAIA_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        return from_pretrained("rapid", device="cpu", save_root=str(MAIA_WEIGHTS_DIR))
    with as_file(files("maia2.configs").joinpath("maia2-training.yaml")) as config_path:
        config = parse_args(config_path)
    return MAIA2Model(len(ALL_MOVES), ELO_DICT, config)


class MaiaGRU(nn.Module):
    """B3: Maia-2 reads each position, a bidirectional GRU reads the sequence, a linear head rates the puzzle.

    ``unused_parameter_prefixes`` names Maia-2's value head, which B3 never
    uses (it gets no gradient), so ``tactigraph.model.count_parameters``
    leaves it out of the reported count.

    Args:
        pretrained: Start Maia-2 from its published weights (B3) or from
            scratch (B3-scratch).
        target_mean: Training mean of the ratings (mu).
        target_sd: Training standard deviation of the ratings (s_y).
        gru_hidden: GRU hidden size per direction.
        move_dim: Width of the move embedding.
        dropout: Dropout between the GRU layers and before the head.
        aux_weight: Weight of the auxiliary cross-entropy term.
    """

    unused_parameter_prefixes = ("maia.fc_3",)  # Maia-2's value head (fc_3 and fc_3_1)

    def __init__(
        self,
        pretrained: bool,
        target_mean: float = 0.0,
        target_sd: float = 1.0,
        gru_hidden: int = 512,
        move_dim: int = 128,
        dropout: float = 0.1,
        aux_weight: float = AUX_WEIGHT,
    ):
        """Build the backbone, move MLP, GRU and head, and hook the backbone's embedding."""
        super().__init__()
        self.maia = maia_backbone(pretrained)
        self.aux_weight = aux_weight
        self.register_buffer("target_mean", torch.tensor(float(target_mean)))
        self.register_buffer("target_sd", torch.tensor(float(target_sd)))
        self.register_buffer("skill", torch.tensor(SKILL_CATEGORY))
        # A 2-layer MLP on the move played; its first layer acts on a one-hot,
        # i.e. it is an embedding table.
        self.move_mlp = nn.Sequential(nn.Embedding(len(ALL_MOVES), move_dim), nn.ReLU(), nn.Linear(move_dim, move_dim))
        embedding_dim = self.maia.last_ln.normalized_shape[0]  # 1024
        self.gru = nn.GRU(
            embedding_dim + 2 + move_dim,
            gru_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * gru_hidden, 1)
        # Maia-2's position embedding is the output of its last LayerNorm; a
        # forward hook captures it during the normal forward pass.
        self._embedding = None
        self.maia.last_ln.register_forward_hook(self._keep_embedding)

    def _keep_embedding(self, module, inputs, output) -> None:
        """Forward hook: remember the output of Maia-2's ``last_ln``."""
        self._embedding = output

    def forward(self, batch: MaiaBatch) -> tuple:
        """Predict the ratings of a batch of puzzles.

        Args:
            batch: A ``MaiaBatch`` on the model's device.

        Returns:
            ``(ratings, auxiliary_loss)``: float tensor [B] of predicted
            ratings, and the weighted auxiliary cross-entropy (a scalar) that
            the training loop adds to the loss.
        """
        skill = self.skill.expand(batch.boards.size(0))
        move_logits, side_logits, _ = self.maia(batch.boards, skill, skill)
        move_surprise = F.cross_entropy(move_logits, batch.move_index, reduction="none")
        side_surprise = F.binary_cross_entropy_with_logits(side_logits, batch.side_info, reduction="none").mean(1)
        features = torch.cat(
            [
                self._embedding,
                move_surprise.unsqueeze(1),
                side_surprise.unsqueeze(1),
                self.move_mlp(batch.move_index),
            ],
            dim=1,
        )
        # Positions of a puzzle are consecutive: regroup them into a padded
        # [B, L, F] tensor, then let the GRU skip the padding.
        sequences = pad_sequence(torch.split(features, batch.lengths.tolist()), batch_first=True)
        packed = pack_padded_sequence(sequences, batch.lengths, batch_first=True, enforce_sorted=False)
        _, final = self.gru(packed)  # [layers * 2, B, hidden]
        summary = torch.cat([final[-2], final[-1]], dim=1)  # last layer, both directions
        ratings = self.target_mean + self.target_sd * self.head(self.dropout(summary)).squeeze(1)
        auxiliary = self.aux_weight * (move_surprise.mean() + side_surprise.mean())
        return ratings, auxiliary
