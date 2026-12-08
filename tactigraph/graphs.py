"""Puzzle -> PyG ``HeteroData`` graph construction.

Each puzzle becomes ONE heterogeneous graph holding every position it involves
(a "graph of graphs"): the setup transition s_-1 -> s_0, the solution line up
to s_T, and optionally branches at the solver's decisions.

Typical use::

    from tactigraph.data import load_puzzles, select_puzzles
    from tactigraph.graphs import check_graph, describe_graph, puzzle_to_graph

    puzzles = load_puzzles()
    row = select_puzzles(puzzles, "train", n=1).iloc[0]
    graph = puzzle_to_graph(row, "g1")
    print(graph)                  # node and edge counts per type
    print(describe_graph(graph))  # every edge in words, e.g. "s0  Qe6 -defends-> Nh6"
    check_graph(graph, row)       # raises if the graph disagrees with the board

Branches (G2)
-------------
G2 adds tempting wrong moves. At every solver decision of the main line (s_0,
s_2, ...), up to ``MAX_ALTERNATIVES`` alternatives are chosen, and each gets
a branch position (the decision plus the alternative, one time step later)
followed by up to ``MAX_REPLIES`` positions after the opponent's replies:

* **Forcing** (``branch_policy="forcing"``, the default): at most
  ``MAX_ALTERNATIVES`` in total, checks first (a check that also captures
  counts once, as a check), then captures; within each group the higher
  captured value first (the captured piece's value; en passant = 1), then
  UCI order, i.e. the alphabetical order of the moves' UCI strings in solver
  view. Quiet moves (promotions included, unless they check or capture) are
  never chosen, so a decision can get fewer (or no) alternatives; about 20%
  of decisions get none under either policy.
* **Random** (``"random"``): as many alternatives per decision as Forcing
  picks there (so Random branches only where Forcing does), drawn at random
  but reproducibly (seeded by a hash of puzzle ID and decision).
* **All replies** (``"allreplies"``, an exploration of 2026-11-05): Forcing's
  alternatives, but when the opponent has at most ``ALL_REPLIES_UP_TO`` legal
  replies to an alternative, every one of them is kept, so a position where
  every move loses (zugzwang) shows that it does; otherwise the usual
  ``MAX_REPLIES``.
* All exclude the solution and every move that mates (a mate would be
  accepted as correct). Replies: checks, then captures, then the other
  moves, each group in the same order as above.

Branch positions carry ``is_branch`` (node feature and position attribute),
their own rule edges, a ``move`` edge of type ``alternative`` or ``reply``
from the position they branch from, and ``identity`` edges from the piece's
copy there and from its s_0 copy (deduplicated), so any two copies of a piece
stay within two hops. They are appended after the main line: a G2 graph's
main-line nodes and edges are exactly the G1 graph. The model is not told
the order in which alternatives were chosen ("hidden ranks").

Solver view
-----------
The solver is the side to move after the setup move. When Black solves, every
board and move is mirrored first (colors swapped, ranks flipped, as python-chess's
``Board.mirror()`` does), so the solver always plays the White pieces up the
board. A puzzle and its color-mirrored twin therefore get identical graphs.
The node feature ``side`` is 1 for the solver's pieces, 0 for the opponent's.

Schema (the contract between ``graphs.py`` and ``model.py``)
-----------------------------------------------------------
Node types
    ``"piece"``     one node per piece *copy* (the same physical piece appears
                    once in every position it is on the board). Features
                    ``x`` of width ``NODE_DIM``, laid out as ``NODE_FEATURES``.
                    Nodes are ordered by position, then by square (a1 ... h8).
    ``"position"``  one node per board position (s_-1, s_0, ..., s_T in
                    order). No ``x``; carries ``is_branch`` (bool) so the
                    readout can pool main-line and branch positions with
                    separate weights.

Message-passing relations (all ``piece -> piece``), listed in ``EDGE_TYPES``
    Rule edges, inside one position; ``edge_attr`` = (delta file, delta rank),
    target minus source:

    ``attacks``  a piece -> an enemy piece on a square it attacks. Attack sets
                 are python-chess's: they ignore pins, and pawns attack
                 diagonally only. An attack on the king is a check.
    ``defends``  a piece -> a friendly piece on a square it attacks, never
                 into a king.
    ``xray``     a bishop, rook or queen -> the second piece on one of its
                 lines, at any distance behind the first. Both pieces may be of
                 either color, and the first may be a king; the only exclusion
                 is the target being the slider's own king. This is the
                 geometry of pins, skewers and discovered attacks.

    Temporal edges, across positions, always pointing forward in time:

    ``identity`` a piece copy -> the same piece's copy in the next position,
                 and the s_0 copy -> every later copy (deduplicated), so any
                 two copies of one piece are at most two hops apart.
                 ``edge_attr`` = time gap. A promoted pawn keeps its
                 identity; castling moves the rook along its identity edge.
    ``move``     the moving piece's copy before a move -> its copy after; one
                 edge per move (for castling, the king's). ``edge_attr`` laid
                 out as ``EDGE_FEATURES["move"]``: move type one-hot
                 (``solution`` = the solver's move on the main line,
                 ``opponent`` = the setup move or the opponent's move on the
                 main line; in G2 branches, ``alternative`` = a wrong solver
                 move and ``reply`` = the opponent's answer to it), capture,
                 captured value, check, mate, and the
                 material balance (solver minus opponent) after the move.

    Plus one ``rev_<name>`` relation for each, which gets its own weights in
    the model. Reverse edges are the forward edges flipped; offset attributes
    (delta file, delta rank, time gap) are negated so they still mean target
    minus source, and move attributes are copied unchanged.

Readout relation (NOT message passing), ``MEMBERSHIP_EDGE``
    ``("piece", "in", "position")`` links each piece copy to its position.

Graph-level attributes
    ``y``          the puzzle's Glicko-2 rating, float tensor of shape [1].
    ``puzzle_id``  the Lichess puzzle id (str).

Every graph contains all node and edge types, even when a relation has no
edges (``edge_index`` of shape [2, 0]), so graphs always collate into batches.

Node features (``NODE_FEATURES``)
    piece type (one-hot), side (1 = solver), file and rank (one-hot, solver
    view), conventional value (pawn 1 ... queen 9, king 0), in- and
    out-degree under each rule relation, mobility (below), time step of the
    position (-1 for s_-1, 0 for s_0, ...), and the branch flag.

    Mobility, from ``piece_mobility``: the piece's legal moves, its "safe"
    legal moves (after the move, the destination is not attacked by the other
    side) and its checking moves (moves that create a new check). Pieces of
    the side not to move are counted as if it were their turn. These counts let the model see trapped pieces,
    flight squares and checks that the attack edges alone do not show.
    ``puzzle_to_graph(..., mobility=False)`` fills these columns with zeros
    (same width). (``run.py --ablation nomob`` no longer uses this switch: it
    hides the columns inside the model, with ``TactiGraphGNN``'s
    ``masked_features``, and keeps the standard graphs.)

Read sizes from the constants below instead of hard-coding them; the model
follows them automatically. ``BUILDER_VERSION`` changes whenever the content of
the graphs changes, and is part of the cache folder name.

Many graphs at once, and caching
--------------------------------
``build_graphs`` builds a sample's graphs with several processes, and
``load_or_build_graphs`` caches them as one collated file under
``cache/graphs/`` (a ``PuzzleGraphs`` dataset, which PyG's ``DataLoader``
batches directly)::

    graphs = load_or_build_graphs(train, "train", "g1", processes=12)
    loader = DataLoader(graphs, batch_size=128, shuffle=True)

``run_pilot`` measures sizes, build speed, memory and hop distances
(``run.py --pilot``). G2 graphs are about 3.5 times larger than G1's, so new
caches with more than ``CACHE_PART_SIZE`` graphs are built and saved in parts
(``PuzzleGraphParts``), in compact storage (``compact_graph``: exact float16
features, int32 indices; ``PuzzleGraphs.get`` converts back). The G0/G1
caches built before this are single files, which still load as before.

Caches larger than memory
-------------------------
A cache can be memory-mapped instead of read into memory
(``load_or_build_graphs(..., mmap=True)``, ``run.py --mmap-graphs``): its
tensors stay in the cache files, the operating system reads the pages a batch
needs and keeps recently used ones in its file cache, and the ``DataLoader``
workers share that cache. Batches hold exactly the same values, so training
gives the same results; only the place the bytes come from changes.

This version works where ``DataLoader`` workers are forked, i.e. Linux
(the default start method there up to Python 3.13). A mapped dataset refuses
to be pickled, because spawned workers (the default on macOS and Windows)
receive the dataset pickled, and pickling would copy every mapped tensor into
memory. Keep a mapped cache on a local disk; under WSL, on the Linux file
system rather than a Windows drive under ``/mnt/``, where mapped reads are slow.
"""

import copy
import hashlib
import json
import multiprocessing
import pickle
import random
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from torch_geometric.data import HeteroData, InMemoryDataset
from torch_geometric.data.separate import separate
from torch_geometric.utils import degree
from tqdm.auto import tqdm

from tactigraph.data import LABEL_REVISION, SPLIT_VERSION, mirror_uci

# Which positions a graph includes: G0 = setup transition only, G1 = G0 plus
# the solution line, G2 = G1 plus branches at the solver's decisions.
GRAPH_VARIANTS = ("g0", "g1", "g2")

# Version of the graph content; bump it whenever puzzle_to_graph changes what
# it produces, so cached graphs from older code are never reused.
BUILDER_VERSION = 2  # 2 (2026-11-01): checking moves count only newly created checks

# Built graphs are cached under <repo>/cache/graphs (gitignored).
CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "graphs"

PIECE = "piece"
POSITION = "position"

RULE_RELATIONS = ("attacks", "defends", "xray")
TEMPORAL_RELATIONS = ("identity", "move")
RELATIONS = RULE_RELATIONS + TEMPORAL_RELATIONS

# The relation set R: the five edge types and their reverses.
EDGE_TYPES = [(PIECE, rel, PIECE) for rel in RELATIONS] + [
    (PIECE, f"rev_{rel}", PIECE) for rel in RELATIONS
]
MEMBERSHIP_EDGE = (PIECE, "in", POSITION)

# Piece types in one-hot order (python-chess numbers them 1..6 in this order),
# and their conventional values.
PIECE_TYPES = ("pawn", "knight", "bishop", "rook", "queen", "king")
PIECE_VALUES = (1, 3, 3, 5, 9, 0)

# Who plays a move, in one-hot order (an edge feature of ``move`` edges).
MOVE_TYPES = ("solution", "opponent", "alternative", "reply")

# Columns of data["piece"].x, in order: feature name -> width.
NODE_FEATURES = {
    "piece_type": len(PIECE_TYPES),  # one-hot
    "side": 1,  # 1 = solver's piece, 0 = opponent's
    "file": 8,  # one-hot, a..h
    "rank": 8,  # one-hot, 1..8 (solver view)
    "value": 1,
    "degree": 2 * len(RULE_RELATIONS),  # (in, out) for each rule relation
    "mobility": 3,  # legal moves, safe moves, checking moves
    "time_step": 1,  # -1 for s_-1, 0 for s_0, ...
    "is_branch": 1,  # 1 if the piece's position is off the main line
}
NODE_DIM = sum(NODE_FEATURES.values())


def _feature_slices(widths: dict) -> dict:
    """Map each feature name to its column slice, given the widths in order."""
    slices, start = {}, 0
    for name, width in widths.items():
        slices[name] = slice(start, start + width)
        start += width
    return slices


# Column slice of every node feature, e.g. x[:, NODE_SLICES["mobility"]].
NODE_SLICES = _feature_slices(NODE_FEATURES)
# A readable name for every column of x, in order (for tables and analysis).
NODE_COLUMN_NAMES = (
    [f"piece_{name}" for name in PIECE_TYPES]
    + ["side"]
    + [f"file_{letter}" for letter in "abcdefgh"]
    + [f"rank_{number}" for number in range(1, 9)]
    + ["value"]
    + [f"{rel}_{direction}" for rel in RULE_RELATIONS for direction in ("in", "out")]
    + ["legal_moves", "safe_moves", "checking_moves", "time_step", "is_branch"]
)

# Columns of edge_attr per relation, in order: feature name -> width.
EDGE_FEATURES = {
    "attacks": {"delta_file": 1, "delta_rank": 1},
    "defends": {"delta_file": 1, "delta_rank": 1},
    "xray": {"delta_file": 1, "delta_rank": 1},
    "identity": {"time_gap": 1},
    "move": {
        "move_type": len(MOVE_TYPES),  # one-hot
        "capture": 1,
        "captured_value": 1,
        "check": 1,
        "mate": 1,
        "material_balance": 1,
    },
}
# edge_attr width for each of the ten edge types (a reverse relation has the
# same width as its forward relation).
EDGE_DIMS = {
    (PIECE, prefix + rel, PIECE): sum(columns.values())
    for rel, columns in EDGE_FEATURES.items()
    for prefix in ("", "rev_")
}
# Relations whose attribute is an offset (target minus source), negated on the
# reverse edge; the move attributes are copied unchanged.
OFFSET_RELATIONS = ("attacks", "defends", "xray", "identity")

# Line directions (delta file, delta rank) of the sliding pieces, for x-rays.
_ROOK_LINES = ((1, 0), (-1, 0), (0, 1), (0, -1))
_BISHOP_LINES = ((1, 1), (1, -1), (-1, 1), (-1, -1))
SLIDER_LINES = {chess.ROOK: _ROOK_LINES, chess.BISHOP: _BISHOP_LINES, chess.QUEEN: _ROOK_LINES + _BISHOP_LINES}


# ---------------------------------------------------------------------------
# Chess helpers (also used by the B2 baseline, so both see the same features)
# ---------------------------------------------------------------------------


def solver_view_line(fen: str, moves: str) -> tuple:
    """Replay a puzzle's main line from the solver's side.

    The FEN's side to move plays the setup move; the other side is the
    solver. When Black solves, the starting board and every move are mirrored
    so that the solver plays White.

    Args:
        fen: The puzzle's FEN (the position before the setup move).
        moves: The puzzle's moves in UCI notation, space-separated: the setup
            move, then the solution.

    Returns:
        ``(boards, moves)``: ``boards[0]`` is s_-1, ``boards[1]`` is s_0 and
        ``boards[t + 1]`` is s_t; ``moves[i]`` (a ``chess.Move``) leads from
        ``boards[i]`` to ``boards[i + 1]``, so ``moves[0]`` is the setup move.
        All in solver view.

    Raises:
        ValueError: If a move is illegal in its position.
    """
    board = chess.Board(fen)
    ucis = moves.split()
    if board.turn == chess.WHITE:  # White plays the setup move, so Black solves
        board = board.mirror()
        ucis = [mirror_uci(uci) for uci in ucis]
    boards, played = [board.copy(stack=False)], []
    for uci in ucis:
        move = chess.Move.from_uci(uci)
        if not board.is_legal(move):
            raise ValueError(f"illegal move {uci} in {board.fen()}")
        board.push(move)
        boards.append(board.copy(stack=False))
        played.append(move)
    return boards, played


def castling_rook_squares(board: chess.Board, move: chess.Move) -> tuple:
    """Return where the rook stands before and after a castling move.

    Args:
        board: Position before the move.
        move: A castling move in standard notation (king two squares
            sideways, e.g. e1g1).

    Returns:
        ``(from_square, to_square)`` of the rook.
    """
    rank = chess.square_rank(move.from_square)
    if board.is_kingside_castling(move):
        return chess.square(7, rank), chess.square(5, rank)  # h-file rook to the f-file
    return chess.square(0, rank), chess.square(3, rank)  # a-file rook to the d-file


def captured_square(board: chess.Board, move: chess.Move):
    """Return the square of the piece a move captures, or ``None``.

    Args:
        board: Position before the move.
        move: A legal move in that position.

    Returns:
        The captured piece's square. For en passant, that is the square the
        captured pawn stands on, beside the moving pawn, not the target square.
    """
    if board.is_en_passant(move):
        return chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
    if board.piece_at(move.to_square) is not None and not board.is_castling(move):
        return move.to_square
    return None


def track_pieces(boards: list, moves: list) -> list:
    """Follow each physical piece through a line of positions.

    Every piece of the first position gets an ID (0, 1, ... in square order).
    A moving piece keeps its ID (a promoted pawn too), a captured piece's ID
    disappears, and when castling the rook keeps its ID on its new square.

    Args:
        boards: Positions from ``solver_view_line``.
        moves: The moves between them.

    Returns:
        One dict per position mapping each occupied square to the ID of the
        piece on it.

    Raises:
        AssertionError: If the tracked squares disagree with a board, which
            would mean a bug in the tracking.
    """
    history = [{square: piece_id for piece_id, square in enumerate(chess.SquareSet(boards[0].occupied))}]
    for board, move, after in zip(boards, moves, boards[1:]):
        history.append(advance_occupant(history[-1], board, move, after))
    return history


def advance_occupant(occupant: dict, board: chess.Board, move: chess.Move, after: chess.Board) -> dict:
    """Piece IDs after one move: the step ``track_pieces`` repeats along a line.

    Args:
        occupant: Square -> piece ID before the move.
        board: Position before the move.
        move: The move.
        after: Position after the move (used to check the result).

    Returns:
        A new dict, square -> piece ID after the move.

    Raises:
        AssertionError: If the tracked squares disagree with ``after``.
    """
    occupant = dict(occupant)
    captured = captured_square(board, move)
    if captured is not None:
        del occupant[captured]
    if board.is_castling(move):
        rook_from, rook_to = castling_rook_squares(board, move)
        occupant[rook_to] = occupant.pop(rook_from)
    occupant[move.to_square] = occupant.pop(move.from_square)
    assert set(occupant) == set(chess.SquareSet(after.occupied)), f"piece tracking broke at {move.uci()}"
    return occupant


def piece_mobility(board: chess.Board, square: int) -> tuple:
    """Count a piece's legal, safe and checking moves.

    A move is *safe* if, after it, the destination square is not attacked by
    the other side. A move is *checking* if it creates a check: after it, the
    enemy king is attacked from a square it was not attacked from before.
    That is the moved piece on its new square (even if it already gave check
    from its old one, in the hypothetical position below) or a piece whose
    line the move opened.

    Pieces of the side not to move are counted as if it were their turn (on a
    copy of the board with the turn flipped and no en-passant square). In that
    hypothetical position the enemy king may already be in check; a move that
    merely leaves that check standing is not a checking move, and "moves" that
    capture the king are not counted at all. For the side to move nothing is
    hypothetical: the enemy king is never in check beforehand, so "checking"
    is simply "gives check".

    Args:
        board: A position (not modified; moves are pushed and popped on a
            copy or undone).
        square: Square of the piece.

    Returns:
        ``(legal, safe, checking)`` move counts.
    """
    piece = board.piece_at(square)
    if piece.color == board.turn:
        view = board
    else:
        view = board.copy(stack=False)
        view.turn = piece.color
        view.ep_square = None
    enemy_king = view.king(not piece.color)
    checkers_before = view.attackers_mask(piece.color, enemy_king)
    legal = safe = checking = 0
    for move in view.generate_legal_moves(from_mask=chess.BB_SQUARES[square]):
        if move.to_square == enemy_king:
            continue
        legal += 1
        view.push(move)
        safe += not view.is_attacked_by(view.turn, move.to_square)  # view.turn is now the other side
        checking += bool(view.attackers_mask(piece.color, enemy_king) & ~checkers_before)  # a new checker
        view.pop()
    return legal, safe, checking


def _behind_first_blocker(board: chess.Board, square: int, delta_file: int, delta_rank: int):
    """Walk from a square along one line; return the second piece met, or ``None``.

    Args:
        board: The position.
        square: Start square (the slider's).
        delta_file: File step of the line (-1, 0 or 1).
        delta_rank: Rank step of the line (-1, 0 or 1).

    Returns:
        The square of the piece directly behind the first piece on the line.
    """
    file, rank = chess.square_file(square), chess.square_rank(square)
    seen = 0
    while True:
        file, rank = file + delta_file, rank + delta_rank
        if not (0 <= file < 8 and 0 <= rank < 8):
            return None
        target = chess.square(file, rank)
        if board.piece_at(target) is not None:
            seen += 1
            if seen == 2:
                return target


def rule_edges(board: chess.Board) -> dict:
    """List the attack, defense and x-ray edges of one position.

    See the module docstring for the definitions.

    Args:
        board: The position (solver view).

    Returns:
        Dict mapping each name in ``RULE_RELATIONS`` to a list of
        ``(source square, target square)`` pairs, in square order.
    """
    edges = {rel: [] for rel in RULE_RELATIONS}
    for square in chess.SquareSet(board.occupied):
        piece = board.piece_at(square)
        for target in board.attacks(square):
            other = board.piece_at(target)
            if other is None:
                continue
            if other.color != piece.color:
                edges["attacks"].append((square, target))
            elif other.piece_type != chess.KING:  # nothing "defends" a king
                edges["defends"].append((square, target))
        for delta_file, delta_rank in SLIDER_LINES.get(piece.piece_type, ()):
            target = _behind_first_blocker(board, square, delta_file, delta_rank)
            if target is not None and board.piece_at(target) != chess.Piece(chess.KING, piece.color):
                edges["xray"].append((square, target))
    return edges


def material(board: chess.Board, color: bool) -> int:
    """Sum of the conventional piece values of one side (king counts 0).

    Args:
        board: The position.
        color: ``chess.WHITE`` (the solver, in solver view) or ``chess.BLACK``.

    Returns:
        The material total.
    """
    return sum(
        value * len(board.pieces(piece_type, color))
        for piece_type, value in zip(range(1, 7), PIECE_VALUES)
    )


# ---------------------------------------------------------------------------
# Branches (G2): tempting wrong moves at the solver's decisions
# ---------------------------------------------------------------------------

# How alternatives (and their replies) are chosen at each solver decision, for G2.
BRANCH_POLICIES = ("forcing", "random", "allreplies")
MAX_ALTERNATIVES = 3  # k: alternatives per solver decision
MAX_REPLIES = 2  # k_r: opponent replies per alternative
# "allreplies": keep every reply when the opponent has at most this many.
ALL_REPLIES_UP_TO = 6


def _forcing_key(board: chess.Board, move: chess.Move) -> tuple:
    """Sort key: higher captured value first, then UCI order (the fixed tie-break)."""
    victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    value = PIECE_VALUES[victim - 1] if board.is_capture(move) and victim else 0
    return (-value, move.uci())


def _candidate_alternatives(board: chess.Board, solution: chess.Move) -> list:
    """Legal moves that may serve as wrong alternatives: not the solution, and not mating.

    A move that mates would be accepted as correct by Lichess, so it is not a
    wrong alternative.

    Args:
        board: A solver decision position.
        solution: The solution move from it.

    Returns:
        The candidate moves, in UCI order.
    """
    candidates = []
    for move in sorted(board.legal_moves, key=lambda m: m.uci()):
        if move == solution:
            continue
        board.push(move)
        mates = board.is_checkmate()
        board.pop()
        if not mates:
            candidates.append(move)
    return candidates


def forcing_alternatives(board: chess.Board, solution: chess.Move) -> list:
    """The Forcing policy: at most ``MAX_ALTERNATIVES`` moves in total, checks first, then captures.

    Checks come first (including checks that capture), then captures that do
    not give check; within each group, higher captured value first, then the
    alphabetical order of the UCI strings. Quiet moves are never chosen, so a
    decision may get fewer alternatives (or none).

    Args:
        board: A solver decision position.
        solution: The solution move from it (excluded, as are mating moves).

    Returns:
        The chosen alternative moves.
    """
    candidates = _candidate_alternatives(board, solution)
    checks = sorted((m for m in candidates if board.gives_check(m)), key=lambda m: _forcing_key(board, m))
    captures = sorted(
        (m for m in candidates if board.is_capture(m) and not board.gives_check(m)),
        key=lambda m: _forcing_key(board, m),
    )
    return (checks + captures)[:MAX_ALTERNATIVES]


def random_alternatives(board: chess.Board, solution: chess.Move, count: int, seed_text: str) -> list:
    """The Random policy: ``count`` legal alternatives drawn at random, reproducibly.

    Args:
        board: A solver decision position.
        solution: The solution move from it (excluded, as are mating moves).
        count: How many to draw (the Forcing policy's count at the same
            decision, so both policies give branches of the same size).
        seed_text: Text the draw is seeded with (puzzle ID and decision), via
            a stable hash, so caches are reproducible.

    Returns:
        The chosen moves, in UCI order (their order carries no meaning).
    """
    candidates = _candidate_alternatives(board, solution)
    seed = int.from_bytes(hashlib.blake2b(seed_text.encode(), digest_size=8).digest(), "big")
    chosen = random.Random(seed).sample(candidates, min(count, len(candidates)))
    return sorted(chosen, key=lambda m: m.uci())


def reply_moves(board: chess.Board, all_up_to: int = 0) -> list:
    """The opponent's replies to an alternative: up to ``MAX_REPLIES`` legal moves.

    Checks first, then captures, then the other moves; within each group,
    higher captured value first, then UCI order.

    Args:
        board: The position after the alternative (opponent to move).
        all_up_to: If the opponent has at most this many legal moves (and
            at least one), keep all of them, in the same order (the
            ``"allreplies"`` policy uses ``ALL_REPLIES_UP_TO``); 0 never does.

    Returns:
        The chosen reply moves (none if the opponent has no legal move).
    """
    legal = list(board.legal_moves)
    checks = sorted((m for m in legal if board.gives_check(m)), key=lambda m: _forcing_key(board, m))
    captures = sorted(
        (m for m in legal if board.is_capture(m) and not board.gives_check(m)), key=lambda m: _forcing_key(board, m)
    )
    others = sorted((m for m in legal if not board.is_capture(m) and not board.gives_check(m)), key=lambda m: m.uci())
    ordered = checks + captures + others
    return ordered if len(ordered) <= all_up_to else ordered[:MAX_REPLIES]


def graph_positions(row, variant: str, branch_policy: str = "forcing") -> dict:
    """Every position a puzzle's graph contains, how each was reached, and its piece IDs.

    The main line comes first (s_-1, s_0, ..., s_T; only s_-1 and s_0 for
    G0). For G2, branch positions follow: at each solver decision s_t (in
    order), each alternative (``forcing_alternatives`` or
    ``random_alternatives``) gives a position at time step t + 1, followed by
    the positions after each of its replies (``reply_moves``) at t + 2.

    Args:
        row: A puzzle row (``PuzzleId``, ``FEN``, ``Moves``).
        variant: ``"g0"``, ``"g1"`` or ``"g2"``.
        branch_policy: For G2, ``"forcing"``, ``"random"`` or ``"allreplies"``.

    Returns:
        Dict of aligned lists, one entry per position: ``boards`` (solver
        view), ``occupants`` (square -> piece ID), ``parents`` (index of the
        position it was reached from; ``None`` for s_-1), ``moves`` (the move
        from the parent; ``None`` for s_-1), ``move_types`` (one of
        ``MOVE_TYPES``), ``time_steps`` and ``is_branch``; plus
        ``num_main``, the number of main-line positions.

    Raises:
        ValueError: For an unknown variant or branch policy.
    """
    if variant not in GRAPH_VARIANTS:
        raise ValueError(f"variant must be one of {GRAPH_VARIANTS}, got {variant!r}")
    if branch_policy not in BRANCH_POLICIES:
        raise ValueError(f"branch_policy must be one of {BRANCH_POLICIES}, got {branch_policy!r}")
    boards, moves = solver_view_line(row["FEN"], row["Moves"])
    if variant == "g0":  # only the setup transition s_-1 -> s_0
        boards, moves = boards[:2], moves[:1]
    occupants = track_pieces(boards, moves)
    num_main = len(boards)
    positions = {
        "boards": list(boards),
        "occupants": occupants,
        "parents": [None] + list(range(num_main - 1)),
        "moves": [None] + list(moves),
        "move_types": [None]
        + ["solution" if board.turn == chess.WHITE else "opponent" for board in boards[:-1]],
        "time_steps": list(range(-1, num_main - 1)),
        "is_branch": [False] * num_main,
        "num_main": num_main,
    }
    if variant != "g2":
        return positions

    def add(parent: int, move: chess.Move, move_type: str) -> int:
        """Append the position reached by a move from ``parent``; return its index."""
        board = positions["boards"][parent]
        after = board.copy(stack=False)
        after.push(move)
        positions["boards"].append(after)
        positions["occupants"].append(advance_occupant(positions["occupants"][parent], board, move, after))
        positions["parents"].append(parent)
        positions["moves"].append(move)
        positions["move_types"].append(move_type)
        positions["time_steps"].append(positions["time_steps"][parent] + 1)
        positions["is_branch"].append(True)
        return len(positions["boards"]) - 1

    # Solver decisions are the main-line positions from which the solver moves:
    # s_0, s_2, ... (indices 1, 3, ...), each with its solution move.
    for decision in range(1, num_main - 1, 2):
        board, solution = boards[decision], moves[decision]
        alternatives = forcing_alternatives(board, solution)
        if branch_policy == "random":
            alternatives = random_alternatives(board, solution, len(alternatives), f"{row['PuzzleId']}:{decision}")
        all_up_to = ALL_REPLIES_UP_TO if branch_policy == "allreplies" else 0
        for alternative in alternatives:
            branch = add(decision, alternative, "alternative")
            for reply in reply_moves(positions["boards"][branch], all_up_to):
                add(branch, reply, "reply")
    return positions


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def _edge_tensors(pairs: list, attrs: list, width: int) -> tuple:
    """Turn lists of (source, target) node pairs and attribute rows into tensors.

    Args:
        pairs: List of ``(source node, target node)``.
        attrs: List of attribute rows, aligned with ``pairs``.
        width: Attribute width (used when there are no edges).

    Returns:
        ``(edge_index, edge_attr)``: long tensor [2, E] and float tensor [E, width].
    """
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0, width))
    return torch.tensor(pairs, dtype=torch.long).t().contiguous(), torch.tensor(attrs, dtype=torch.float)


def add_reverse_edges(data: HeteroData) -> HeteroData:
    """Add the ``rev_<name>`` relation for each of the five forward relations.

    Reverse edges are the forward edges flipped. Offset attributes (delta
    file, delta rank, time gap) are negated so they still mean target minus
    source; move attributes are copied unchanged.

    Args:
        data: A graph that has the forward relations.

    Returns:
        The same graph object, with the reverse relations added (replacing
        any that were there).
    """
    for rel in RELATIONS:
        forward = data[PIECE, rel, PIECE]
        reverse = data[PIECE, f"rev_{rel}", PIECE]
        reverse.edge_index = forward.edge_index.flip(0)
        reverse.edge_attr = -forward.edge_attr if rel in OFFSET_RELATIONS else forward.edge_attr.clone()
    return data


def puzzle_to_graph(
    row, variant: str, mobility: bool = True, with_rule_edges: bool = True, branch_policy: str = "forcing"
) -> HeteroData:
    """Build the solver-view graph of one puzzle.

    Args:
        row: One row of the puzzle table (a mapping or ``pandas.Series``) with
            the Lichess columns ``PuzzleId``, ``FEN``, ``Moves`` and
            ``Rating``. The first move in ``Moves`` is the opponent's setup
            move; the rest is the solution.
        variant: ``"g0"`` (s_-1 and s_0 only), ``"g1"`` (the whole solution
            line) or ``"g2"`` (G1 plus branches at the solver's decisions;
            see ``graph_positions``).
        mobility: Fill the mobility columns (``False`` zeroes them). The
            mobility ablation of ``run.py`` masks them in the model instead.
        with_rule_edges: Keep the ``attacks``, ``defends`` and ``xray`` relations.
            ``False`` gives the H1 ablation: those relations are empty, but
            every node feature stays, including the rule-relation degrees, so
            the model still knows how many pieces each piece attacks or
            defends, just not which ones.
        branch_policy: For G2, how alternatives and replies are chosen:
            ``"forcing"``, ``"random"`` or ``"allreplies"`` (see ``BRANCH_POLICIES``).

    Returns:
        A ``HeteroData`` graph following the schema in the module docstring.

    Raises:
        ValueError: For an unknown variant or branch policy, or an illegal move.
    """
    positions = graph_positions(row, variant, branch_policy)
    boards, occupants, num_main = positions["boards"], positions["occupants"], positions["num_main"]

    # Nodes: one per piece copy, ordered by position, then square.
    node_of = {}  # (position, piece ID) -> node index
    node_position, node_square = [], []
    for position, occupant in enumerate(occupants):
        for square, piece_id in sorted(occupant.items()):
            node_of[position, piece_id] = len(node_position)
            node_position.append(position)
            node_square.append(square)
    num_nodes = len(node_position)

    pairs = {rel: [] for rel in RELATIONS}
    attrs = {rel: [] for rel in RELATIONS}

    # Rule edges, position by position, with the board offset as attribute.
    for position, (board, occupant) in enumerate(zip(boards, occupants)):
        for rel, square_pairs in rule_edges(board).items():
            for source, target in square_pairs:
                pairs[rel].append((node_of[position, occupant[source]], node_of[position, occupant[target]]))
                attrs[rel].append(
                    (
                        chess.square_file(target) - chess.square_file(source),
                        chess.square_rank(target) - chess.square_rank(source),
                    )
                )

    # Identity edges on the main line: each copy -> the next copy, and the s_0
    # copy -> every later copy. s_0 is position 1; its link to position 2 is
    # already the "next copy" link, so hub links start at position 3
    # (deduplication).
    copies = {}  # piece ID -> main-line positions where the piece exists, in order
    for position, piece_id in node_of:
        if position < num_main:
            copies.setdefault(piece_id, []).append(position)
    for piece_id, piece_positions in copies.items():
        links = list(zip(piece_positions, piece_positions[1:]))
        if 1 in piece_positions:
            links += [(1, later) for later in piece_positions if later >= 3]
        for earlier, later in links:
            pairs["identity"].append((node_of[earlier, piece_id], node_of[later, piece_id]))
            attrs["identity"].append((later - earlier,))
    # Identity edges into branch positions (G2): from the copy in the position
    # it branches from, and from the s_0 copy (unless that is the same link).
    time_steps = positions["time_steps"]
    for child in range(num_main, len(boards)):
        parent = positions["parents"][child]
        for square, piece_id in sorted(occupants[child].items()):
            for earlier in [parent] if parent == 1 else [parent, 1]:
                pairs["identity"].append((node_of[earlier, piece_id], node_of[child, piece_id]))
                attrs["identity"].append((time_steps[child] - time_steps[earlier],))

    # Move edges: the moving piece's copy before the move -> its copy after,
    # for every position reached by a move (main line first, then branches).
    for child in range(1, len(boards)):
        parent, move = positions["parents"][child], positions["moves"][child]
        board, after = boards[parent], boards[child]
        mover = occupants[parent][move.from_square]
        captured = captured_square(board, move)
        captured_value = 0 if captured is None else PIECE_VALUES[board.piece_type_at(captured) - 1]
        move_type = MOVE_TYPES.index(positions["move_types"][child])
        pairs["move"].append((node_of[parent, mover], node_of[child, mover]))
        attrs["move"].append(
            tuple(float(i == move_type) for i in range(len(MOVE_TYPES)))
            + (
                float(captured is not None),
                captured_value,
                float(after.is_check()),
                float(after.is_checkmate()),
                material(after, chess.WHITE) - material(after, chess.BLACK),
            )
        )

    edges = {rel: _edge_tensors(pairs[rel], attrs[rel], EDGE_DIMS[PIECE, rel, PIECE]) for rel in RELATIONS}

    # Node features, in NODE_FEATURES order.
    node_piece = [boards[p].piece_at(s) for p, s in zip(node_position, node_square)]
    piece_type = torch.tensor([piece.piece_type - 1 for piece in node_piece])
    square = torch.tensor(node_square)
    position = torch.tensor(node_position)
    degrees = []
    for rel in RULE_RELATIONS:
        source, target = edges[rel][0]
        degrees += [degree(target, num_nodes), degree(source, num_nodes)]  # in, out
    if mobility:
        moves_per_node = [piece_mobility(boards[p], s) for p, s in zip(node_position, node_square)]
        mobility_columns = torch.tensor(moves_per_node, dtype=torch.float)
    else:
        mobility_columns = torch.zeros((num_nodes, NODE_FEATURES["mobility"]))
    x = torch.cat(
        [
            F.one_hot(piece_type, len(PIECE_TYPES)),
            torch.tensor([piece.color == chess.WHITE for piece in node_piece]).unsqueeze(1),
            F.one_hot(square % 8, 8),  # file
            F.one_hot(square // 8, 8),  # rank
            torch.tensor(PIECE_VALUES)[piece_type].unsqueeze(1),
            torch.stack(degrees, dim=1),
            mobility_columns,
            torch.tensor(time_steps)[position].unsqueeze(1),  # s_-1 is -1, s_0 is 0, ...
            torch.tensor(positions["is_branch"])[position].unsqueeze(1),
        ],
        dim=1,
    ).float()
    assert x.size(1) == NODE_DIM, "x no longer matches NODE_FEATURES"

    data = HeteroData()
    data[PIECE].x = x
    data[POSITION].num_nodes = len(boards)
    data[POSITION].is_branch = torch.tensor(positions["is_branch"], dtype=torch.bool)
    for rel, (edge_index, edge_attr) in edges.items():
        if rel in RULE_RELATIONS and not with_rule_edges:  # H1: no rule edges (their degrees stay in x)
            edge_index, edge_attr = _edge_tensors([], [], EDGE_DIMS[PIECE, rel, PIECE])
        data[PIECE, rel, PIECE].edge_index = edge_index
        data[PIECE, rel, PIECE].edge_attr = edge_attr
    add_reverse_edges(data)
    data[MEMBERSHIP_EDGE].edge_index = torch.stack([torch.arange(num_nodes), position])
    data.y = torch.tensor([float(row["Rating"])])
    data.puzzle_id = str(row["PuzzleId"])
    return data


# ---------------------------------------------------------------------------
# Inspection and checks
# ---------------------------------------------------------------------------


def decode_nodes(data: HeteroData) -> list:
    """Read each piece node's identity back from its features.

    Args:
        data: A graph from ``puzzle_to_graph``.

    Returns:
        One tuple per node: ``(position index, square, piece type, is_solver)``,
        with the position index from the membership edges (0 = s_-1), the
        square as a python-chess square (solver view) and the piece type as
        a python-chess piece type (1 = pawn ... 6 = king).
    """
    x = data[PIECE].x
    piece_type = x[:, NODE_SLICES["piece_type"]].argmax(1) + 1
    file = x[:, NODE_SLICES["file"]].argmax(1)
    rank = x[:, NODE_SLICES["rank"]].argmax(1)
    side = x[:, NODE_SLICES["side"]].squeeze(1)
    position = torch.empty(x.size(0), dtype=torch.long)
    node, owner = data[MEMBERSHIP_EDGE].edge_index
    position[node] = owner
    return [
        (int(p), int(r) * 8 + int(f), int(t), bool(s))
        for p, f, r, t, s in zip(position, file, rank, piece_type, side)
    ]


def node_name(node: tuple) -> str:
    """Short readable name of a decoded node, e.g. ``"Qe6"`` (solver) or ``"rf8"`` (opponent).

    Args:
        node: A tuple from ``decode_nodes``.

    Returns:
        Piece letter (upper case for the solver, lower case for the opponent)
        followed by the square in solver view.
    """
    _, square, piece_type, is_solver = node
    letter = chess.piece_symbol(piece_type)
    return (letter.upper() if is_solver else letter) + chess.square_name(square)


def describe_graph(data: HeteroData) -> str:
    """List every forward edge of a graph in words, position by position.

    Meant for checking a graph by eye and for illustrations. Squares are in
    solver view; upper-case pieces are the solver's.

    Args:
        data: A graph from ``puzzle_to_graph``.

    Returns:
        A multi-line string, e.g.::

            s0  Qe6 -defends-> Nh6  (+3, +0)
            s0 -> s1  Qe6 -move-> Qg8  solution, check, balance +7
            s0 -> b1@t1  Nh6 -move-> Nf7  alternative, check, ...

        Main-line positions are labelled by time step (``s0``); branch
        positions of G2 as ``b<k>@t<t>`` (the k-th branch position, at time
        step t).
    """
    nodes = decode_nodes(data)
    # Label positions by time step: s<t> on the main line, b<k>@t<t> for the
    # k-th branch position (G2), so branches are not mistaken for the main line.
    x = data[PIECE].x
    step_of, branch_of = {}, {}
    for i, node in enumerate(nodes):
        step_of[node[0]] = int(x[i, NODE_SLICES["time_step"]])
        branch_of[node[0]] = bool(x[i, NODE_SLICES["is_branch"]])
    label, branches = {}, 0
    for position in sorted(step_of):
        if branch_of[position]:
            branches += 1
            label[position] = f"b{branches}@t{step_of[position]}"
        else:
            label[position] = f"s{step_of[position]}"
    lines = [f"puzzle {data.puzzle_id}, rating {float(data.y):.0f}, {len(nodes)} piece nodes"]
    for rel in RELATIONS:
        edge_index = data[PIECE, rel, PIECE].edge_index
        edge_attr = data[PIECE, rel, PIECE].edge_attr
        lines.append(f"--- {rel} ({edge_index.size(1)} edges)")
        for (source, target), attr in zip(edge_index.t().tolist(), edge_attr.tolist()):
            where = label[nodes[source][0]]
            if nodes[target][0] != nodes[source][0]:
                where += f" -> {label[nodes[target][0]]}"
            if rel == "move":
                kind = MOVE_TYPES[max(range(len(MOVE_TYPES)), key=lambda i: attr[i])]
                flags = [name for name, i in (("capture", 4), ("check", 6), ("mate", 7)) if attr[i]]
                extra = ", ".join([kind] + flags) + f", captured value {attr[5]:g}, balance {attr[8]:+g}"
            elif rel == "identity":
                extra = f"gap {attr[0]:g}"
            else:
                extra = f"({attr[0]:+g}, {attr[1]:+g})"
            lines.append(f"{where:>9}  {node_name(nodes[source])} -{rel}-> {node_name(nodes[target])}  {extra}")
    return "\n".join(lines)


def check_graph(data: HeteroData, row, with_rule_edges: bool = True, branch_policy: str = "forcing") -> None:
    """Check a built graph against the puzzle's boards; raise on any mismatch.

    The checks recompute everything they can from python-chess, independently
    of the node and edge order:

    1. All node and edge types exist with the schema's widths.
    2. Board round trip: the pieces decoded from the node features of each
       position equal the solver-view board, square for square.
    3. Rule edges stay inside one position; temporal edges go forward in time
       (by time step, so also from a decision into its branches).
    4. The degree columns equal the actual rule-edge counts.
    5. Reverse relations are exact flips (offsets negated).
    6. Move round trip: one move edge into every position but s_-1, from the
       position it was reached from, joining the moving piece's square to its
       target square, with the right capture flag, captured value, check and
       mate flags.
    6b. The reply rule, counted from the legal moves: every alternative has
       ``min(legal, MAX_REPLIES)`` distinct legal replies, or all of them under
       ``"allreplies"`` when there are at most ``ALL_REPLIES_UP_TO``.
    7. Any two copies of one piece are at most two identity hops apart.
    8. Mobility totals, for both sides of every position: the per-piece legal
       and checking moves add up to counts computed for the whole position at
       once (python-chess's legal moves; for the side not to move, on the
       turn-flipped board, counting only moves that create a new check).
       Skipped when the mobility columns are all zero.
    9. Rule edges equal ``rule_edges(board)`` for every position, offsets
       included, with no duplicates.
    10. Identity edges equal the links expected from the piece tracking (on
        the main line each copy to the next one and the s_0 copy to every
        later one; into a branch position, from the position it branches from
        and from s_0), with the right time gaps; move edges carry the right
        move type and material balance.
    11. The ``value``, ``time_step`` and ``is_branch`` columns, the positions'
        ``is_branch``, ``y`` (the rating) and ``puzzle_id``.

    The positions themselves come from ``graph_positions``, so for G2 the
    choice of branches is taken as given here; the branch policies have their
    own tests.

    For an H1 graph (``with_rule_edges=False``), checks 4 and 9 instead verify
    that the rule relations are empty and that the degree columns still count
    the rule edges of the board.

    Args:
        data: A graph from ``puzzle_to_graph``.
        row: The puzzle row it was built from.
        with_rule_edges: The ``with_rule_edges`` argument the graph was built with.
        branch_policy: For a G2 graph, the branch policy it was built with.

    Raises:
        AssertionError: Naming the puzzle and the failed check.
    """
    pid = data.puzzle_id
    num_positions = data[POSITION].num_nodes
    main_line_length = len(row["Moves"].split()) + 1
    if bool(data[POSITION].is_branch.any()):
        variant = "g2"
    else:  # a G2 graph without any branch is identical to G1
        variant = "g0" if num_positions == 2 < main_line_length else "g1"
    positions = graph_positions(row, variant, branch_policy)
    boards, parents, time_steps = positions["boards"], positions["parents"], positions["time_steps"]
    assert len(boards) == num_positions, f"{pid}: {num_positions} positions, expected {len(boards)}"
    x = data[PIECE].x
    num_nodes = x.size(0)

    # 1. Types and widths.
    assert x.size(1) == NODE_DIM, f"{pid}: x has {x.size(1)} columns"
    for edge_type in EDGE_TYPES:
        store = data[edge_type]
        assert store.edge_index.size(0) == 2, f"{pid}: {edge_type} edge_index shape"
        assert store.edge_attr.size() == (store.edge_index.size(1), EDGE_DIMS[edge_type]), f"{pid}: {edge_type} attr"

    # 2. Board round trip.
    nodes = decode_nodes(data)
    for position, board in enumerate(boards):
        decoded = {square: (piece_type, is_solver) for p, square, piece_type, is_solver in nodes if p == position}
        expected = {
            square: (piece.piece_type, piece.color == chess.WHITE) for square, piece in board.piece_map().items()
        }
        assert decoded == expected, f"{pid}: pieces of position {position} differ from the board"

    position = torch.tensor([node[0] for node in nodes])
    # 3. Rule edges inside one position, temporal edges forward in time.
    for rel in RELATIONS:
        source, target = data[PIECE, rel, PIECE].edge_index
        assert (source != target).all(), f"{pid}: {rel} self-loop"
        if rel in RULE_RELATIONS:
            assert (position[source] == position[target]).all(), f"{pid}: {rel} edge crosses positions"
        else:
            steps = torch.tensor(time_steps)
            assert (steps[position[source]] < steps[position[target]]).all(), f"{pid}: {rel} not forward in time"

    # 4. Degree columns (for H1 graphs, checked against the boards in check 9).
    degrees = x[:, NODE_SLICES["degree"]]
    for i, rel in enumerate(RULE_RELATIONS if with_rule_edges else ()):
        source, target = data[PIECE, rel, PIECE].edge_index
        assert torch.equal(degrees[:, 2 * i], degree(target, num_nodes)), f"{pid}: {rel} in-degree"
        assert torch.equal(degrees[:, 2 * i + 1], degree(source, num_nodes)), f"{pid}: {rel} out-degree"

    # 5. Reverse relations.
    for rel in RELATIONS:
        forward, reverse = data[PIECE, rel, PIECE], data[PIECE, f"rev_{rel}", PIECE]
        sign = -1 if rel in OFFSET_RELATIONS else 1
        assert torch.equal(reverse.edge_index, forward.edge_index.flip(0)), f"{pid}: rev_{rel} index"
        assert torch.equal(reverse.edge_attr, sign * forward.edge_attr), f"{pid}: rev_{rel} attr"

    # 6. Move round trip: exactly one move edge into every position but s_-1.
    num_main = positions["num_main"]
    move_index = data[PIECE, "move", PIECE].edge_index
    move_attr = data[PIECE, "move", PIECE].edge_attr
    assert move_index.size(1) == num_positions - 1, f"{pid}: {move_index.size(1)} move edges"
    reached = set()
    for (source, target), attr in zip(move_index.t().tolist(), move_attr.tolist()):
        parent, child = nodes[source][0], nodes[target][0]
        assert parents[child] == parent and child not in reached, f"{pid}: move edge into position {child}"
        reached.add(child)
        board, move, after = boards[parent], positions["moves"][child], boards[child]
        squares = (nodes[source][1], nodes[target][1])
        assert squares == (move.from_square, move.to_square), f"{pid}: move {child} squares"
        assert attr[4] == float(board.is_capture(move)), f"{pid}: move {child} capture flag"
        victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        value = PIECE_VALUES[victim - 1] if board.is_capture(move) else 0
        assert attr[5] == value, f"{pid}: move {child} captured value"
        assert attr[6] == float(after.is_check()), f"{pid}: move {child} check flag"
        assert attr[7] == float(after.is_checkmate()), f"{pid}: move {child} mate flag"
        solver_moves = board.color_at(move.from_square) == chess.WHITE
        if child < num_main:  # the main line: the solver's moves are the solution
            move_type = "solution" if solver_moves else "opponent"
        else:  # a branch: the solver's wrong alternative, or the opponent's reply to one
            assert solver_moves == (parent < num_main), f"{pid}: branch move {child} by the wrong side"
            move_type = "alternative" if parent < num_main else "reply"
        expected_type = [float(name == move_type) for name in MOVE_TYPES]
        assert attr[: len(MOVE_TYPES)] == expected_type, f"{pid}: move {child} type"
        balance = material(after, chess.WHITE) - material(after, chess.BLACK)
        assert attr[8] == balance, f"{pid}: move {child} material balance"

    # 6b. The reply rule, from the legal moves (independently of reply_moves):
    # each alternative has min(legal, MAX_REPLIES) distinct legal replies, or,
    # under "allreplies", all of them when there are at most ALL_REPLIES_UP_TO.
    for alternative in range(num_main, num_positions):
        if parents[alternative] >= num_main:
            continue  # a reply, not an alternative
        legal = set(boards[alternative].legal_moves)
        replies = [positions["moves"][c] for c in range(num_main, num_positions) if parents[c] == alternative]
        everything = branch_policy == "allreplies" and len(legal) <= ALL_REPLIES_UP_TO
        expected = len(legal) if everything else min(len(legal), MAX_REPLIES)
        assert len(replies) == expected, f"{pid}: {len(replies)} replies to position {alternative}, expected {expected}"
        assert len(set(replies)) == len(replies) and set(replies) <= legal, f"{pid}: replies to {alternative}"

    # 7. Copies of a piece within two identity hops. Copies of one piece form
    # a connected component of the identity edges.
    source, target = data[PIECE, "identity", PIECE].edge_index.tolist()
    neighbors = {node: set() for node in range(num_nodes)}
    for s, t in zip(source, target):
        neighbors[s].add(t)
        neighbors[t].add(s)
    for node in range(num_nodes):
        two_hops = set(neighbors[node]).union(*(neighbors[n] for n in neighbors[node]))
        component, frontier = {node}, [node]
        while frontier:
            current = frontier.pop()
            for n in neighbors[current] - component:
                component.add(n)
                frontier.append(n)
        assert component - {node} <= two_hops, f"{pid}: a copy of node {node} is more than two hops away"

    # 8. Mobility totals, both sides, counted for the whole position at once.
    mobility = x[:, NODE_SLICES["mobility"]]
    side = x[:, NODE_SLICES["side"]].squeeze(1)
    if mobility.abs().sum() > 0:
        for p, board in enumerate(boards):
            for color in (chess.WHITE, chess.BLACK):
                mine = (position == p) & (side == float(color == chess.WHITE))
                if color == board.turn:
                    legal = list(board.legal_moves)
                    checks = sum(board.gives_check(m) for m in legal)
                else:  # as if it were this side's turn; only newly created checks count
                    view = board.copy(stack=False)
                    view.turn, view.ep_square = color, None
                    king = view.king(not color)
                    before = view.attackers(color, king)
                    legal = [m for m in view.legal_moves if m.to_square != king]
                    checks = 0
                    for m in legal:
                        view.push(m)
                        checks += bool(view.attackers(color, king) - before)
                        view.pop()
                assert mobility[mine, 0].sum() == len(legal), f"{pid}: legal-move total, position {p}, side {color}"
                assert mobility[mine, 2].sum() == checks, f"{pid}: checking-move total, position {p}, side {color}"

    # 9. Rule edges against the boards, offsets included (sorted lists, so
    # duplicates would show).
    node_at = {(p, square): i for i, (p, square, _, _) in enumerate(nodes)}
    for i, rel in enumerate(RULE_RELATIONS if not with_rule_edges else ()):  # H1: no edges, degrees kept
        assert data[PIECE, rel, PIECE].edge_index.size(1) == 0, f"{pid}: H1 graph has {rel} edges"
        board_pairs = [
            (node_at[p, a], node_at[p, b]) for p, board in enumerate(boards) for a, b in rule_edges(board)[rel]
        ]
        source = torch.tensor([a for a, _ in board_pairs], dtype=torch.long)
        target = torch.tensor([b for _, b in board_pairs], dtype=torch.long)
        assert torch.equal(degrees[:, 2 * i], degree(target, num_nodes)), f"{pid}: H1 {rel} in-degree"
        assert torch.equal(degrees[:, 2 * i + 1], degree(source, num_nodes)), f"{pid}: H1 {rel} out-degree"
    for rel in RULE_RELATIONS if with_rule_edges else ():
        store = data[PIECE, rel, PIECE]
        got = sorted(
            (s, t, tuple(a)) for (s, t), a in zip(store.edge_index.t().tolist(), store.edge_attr.tolist())
        )
        expected = sorted(
            (
                node_at[p, a],
                node_at[p, b],
                (
                    float(chess.square_file(b) - chess.square_file(a)),
                    float(chess.square_rank(b) - chess.square_rank(a)),
                ),
            )
            for p, board in enumerate(boards)
            for a, b in rule_edges(board)[rel]
        )
        assert got == expected, f"{pid}: {rel} edges differ from the boards"

    # 10. Identity edges against the piece tracking (a set of expected links,
    # so a duplicated edge would show as a mismatch).
    square_of = [{piece_id: square for square, piece_id in occupant.items()} for occupant in positions["occupants"]]
    expected = []
    for piece_id in square_of[0]:
        present = [p for p in range(num_main) if piece_id in square_of[p]]
        links = set(zip(present, present[1:])) | {(1, later) for later in present if later >= 3 and 1 in present}
        for child in range(num_main, num_positions):  # branch positions: from the parent, and from s_0
            if piece_id in square_of[child]:
                links |= {(parents[child], child), (1, child)}
        expected += [
            (
                node_at[a, square_of[a][piece_id]],
                node_at[b, square_of[b][piece_id]],
                (float(time_steps[b] - time_steps[a]),),
            )
            for a, b in links
        ]
    store = data[PIECE, "identity", PIECE]
    got = sorted((s, t, tuple(a)) for (s, t), a in zip(store.edge_index.t().tolist(), store.edge_attr.tolist()))
    assert got == sorted(expected), f"{pid}: identity edges differ from the piece tracking"

    # 11. Remaining node columns and graph-level attributes.
    piece_type = torch.tensor([node[2] for node in nodes])
    values = torch.tensor(PIECE_VALUES, dtype=torch.float)[piece_type - 1]
    assert torch.equal(x[:, NODE_SLICES["value"]].squeeze(1), values), f"{pid}: value column"
    steps = torch.tensor(time_steps, dtype=torch.float)
    assert torch.equal(x[:, NODE_SLICES["time_step"]].squeeze(1), steps[position]), f"{pid}: time_step column"
    branch = torch.tensor(positions["is_branch"])
    assert torch.equal(x[:, NODE_SLICES["is_branch"]].squeeze(1), branch[position].float()), f"{pid}: is_branch column"
    assert torch.equal(data[POSITION].is_branch, branch), f"{pid}: positions' is_branch"
    assert float(data.y) == float(row["Rating"]), f"{pid}: y is not the rating"
    assert data.puzzle_id == str(row["PuzzleId"]), f"{pid}: puzzle_id"


# ---------------------------------------------------------------------------
# Building many graphs, caching them, and the pilot statistics
# ---------------------------------------------------------------------------


def _build_pickled(job: tuple) -> bytes:
    """Build one graph in a worker process and return it pickled.

    Graphs travel back to the main process as plain pickled bytes: sending
    tensors directly would make torch share each one through a separate file
    descriptor, which runs out with tens of thousands of small graphs.

    Args:
        job: ``(row dict, variant, mobility, with_rule_edges, branch_policy)``.

    Returns:
        ``pickle.dumps`` of the graph.
    """
    return pickle.dumps(puzzle_to_graph(*job))


def build_graphs(
    rows: pd.DataFrame,
    variant: str,
    mobility: bool = True,
    processes: int = 1,
    with_rule_edges: bool = True,
    branch_policy: str = "forcing",
) -> list:
    """Build the graphs of many puzzles, in parallel if asked.

    Args:
        rows: Puzzle table (e.g. from ``select_puzzles``) with columns
            ``PuzzleId``, ``FEN``, ``Moves`` and ``Rating``.
        variant: Graph variant, ``"g0"``, ``"g1"`` or ``"g2"``.
        mobility: Passed to ``puzzle_to_graph``.
        processes: Worker processes; 1 builds in this process.
        with_rule_edges: Passed to ``puzzle_to_graph`` (``False`` for H1).
        branch_policy: Passed to ``puzzle_to_graph`` (G2 only).

    Returns:
        List of graphs, in the order of ``rows``.
    """
    records = rows[["PuzzleId", "FEN", "Moves", "Rating"]].to_dict("records")
    jobs = [(record, variant, mobility, with_rule_edges, branch_policy) for record in records]
    bar = dict(total=len(jobs), desc=f"building {variant} graphs", unit="graph", mininterval=10)
    if processes > 1:
        with Pool(processes) as pool:
            return [pickle.loads(blob) for blob in tqdm(pool.imap(_build_pickled, jobs, chunksize=256), **bar)]
    return [puzzle_to_graph(*job) for job in tqdm(jobs, **bar)]


# Caches with more graphs than this are built and saved in parts of this size,
# so that building never holds more than one part's graphs in memory.
CACHE_PART_SIZE = 10_000


def compact_graph(data: HeteroData) -> HeteroData:
    """Store a graph's features as float16 and its edge indices as int32 (in place).

    Every node and edge feature is a small integer (one-hots, counts, board
    offsets, time steps, piece values, material balance), which float16
    stores exactly, so this halves a cache's size without changing any value.
    ``PuzzleGraphs.get`` converts back to float32 and int64. ``y`` (ratings
    above 2048 are not exact in float16) is left as it is.

    Args:
        data: A graph from ``puzzle_to_graph``.

    Returns:
        The same graph object.

    Raises:
        AssertionError: If a feature is not an integer below 2048 in size,
            i.e. would not survive the conversion exactly.
    """
    x = data[PIECE].x
    for name, values in [("x", x)] + [(str(et), data[et].edge_attr) for et in EDGE_TYPES]:
        largest = float(values.abs().max()) if values.numel() else 0.0
        assert torch.equal(values, values.round()) and largest < 2048, f"{name} is not exactly compactable"
    data[PIECE].x = x.half()
    for edge_type in EDGE_TYPES:
        data[edge_type].edge_attr = data[edge_type].edge_attr.half()
        data[edge_type].edge_index = data[edge_type].edge_index.int()
    data[MEMBERSHIP_EDGE].edge_index = data[MEMBERSHIP_EDGE].edge_index.int()
    return data


def _expand_graph(data: HeteroData) -> HeteroData:
    """Undo ``compact_graph``: float32 features, int64 edge indices (no-op if already so)."""
    data[PIECE].x = data[PIECE].x.float()
    for edge_type in EDGE_TYPES:
        data[edge_type].edge_attr = data[edge_type].edge_attr.float()
        data[edge_type].edge_index = data[edge_type].edge_index.long()
    data[MEMBERSHIP_EDGE].edge_index = data[MEMBERSHIP_EDGE].edge_index.long()
    return data


class PuzzleGraphs(InMemoryDataset):
    """Puzzle graphs collated into one block of tensors, loaded from a cache file.

    Indexing returns one ``HeteroData`` graph (in float32/int64, whatever the
    storage); the dataset works with PyG's ``DataLoader``. Create caches with
    ``load_or_build_graphs``.

    Args:
        path: A file written by ``InMemoryDataset.save`` (see
            ``load_or_build_graphs``).
        transform: Optional function applied to each graph when it is
            accessed.
        mmap: Map the file's tensors instead of reading them into memory
            (see "Caches larger than memory" in the module docstring).
    """

    def __init__(self, path, transform=None, mmap: bool = False):
        """Load the cache file, memory-mapped if ``mmap`` (arguments as in the class docstring)."""
        super().__init__(root=None, transform=transform)
        self.mapped = mmap
        if mmap:
            self._load_mapped(path)
        else:
            self.load(str(path), data_cls=HeteroData)

    def _load_mapped(self, path) -> None:
        """Like ``InMemoryDataset.load``, but with the file's tensors memory-mapped.

        ``torch.load(..., mmap=True)`` maps the tensor storage of the file
        instead of reading it, so loading takes almost no memory; pages are
        read when a graph is cut out. ``weights_only=False`` because the file
        also holds the data class; these are our own cache files.

        Args:
            path: A file written by ``InMemoryDataset.save``.
        """
        data, self.slices, data_cls = torch.load(str(path), mmap=True, weights_only=False)
        self.data = data_cls.from_dict(data)

    def __getstate__(self) -> dict:
        """Pickle the dataset as usual, unless it is memory-mapped.

        Spawned ``DataLoader`` workers (macOS, Windows) receive the dataset
        pickled, which would copy every mapped tensor into memory, the very
        thing mapping avoids. Forked workers (Linux) inherit the mapping and
        never pickle the dataset.

        Returns:
            The instance's attributes.

        Raises:
            RuntimeError: If the dataset is memory-mapped.
        """
        if self.__dict__.get("mapped"):
            raise RuntimeError(
                "a memory-mapped graph cache works only with forked DataLoader workers (Linux); "
                "load it without mmap here (see 'Caches larger than memory' in tactigraph/graphs.py)"
            )
        return self.__dict__.copy()

    @property
    def puzzle_ids(self) -> list:
        """The puzzle IDs of the graphs, in dataset order."""
        ids = self._data.puzzle_id
        return [ids] if isinstance(ids, str) else list(ids)  # a single collated graph keeps a plain string

    def get(self, idx: int) -> HeteroData:
        """Return one graph, cut out of the collated tensors on every call.

        PyG's default ``InMemoryDataset.get`` also keeps a copy of every graph
        it has returned. That adds the whole dataset's size again after one
        epoch, and with ``DataLoader`` workers every worker fills its own copy,
        which exhausted memory within two epochs. Not caching costs nothing
        noticeable, because cutting a graph out is cheap.

        Args:
            idx: Index of the graph.

        Returns:
            The graph as a ``HeteroData``.
        """
        if self.slices is None:  # PyG stores a one-graph dataset without slices
            return _expand_graph(copy.copy(self._data))
        graph = separate(cls=self._data.__class__, batch=self._data, idx=idx, slice_dict=self.slices, decrement=False)
        return _expand_graph(graph)

    @property
    def parts(self) -> list:
        """The collated blocks of graphs (just this dataset; see ``PuzzleGraphParts``)."""
        return [self]


class PuzzleGraphParts(torch.utils.data.ConcatDataset):
    """A cache saved in several parts (``CACHE_PART_SIZE`` graphs each), read as one dataset.

    Works like ``PuzzleGraphs``: indexing returns one graph, it works with
    PyG's ``DataLoader``, ``puzzle_ids`` lists the IDs in order, and ``parts``
    gives the underlying ``PuzzleGraphs`` blocks (for statistics computed
    over the collated tensors).

    Args:
        paths: The part files, in order.
        mmap: Memory-map the parts instead of reading them into memory.
    """

    def __init__(self, paths: list, mmap: bool = False):
        """Open every part as a ``PuzzleGraphs`` and chain them in order."""
        super().__init__([PuzzleGraphs(path, mmap=mmap) for path in paths])

    @property
    def parts(self) -> list:
        """The ``PuzzleGraphs`` blocks, in order."""
        return list(self.datasets)

    @property
    def puzzle_ids(self) -> list:
        """The puzzle IDs of all graphs, in dataset order."""
        return [puzzle_id for part in self.datasets for puzzle_id in part.puzzle_ids]


def graph_cache_path(
    split: str,
    n: int,
    variant: str,
    mobility: bool = True,
    cache_dir=CACHE_DIR,
    with_rule_edges: bool = True,
    branch_policy: str = "forcing",
) -> Path:
    """Return where the graphs of one puzzle sample are cached.

    The folder name holds the dataset revision, the split version and the
    builder version, so graphs built from other data or by older code are
    never reused; the file name holds the variant, the ablation switches
    (``_nomob``, ``_norule``), the branch policy of G2 graphs (``_random`` or
    ``_allreplies`` when it is not the default Forcing), the split and the
    sample size.

    Args:
        split: Split name, e.g. ``"train"``.
        n: Sample size (the first n puzzles of ``select_puzzles``).
        variant: Graph variant.
        mobility: Whether the mobility columns are filled.
        cache_dir: Root cache folder.
        with_rule_edges: Whether the rule relations are kept (``False``: H1).
        branch_policy: G2's branch policy.

    Returns:
        Path of the cache file.
    """
    folder = Path(cache_dir) / f"{LABEL_REVISION[:12]}_split{SPLIT_VERSION}_builder{BUILDER_VERSION}"
    switches = ("" if mobility else "_nomob") + ("" if with_rule_edges else "_norule")
    switches += f"_{branch_policy}" if variant == "g2" and branch_policy != "forcing" else ""
    return folder / f"{variant}{switches}_{split}_{n}.pt"


def _build_cache_part(
    rows: pd.DataFrame,
    part_path: Path,
    variant: str,
    mobility: bool,
    processes: int,
    with_rule_edges: bool,
    branch_policy: str,
) -> None:
    """Build one part of a graph cache and save it, compacted (run in a child process).

    Called by ``load_or_build_graphs`` in a forked child process that exits
    afterwards, which returns all of the part's memory to the system. The
    part is written to a temporary name first and renamed when complete, so
    an interrupted build never leaves a half-written part.

    Args:
        rows: The part's puzzles (at most ``CACHE_PART_SIZE``).
        part_path: Where to save the part.
        variant, mobility, processes, with_rule_edges, branch_policy: As in
            ``build_graphs``.
    """
    # A forked child must not use the OpenMP thread pool it inherited: if the
    # parent had already run multi-threaded torch operations, the child's first
    # parallel region (e.g. collating the part for saving) deadlocks. PyTorch's
    # DataLoader workers guard against this the same way.
    torch.set_num_threads(1)
    graphs = build_graphs(rows, variant, mobility, processes, with_rule_edges, branch_policy)
    unfinished = part_path.with_suffix(".unfinished")
    InMemoryDataset.save([compact_graph(graph) for graph in graphs], str(unfinished))
    unfinished.replace(part_path)


def load_or_build_graphs(
    rows: pd.DataFrame,
    split: str,
    variant: str,
    mobility: bool = True,
    processes: int = 1,
    cache_dir=CACHE_DIR,
    with_rule_edges: bool = True,
    branch_policy: str = "forcing",
    mmap: bool = False,
) -> PuzzleGraphs | PuzzleGraphParts:
    """Load a sample's graphs from the cache, building and caching them first if needed.

    Args:
        rows: The puzzle sample, e.g. ``select_puzzles(table, "train", n=TRAIN_SAMPLE)``.
        split: Its split name (part of the cache file name).
        variant: Graph variant, ``"g0"``, ``"g1"`` or ``"g2"``.
        mobility: Passed to ``puzzle_to_graph``.
        processes: Worker processes for building.
        cache_dir: Root cache folder.
        with_rule_edges: Passed to ``puzzle_to_graph`` (``False`` for H1).
        branch_policy: Passed to ``puzzle_to_graph`` (G2 only).
        mmap: Memory-map the cache instead of reading it into memory, for
            caches larger than memory (see the module docstring; Linux only).

    Returns:
        The graphs, in the order of ``rows``: a ``PuzzleGraphs`` for a cache
        in one file, or a ``PuzzleGraphParts`` for one saved in parts.

    Raises:
        AssertionError: If a cached file holds other puzzles than ``rows``.

    A cache is one file when it was built in one go (all G0/G1 caches so far);
    new caches with more than ``CACHE_PART_SIZE`` graphs are built, compacted
    (``compact_graph``) and saved part by part, with a manifest
    (``<name>.parts.json``) written last, so a cache is only used once every
    part exists.
    """
    path = graph_cache_path(split, len(rows), variant, mobility, cache_dir, with_rule_edges, branch_policy)
    manifest = path.with_suffix(".parts.json")
    if path.exists():
        dataset = PuzzleGraphs(path, mmap=mmap)
    else:
        if not manifest.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part_paths = []
            for start in range(0, len(rows), CACHE_PART_SIZE):
                part_path = path.with_name(f"{path.stem}.part{start // CACHE_PART_SIZE}.pt")
                if not part_path.exists():
                    # Each part is built in a short-lived child process, so this
                    # process never holds graphs. Built in this process, the parts'
                    # freed tensors stayed in its heap (11 GB after 10 G2 parts),
                    # and every part's workers were forked from it (23 GB in all
                    # with 12 workers, 2026-11-02).
                    part_rows = rows.iloc[start : start + CACHE_PART_SIZE]
                    args = (part_rows, part_path, variant, mobility, processes, with_rule_edges, branch_policy)
                    child = multiprocessing.get_context("fork").Process(target=_build_cache_part, args=args)
                    child.start()
                    child.join()
                    if child.exitcode != 0:
                        raise RuntimeError(f"building {part_path.name} failed (exit code {child.exitcode})")
                part_paths.append(part_path.name)
            manifest.write_text(json.dumps({"parts": part_paths, "graphs": len(rows)}) + "\n")
        part_names = json.loads(manifest.read_text())["parts"]
        dataset = PuzzleGraphParts([path.parent / name for name in part_names], mmap=mmap)
    expected = rows["PuzzleId"].astype(str).tolist()
    assert dataset.puzzle_ids == expected, f"{path} holds other puzzles; delete it to rebuild"
    return dataset


def graph_statistics(data: HeteroData) -> dict:
    """Size and reach of one graph, for the pilot.

    Hop distances are measured on the undirected union of all message-passing
    relations (as the model sees it: every relation has a reverse), between
    pairs of piece nodes that are connected at all. A model with L layers
    lets information travel L hops before pooling, so the share of pairs
    farther than 3 hops tells whether a 4th layer could matter.

    Args:
        data: A graph from ``puzzle_to_graph``.

    Returns:
        Dict with ``positions``, ``pieces``, ``edges`` (all relations,
        reverses included), one ``edges_<relation>`` count per forward
        relation, ``mean_hops`` and ``share_beyond_3_hops`` /
        ``share_beyond_4_hops`` among connected piece pairs, and
        ``disconnected_share`` (pairs with no path at all).
    """
    num_nodes = data[PIECE].num_nodes
    stats = {"positions": data[POSITION].num_nodes, "pieces": num_nodes}
    sources, targets = [], []
    for rel in RELATIONS:
        index = data[PIECE, rel, PIECE].edge_index
        stats[f"edges_{rel}"] = index.size(1)
        sources.append(index[0])
        targets.append(index[1])
    stats["edges"] = 2 * sum(stats[f"edges_{rel}"] for rel in RELATIONS)
    source, target = torch.cat(sources).numpy(), torch.cat(targets).numpy()
    adjacency = coo_matrix((np.ones(len(source)), (source, target)), shape=(num_nodes, num_nodes))
    hops = shortest_path(adjacency, directed=False, unweighted=True)
    pairs = hops[np.triu_indices(num_nodes, k=1)]
    connected = pairs[np.isfinite(pairs)]
    stats["mean_hops"] = float(connected.mean()) if len(connected) else 0.0
    stats["share_beyond_3_hops"] = float((connected > 3).mean()) if len(connected) else 0.0
    stats["share_beyond_4_hops"] = float((connected > 4).mean()) if len(connected) else 0.0
    stats["disconnected_share"] = float(1 - len(connected) / len(pairs)) if len(pairs) else 0.0
    return stats


def run_pilot(
    rows: pd.DataFrame, variants=("g0", "g1", "g2"), processes: int = 1, timing_sample: int = 500
) -> pd.DataFrame:
    """Measure graph sizes, build speed, memory and hop distances on a sample.

    Args:
        rows: The pilot puzzles (e.g. the first 5,000 of the training sample).
        variants: Graph variants to measure.
        processes: Worker processes for building the whole sample.
        timing_sample: How many puzzles to build in a single process to
            measure the build time per graph.

    Returns:
        One row per variant and statistic (``mean``, ``median``, ``p95``,
        ``max`` of each ``graph_statistics`` entry), plus the measured
        ``ms_per_graph`` (one process), ``seconds_parallel`` (the whole sample
        with ``processes`` workers) and ``bytes_per_graph`` (size of the
        collated tensors, which is what a cache holds in memory and on disk).
    """
    tables = []
    for variant in variants:
        start = time.perf_counter()
        for _, row in rows.head(timing_sample).iterrows():
            puzzle_to_graph(row, variant)
        ms_per_graph = 1000 * (time.perf_counter() - start) / min(timing_sample, len(rows))
        start = time.perf_counter()
        graphs = build_graphs(rows, variant, processes=processes)
        seconds_parallel = time.perf_counter() - start
        collated, _ = InMemoryDataset.collate(graphs)
        num_bytes = sum(
            value.numel() * value.element_size()
            for store in collated.stores
            for value in store.values()
            if torch.is_tensor(value)
        )
        stats = pd.DataFrame([graph_statistics(graph) for graph in graphs])
        table = stats.describe(percentiles=[0.5, 0.95]).loc[["mean", "50%", "95%", "max"]].T
        table.columns = ["mean", "median", "p95", "max"]
        table.loc["ms_per_graph"] = ms_per_graph
        table.loc["seconds_parallel"] = seconds_parallel
        table.loc["bytes_per_graph"] = num_bytes / len(graphs)
        tables.append(table.assign(variant=variant))
    return pd.concat(tables).rename_axis("statistic").reset_index().set_index(["variant", "statistic"])


# ---------------------------------------------------------------------------
# Random graphs with the real schema (for building the model before the data)
# ---------------------------------------------------------------------------


def _sample_piece_in(position_ids, first_piece, pieces_per_position, generator):
    """Pick one random piece (node index) from each of the given positions.

    Args:
        position_ids: Long tensor [k] of position indices.
        first_piece: Long tensor [num_positions], node index of each
            position's first piece.
        pieces_per_position: Long tensor [num_positions], piece counts.
        generator: ``torch.Generator`` or ``None``.

    Returns:
        Long tensor [k] of node indices, the i-th lying in ``position_ids[i]``.
    """
    counts = pieces_per_position[position_ids]
    offset = (torch.rand(len(position_ids), generator=generator) * counts).long()
    return first_piece[position_ids] + offset


def make_dummy_graph(variant: str = "g1", seed: int | None = None) -> HeteroData:
    """Return a random graph with the real schema, for testing the model.

    The content is noise, but the structure matches what ``puzzle_to_graph``
    produces: the same node and edge types, feature widths and dtypes, rule
    edges that stay inside one position, temporal edges that cross positions,
    and branch positions only for ``"g2"`` (where a graph may still have none,
    so the "no branches" path of the readout gets exercised).

    Args:
        variant: One of ``GRAPH_VARIANTS``; controls how many positions exist.
        seed: Seed for reproducible graphs; ``None`` uses torch's global RNG.

    Returns:
        A ``HeteroData`` graph following the schema in the module docstring.
    """
    if variant not in GRAPH_VARIANTS:
        raise ValueError(f"variant must be one of {GRAPH_VARIANTS}, got {variant!r}")
    gen = None if seed is None else torch.Generator().manual_seed(seed)

    # Main line s_-1, s_0, ..., s_T. G0 stops at s_0; otherwise the solution
    # has an odd number of plies T, since the solver moves first and last.
    num_plies = 0 if variant == "g0" else 2 * int(torch.randint(0, 3, (), generator=gen)) + 1
    num_main = 2 + num_plies
    num_branch = int(torch.randint(0, 7, (), generator=gen)) if variant == "g2" else 0
    num_positions = num_main + num_branch
    is_branch = torch.arange(num_positions) >= num_main
    time_step = torch.cat(
        [
            torch.arange(-1, num_main - 1),
            torch.randint(1, num_main, (num_branch,), generator=gen),
        ]
    ).float()

    # Pieces: each position owns a contiguous block of nodes.
    pieces_per_position = torch.randint(4, 17, (num_positions,), generator=gen)
    num_pieces = int(pieces_per_position.sum())
    first_piece = torch.cumsum(pieces_per_position, dim=0) - pieces_per_position
    position = torch.repeat_interleave(torch.arange(num_positions), pieces_per_position)
    piece_type = torch.randint(0, len(PIECE_TYPES), (num_pieces,), generator=gen)
    side = torch.randint(0, 2, (num_pieces,), generator=gen)
    file = torch.randint(0, 8, (num_pieces,), generator=gen)
    rank = torch.randint(0, 8, (num_pieces,), generator=gen)

    edges = {}  # relation name -> (edge_index [2, E], edge_attr [E, d])

    # Rule edges join two different pieces of the same position; their
    # attribute is the board offset (delta file, delta rank).
    for rel in RULE_RELATIONS:
        src = torch.randint(0, num_pieces, (2 * num_pieces,), generator=gen)
        dst = _sample_piece_in(position[src], first_piece, pieces_per_position, gen)
        edge_index = torch.unique(torch.stack([src, dst])[:, src != dst], dim=1)
        src, dst = edge_index
        offset = torch.stack([file[dst] - file[src], rank[dst] - rank[src]], dim=1)
        edges[rel] = (edge_index, offset.float())

    # Identity edges join copies of a piece in two different positions,
    # pointing forward in time; their attribute is the time gap.
    src = torch.randint(0, num_pieces, (num_pieces,), generator=gen)
    other = torch.randint(0, num_positions, (num_pieces,), generator=gen)
    dst = _sample_piece_in(other, first_piece, pieces_per_position, gen)
    keep = time_step[position[src]] != time_step[position[dst]]
    src, dst = src[keep], dst[keep]
    forward = time_step[position[dst]] > time_step[position[src]]
    src, dst = torch.where(forward, src, dst), torch.where(forward, dst, src)
    time_gap = time_step[position[dst]] - time_step[position[src]]
    edges["identity"] = (torch.stack([src, dst]), time_gap.unsqueeze(1))

    # Move edges: one per position after the first, from a piece in the parent
    # position (the previous one on the main line, any main-line position
    # after s_-1 for a branch) to its copy after the move.
    child = torch.arange(1, num_positions)
    branch_parent = torch.randint(1, num_main, (num_positions - 1,), generator=gen)
    parent = torch.where(is_branch[child], branch_parent, child - 1)
    src = _sample_piece_in(parent, first_piece, pieces_per_position, gen)
    dst = _sample_piece_in(child, first_piece, pieces_per_position, gen)
    num_moves = num_positions - 1
    capture = torch.randint(0, 2, (num_moves, 1), generator=gen)
    move_attr = torch.cat(
        [
            F.one_hot(torch.randint(0, len(MOVE_TYPES), (num_moves,), generator=gen), len(MOVE_TYPES)),
            capture,
            capture * torch.randint(1, 10, (num_moves, 1), generator=gen),  # captured value
            torch.randint(0, 2, (num_moves, 1), generator=gen),  # check
            torch.randint(0, 2, (num_moves, 1), generator=gen),  # mate
            torch.randint(-9, 10, (num_moves, 1), generator=gen),  # material balance
        ],
        dim=1,
    )
    edges["move"] = (torch.stack([src, dst]), move_attr.float())

    # Node features, in NODE_FEATURES order. Degrees are counted from the rule
    # edges sampled above, so the features agree with the graph.
    degrees = []
    for rel in RULE_RELATIONS:
        src, dst = edges[rel][0]
        degrees += [degree(dst, num_pieces), degree(src, num_pieces)]  # in, out
    x = torch.cat(
        [
            F.one_hot(piece_type, len(PIECE_TYPES)),
            side.unsqueeze(1),
            F.one_hot(file, 8),
            F.one_hot(rank, 8),
            torch.tensor(PIECE_VALUES)[piece_type].unsqueeze(1),
            torch.stack(degrees, dim=1),
            torch.randint(0, 15, (num_pieces, NODE_FEATURES["mobility"]), generator=gen),
            time_step[position].unsqueeze(1),
            is_branch[position].unsqueeze(1),
        ],
        dim=1,
    ).float()
    assert x.size(1) == NODE_DIM, "x no longer matches NODE_FEATURES"

    data = HeteroData()
    data[PIECE].x = x
    data[POSITION].num_nodes = num_positions
    data[POSITION].is_branch = is_branch
    for rel, (edge_index, edge_attr) in edges.items():
        assert edge_attr.size(1) == EDGE_DIMS[PIECE, rel, PIECE], f"{rel} edge_attr no longer matches EDGE_FEATURES"
        data[PIECE, rel, PIECE].edge_index = edge_index
        data[PIECE, rel, PIECE].edge_attr = edge_attr
    add_reverse_edges(data)
    data[MEMBERSHIP_EDGE].edge_index = torch.stack([torch.arange(num_pieces), position])
    data.y = 400 + 2950 * torch.rand(1, generator=gen)  # ratings span 400-3,350
    data.puzzle_id = "dummy" if seed is None else f"dummy{seed}"
    return data
