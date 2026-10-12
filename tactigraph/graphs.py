"""Puzzle -> PyG ``HeteroData`` graph construction (owner: B).

Each puzzle becomes ONE heterogeneous graph holding every position it involves
(a "graph of graphs"): the setup transition s_-1 -> s_0, the solution line up
to s_T, and optionally branches at the solver's decisions.

Schema (the contract between ``graphs.py`` and ``model.py``)
-----------------------------------------------------------
Node types
    ``"piece"``     one node per piece *copy* (the same physical piece appears
                    once in every position it is on the board). Features
                    ``x`` of width ``NODE_DIM``, laid out as ``NODE_FEATURES``.
    ``"position"``  one node per board position. No ``x``; carries
                    ``is_branch`` (bool) so the readout can pool main-line and
                    branch positions with separate weights.

Message-passing relations (all ``piece -> piece``), listed in ``EDGE_TYPES``
    Rule edges, inside one position:   ``attacks``, ``defends``, ``xray``
    Temporal edges, across positions:  ``identity``, ``move``
    plus one ``rev_<name>`` relation for each, which gets its own weights.
    Every relation has ``edge_attr`` of width ``EDGE_DIMS[edge_type]``, laid
    out as ``EDGE_FEATURES``.

Readout relation (NOT message passing), ``MEMBERSHIP_EDGE``
    ``("piece", "in", "position")`` links each piece copy to its position.

Graph-level attributes
    ``y``          the puzzle's Glicko-2 rating, float tensor of shape [1].
    ``puzzle_id``  the Lichess puzzle id (str).

Every graph contains all node and edge types, even when a relation has no
edges (``edge_index`` of shape [2, 0]), so graphs always collate into batches.

Read sizes from the constants below instead of hard-coding them: the feature
layout is provisional until the real builder lands, and the model should
follow it automatically.
"""

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.utils import degree

# Which positions a graph includes: G0 = setup transition only, G1 = G0 plus
# the solution line, G2 = G1 plus branches at the solver's decisions.
GRAPH_VARIANTS = ("g0", "g1", "g2")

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

# Piece types in one-hot order, and their conventional values.
PIECE_TYPES = ("pawn", "knight", "bishop", "rook", "queen", "king")
PIECE_VALUES = (1, 3, 3, 5, 9, 0)

# Who plays a move, in one-hot order (an edge feature of ``move`` edges).
MOVE_TYPES = ("solution", "opponent", "alternative", "reply")

# Columns of data["piece"].x, in order: feature name -> width.
NODE_FEATURES = {
    "piece_type": len(PIECE_TYPES),  # one-hot
    "side": 1,  # 1 = solver's piece, 0 = opponent's
    "file": 8,  # one-hot
    "rank": 8,  # one-hot
    "value": 1,
    "degree": 2 * len(RULE_RELATIONS),  # (in, out) for each rule relation
    "time_step": 1,  # -1 for s_-1, 0 for s_0, ...
    "is_branch": 1,  # 1 if the piece's position is off the main line
}
NODE_DIM = sum(NODE_FEATURES.values())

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


def puzzle_to_graph(row, variant: str) -> HeteroData:
    """Build the solver-view graph of one puzzle.

    Args:
        row: One row of the puzzle table (a mapping or ``pandas.Series``) with
            the Lichess columns ``PuzzleId``, ``FEN``, ``Moves`` and
            ``Rating``. The first move in ``Moves`` is the opponent's setup
            move; the rest is the solution.
        variant: One of ``GRAPH_VARIANTS``.

    Returns:
        A ``HeteroData`` graph following the schema in the module docstring.
    """
    raise NotImplementedError(
        "puzzle_to_graph is not implemented yet; use make_dummy_graph() meanwhile."
    )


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
    """Return a random graph with the real schema, for building the model early.

    The content is noise, but the structure matches what ``puzzle_to_graph``
    will produce: the same node and edge types, feature widths and dtypes,
    rule edges that stay inside one position, temporal edges that cross
    positions, and branch positions only for ``"g2"`` (where a graph may still
    have none, so the "no branches" path of the readout gets exercised).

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

    # Identity edges join copies of a piece in two different positions; their
    # attribute is the time gap between those positions.
    src = torch.randint(0, num_pieces, (num_pieces,), generator=gen)
    other = torch.randint(0, num_positions, (num_pieces,), generator=gen)
    dst = _sample_piece_in(other, first_piece, pieces_per_position, gen)
    keep = position[src] != position[dst]
    src, dst = src[keep], dst[keep]
    time_gap = (time_step[position[dst]] - time_step[position[src]]).abs()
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
        data[PIECE, f"rev_{rel}", PIECE].edge_index = edge_index.flip(0)
        data[PIECE, f"rev_{rel}", PIECE].edge_attr = edge_attr
    data[MEMBERSHIP_EDGE].edge_index = torch.stack([torch.arange(num_pieces), position])
    data.y = 400 + 2950 * torch.rand(1, generator=gen)  # ratings span 400-3,350
    data.puzzle_id = "dummy" if seed is None else f"dummy{seed}"
    return data
