"""The relational graph transformer (TactiGraph GNN) and its pooling.

The model reads one batch of puzzle graphs (``tactigraph.graphs`` schema) and
predicts one rating per puzzle:

1. **Input.** Node and edge features are standardized with fixed
   training-set statistics (``feature_statistics``), then each node's
   features are projected to the hidden width.
2. **Message passing.** ``num_layers`` relational transformer layers
   (``RelationalTransformerLayer``), each implementing the layer update,
   eq. (1)::

       h <- LayerNorm(h + ReLU(W0 h + sum_r sum_u alpha^r_vu (V_r h_u + E_r e_uv)))

   with one ``TransformerConv`` per relation in ``EDGE_TYPES`` (attention is
   a softmax over each relation's neighbors separately; the edge features
   enter both the attention scores and the messages) and a root weight W0
   shared across relations.
3. **Pooling.** A gated sum (``GatedSumPool``) pools the piece copies of each
   position into a position vector, then the main-line positions and the
   branch positions into two graph vectors with separate weights (the branch
   vector is zero when a graph has no branches, as in G0 and G1).
4. **Head.** ``y_hat = mu + s_y * MLP([main || branch])``, where mu and s_y
   are the training mean and standard deviation of the ratings, so the MLP
   works on standardized ratings.

Typical use::

    from torch_geometric.loader import DataLoader
    from tactigraph.model import TactiGraphGNN, count_parameters, feature_statistics

    model = TactiGraphGNN(
        hidden=128, num_layers=4, heads=4,
        target_mean=1548.0, target_sd=395.0,
        feature_stats=feature_statistics(train_graphs),
    )
    batch = next(iter(DataLoader(train_graphs, batch_size=128)))
    ratings = model(batch)            # tensor [128] of predicted ratings
    print(count_parameters(model))

``tactigraph.train.train_model`` trains it; ``run.py --model gnn`` does
everything end to end.

Architecture variants (``run.py --arch``; the defaults give the model
described above):

* ``relation_aggr``: how the per-relation messages are combined, ``"sum"``
  (default, eq. (1)), ``"mean"`` or ``"max"`` (the main reported runs, the
  ``-aggrmax`` ones, use ``"max"``).
* ``conv``: ``"transformer"`` (default) or ``"gatv2"``, a GATv2 attention per
  relation (edge features in the attention scores only), or
  ``"homogeneous"``: one ``TransformerConv`` over all edges at once, the
  relation type becoming part of the edge features (``merge_relations``), so
  a piece attends over all its neighbors in one softmax instead of one per
  relation (``relation_aggr`` then has no effect).
* ``jumping_knowledge``: pool the concatenation of every layer's piece
  embeddings (projected back to the hidden width) instead of only the last
  layer's.

Position inputs (``position_input``; ``run.py --position-input``): ``"graph"``
(default) builds each position vector by pooling the position's piece nodes;
``"hybrid"`` adds a learned projection of frozen Maia-2's embedding of that
position (``data["position"].maia``, from ``tactigraph.hybrid``); ``"maia"``
uses the projection alone and has no piece message passing (the control for
the hybrid).

Move probabilities (``move_maia_levels``; ``run.py --move-maia``): the
``move`` edges and their reverses get extra features, Maia-2's log-probability
of the move at each of a few skill levels (``data[...].maia``, from
``tactigraph.hybrid.WithMoveProbabilities``), standardized with training
statistics and appended to the move edges' own features, so attention and
messages along a move see how likely a human is to play it.

Input ablations (``run.py --ablation nomob | nodeg | notime``):
``masked_features`` names node-feature groups of ``NODE_FEATURES`` (e.g.
``("degree",)``) whose columns are set to zero after standardization, so the
model never sees them; the graphs themselves are unchanged. The mask is fixed,
not learned, and is not saved in checkpoints (the run's ``settings.json``
records it).

Parameter counts: PyG's ``TransformerConv`` allocates ``lin_skip`` weights
even with ``root_weight=False`` and never uses them (they get no gradient), so
``count_parameters`` leaves them out.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv, HeteroConv, TransformerConv
from torch_geometric.utils import scatter

from tactigraph.graphs import (
    EDGE_DIMS,
    EDGE_TYPES,
    MEMBERSHIP_EDGE,
    NODE_DIM,
    NODE_FEATURES,
    MOVE_TYPES,
    NODE_SLICES,
    PIECE,
    POSITION,
)


def _buffer_name(edge_type: tuple) -> str:
    """Name of the buffers that hold one relation's edge-feature statistics."""
    return f"edge_{edge_type[1]}"


# Rows that column_mean_std converts to float64 at a time (at most about 300 MB
# for the widest features, the NODE_DIM node columns).
STATISTICS_CHUNK_ROWS = 1 << 20


def column_mean_std(blocks: list) -> tuple:
    """Mean and sample standard deviation of each column of several row blocks, as if stacked.

    The blocks are read chunk by chunk (``STATISTICS_CHUNK_ROWS`` rows) and
    their moments merged in float64 with the pairwise update of Chan et al.,
    so memory stays small however many rows there are; stacking a 300k-graph
    G2 cache in float32 to compute the same numbers took about 30 GB. Columns
    with a standard deviation of at most 1e-6 (constant ones) get 1.

    Args:
        blocks: Tensors ``[rows_k, d]`` with the same ``d`` (any dtype, e.g.
            the float16 of compact caches; memory-mapped ones are fine).

    Returns:
        ``(mean [d], std [d])`` in float32; ``(zeros, ones)`` if there are no
        rows at all.
    """
    count, mean, m2 = 0, None, None
    for values in blocks:
        for start in range(0, values.size(0), STATISTICS_CHUNK_ROWS):
            chunk = values[start : start + STATISTICS_CHUNK_ROWS].double()
            n = chunk.size(0)
            chunk_mean = chunk.mean(dim=0)
            chunk_m2 = ((chunk - chunk_mean) ** 2).sum(dim=0)
            if count == 0:
                count, mean, m2 = n, chunk_mean, chunk_m2
            else:  # merge (count, mean, m2) with the chunk's
                delta = chunk_mean - mean
                total = count + n
                mean = mean + delta * (n / total)
                m2 = m2 + chunk_m2 + delta**2 * (count * n / total)
                count = total
    width = blocks[0].size(1)
    if count == 0:
        return torch.zeros(width), torch.ones(width)
    # one row has no spread (torch.std would give NaN); it is treated as constant
    std = (m2 / (count - 1)).sqrt() if count > 1 else torch.zeros_like(m2)
    return mean.float(), torch.where(std > 1e-6, std, torch.ones_like(std)).float()


# Width of the merged edge features of conv="homogeneous": the relation's
# one-hot, then its own features padded with zeros to the widest relation's.
MERGED_EDGE_DIM = len(EDGE_TYPES) + max(EDGE_DIMS.values())


def merge_relations(edge_index_dict: dict, edge_attr_dict: dict) -> tuple:
    """Merge every relation into one edge set, the relation type becoming part of the edge features.

    Used by ``conv="homogeneous"``: one attention over all of a piece's
    neighbors, as if the graph had a single edge type.

    Args:
        edge_index_dict: ``edge_type -> edge_index`` for the relations in
            ``EDGE_TYPES``.
        edge_attr_dict: ``edge_type -> edge_attr`` (already standardized).

    Returns:
        ``(edge_index [2, E], edge_attr [E, MERGED_EDGE_DIM])``: the edges of
        all relations in ``EDGE_TYPES`` order; each edge's features are the
        one-hot of its relation followed by its own features, zero-padded.
    """
    width = max(EDGE_DIMS.values())
    indices, attrs = [], []
    for i, edge_type in enumerate(EDGE_TYPES):
        index, attr = edge_index_dict[edge_type], edge_attr_dict[edge_type]
        one_hot = torch.zeros(index.size(1), len(EDGE_TYPES), device=attr.device, dtype=attr.dtype)
        one_hot[:, i] = 1.0
        indices.append(index)
        attrs.append(torch.cat([one_hot, F.pad(attr, (0, width - attr.size(1)))], dim=1))
    return torch.cat(indices, dim=1), torch.cat(attrs)


# The relations that carry Maia-2's move probabilities (move_maia_levels).
MOVE_RELATIONS = ((PIECE, "move", PIECE), (PIECE, "rev_move", PIECE))
MOVE_EDGE = MOVE_RELATIONS[0]

# Puzzle-level summary of the move probabilities (maia_summary, an exploration):
# per skill level, the solver's main-line surprise (-log p: sum, mean, max), the
# opponent's mean surprise, the most likely and the total probability of the
# selected wrong alternatives, and that maximum minus the probability of the
# least likely solution move; then log(1 + count) of solution moves and of alternatives.
SUMMARY_PER_LEVEL = 7
SUMMARY_SHARED = 2


def maia_summary_features(batch, levels: int) -> torch.Tensor:
    """Puzzle-level statistics of Maia-2's move probabilities (``SUMMARY_PER_LEVEL`` per level).

    Uses the raw move-type one-hot of the move edges (solution, opponent,
    alternative, reply) and the first ``levels`` columns of
    ``batch[MOVE_EDGE].maia`` (the log-probabilities). Groups without moves
    (e.g. no alternatives) give 0, which for the probability columns means
    "nothing tempting". The opponent's moves include the setup move.

    Args:
        batch: A batch of graphs carrying move probabilities.
        levels: Number of log-probability columns (skill levels).

    Returns:
        Float tensor [num_graphs, levels * SUMMARY_PER_LEVEL + SUMMARY_SHARED]:
        the seven statistics in the order listed above, each as ``levels``
        consecutive columns (one per skill level), then the two counts.
    """
    edge_index = batch[MOVE_EDGE].edge_index
    kind = batch[MOVE_EDGE].edge_attr[:, : len(MOVE_TYPES)].argmax(1)  # index into MOVE_TYPES
    log_p = batch[MOVE_EDGE].maia[:, :levels].float()
    graph = batch[PIECE].batch[edge_index[0]]
    n = batch.num_graphs

    def pool(mask, values, reduce):
        """Reduce the rows of ``values`` selected by ``mask`` per graph (0 for a graph with none)."""
        return scatter(values[mask], graph[mask], dim=0, dim_size=n, reduce=reduce)

    solution, opponent, alternative = (
        kind == MOVE_TYPES.index(name) for name in ("solution", "opponent", "alternative")
    )
    # Cap the surprise at 30 nats (p < 1e-13): such near-impossible moves count
    # alike, so a single one cannot dominate the sum and the maximum.
    surprise = (-log_p).clamp(max=30.0)
    probability = log_p.exp()
    least_likely_solution = (-pool(solution, surprise, "max")).exp()
    most_tempting = pool(alternative, probability, "max")
    per_level = [
        pool(solution, surprise, "sum"),
        pool(solution, surprise, "mean"),
        pool(solution, surprise, "max"),
        pool(opponent, surprise, "mean"),
        most_tempting,
        pool(alternative, probability, "sum"),
        most_tempting - least_likely_solution,
    ]
    ones = torch.ones(len(kind), 1, device=log_p.device)
    shared = [torch.log1p(pool(solution, ones, "sum")), torch.log1p(pool(alternative, ones, "sum"))]
    return torch.cat(per_level + shared, dim=1)


# How the position vectors are made (TactiGraphGNN's position_input).
POSITION_INPUTS = ("graph", "hybrid", "maia")
# Width of Maia-2's position embedding (data["position"].maia; see tactigraph.hybrid).
MAIA_EMBEDDING_DIM = 1024


def feature_statistics(graphs) -> dict:
    """Mean and standard deviation of every node and edge feature column.

    Computed once on the training graphs and stored in the model, so that the
    same fixed standardization applies to training, validation and test
    graphs. Columns that never vary (e.g. the branch flag in G0/G1) get a
    standard deviation of 1, so they are only centered. Uses
    ``column_mean_std``, so it needs little memory even for caches that are
    larger than memory and memory-mapped.

    Args:
        graphs: A ``tactigraph.graphs.PuzzleGraphs`` or ``PuzzleGraphParts``
            dataset (collated, possibly in compact storage), or a dataset
            wrapping one as ``.graphs`` (``tactigraph.hybrid.WithPositionEmbeddings``,
            ``WithMoveProbabilities``, or both).

    Returns:
        Dict with ``"node"`` -> ``(mean [NODE_DIM], std [NODE_DIM])`` and one
        ``edge_type`` -> ``(mean [d], std [d])`` per relation in
        ``EDGE_TYPES``.
    """
    while hasattr(graphs, "graphs"):  # unwrap WithPositionEmbeddings / WithMoveProbabilities (possibly both)
        graphs = graphs.graphs
    # every graph's tensors (a cache saved in parts has one block per part)
    blocks = [part._data for part in getattr(graphs, "parts", [graphs])]
    stats = {"node": column_mean_std([data[PIECE].x for data in blocks])}
    for edge_type in EDGE_TYPES:
        stats[edge_type] = column_mean_std([data[edge_type].edge_attr for data in blocks])
    return stats


class RelationalTransformerLayer(nn.Module):
    """One message-passing layer: per-relation attention, a shared root weight, residual and LayerNorm.

    Implements ``h <- LayerNorm(h + ReLU(W0 h + AGG over relations of
    TransformerConv_r(h)))``, where AGG is ``relation_aggr``: a sum in
    eq. (1) of the module docstring and the class default, a max in the
    reported models (the ``-aggrmax`` runs). Each relation's
    ``TransformerConv`` has ``heads`` attention heads of width
    ``hidden // heads`` (concatenated back to ``hidden``) and
    ``root_weight=False``: the self-connection is the one W0 shared by all
    relations, instead of one per relation. Dropout is applied to the update
    before the residual sum. Optionally a position-wise feed-forward block
    follows, as in a standard transformer layer (off by default, to match
    eq. (1)).

    Args:
        hidden: Hidden width (must be divisible by ``heads``).
        heads: Attention heads per relation.
        dropout: Dropout rate on the update (and inside the feed-forward block).
        feed_forward: Add the feed-forward block.
        relation_aggr: How the relations' messages are combined: ``"sum"``
            (eq. (1) of the module docstring), ``"mean"`` or ``"max"`` (the
            reported models, chosen on validation).
        conv: ``"transformer"`` (``TransformerConv``, eq. (1)),
            ``"gatv2"`` (``GATv2Conv``, an architecture variant) or
            ``"homogeneous"`` (one ``TransformerConv`` over the merged
            relations, see ``merge_relations``; ``relation_aggr`` is unused).
        extra_edge_dims: Extra edge-feature columns per relation (e.g. the
            move probabilities on ``MOVE_RELATIONS``); not for ``"homogeneous"``.

    Raises:
        ValueError: If ``hidden`` is not divisible by ``heads``, for an
            unknown ``relation_aggr`` or ``conv``, or for ``extra_edge_dims``
            with ``conv="homogeneous"``.
    """

    def __init__(
        self,
        hidden: int,
        heads: int,
        dropout: float,
        feed_forward: bool = False,
        relation_aggr: str = "sum",
        conv: str = "transformer",
        extra_edge_dims: dict | None = None,
    ):
        """Build the per-relation convolutions, the shared root weight W0 and the norms."""
        super().__init__()
        extra_edge_dims = extra_edge_dims or {}
        if extra_edge_dims and conv == "homogeneous":
            raise ValueError("extra edge features are not supported with conv='homogeneous'")
        if hidden % heads:
            raise ValueError(f"hidden ({hidden}) must be divisible by heads ({heads})")
        if relation_aggr not in ("sum", "mean", "max") or conv not in ("transformer", "gatv2", "homogeneous"):
            raise ValueError(f"unknown relation_aggr {relation_aggr!r} or conv {conv!r}")

        def make_conv(edge_type):
            """One relation's convolution, writing ``heads`` x ``hidden // heads`` features."""
            edge_dim = EDGE_DIMS[edge_type] + extra_edge_dims.get(edge_type, 0)
            if conv == "gatv2":
                return GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim, add_self_loops=False)
            return TransformerConv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim, root_weight=False)

        self.homogeneous = conv == "homogeneous"
        if self.homogeneous:  # one attention over the merged relations
            self.conv = TransformerConv(
                hidden, hidden // heads, heads=heads, edge_dim=MERGED_EDGE_DIM, root_weight=False
            )
        else:
            self.conv = HeteroConv(
                {edge_type: make_conv(edge_type) for edge_type in EDGE_TYPES}, aggr=relation_aggr
            )
        self.root = nn.Linear(hidden, hidden)  # W0, shared across relations
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = None
        if feed_forward:
            self.feed_forward = nn.Sequential(
                nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * hidden, hidden)
            )
            self.feed_forward_norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, edge_index_dict: dict, edge_attr_dict: dict) -> torch.Tensor:
        """Update the piece embeddings once.

        Args:
            h: Piece embeddings, float tensor [num_pieces, hidden].
            edge_index_dict: ``edge_type -> edge_index`` for the relations in
                ``EDGE_TYPES``.
            edge_attr_dict: ``edge_type -> edge_attr`` (standardized).

        Returns:
            The new embeddings, same shape as ``h``.
        """
        if self.homogeneous:
            messages = self.conv(h, *merge_relations(edge_index_dict, edge_attr_dict))
        else:
            messages = self.conv({PIECE: h}, edge_index_dict, edge_attr_dict=edge_attr_dict)[PIECE]
        h = self.norm(h + self.dropout(F.relu(self.root(h) + messages)))
        if self.feed_forward is not None:
            h = self.feed_forward_norm(h + self.dropout(self.feed_forward(h)))
        return h


class GatedSumPool(nn.Module):
    """Gated sum pooling: ``sum_v sigmoid(W_i h_v) * tanh(W_j h_v)`` over each group.

    The gate decides how much each element contributes; because it is a sum,
    the pooled vector also reflects how many elements a group has (a mean
    would hide that).

    Args:
        hidden: Width of the inputs and of the pooled vector.
    """

    def __init__(self, hidden: int):
        """Build the gate (W_i) and value (W_j) projections."""
        super().__init__()
        self.gate = nn.Linear(hidden, hidden)  # W_i
        self.value = nn.Linear(hidden, hidden)  # W_j

    def forward(self, h: torch.Tensor, group: torch.Tensor, num_groups: int) -> torch.Tensor:
        """Pool the rows of ``h`` by group.

        Args:
            h: Float tensor [n, hidden].
            group: Long tensor [n], the group of each row.
            num_groups: Number of groups (empty groups get a zero vector).

        Returns:
            Float tensor [num_groups, hidden].
        """
        gated = torch.sigmoid(self.gate(h)) * torch.tanh(self.value(h))
        return scatter(gated, group, dim=0, dim_size=num_groups, reduce="sum")


class TactiGraphGNN(nn.Module):
    """Relational graph transformer that predicts a puzzle's rating from its graph.

    Args:
        hidden: Hidden width, shared by every GNN variant we compare.
        num_layers: Number of ``RelationalTransformerLayer`` s.
        heads: Attention heads per relation.
        dropout: Dropout rate in the layers and the head.
        feed_forward: Add a feed-forward block to every layer.
        target_mean: Training mean of the ratings (mu).
        target_sd: Training standard deviation of the ratings (s_y).
        feature_stats: Output of ``feature_statistics`` on the training
            graphs; ``None`` leaves the features unscaled (for tests).
        relation_aggr: Passed to every layer (architecture variant).
        conv: Passed to every layer (architecture variant).
        jumping_knowledge: Pool all layers' piece embeddings (concatenated
            and projected back to ``hidden``) instead of the last layer's.
        masked_features: Names of node-feature groups (keys of
            ``NODE_FEATURES``, e.g. ``("degree",)``) whose columns are zeroed
            after standardization, for the input ablations; empty (default)
            uses every column.
        position_input: ``"graph"`` (default: pooled piece nodes),
            ``"hybrid"`` (pooled piece nodes plus a projection of Maia-2's
            position embedding) or ``"maia"`` (the projection only; no
            message passing, so the piece encoder and layers are not built).
            The last two need ``data["position"].maia`` on every graph.
        position_dim: Width of the Maia-2 embedding (``MAIA_EMBEDDING_DIM``).
        move_maia_levels: Number of Maia-2 move-probability columns appended
            to the move edges' features (0, the default, appends none). The
            graphs must then carry ``data[...].maia`` on ``MOVE_RELATIONS``.
        move_maia_stats: ``(mean, std)`` tensors [move_maia_levels] of the
            training log-probabilities, for standardization; ``None`` when the
            weights come from a checkpoint (which holds them).
        maia_summary_levels: If positive (an exploration), add a small MLP on
            ``maia_summary_features`` over that many log-probability columns,
            whose output is added to the standardized prediction; its last
            layer starts at zero, so training starts from the plain model.

    Raises:
        ValueError: If ``masked_features`` names a group not in
            ``NODE_FEATURES``, for an unknown ``position_input``, for move
            probabilities with ``position_input="maia"`` or ``conv="homogeneous"``,
            or for ``maia_summary_levels`` without ``move_maia_levels``.
    """

    def __init__(
        self,
        hidden: int = 128,
        num_layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        feed_forward: bool = False,
        target_mean: float = 0.0,
        target_sd: float = 1.0,
        feature_stats: dict | None = None,
        relation_aggr: str = "sum",
        conv: str = "transformer",
        jumping_knowledge: bool = False,
        masked_features: tuple = (),
        position_input: str = "graph",
        position_dim: int = MAIA_EMBEDDING_DIM,
        move_maia_levels: int = 0,
        move_maia_stats: tuple | None = None,
        maia_summary_levels: int = 0,
    ):
        """Store the scaling buffers and build the encoder, layers, pools and head."""
        super().__init__()
        if maia_summary_levels and not move_maia_levels:
            raise ValueError("maia_summary_levels needs the move probabilities (move_maia_levels)")
        if move_maia_levels and (position_input == "maia" or conv == "homogeneous"):
            raise ValueError("move probabilities need piece message passing with per-relation convolutions")
        self.move_maia_levels = move_maia_levels
        if move_maia_levels:  # standardization of the appended log-probabilities (saved with the weights)
            mean, std = move_maia_stats if move_maia_stats is not None else (None, None)
            self.register_buffer("move_maia_mean", torch.zeros(move_maia_levels) if mean is None else mean.float())
            self.register_buffer("move_maia_std", torch.ones(move_maia_levels) if std is None else std.float())
        if position_input not in POSITION_INPUTS:
            raise ValueError(f"position_input must be one of {POSITION_INPUTS}, got {position_input!r}")
        self.position_input = position_input
        unknown = sorted(set(masked_features) - set(NODE_FEATURES))
        if unknown:
            raise ValueError(f"masked_features must be keys of NODE_FEATURES, got {unknown}")
        # 1 for every input column the model sees, 0 for the masked groups.
        # Not persistent: checkpoints keep their keys, and settings.json records the mask.
        node_mask = torch.ones(NODE_DIM)
        for name in masked_features:
            node_mask[NODE_SLICES[name]] = 0.0
        self.register_buffer("node_mask", node_mask, persistent=False)
        # Fixed (not learned) input standardization and target scale, stored
        # as buffers so they are saved with the checkpoint.
        if feature_stats is None:
            feature_stats = {"node": (torch.zeros(NODE_DIM), torch.ones(NODE_DIM))}
            feature_stats.update({et: (torch.zeros(EDGE_DIMS[et]), torch.ones(EDGE_DIMS[et])) for et in EDGE_TYPES})
        self.register_buffer("node_mean", feature_stats["node"][0].float())
        self.register_buffer("node_std", feature_stats["node"][1].float())
        for edge_type in EDGE_TYPES:
            mean, std = feature_stats[edge_type]
            self.register_buffer(f"{_buffer_name(edge_type)}_mean", mean.float())
            self.register_buffer(f"{_buffer_name(edge_type)}_std", std.float())
        self.register_buffer("target_mean", torch.tensor(float(target_mean)))
        self.register_buffer("target_sd", torch.tensor(float(target_sd)))

        # Piece message passing and pooling (not built for position_input="maia").
        uses_graph = position_input != "maia"
        self.encoder = nn.Linear(NODE_DIM, hidden) if uses_graph else None
        self.layers = nn.ModuleList(
            RelationalTransformerLayer(
                hidden, heads, dropout, feed_forward, relation_aggr, conv,
                extra_edge_dims={edge_type: move_maia_levels for edge_type in MOVE_RELATIONS} if move_maia_levels else None,
            )
            for _ in range(num_layers if uses_graph else 0)
        )
        # Jumping knowledge: the readout sees every layer's embedding (the input
        # projection included), concatenated and projected back to ``hidden``.
        use_jk = jumping_knowledge and uses_graph
        self.jumping_knowledge = nn.Linear((num_layers + 1) * hidden, hidden) if use_jk else None
        self.piece_pool = GatedSumPool(hidden) if uses_graph else None  # pieces -> position vectors
        # Maia-2's embedding of each position -> a vector of the hidden width.
        self.position_proj = (
            nn.Sequential(nn.Linear(position_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
            if position_input != "graph"
            else None
        )
        self.main_pool = GatedSumPool(hidden)  # main-line positions -> graph vector
        self.branch_pool = GatedSumPool(hidden)  # branch positions -> graph vector
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.maia_summary_levels = maia_summary_levels
        self.summary = None
        if maia_summary_levels:
            width = maia_summary_levels * SUMMARY_PER_LEVEL + SUMMARY_SHARED
            self.summary = nn.Sequential(
                nn.BatchNorm1d(width, affine=False),  # standardizes the summary with running statistics
                nn.Linear(width, hidden // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden // 2, 1),
            )
            nn.init.zeros_(self.summary[-1].weight)
            nn.init.zeros_(self.summary[-1].bias)

    def forward(self, batch) -> torch.Tensor:
        """Predict the ratings of a batch of graphs.

        Args:
            batch: A batch from PyG's ``DataLoader`` over puzzle graphs (one
                ``HeteroData`` per puzzle, collated).

        Returns:
            Float tensor [num_graphs] of predicted ratings.
        """
        num_positions = batch[POSITION].num_nodes
        if self.position_input == "maia":  # the control: Maia-2's view of each position only
            positions = self.position_proj(batch[POSITION].maia.float())
        else:
            positions = self._pooled_pieces(batch, num_positions)
            if self.position_input == "hybrid":
                positions = positions + self.position_proj(batch[POSITION].maia.float())

        # Positions -> one main-line and one branch vector per graph.
        graph = batch[POSITION].batch
        is_branch = batch[POSITION].is_branch
        num_graphs = batch.num_graphs
        main = self.main_pool(positions[~is_branch], graph[~is_branch], num_graphs)
        branch = self.branch_pool(positions[is_branch], graph[is_branch], num_graphs)  # zero without branches
        standardized = self.head(torch.cat([main, branch], dim=1)).squeeze(1)
        if self.summary is not None:
            features = maia_summary_features(batch, self.maia_summary_levels)
            norm = self.summary[0]
            single = self.training and features.size(0) < 2  # BatchNorm cannot train on one graph: use its running statistics
            if single:
                norm.eval()
            standardized = standardized + self.summary(features).squeeze(1)
            if single:
                norm.train()
        return self.target_mean + self.target_sd * standardized

    def _pooled_pieces(self, batch, num_positions: int) -> torch.Tensor:
        """Message passing over the piece graph, then a gated sum of each position's pieces.

        Args:
            batch: A batch of puzzle graphs.
            num_positions: Number of position nodes in the batch.

        Returns:
            Float tensor [num_positions, hidden], one vector per position node.
        """
        x = (batch[PIECE].x - self.node_mean) / self.node_std * self.node_mask  # masked columns -> 0
        edge_index_dict = {edge_type: batch[edge_type].edge_index for edge_type in EDGE_TYPES}
        edge_attr_dict = {
            edge_type: (batch[edge_type].edge_attr - getattr(self, f"{_buffer_name(edge_type)}_mean"))
            / getattr(self, f"{_buffer_name(edge_type)}_std")
            for edge_type in EDGE_TYPES
        }
        if self.move_maia_levels:  # append the standardized move probabilities to the move edges' features
            for edge_type in MOVE_RELATIONS:
                maia = (batch[edge_type].maia.float() - self.move_maia_mean) / self.move_maia_std
                edge_attr_dict[edge_type] = torch.cat([edge_attr_dict[edge_type], maia], dim=1)
        h = self.encoder(x)
        layer_outputs = [h]
        for layer in self.layers:
            h = layer(h, edge_index_dict, edge_attr_dict)
            layer_outputs.append(h)
        if self.jumping_knowledge is not None:
            h = self.jumping_knowledge(torch.cat(layer_outputs, dim=1))

        # Pieces -> positions, along the membership edges.
        piece, position = batch[MEMBERSHIP_EDGE].edge_index
        return self.piece_pool(h[piece], position, num_positions)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters, leaving out weights the model never uses.

    Always leaves out ``TransformerConv``'s unused ``lin_skip`` weights, and
    any parameter whose name starts with one of the model's
    ``unused_parameter_prefixes`` (e.g. Maia-2's value head in B3).

    Args:
        model: Any module.

    Returns:
        The parameter count to report.
    """
    unused = tuple(getattr(model, "unused_parameter_prefixes", ()))
    return sum(
        p.numel()
        for name, p in model.named_parameters()
        if p.requires_grad and "lin_skip" not in name and not (unused and name.startswith(unused))
    )
