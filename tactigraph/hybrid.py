"""Hybrid inputs from frozen Maia-2: position embeddings and move probabilities.

The graph model (``tactigraph.model.TactiGraphGNN``) summarizes each position
of a puzzle by pooling its piece nodes. Maia-2 (``tactigraph.maia``) is a
model pretrained on a large corpus of human games. This module computes two
inputs from it for the graph model, with the pretrained weights frozen:

* position embeddings on the graph's position nodes
  (``load_or_build_position_embeddings``, ``WithPositionEmbeddings``;
  ``run.py --position-input``), described next;
* move probabilities on the graph's move edges: how likely a player of a
  given rating is to play each move (``load_or_build_move_probabilities``,
  ``move_log_probabilities``, ``WithMoveProbabilities``;
  ``run.py --move-maia``, the input of the G1 and G2 + move probabilities
  models), plus ``policy_statistics``, statistics of Maia-2's whole move
  distribution for an exploration (``run.py --exp policy``). See "Move
  probabilities at several skill levels" below.

Maia-2 summarizes a position in a 1024-dimensional vector of its own. This
module computes that vector for every position node of every graph,
including the branch positions of G2, which B3 never sees, and hands it to
the model as ``data["position"].maia``. ``TactiGraphGNN(position_input=...)``
then uses it:

* ``"hybrid"``: each position vector is the pooled piece graph plus a learned
  projection of Maia-2's vector;
* ``"maia"``: the projection alone, with no piece message passing (the
  control: does the graph add anything once Maia-2's knowledge is there?).

Typical use (``run.py --model gnn --position-input hybrid`` does this)::

    from tactigraph.graphs import load_or_build_graphs
    from tactigraph.hybrid import WithPositionEmbeddings, load_or_build_position_embeddings

    graphs = load_or_build_graphs(train, "train", "g2")
    table = load_or_build_position_embeddings(train, "train", "g2")
    train_set = WithPositionEmbeddings(graphs, table)   # graphs carry data["position"].maia

How a position is shown to Maia-2
---------------------------------
The positions are those of ``tactigraph.graphs.graph_positions``, the same
function and the same order the graph builder uses for its position nodes, so
the i-th embedding of a puzzle belongs to its i-th position node. Graph
positions are in the solver's view (the board mirrored when Black solves);
Maia-2 expects the side to move as White, so a position with Black to move is
mirrored (``chess.Board.mirror``: colors swapped, ranks flipped, castling and
en passant carried along), exactly as B3 does. Main-line positions therefore
get the same embedding B3's backbone would compute before fine-tuning. Both
skill inputs are B3's constant level (``tactigraph.maia.SKILL_CATEGORY``). The
backbone runs in eval mode (its BatchNorm uses the pretrained statistics), and
the embedding is the output of its last LayerNorm, captured by a forward hook,
as in B3. Embeddings are stored as float16.

Move probabilities at several skill levels
------------------------------------------
``move_log_probabilities`` asks Maia-2 a narrower question about each move of
a puzzle's graph: how likely is a player of a given rating to play it? For
every move (in move-edge order: the setup move, the solution and opponent
moves, then G2's alternatives and replies), the position it is played from is
shown to Maia-2 as above, and the log-probability of the move among the legal
moves (Maia-2's own masked softmax, as in ``maia2.inference``) is taken at
each of ``SKILL_LEVELS``, both skill inputs set to that level. The levels are
the same constants for every puzzle, so nothing about a puzzle's own rating
goes in; a move that strong players find and weaker players miss gets a
higher probability at 1900 than at 1100. B3 uses the same probability at one
level (its move surprise is minus the log of it over all moves).

``WithMoveProbabilities`` attaches them to a graph's ``move`` edges and their
reverses as ``data["piece", "move", "piece"].maia`` (float [moves, levels]),
which ``TactiGraphGNN(move_maia_levels=...)`` appends to those edges' features
(``run.py --move-maia``). Move edges are built in the order of the positions
they lead to, the order of the table, and reverse edges are the same edges
flipped, so row i belongs to edge i of both.

Caches
------
Embeddings are computed once per sample (about 20 positions per G2 puzzle,
2 KB each: 4.1 GB for 100k G2 training puzzles) and cached under
``cache/maia_positions/`` in a folder named like the graph caches plus
``EMBEDDING_VERSION`` and Maia-2's skill level, with the puzzle IDs and
per-puzzle offsets. Build them before loading the graphs (``run.py`` does):
building briefly holds the table twice, about 8 GB for the 100k G2 sample.
``WithPositionEmbeddings`` checks, for every graph it serves, that the puzzle
ID and the number of position nodes match the cached entry, so a misaligned
cache cannot pass silently.
"""

import multiprocessing
import time
from collections import deque
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from tactigraph.data import LABEL_REVISION, SPLIT_VERSION
from tactigraph.graphs import BRANCH_POLICIES, BUILDER_VERSION, GRAPH_VARIANTS, PIECE, POSITION, graph_positions
from tactigraph.maia import (
    ELO_DICT,
    MOVE_INDEX,
    SKILL_CATEGORY,
    SKILL_ELO,
    board_to_tensor,
    maia_backbone,
    map_to_category,
    mirror_move,
)

# Chunks a worker pool may encode ahead of the backbone, per worker process (see _in_order).
JOBS_AHEAD_PER_PROCESS = 2
# Width of Maia-2's position embedding (its last LayerNorm).
MAIA_EMBEDDING_DIM = 1024
# Version of the embedding content; bump it whenever the boards or the way they
# are embedded change, so older caches are never reused.
EMBEDDING_VERSION = 1
EMBEDDING_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "maia_positions"
# Puzzles per job handed to a worker process (about 20,000 G2 positions, 23 MB).
CHUNK_PUZZLES = 1_000
# Positions per forward pass of the backbone.
EMBED_BATCH = 1_024
# The move relation and its reverse (same edge order), which carry the move probabilities.
MOVE_EDGE = (PIECE, "move", PIECE)
REV_MOVE_EDGE = (PIECE, "rev_move", PIECE)
# Version of the move-probability content (separate from EMBEDDING_VERSION).
MOVE_PROBABILITY_VERSION = 1
# Skill levels (Elo) at which move_log_probabilities asks Maia-2 about each move.
SKILL_LEVELS = (1100, 1500, 1900)
# policy_statistics: the columns per level, and the bound on the margin (the margin of a lone legal move).
POLICY_STATISTICS = ("entropy", "margin", "log_rank")
MARGIN_CAP = 20.0
MOVE_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "maia_moves"


def maia_view(board: chess.Board) -> chess.Board:
    """The board as Maia-2 expects it: side to move as White (mirrored when Black is to move).

    The board is rebuilt from its FEN, as B3 and Maia-2's own preprocessing do:
    FEN keeps an en passant square only when an en passant capture is legal,
    while python-chess sets one after every double pawn push, and Maia-2 reads
    it as an input plane.
    """
    view = board.mirror() if board.turn == chess.BLACK else board
    return chess.Board(view.fen())


def position_boards(row, variant: str, branch_policy: str = "forcing") -> list:
    """Every position of a puzzle's graph, in position-node order, oriented for Maia-2.

    Args:
        row: A puzzle row (``PuzzleId``, ``FEN``, ``Moves``).
        variant: ``"g0"``, ``"g1"`` or ``"g2"``.
        branch_policy: For G2, ``"forcing"``, ``"random"`` or ``"allreplies"``.

    Returns:
        List of ``chess.Board``, one per position node, each with White to move.
    """
    return [maia_view(board) for board in graph_positions(row, variant, branch_policy)["boards"]]


def _encode_puzzles(job: tuple) -> tuple:
    """Worker: encode the positions of a chunk of puzzles as Maia-2 board tensors.

    Args:
        job: ``(records, variant, branch_policy)``, records being dicts with
            ``PuzzleId``, ``FEN`` and ``Moves``.

    Returns:
        ``(boards, counts)``: uint8 array [positions, 18, 8, 8] (Maia-2's
        planes are 0/1, so this is exact) and the number of positions of each
        puzzle, in order.
    """
    records, variant, branch_policy = job
    planes, counts = [], []
    for row in records:
        boards = position_boards(row, variant, branch_policy)
        counts.append(len(boards))
        planes.extend(board_to_tensor(board).numpy().astype(np.uint8) for board in boards)
    return np.stack(planes), counts


@torch.no_grad()
def embed_boards(backbone: torch.nn.Module, boards: np.ndarray, device: str, batch_size: int = EMBED_BATCH) -> torch.Tensor:
    """Maia-2's position embeddings of encoded boards.

    Args:
        backbone: A ``maia2.main.MAIA2Model`` in eval mode, on ``device``.
        boards: uint8 array [n, 18, 8, 8] from ``_encode_puzzles`` (White to move).
        device: Where the backbone runs.
        batch_size: Positions per forward pass.

    Returns:
        Float16 tensor [n, MAIA_EMBEDDING_DIM] on the CPU: the output of the
        backbone's last LayerNorm for each board.
    """
    captured = {}
    hook = backbone.last_ln.register_forward_hook(lambda module, inputs, output: captured.update(out=output))
    pieces = []
    try:
        for start in range(0, len(boards), batch_size):
            x = torch.from_numpy(boards[start : start + batch_size]).to(device).float()
            skill = torch.full((len(x),), SKILL_CATEGORY, dtype=torch.long, device=device)
            backbone(x, skill, skill)
            pieces.append(captured["out"].float().cpu().half())
    finally:
        hook.remove()
    return torch.cat(pieces)


def _in_order(pool, function, jobs: list, ahead: int):
    """Yield ``function(job)`` for every job, in order, computed by ``pool``, with at most ``ahead`` jobs in flight.

    Like ``pool.imap``, but bounded: ``imap`` hands out every job at once, so
    when the consumer (here the backbone on the GPU) is slower than the
    workers, finished chunks pile up in memory (tens of MB each, 300 chunks
    for a 300k G2 sample). Here a new job is submitted only when an old
    result is taken.

    Args:
        pool: A ``multiprocessing`` pool.
        function: The worker function (picklable).
        jobs: Its arguments, one per call.
        ahead: Most jobs submitted but not yet yielded (at least 1).

    Yields:
        The results, in the order of ``jobs``.
    """
    pending = deque()
    for job in jobs:
        pending.append(pool.apply_async(function, (job,)))
        if len(pending) >= max(ahead, 1):
            yield pending.popleft().get()
    while pending:
        yield pending.popleft().get()


def build_position_embeddings(
    rows: pd.DataFrame, variant: str, branch_policy: str = "forcing", processes: int = 12, device: str | None = None
) -> dict:
    """Compute the frozen Maia-2 embedding of every position node of a sample's graphs.

    Worker processes replay the puzzles and encode the boards; the main
    process runs the pretrained backbone on them, chunk by chunk, so memory
    stays small.

    Args:
        rows: Puzzles (``PuzzleId``, ``FEN``, ``Moves``), in the order of the
            graph cache they go with.
        variant: Graph variant.
        branch_policy: For G2, ``"forcing"``, ``"random"`` or ``"allreplies"``.
        processes: Worker processes for encoding boards.
        device: Where the backbone runs (default: CUDA if available).

    Returns:
        Dict with ``embeddings`` (float16 [total positions, 1024]),
        ``offsets`` (long [n + 1]; puzzle i owns rows ``offsets[i]`` to
        ``offsets[i + 1]``), ``puzzle_ids`` (list of str), ``variant``,
        ``branch_policy`` and ``version``.

    Raises:
        ValueError: For an unknown variant or branch policy.
    """
    if variant not in GRAPH_VARIANTS or branch_policy not in BRANCH_POLICIES:
        raise ValueError(f"unknown variant {variant!r} or branch policy {branch_policy!r}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    records = rows[["PuzzleId", "FEN", "Moves"]].to_dict("records")
    jobs = [(records[i : i + CHUNK_PUZZLES], variant, branch_policy) for i in range(0, len(records), CHUNK_PUZZLES)]
    embeddings, counts = [], []
    # The workers only replay puzzles and encode boards on the CPU, one thread
    # each, and never use CUDA (which may already be initialized here, e.g. when
    # the validation table is built after the training one).
    context = multiprocessing.get_context("fork")
    with context.Pool(processes, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        backbone = maia_backbone(pretrained=True).to(device).eval()
        encoded = _in_order(pool, _encode_puzzles, jobs, JOBS_AHEAD_PER_PROCESS * processes)
        for boards, chunk_counts in tqdm(encoded, total=len(jobs), desc="Maia-2 embeddings"):
            embeddings.append(embed_boards(backbone, boards, device))
            counts.extend(chunk_counts)
    del backbone
    if device == "cuda":
        torch.cuda.empty_cache()  # release the backbone's memory before training starts
    offsets = torch.zeros(len(counts) + 1, dtype=torch.long)
    offsets[1:] = torch.tensor(counts, dtype=torch.long).cumsum(0)
    return {
        "embeddings": torch.cat(embeddings),
        "offsets": offsets,
        "puzzle_ids": [str(record["PuzzleId"]) for record in records],
        "variant": variant,
        "branch_policy": branch_policy,
        "version": EMBEDDING_VERSION,
    }


def position_embedding_path(
    split: str, n: int, variant: str, branch_policy: str = "forcing", cache_dir=EMBEDDING_CACHE_DIR
) -> Path:
    """Where the Maia-2 embeddings of one sample's position nodes are cached.

    The folder name holds the dataset revision, split version, graph builder
    version, ``EMBEDDING_VERSION`` and Maia-2's skill level (``SKILL_ELO``);
    the file name the variant, the G2
    branch policy (when not Forcing), the split and the sample size, as for
    the graph caches.

    Args:
        split: Split name, e.g. ``"train"``.
        n: Sample size.
        variant: Graph variant.
        branch_policy: G2's branch policy.
        cache_dir: Root cache folder.

    Returns:
        Path of the cache file.
    """
    folder = (
        Path(cache_dir)
        / f"{LABEL_REVISION[:12]}_split{SPLIT_VERSION}_builder{BUILDER_VERSION}_maia{EMBEDDING_VERSION}_elo{SKILL_ELO}"
    )
    policy = f"_{branch_policy}" if variant == "g2" and branch_policy != "forcing" else ""
    return folder / f"{variant}{policy}_{split}_{n}.pt"


def _encode_moves(job: tuple) -> tuple:
    """Worker: every move of a chunk of puzzles' graphs, encoded for Maia-2.

    Args:
        job: ``(records, variant, branch_policy)``, records being dicts with
            ``PuzzleId``, ``FEN`` and ``Moves``.

    Returns:
        ``(boards, move_index, legal, counts)``: uint8 array [moves, 18, 8, 8]
        of the positions the moves are played from (oriented by
        ``maia_view``), the index of each move in Maia-2's move list (mirrored
        with its board), a list of each position's legal-move indices, and
        the number of moves of each puzzle. Moves are in move-edge order: the
        move into position 1, 2, ... of ``graph_positions``.
    """
    records, variant, branch_policy = job
    planes, move_index, legal, counts = [], [], [], []
    for row in records:
        positions = graph_positions(row, variant, branch_policy)
        boards, parents, moves = positions["boards"], positions["parents"], positions["moves"]
        for child in range(1, len(boards)):
            board = boards[parents[child]]
            view = maia_view(board)
            uci = moves[child].uci() if board.turn == chess.WHITE else mirror_move(moves[child].uci())
            planes.append(board_to_tensor(view).numpy().astype(np.uint8))
            move_index.append(MOVE_INDEX[uci])
            legal.append([MOVE_INDEX[move.uci()] for move in view.legal_moves])
        counts.append(len(boards) - 1)
    return np.stack(planes), np.asarray(move_index, dtype=np.int64), legal, counts


@torch.no_grad()
def policy_statistics(log_probs: torch.Tensor, mask: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Statistics of Maia-2's whole move distribution around one move (``POLICY_STATISTICS``).

    Args:
        log_probs: Float tensor [n, moves], masked log-softmax (``-inf`` off the legal moves).
        mask: Bool tensor [n, moves], the legal moves.
        index: Long tensor [n], the move's index (a legal move).

    Returns:
        Float tensor [n, 3]: the distribution's entropy (nats); the move's
        log-probability minus the highest log-probability of any other legal
        move (positive when the move is the favourite), clamped to
        [-``MARGIN_CAP``, ``MARGIN_CAP``] (``MARGIN_CAP`` exactly when it is the
        only legal move); and log(1 + the number of legal moves more likely
        than it).
    """
    probs = log_probs.exp()
    entropy = -torch.where(mask, probs * log_probs, torch.zeros_like(probs)).sum(1)
    own = log_probs.gather(1, index.unsqueeze(1)).squeeze(1)
    others = log_probs.scatter(1, index.unsqueeze(1), float("-inf")).max(1).values
    margin = (own - others).clamp(-MARGIN_CAP, MARGIN_CAP)
    rank = ((log_probs > own.unsqueeze(1)) & mask).sum(1).float()
    return torch.stack([entropy, margin, torch.log1p(rank)], dim=1)


@torch.no_grad()
def move_log_probabilities(
    backbone: torch.nn.Module,
    boards: np.ndarray,
    move_index: np.ndarray,
    legal: list,
    device: str,
    levels: tuple = SKILL_LEVELS,
    batch_size: int = EMBED_BATCH,
    policy: bool = False,
) -> torch.Tensor:
    """Maia-2's log-probability of each move among the legal moves, at each skill level.

    Args:
        backbone: A ``maia2.main.MAIA2Model`` in eval mode, on ``device``.
        boards: uint8 array [n, 18, 8, 8] (White to move), from ``_encode_moves``.
        move_index: Long array [n], each move's index in Maia-2's move list.
        legal: n lists of legal-move indices (the move must be among them).
        device: Where the backbone runs.
        levels: Skill levels (Elo); both of Maia-2's skill inputs take each.
        batch_size: Positions per forward pass.
        policy: Also return ``policy_statistics`` at each level and the log of
            the number of legal moves (an exploration, ``run.py --exp policy``).

    Returns:
        Float tensor [n, len(levels)] on the CPU (natural log, <= 0); with
        ``policy``, [n, 4 * len(levels) + 1]: the log-probabilities, then the
        three statistics of each level in level order, then log(legal moves).
    """
    categories = [map_to_category(level, ELO_DICT) for level in levels]
    out = []
    for start in range(0, len(boards), batch_size):
        x = torch.from_numpy(boards[start : start + batch_size]).to(device).float()
        index = torch.from_numpy(move_index[start : start + batch_size]).to(device)
        mask = torch.zeros(len(x), len(MOVE_INDEX), dtype=torch.bool, device=device)
        rows = torch.repeat_interleave(torch.arange(len(x)), torch.tensor([len(l) for l in legal[start : start + batch_size]]))
        cols = torch.tensor([i for l in legal[start : start + batch_size] for i in l], dtype=torch.long)
        mask[rows.to(device), cols.to(device)] = True
        columns, statistics = [], []
        for category in categories:
            skill = torch.full((len(x),), category, dtype=torch.long, device=device)
            logits, _, _ = backbone(x, skill, skill)
            log_probs = logits.float().masked_fill(~mask, float("-inf")).log_softmax(-1)
            columns.append(log_probs.gather(1, index.unsqueeze(1)).squeeze(1))
            if policy:
                statistics.append(policy_statistics(log_probs, mask, index))
        block = torch.stack(columns, dim=1)
        if policy:
            legal_count = mask.sum(1, keepdim=True).float().log()
            block = torch.cat([block, *statistics, legal_count], dim=1)
        out.append(block.cpu())
    return torch.cat(out)


def build_move_probabilities(
    rows: pd.DataFrame,
    variant: str,
    branch_policy: str = "forcing",
    processes: int = 12,
    levels: tuple = SKILL_LEVELS,
    device: str | None = None,
    policy: bool = False,
) -> dict:
    """Maia-2's log-probability of every move of a sample's graphs at each skill level.

    Args:
        rows: Puzzles (``PuzzleId``, ``FEN``, ``Moves``), in the order of the
            graph cache they go with.
        variant: Graph variant (``"g1"`` for the main line only).
        branch_policy: For G2, ``"forcing"``, ``"random"`` or ``"allreplies"``.
        processes: Worker processes for encoding.
        levels: Skill levels (Elo).
        device: Where the backbone runs (default: CUDA if available).
        policy: Also keep ``policy_statistics`` (see ``move_log_probabilities``).

    Returns:
        Dict with ``log_probs`` (float32 [total moves, len(levels)], or the
        wider table of ``move_log_probabilities`` with ``policy``),
        ``offsets`` (puzzle i owns rows ``offsets[i]`` to ``offsets[i + 1]``,
        in move-edge order), ``puzzle_ids``, ``levels``, ``variant``,
        ``branch_policy``, ``version`` and ``policy`` (whether the policy
        statistics are included).
    """
    if variant not in GRAPH_VARIANTS or branch_policy not in BRANCH_POLICIES:
        raise ValueError(f"unknown variant {variant!r} or branch policy {branch_policy!r}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    records = rows[["PuzzleId", "FEN", "Moves"]].to_dict("records")
    jobs = [(records[i : i + CHUNK_PUZZLES], variant, branch_policy) for i in range(0, len(records), CHUNK_PUZZLES)]
    pieces, counts = [], []
    context = multiprocessing.get_context("fork")
    with context.Pool(processes, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        backbone = maia_backbone(pretrained=True).to(device).eval()
        for boards, move_index, legal, chunk_counts in tqdm(
            _in_order(pool, _encode_moves, jobs, JOBS_AHEAD_PER_PROCESS * processes),
            total=len(jobs),
            desc="Maia-2 move probabilities",
        ):
            pieces.append(move_log_probabilities(backbone, boards, move_index, legal, device, levels, policy=policy))
            counts.extend(chunk_counts)
    del backbone
    if device == "cuda":
        torch.cuda.empty_cache()
    offsets = torch.zeros(len(counts) + 1, dtype=torch.long)
    offsets[1:] = torch.tensor(counts, dtype=torch.long).cumsum(0)
    return {
        "log_probs": torch.cat(pieces),
        "offsets": offsets,
        "puzzle_ids": [str(record["PuzzleId"]) for record in records],
        "levels": tuple(levels),
        "variant": variant,
        "branch_policy": branch_policy,
        "version": MOVE_PROBABILITY_VERSION,
        "policy": policy,
    }


def load_or_build_move_probabilities(
    rows: pd.DataFrame,
    split: str,
    variant: str,
    branch_policy: str = "forcing",
    processes: int = 12,
    levels: tuple = SKILL_LEVELS,
    cache_dir=MOVE_CACHE_DIR,
    policy: bool = False,
) -> dict:
    """Load a sample's cached move log-probabilities, building and caching them if missing.

    Cached under ``cache/maia_moves/`` in a folder named like the embedding
    caches plus the skill levels.

    Args:
        rows: The sample's puzzles, in graph-cache order.
        split: Split name (part of the cache name).
        variant: Graph variant.
        branch_policy: For G2, the branch policy.
        processes: Worker processes when building.
        levels: Skill levels (Elo).
        cache_dir: Root cache folder.
        policy: Also keep ``policy_statistics`` (a separate cache, ``_policy``).

    Returns:
        The dict of ``build_move_probabilities``.

    Raises:
        RuntimeError: If a cached file belongs to other puzzles or another order,
            or if a cached or newly built table does not have the expected
            number of columns (``len(levels)``, or
            ``len(levels) * (1 + len(POLICY_STATISTICS)) + 1`` with ``policy``).
    """
    folder = (
        Path(cache_dir)
        / f"{LABEL_REVISION[:12]}_split{SPLIT_VERSION}_builder{BUILDER_VERSION}_maia{MOVE_PROBABILITY_VERSION}"
        f"_levels{'-'.join(str(level) for level in levels)}{'_policy' if policy else ''}"
    )
    suffix = f"_{branch_policy}" if variant == "g2" and branch_policy != "forcing" else ""
    path = folder / f"{variant}{suffix}_{split}_{len(rows)}.pt"
    puzzle_ids = rows["PuzzleId"].astype(str).tolist()
    width = len(levels) * (1 + len(POLICY_STATISTICS)) + 1 if policy else len(levels)
    if path.exists():
        table = torch.load(path, weights_only=False)
        if table["puzzle_ids"] != puzzle_ids:
            raise RuntimeError(f"{path} holds other puzzles or another order; delete it to rebuild")
        if table["log_probs"].size(1) != width:
            raise RuntimeError(f"{path} has {table['log_probs'].size(1)} columns, expected {width}; delete it to rebuild")
        return table
    start = time.perf_counter()
    table = build_move_probabilities(rows, variant, branch_policy, processes, levels, policy=policy)
    if table["log_probs"].size(1) != width:
        raise RuntimeError(f"built {table['log_probs'].size(1)} columns, expected {width}")
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".pt.unfinished")
    torch.save(table, unfinished)
    unfinished.replace(path)
    print(f"Maia-2 move probabilities: {len(table['log_probs']):,} moves at {path} "
          f"({time.perf_counter() - start:.0f} s)", flush=True)
    return table


def load_or_build_position_embeddings(
    rows: pd.DataFrame,
    split: str,
    variant: str,
    branch_policy: str = "forcing",
    processes: int = 12,
    cache_dir=EMBEDDING_CACHE_DIR,
) -> dict:
    """Load a sample's cached Maia-2 position embeddings, building and caching them if missing.

    Args:
        rows: The sample's puzzles, in the order of its graph cache.
        split: Split name (part of the cache name).
        variant: Graph variant.
        branch_policy: For G2, ``"forcing"``, ``"random"`` or ``"allreplies"``.
        processes: Worker processes when building.
        cache_dir: Root cache folder.

    Returns:
        The dict of ``build_position_embeddings``.

    Raises:
        RuntimeError: If a cached file does not belong to these puzzles, in
            this order.
    """
    path = position_embedding_path(split, len(rows), variant, branch_policy, cache_dir)
    puzzle_ids = rows["PuzzleId"].astype(str).tolist()
    if path.exists():
        table = torch.load(path, weights_only=False)
        if table["puzzle_ids"] != puzzle_ids:
            raise RuntimeError(f"{path} holds other puzzles or another order; delete it to rebuild")
        return table
    start = time.perf_counter()
    table = build_position_embeddings(rows, variant, branch_policy, processes)
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".pt.unfinished")  # renamed only once complete
    torch.save(table, unfinished)
    unfinished.replace(path)
    size_gb = path.stat().st_size / 1e9
    print(f"Maia-2 embeddings: {len(table['embeddings']):,} positions, {size_gb:.2f} GB at {path} "
          f"({time.perf_counter() - start:.0f} s)", flush=True)
    return table


class WithPositionEmbeddings(torch.utils.data.Dataset):
    """A graph dataset whose graphs also carry Maia-2's embedding of each position node.

    Item i is graph i of ``graphs`` with ``data["position"].maia`` (float16
    [positions, 1024]) set from ``table``. Every item is checked: the puzzle
    ID must equal ``table["puzzle_ids"][i]`` and the number of position nodes
    the number of cached embeddings, otherwise ``RuntimeError``. PyG's
    ``DataLoader`` batches it like any graph dataset (the embeddings follow
    the position nodes).

    Args:
        graphs: A ``PuzzleGraphs`` or ``PuzzleGraphParts`` dataset.
        table: The dict of ``load_or_build_position_embeddings`` for the same
            puzzles, in the same order.

    Attributes:
        graphs: The wrapped dataset (``tactigraph.model.feature_statistics``
            reads its features from here).

    Raises:
        ValueError: If the dataset and the table hold different numbers of puzzles.
    """

    def __init__(self, graphs, table: dict):
        """Check that the dataset and the table hold as many puzzles, and keep both."""
        if len(graphs) != len(table["puzzle_ids"]):
            raise ValueError(f"{len(graphs)} graphs but {len(table['puzzle_ids'])} embedded puzzles")
        self.graphs = graphs
        self.embeddings = table["embeddings"]
        self.offsets = table["offsets"]
        self.puzzle_ids = table["puzzle_ids"]

    def __len__(self) -> int:
        """Number of graphs."""
        return len(self.graphs)

    def __getitem__(self, idx: int):
        """Graph ``idx`` with ``data["position"].maia`` attached (after the alignment checks)."""
        data = self.graphs[idx]
        if data.puzzle_id != self.puzzle_ids[idx]:
            raise RuntimeError(f"graph {idx} is puzzle {data.puzzle_id}, embeddings are for {self.puzzle_ids[idx]}")
        start, end = int(self.offsets[idx]), int(self.offsets[idx + 1])
        if data[POSITION].num_nodes != end - start:
            raise RuntimeError(
                f"puzzle {data.puzzle_id}: {data[POSITION].num_nodes} position nodes, {end - start} embeddings"
            )
        data[POSITION].maia = self.embeddings[start:end]
        return data


class WithMoveProbabilities(torch.utils.data.Dataset):
    """A graph dataset whose move edges also carry Maia-2's log-probability of each move.

    Item i is graph i of ``graphs`` with ``data[MOVE_EDGE].maia`` and
    ``data[REV_MOVE_EDGE].maia`` (float32 [moves, levels], or the wider table
    of ``move_log_probabilities`` with ``policy``; the same rows: reverse
    edges are the move edges flipped, in the same order) set from ``table``.
    Every item is checked: the puzzle ID must equal ``table["puzzle_ids"][i]``
    and the number of move edges the number of cached moves, otherwise
    ``RuntimeError``. PyG's ``DataLoader`` batches the rows with their edges.

    Args:
        graphs: A graph dataset (``PuzzleGraphs``, ``PuzzleGraphParts``, or a
            wrapper of one).
        table: The dict of ``load_or_build_move_probabilities`` for the same
            puzzles, variant and branch policy, in the same order.

    Attributes:
        graphs: The wrapped dataset (``feature_statistics`` reads it).

    Raises:
        ValueError: If the dataset and the table hold different numbers of puzzles.
    """

    def __init__(self, graphs, table: dict):
        """Check that the dataset and the table hold as many puzzles, and keep both (the table as float32)."""
        if len(graphs) != len(table["puzzle_ids"]):
            raise ValueError(f"{len(graphs)} graphs but {len(table['puzzle_ids'])} puzzles with move probabilities")
        self.graphs = graphs
        self.log_probs = table["log_probs"].float()
        self.offsets = table["offsets"]
        self.puzzle_ids = table["puzzle_ids"]

    def __len__(self) -> int:
        """Number of graphs."""
        return len(self.graphs)

    def __getitem__(self, idx: int):
        """Graph ``idx`` with the move probabilities on its move edges (after the alignment checks)."""
        data = self.graphs[idx]
        if data.puzzle_id != self.puzzle_ids[idx]:
            raise RuntimeError(f"graph {idx} is puzzle {data.puzzle_id}, move probabilities are for {self.puzzle_ids[idx]}")
        start, end = int(self.offsets[idx]), int(self.offsets[idx + 1])
        if data[MOVE_EDGE].edge_index.size(1) != end - start:
            raise RuntimeError(
                f"puzzle {data.puzzle_id}: {data[MOVE_EDGE].edge_index.size(1)} move edges, {end - start} probabilities"
            )
        rows = self.log_probs[start:end]
        data[MOVE_EDGE].maia = rows
        data[REV_MOVE_EDGE].maia = rows.clone()
        return data
