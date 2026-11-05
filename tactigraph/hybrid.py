"""Hybrid inputs: frozen Maia-2 position embeddings on the graph's position nodes.

The graph model (``tactigraph.model.TactiGraphGNN``) summarizes each position
of a puzzle by pooling its piece nodes. Maia-2 (``tactigraph.maia``), a model
pretrained on a large corpus of human games, summarizes a position in a
1024-dimensional vector of its own. This module computes that vector, with
the pretrained weights frozen, for every position node of every graph,
including the branch positions of G2, which B3 never sees, and hands it to the
model as ``data["position"].maia``. ``TactiGraphGNN(position_input=...)`` then
uses it:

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
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from tactigraph.data import LABEL_REVISION, SPLIT_VERSION
from tactigraph.graphs import BRANCH_POLICIES, BUILDER_VERSION, GRAPH_VARIANTS, POSITION, graph_positions
from tactigraph.maia import SKILL_CATEGORY, SKILL_ELO, board_to_tensor, maia_backbone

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
        for boards, chunk_counts in tqdm(pool.imap(_encode_puzzles, jobs), total=len(jobs), desc="Maia-2 embeddings"):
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
