"""Dataset download, filtering and splits.

The puzzles are the Lichess puzzle database (CC0) on Hugging Face
(``Lichess/chess-puzzles``), read at two exact commits: ``LABEL_REVISION``
(7 September 2026) supplies every puzzle and its rating, and ``OLD_REVISION``
(4 September 2025) only tells which puzzles are new since then.

Typical use::

    puzzles = load_puzzles()                                # every puzzle + its split
    train = select_puzzles(puzzles, "train", n=TRAIN_SAMPLE)  # the 100k training sample
    val = select_puzzles(puzzles, "val", n=VAL_SAMPLE)        # the 30k tuning subsample

How the splits are made
-----------------------
``load_puzzles`` adds these columns to the Lichess ones:

``split``
    ``"test_new"``     the primary test set: puzzles absent from the 2025
                       snapshot.
    ``"train"``, ``"val"``, ``"test_indist"``
                       the older puzzles, split 80/10/10 (``test_indist`` is
                       the in-distribution test set).
    ``"excluded"``     older puzzles that duplicate a new puzzle; using them
                       would leak the primary test set into training.
``sample_rank``
    A fixed shuffle of all puzzles. A sample of size n is the n lowest ranks
    among the eligible puzzles, so samples are nested (the 100k training set
    lies inside the 300k one) and the 5k pilot is simply ``n=5_000``.
``is_new``, ``group``, ``rating_2025``, ``rd_2025``
    Whether the puzzle is new, its leak group (below), and its 2025 rating and
    rating deviation (missing for new puzzles). Besides keeping duplicates in
    one split, the leak groups and the 2025 labels feed
    ``evaluate.label_noise_diagnostics`` (run by ``run.py --data``), which
    measures how far the ratings of identical puzzles differ and how much
    ratings changed between the two snapshots.

Two design choices make the splits safe to revise:

* **Splits are assigned before any filter and never depend on one.** The
  split comes from a hash of the game ID, so it is the same on every machine
  and in every run. Filters (rating deviation, play count) are applied
  afterwards by ``select_puzzles`` and can only remove puzzles; changing a
  threshold later cannot move a puzzle from train to test.
* **Duplicate puzzles are kept together.** In this snapshot every puzzle comes
  from a different game, so splitting by game ID alone guarantees nothing. The
  real risk is the same puzzle arising in several games: 59,629 puzzles, in
  21,229 sets (the largest has 106), share the position after the setup move
  and the solution with another puzzle when compared from the solver's side
  as below (mostly endgames and opening positions; exact copies alone are
  47,134 puzzles in 17,594 sets). ``find_leak_groups``
  joins puzzles that share a game or that position-and-solution pair, and a
  whole group goes to one split.

  The comparison is made from the solver's side (``duplicate_key``): a
  Black-to-solve puzzle is compared after mirroring the board, exactly as the
  graphs show it (``tactigraph.graphs`` always puts the solver's pieces at
  the bottom). Without this, a puzzle and its color-mirrored twin would get
  identical graphs but could land in different splits; before the change,
  5,511 kept puzzles (about 0.25% of each test set) were in that situation.

The splits are frozen as of 2026-11-01, when the team settled the filters
(rating deviation at most 80, no play-count filter). ``SPLIT_VERSION`` names
this version of the procedure; it is part of the cached table's file name, so
a table built by an older version of the code is never reused by mistake.

``NbPlays``, ``Popularity`` and the rating deviation are never model inputs;
themes are used for error analysis only.

Downloads and the cached split table go under ``data/`` (gitignored). The
table is read with pandas' pyarrow-backed dtypes, which keeps six million rows
at about 1.3 GB of memory; call ``.to_numpy()`` on a column when a NumPy array
is needed, and ``.tolist()`` on ``Themes`` to get Python lists.
"""

import hashlib
from multiprocessing import Pool
from pathlib import Path

import chess
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm.auto import tqdm

HF_DATASET = "Lichess/chess-puzzles"
# Puzzles and ratings come from this commit (uploaded 7 September 2026).
LABEL_REVISION = "bde6256fd0fb3613fbf209c507ba61e21c329ec7"
# A puzzle is "new" if it is absent from this commit (uploaded 4 September 2025).
OLD_REVISION = "c9eca7483e395ecc93e5cceb8eb1552e7f5d6543"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"  # <repo>/data

# Filters, applied by select_puzzles after the splits are assigned.
MAX_RATING_DEVIATION = 80  # keep puzzles whose rating deviation is at most this
MIN_PLAYS = 0  # keep puzzles attempted at least this often (0 = no filter)

# Share of the older puzzles in each split; the hash below realizes them.
SPLIT_FRACTIONS = {"train": 0.8, "val": 0.1, "test_indist": 0.1}
PRIMARY_TEST = "test_new"
EXCLUDED = "excluded"
SPLIT_NAMES = (*SPLIT_FRACTIONS, PRIMARY_TEST, EXCLUDED)
# Salt of every hash. Changing it reshuffles all splits and samples, and gives
# the cached split table a new file name.
SPLIT_SEED = "tactigraph-v1"
# Version of the split procedure, also part of the cached table's file name.
# Version 2 (2026-11-01) compares duplicates from the solver's side; the hash
# salt is unchanged, so only puzzles in newly merged groups changed split.
SPLIT_VERSION = 2

# Sample sizes every model uses (decided 2026-11-01): the training sample, and
# the validation subsample used for all tuning and early stopping. Both are
# nested samples (see ``select_puzzles``), so they are the same on every machine.
TRAIN_SAMPLE = 100_000
VAL_SAMPLE = 30_000


def download_snapshot(revision: str, data_dir=DATA_DIR) -> Path:
    """Download one commit of the puzzle database from Hugging Face.

    Files that are already present and complete are not downloaded again.

    Args:
        revision: Full commit hash of the ``Lichess/chess-puzzles`` dataset.
        data_dir: Root data folder; files go to ``<data_dir>/raw/<hash[:12]>``.

    Returns:
        The folder holding that commit's parquet files.
    """
    target = Path(data_dir) / "raw" / revision[:12]
    snapshot_download(
        repo_id=HF_DATASET,
        repo_type="dataset",
        revision=revision,
        allow_patterns=["data/*.parquet"],
        local_dir=target,
    )
    return target / "data"


def read_snapshot(revision: str, columns=None, data_dir=DATA_DIR) -> pd.DataFrame:
    """Read one commit of the puzzle database, downloading it if needed.

    The column layout differs between commits (the 2025 one has ``GameUrl``
    where the 2026 one has ``GameId``), so ask only for the columns you need.

    Args:
        revision: Full commit hash of the dataset.
        columns: Column names to read; ``None`` reads all of them.
        data_dir: Root data folder.

    Returns:
        One row per puzzle, in the order of the files, with pyarrow dtypes.
    """
    folder = download_snapshot(revision, data_dir)
    return pd.read_parquet(folder, columns=columns, dtype_backend="pyarrow")


def hash_to_unit(keys, salt: str) -> np.ndarray:
    """Map each string to a fixed pseudo-random number in [0, 1).

    The number depends only on the string and the salt, never on row order,
    the machine or Python's own (randomized) ``hash``.

    Args:
        keys: Iterable of strings.
        salt: Prefix that makes one use of the hash independent of another.

    Returns:
        Float array with one number per key.
    """
    numbers = [
        # the top 53 bits of a 64-bit digest are exactly representable as a float
        int.from_bytes(hashlib.blake2b(f"{salt}:{key}".encode(), digest_size=8).digest(), "big") >> 11
        for key in keys
    ]
    return np.array(numbers, dtype=np.float64) / 2**53


def mirror_uci(move: str) -> str:
    """Mirror a move given in UCI notation top to bottom (e2e4 -> e7e5).

    Used together with ``chess.Board.mirror()``, which flips the board
    vertically and swaps the colors: the mirrored move is the same move in the
    mirrored position. A promotion keeps its piece (e7e8q -> e2e1q).

    Args:
        move: A move such as ``"g1f3"`` or ``"e7e8q"``.

    Returns:
        The mirrored move in UCI notation.
    """
    parsed = chess.Move.from_uci(move)
    mirrored = chess.Move(
        chess.square_mirror(parsed.from_square), chess.square_mirror(parsed.to_square), parsed.promotion
    )
    return mirrored.uci()


def duplicate_key(fen_and_moves) -> str:
    """Describe a puzzle as its solver sees it, to spot duplicates.

    Two puzzles are the same to a solver when they share the position after
    the opponent's setup move and the solution, even if they come from
    different games, reached that position by different setup moves, or differ
    in move counters. The comparison is made from the solver's side: when
    Black solves, the board and the solution are mirrored first (colors
    swapped, ranks flipped), so a puzzle and its color-mirrored twin get the
    same key, just as they get the same graph.

    Args:
        fen_and_moves: Pair ``(FEN, Moves)`` from the puzzle table. The first
            move in ``Moves`` is the setup move; the rest is the solution.

    Returns:
        The position after the setup move (piece placement, side to move,
        castling rights, en-passant square), seen with the solver as White,
        followed by the solution moves in the same orientation.
    """
    fen, moves = fen_and_moves
    setup_move, *solution = moves.split()
    board = chess.Board(fen)
    board.push_uci(setup_move)  # raises if the setup move is illegal
    if board.turn == chess.BLACK:  # Black solves: look at it from Black's side
        board = board.mirror()
        solution = [mirror_uci(move) for move in solution]
    return f"{board.epd()}|{' '.join(solution)}"


def duplicate_keys(fens, moves, processes: int = 1) -> list:
    """Compute ``duplicate_key`` for every puzzle.

    Replaying six million setup moves takes about five minutes in one process.

    Args:
        fens: List of FEN strings.
        moves: List of move strings, aligned with ``fens``.
        processes: Number of worker processes; 1 runs in this process.

    Returns:
        List with one key per puzzle.
    """
    pairs = zip(fens, moves)
    bar = dict(total=len(fens), desc="replaying setup moves", unit="puzzle", unit_scale=True)
    if processes > 1:
        with Pool(processes) as pool:
            return list(tqdm(pool.imap(duplicate_key, pairs, chunksize=10_000), **bar))
    return [duplicate_key(pair) for pair in tqdm(pairs, **bar)]


def find_leak_groups(*keys) -> np.ndarray:
    """Group the puzzles that must stay in the same split.

    Two puzzles are linked when they have the same value in any of the key
    lists (the same game, say, or the same ``duplicate_key``). Links chain: if
    A and B share a game and B and C share a position, all three form one
    group. The groups are the connected components of that link graph.

    Args:
        *keys: One or more lists with one value per puzzle.

    Returns:
        Integer array with a group number per puzzle.
    """
    num_puzzles = len(keys[0])
    rows = np.arange(num_puzzles)
    # For each key, link every puzzle to the first puzzle with the same value.
    first_with_same_value = [
        pd.Series(rows).groupby(pd.factorize(np.asarray(key, dtype=object))[0]).transform("min").to_numpy()
        for key in keys
    ]
    source = np.tile(rows, len(keys))
    target = np.concatenate(first_with_same_value)
    shape = (num_puzzles, num_puzzles)
    links = coo_matrix((np.ones(len(source), dtype=bool), (source, target)), shape=shape)
    return connected_components(links, directed=False)[1]


def check_no_overlap(split, key, what: str) -> None:
    """Raise if a key value appears in two different splits.

    Excluded puzzles are ignored: they are in no split, and they share a key
    with a test puzzle by construction.

    Args:
        split: Split name of each puzzle.
        key: One value per puzzle (a game ID, a ``duplicate_key``, ...).
        what: Name of the key for the error message.
    """
    used = np.asarray(split) != EXCLUDED
    split_code = pd.Series(pd.factorize(np.asarray(split)[used])[0])
    by_key = split_code.groupby(pd.factorize(np.asarray(key, dtype=object)[used])[0])
    num_spanning = int((by_key.min() != by_key.max()).sum())
    if num_spanning:
        raise AssertionError(f"{num_spanning:,} {what} values appear in more than one split")


def build_split_table(puzzles: pd.DataFrame, old: pd.DataFrame, processes: int = 1) -> pd.DataFrame:
    """Assign every puzzle to a split and give it a sampling rank.

    See the module docstring for what the columns mean. Nothing here looks at
    ratings, rating deviations or play counts, so the assignment does not
    depend on any filter.

    Args:
        puzzles: The labelled snapshot, with columns ``PuzzleId``, ``GameId``,
            ``FEN`` and ``Moves``.
        old: The older snapshot, with columns ``PuzzleId``, ``Rating`` and
            ``RatingDeviation``.
        processes: Worker processes for ``duplicate_keys``.

    Returns:
        One row per puzzle, in the order of ``puzzles``, with columns
        ``PuzzleId, split, sample_rank, is_new, group, rating_2025, rd_2025``.
    """
    puzzle_ids = puzzles["PuzzleId"].to_numpy(dtype=str)
    # GameId looks like "787zsVup/black#48": the 8-character game ID, then the
    # solver's side and the ply at which the puzzle starts.
    games = np.array([game_id[:8] for game_id in puzzles["GameId"]])
    keys = duplicate_keys(puzzles["FEN"].tolist(), puzzles["Moves"].tolist(), processes)
    group = find_leak_groups(games, keys)

    # Every group gets one number in [0, 1): the hash of its smallest game ID.
    # A group's members therefore always share a split.
    by_game = np.argsort(games)
    smallest_game_row = pd.Series(by_game).groupby(group[by_game]).first().to_numpy()  # one row per group
    draw = hash_to_unit(games, f"{SPLIT_SEED}:split")[smallest_game_row[group]]
    upper_bounds = np.cumsum(list(SPLIT_FRACTIONS.values()))  # 0.8, 0.9, 1.0
    split_index = np.minimum(np.searchsorted(upper_bounds, draw, side="right"), len(upper_bounds) - 1)
    split = np.array(list(SPLIT_FRACTIONS), dtype=object)[split_index]

    # New puzzles are the primary test set, whatever their hash says. Older
    # puzzles in a group that contains a new puzzle are dropped, so that no
    # duplicate of a test puzzle can be trained on.
    is_new = ~pd.Index(puzzle_ids).isin(old["PuzzleId"].astype(str))
    group_has_new = np.zeros(group.max() + 1, dtype=bool)
    group_has_new[group[is_new]] = True
    split[group_has_new[group]] = EXCLUDED
    split[is_new] = PRIMARY_TEST

    # A fixed shuffle of all puzzles: rank them by a second, independent hash
    # (ties, if any, broken by puzzle ID).
    lottery = hash_to_unit(puzzle_ids, f"{SPLIT_SEED}:sample")
    sample_rank = np.empty(len(puzzles), dtype=np.int32)
    sample_rank[np.lexsort((puzzle_ids, lottery))] = np.arange(len(puzzles))

    # The 2025 labels of the puzzles that existed then (NaN for new puzzles).
    labels_2025 = pd.DataFrame(
        {
            "rating_2025": old["Rating"].to_numpy(dtype=np.float32),
            "rd_2025": old["RatingDeviation"].to_numpy(dtype=np.float32),
        },
        index=old["PuzzleId"].astype(str),
    ).reindex(puzzle_ids)

    # Check the result against the raw keys, independently of the grouping.
    check_no_overlap(split, games, "game ID")
    check_no_overlap(split, keys, "position-and-solution (solver view)")

    return pd.DataFrame(
        {
            "PuzzleId": puzzle_ids,
            "split": split,
            "sample_rank": sample_rank,
            "is_new": is_new,
            "group": group.astype(np.int32),
            "rating_2025": labels_2025["rating_2025"].to_numpy(),
            "rd_2025": labels_2025["rd_2025"].to_numpy(),
        }
    )


def get_split_path(data_dir=DATA_DIR) -> Path:
    """Return where the split table is cached.

    The name contains both dataset commits, the split seed and the split
    version, so changing any of them builds a new table instead of reusing a
    stale one.

    Args:
        data_dir: Root data folder.

    Returns:
        Path of the parquet file.
    """
    name = f"{LABEL_REVISION[:12]}_{OLD_REVISION[:12]}_{SPLIT_SEED}_v{SPLIT_VERSION}.parquet"
    return Path(data_dir) / "splits" / name


def load_puzzles(data_dir=DATA_DIR, processes: int = 1) -> pd.DataFrame:
    """Return every puzzle of the labelled snapshot with its split assignment.

    The first call downloads both snapshots (about 1.4 GB), builds the split
    table and caches it; later calls only read files. Nothing is filtered
    here: use ``select_puzzles`` to get the puzzles of one split.

    Args:
        data_dir: Root data folder.
        processes: Worker processes used if the split table must be built.

    Returns:
        One row per puzzle: the Lichess columns followed by the split-table
        columns described in the module docstring.
    """
    puzzles = read_snapshot(LABEL_REVISION, data_dir=data_dir)
    path = get_split_path(data_dir)
    if not path.exists():
        old = read_snapshot(OLD_REVISION, columns=["PuzzleId", "Rating", "RatingDeviation"], data_dir=data_dir)
        table = build_split_table(puzzles, old, processes)
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".unfinished")
        table.to_parquet(unfinished, index=False)
        unfinished.replace(path)  # an interrupted write never leaves a half-written table behind
    splits = pd.read_parquet(path, dtype_backend="pyarrow")
    if len(splits) != len(puzzles) or (splits["PuzzleId"].to_numpy() != puzzles["PuzzleId"].to_numpy()).any():
        raise AssertionError(f"{path} does not match the puzzle snapshot; delete it to rebuild")
    return pd.concat([puzzles, splits.drop(columns="PuzzleId")], axis=1)


def passes_filters(table: pd.DataFrame, max_rd: int = MAX_RATING_DEVIATION, min_plays: int = MIN_PLAYS) -> pd.Series:
    """Mark the puzzles whose rating is reliable enough to use as a label.

    Args:
        table: Puzzle table from ``load_puzzles``.
        max_rd: Largest rating deviation to keep.
        min_plays: Smallest number of attempts to keep.

    Returns:
        Boolean Series aligned with ``table``.
    """
    return (table["RatingDeviation"] <= max_rd) & (table["NbPlays"] >= min_plays)


def select_puzzles(
    table: pd.DataFrame,
    split: str,
    n: int | None = None,
    max_rd: int = MAX_RATING_DEVIATION,
    min_plays: int = MIN_PLAYS,
) -> pd.DataFrame:
    """Return the puzzles of one split that pass the filters.

    Rows come back in ``sample_rank`` order, i.e. shuffled, and ``n`` keeps
    the first n of them. Samples of one split are therefore nested, as long as
    the filters stay the same.

    Args:
        table: Puzzle table from ``load_puzzles``.
        split: One of ``SPLIT_NAMES``.
        n: Sample size; ``None`` returns every eligible puzzle.
        max_rd: Largest rating deviation to keep.
        min_plays: Smallest number of attempts to keep.

    Returns:
        The selected rows with a fresh 0..n-1 index.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {split!r}")
    eligible = table[(table["split"] == split) & passes_filters(table, max_rd, min_plays)]
    if n is not None and n > len(eligible):
        raise ValueError(f"asked for {n:,} {split} puzzles, but only {len(eligible):,} pass the filters")
    chosen = eligible.sort_values("sample_rank")
    return (chosen if n is None else chosen.head(n)).reset_index(drop=True)


def summarize_splits(
    table: pd.DataFrame, max_rd: int = MAX_RATING_DEVIATION, min_plays: int = MIN_PLAYS
) -> pd.DataFrame:
    """Count the puzzles of each split before and after the filters.

    Args:
        table: Puzzle table from ``load_puzzles``.
        max_rd: Largest rating deviation to keep.
        min_plays: Smallest number of attempts to keep.

    Returns:
        One row per split: ``puzzles`` (all), ``kept`` (pass the filters), and
        the mean, standard deviation, minimum and maximum rating of the kept
        ones (``rating_mean``, ``rating_std``, ``rating_min``, ``rating_max``).
    """
    frame = pd.DataFrame(
        {
            "split": table["split"].to_numpy(),
            "rating": table["Rating"].to_numpy(dtype=float),
            "kept": passes_filters(table, max_rd, min_plays).to_numpy(dtype=bool),
        }
    )
    counts = frame.groupby("split").agg(puzzles=("kept", "size"), kept=("kept", "sum"))
    ratings = frame[frame["kept"]].groupby("split")["rating"].agg(["mean", "std", "min", "max"])
    return counts.join(ratings.round(1).add_prefix("rating_")).reindex(list(SPLIT_NAMES))


def plot_rating_histograms(
    table: pd.DataFrame, path=None, max_rd: int = MAX_RATING_DEVIATION, min_plays: int = MIN_PLAYS
):
    """Plot the rating distribution before and after the filters.

    (a) All puzzles against the ones the filters keep, as counts. (b) The
    kept older puzzles against the kept new ones (the primary test set), as
    shares of each set, since the sets differ in size. Drawn at paper size
    (5.5 inches wide, like ``evaluate.REPORT_WIDTH``), so it prints at its
    natural size.

    Args:
        table: Puzzle table from ``load_puzzles``.
        path: Where to save the figure (PNG or PDF, from the suffix); ``None`` does
            not save it.
        max_rd: Largest rating deviation to keep.
        min_plays: Smallest number of attempts to keep.

    Returns:
        The matplotlib ``Figure``.
    """
    # White surface, so the figure blends into a printed page.
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e1e0d9", "#ffffff"
    blue, orange, gray = "#2a78d6", "#eb6834", "#c3c2b7"
    rating = table["Rating"].to_numpy()
    kept = passes_filters(table, max_rd, min_plays).to_numpy(dtype=bool)
    is_new = table["is_new"].to_numpy(dtype=bool)
    bin_width = 50
    edges = np.arange(int(rating.min()) // bin_width * bin_width, int(rating.max()) + bin_width + 1, bin_width)

    def count(mask):
        """Histogram of the selected puzzles' ratings."""
        return np.histogram(rating[mask], edges)[0]

    def share(mask):
        """The same histogram as a percentage of the selected puzzles."""
        return 100 * count(mask) / mask.sum()

    label = f"RD ≤ {max_rd}" + (f", plays ≥ {min_plays}" if min_plays else "")
    style = {"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
             "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42}
    with plt.rc_context(style):  # drawn at paper size (5.5 inches wide), so it needs no rescaling
        fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 1.95), facecolor=surface, layout="constrained")
        everything = np.ones(len(table), dtype=bool)
        left.stairs(count(everything) / 1000, edges, fill=True, color=gray, label=f"all puzzles ({len(table):,})")
        left.stairs(count(kept) / 1000, edges, fill=True, color=blue, label=f"{label} ({kept.sum():,})")
        left.set_ylabel(f"thousand puzzles per {bin_width} points", color=muted)
        for mask, color, name in ((kept & ~is_new, blue, "older, kept"), (kept & is_new, orange, "new, kept")):
            right.stairs(share(mask), edges, color=color, linewidth=1.3, label=f"{name} ({mask.sum():,})")
        right.set_ylabel(f"% of the set per {bin_width} points", color=muted)
        for ax, letter in ((left, "a"), (right, "b")):
            ax.set_facecolor(surface)
            ax.set_xlabel("puzzle rating", color=muted)
            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color=grid, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color(gray)
            ax.tick_params(colors="#898781", length=0, pad=2)
            ax.legend(frameon=False, loc="upper right", handlelength=1.4, labelcolor=ink)
            ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontsize=8, fontweight="bold",
                    color=ink, ha="right", va="bottom")
        if path is not None:
            fig.savefig(path, dpi=300, facecolor=surface)
    return fig
