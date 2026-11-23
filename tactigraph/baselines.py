"""Non-neural baselines B1 and B2.

* **B1** predicts the mean rating of the training sample for every puzzle.
  Any useful model must beat it; its error by rating band shows how hard the
  extreme ratings are.
* **B2** is LightGBM on per-puzzle summary features: hand-crafted ones
  (``puzzle_features``: solution length, material, piece counts, legal and
  forcing moves, the kinds of moves in the solution) plus sums and maxima of
  the main-line node features of the G1 graph (``node_feature_summary``). It
  is a graph-summary baseline: it sees the same information as the G1 model,
  but as totals instead of a graph. The legal- and checking-move counts come
  from ``tactigraph.graphs.piece_mobility``, the same function that fills the
  graph's mobility features, so the two agree by construction.

Both write predictions as a CSV with columns ``puzzle_id, y_pred``, one file
per run under ``results/preds/``, exactly like the neural models, so
``tactigraph.evaluate`` scores every method the same way.

Typical use::

    from tactigraph.data import TRAIN_SAMPLE, VAL_SAMPLE, load_puzzles, select_puzzles
    from tactigraph.baselines import build_b2_features, predict_training_mean, train_lightgbm

    puzzles = load_puzzles()
    train = select_puzzles(puzzles, "train", n=TRAIN_SAMPLE)
    val = select_puzzles(puzzles, "val", n=VAL_SAMPLE)
    b1 = predict_training_mean(train, val)                       # B1: columns puzzle_id, y_pred

    X_train = build_b2_features(train, "train", processes=8)     # B2 features, one row per puzzle
    X_val = build_b2_features(val, "val", processes=8)
    model = train_lightgbm(X_train, train["Rating"], X_val, val["Rating"], params={}, seed=0)

``run.py --model b1`` and ``run.py --model b2`` do this end to end, with the
feature tables cached under ``cache/features/``.
"""

from multiprocessing import Pool
from pathlib import Path

import chess
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from tactigraph.data import LABEL_REVISION, SPLIT_VERSION
from tactigraph.graphs import (
    BUILDER_VERSION,
    NODE_COLUMN_NAMES,
    NODE_DIM,
    NODE_SLICES,
    PIECE,
    PIECE_TYPES,
    load_or_build_graphs,
    material,
    piece_mobility,
    solver_view_line,
)
from tactigraph.train import sample_configurations

# Version of the feature definitions; bump it when puzzle_features changes, so
# cached feature tables from older code are not reused.
FEATURE_VERSION = 2  # 2 (2026-11-01): checking-move counts only count newly created checks
FEATURE_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "features"

# LightGBM settings shared by every B2 run. The tuned ones are drawn from
# B2_SEARCH_SPACE; bagging and feature subsampling below 1 make the seed
# matter, so the three seeds of B2 are three different models.
B2_FIXED_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
}
B2_SEARCH_SPACE = {
    "num_leaves": [15, 31, 63, 127, 255],
    "learning_rate": [0.02, 0.05, 0.1],
    "min_data_in_leaf": [20, 50, 100, 200],
    "feature_fraction": [0.6, 0.8, 0.9],
    "lambda_l2": [0.0, 1.0, 10.0],
}
MAX_BOOSTING_ROUNDS = 5_000
EARLY_STOPPING_ROUNDS = 100


def predict_training_mean(train: pd.DataFrame, to_predict: pd.DataFrame) -> pd.DataFrame:
    """Baseline B1: predict the training sample's mean rating for every puzzle.

    Args:
        train: Training puzzles (column ``Rating``).
        to_predict: Puzzles to predict (column ``PuzzleId``).

    Returns:
        DataFrame with columns ``puzzle_id`` and ``y_pred``, one row per
        puzzle of ``to_predict``.
    """
    mean_rating = float(train["Rating"].to_numpy(dtype=float).mean())
    return pd.DataFrame(
        {"puzzle_id": to_predict["PuzzleId"].to_numpy(dtype=str), "y_pred": np.full(len(to_predict), mean_rating)}
    )


# ---------------------------------------------------------------------------
# B2 features
# ---------------------------------------------------------------------------


def _side_mobility(board: chess.Board, color: bool) -> tuple:
    """Total legal, safe and checking moves of one side's pieces (``piece_mobility`` summed).

    Args:
        board: A position.
        color: The side, ``chess.WHITE`` (the solver) or ``chess.BLACK``.

    Returns:
        ``(legal, safe, checking)``.
    """
    totals = np.zeros(3, dtype=int)
    for square in chess.SquareSet(board.occupied_co[color]):
        totals += piece_mobility(board, square)
    return tuple(int(t) for t in totals)


def _captured_value(board: chess.Board, move: chess.Move) -> int:
    """Value of the piece a move captures (0 if none; en passant captures a pawn).

    Args:
        board: Position before the move.
        move: A legal move.

    Returns:
        The conventional value of the captured piece.
    """
    if not board.is_capture(move):
        return 0
    victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    return (1, 3, 3, 5, 9, 0)[victim - 1]


def puzzle_features(fen_and_moves: tuple) -> dict:
    """Hand-crafted features of one puzzle for B2.

    Everything is computed from the solver's side (see
    ``tactigraph.graphs.solver_view_line``), from the same positions the G1
    graph contains: s_-1, s_0 and the solution line.

    Args:
        fen_and_moves: ``(FEN, Moves)`` of the puzzle.

    Returns:
        Dict of numeric features:

        * ``solution_plies``, ``solver_moves``: length of the solution.
        * ``sol_checks``, ``sol_captures``, ``sol_quiet``, ``sol_promotions``,
          ``sol_castles``, ``sol_captured_value``: the solver's moves.
        * ``opp_checks``, ``opp_captures``, ``opp_captured_value``: the
          opponent's replies.
        * ``first_check``, ``first_capture``, ``first_quiet``,
          ``first_captured_value``, ``first_piece_<type>``: the first
          solution move and the piece that makes it.
        * ``setup_check``, ``setup_capture``, ``setup_captured_value``: the
          opponent's setup move.
        * ``ends_in_mate``.
        * ``material_solver``, ``material_opponent``, ``material_balance``,
          ``final_balance``, ``balance_gain``: material at s_0 and after the
          last move.
        * ``solver_<type>``, ``opponent_<type>``, ``pieces``: piece counts at s_0.
        * ``s0_legal``, ``s0_safe``, ``s0_checking``, ``s0_captures``: the
          solver's options at s_0; ``s0_opp_legal``, ``s0_opp_checking``:
          the opponent's (as if it were their turn).
        * ``decision_legal_mean/min/max``, ``decision_checking_mean/max``,
          ``decision_captures_mean``: the solver's options over all of the
          solver's decisions (s_0, s_2, ...).
    """
    fen, moves = fen_and_moves
    boards, played = solver_view_line(fen, moves)
    setup, solution = played[0], played[1:]
    features = {"solution_plies": len(solution), "solver_moves": (len(solution) + 1) // 2}

    solver_turns = list(zip(boards[1::2], solution[::2]))  # (position, move) of each solver move
    opponent_turns = list(zip(boards[2::2], solution[1::2]))
    features["sol_checks"] = sum(board.gives_check(move) for board, move in solver_turns)
    features["sol_captures"] = sum(board.is_capture(move) for board, move in solver_turns)
    features["sol_quiet"] = sum(
        not board.gives_check(move) and not board.is_capture(move) for board, move in solver_turns
    )
    features["sol_promotions"] = sum(move.promotion is not None for _, move in solver_turns)
    features["sol_castles"] = sum(board.is_castling(move) for board, move in solver_turns)
    features["sol_captured_value"] = sum(_captured_value(board, move) for board, move in solver_turns)
    features["opp_checks"] = sum(board.gives_check(move) for board, move in opponent_turns)
    features["opp_captures"] = sum(board.is_capture(move) for board, move in opponent_turns)
    features["opp_captured_value"] = sum(_captured_value(board, move) for board, move in opponent_turns)

    s0, first = boards[1], solution[0]
    features["first_check"] = int(s0.gives_check(first))
    features["first_capture"] = int(s0.is_capture(first))
    features["first_quiet"] = int(not s0.gives_check(first) and not s0.is_capture(first))
    features["first_captured_value"] = _captured_value(s0, first)
    first_piece = s0.piece_type_at(first.from_square)
    for piece_type, name in enumerate(PIECE_TYPES, start=1):
        features[f"first_piece_{name}"] = int(first_piece == piece_type)

    features["setup_check"] = int(boards[0].gives_check(setup))
    features["setup_capture"] = int(boards[0].is_capture(setup))
    features["setup_captured_value"] = _captured_value(boards[0], setup)
    features["ends_in_mate"] = int(boards[-1].is_checkmate())

    features["material_solver"] = material(s0, chess.WHITE)
    features["material_opponent"] = material(s0, chess.BLACK)
    features["material_balance"] = features["material_solver"] - features["material_opponent"]
    features["final_balance"] = material(boards[-1], chess.WHITE) - material(boards[-1], chess.BLACK)
    features["balance_gain"] = features["final_balance"] - features["material_balance"]
    for piece_type, name in enumerate(PIECE_TYPES, start=1):
        features[f"solver_{name}"] = len(s0.pieces(piece_type, chess.WHITE))
        features[f"opponent_{name}"] = len(s0.pieces(piece_type, chess.BLACK))
    features["pieces"] = len(s0.piece_map())

    legal, safe, checking = _side_mobility(s0, chess.WHITE)
    features.update(s0_legal=legal, s0_safe=safe, s0_checking=checking)
    features["s0_captures"] = sum(s0.is_capture(move) for move in s0.legal_moves)
    opp_legal, _, opp_checking = _side_mobility(s0, chess.BLACK)
    features.update(s0_opp_legal=opp_legal, s0_opp_checking=opp_checking)

    decisions = [_side_mobility(board, chess.WHITE) for board, _ in solver_turns]
    captures = [sum(board.is_capture(move) for move in board.legal_moves) for board, _ in solver_turns]
    legal_counts = [d[0] for d in decisions]
    checking_counts = [d[2] for d in decisions]
    features["decision_legal_mean"] = float(np.mean(legal_counts))
    features["decision_legal_min"] = min(legal_counts)
    features["decision_legal_max"] = max(legal_counts)
    features["decision_checking_mean"] = float(np.mean(checking_counts))
    features["decision_checking_max"] = max(checking_counts)
    features["decision_captures_mean"] = float(np.mean(captures))
    return features


def feature_cache_path(split: str, n: int, kind: str = "handcrafted", cache_dir=FEATURE_CACHE_DIR) -> Path:
    """Return where a B2 feature table of one puzzle sample is cached.

    Args:
        split: Split name, e.g. ``"train"``.
        n: Sample size.
        kind: ``"handcrafted"`` (``puzzle_features`` only) or ``"b2"`` (all
            of B2's features, see ``build_b2_features``).
        cache_dir: Root cache folder.

    Returns:
        Path of the parquet file; its name holds the dataset revision, split,
        feature and graph-builder versions.
    """
    builder = f"_builder{BUILDER_VERSION}" if kind == "b2" else ""  # node summaries come from the graphs
    name = f"{LABEL_REVISION[:12]}_split{SPLIT_VERSION}_features{FEATURE_VERSION}{builder}_{kind}_{split}_{n}.parquet"
    return Path(cache_dir) / name


def build_feature_table(
    rows: pd.DataFrame, processes: int = 1, split: str | None = None, cache_dir=FEATURE_CACHE_DIR
) -> pd.DataFrame:
    """Compute ``puzzle_features`` for many puzzles, cached if ``split`` is given.

    Args:
        rows: Puzzle table with columns ``PuzzleId``, ``FEN`` and ``Moves``.
        processes: Worker processes; 1 computes in this process.
        split: Split name of the sample; when given, the table is cached
            under ``cache_dir`` (default ``cache/features/``) and reused on
            later calls.
        cache_dir: Root folder of the feature caches.

    Returns:
        One row per puzzle, indexed by ``PuzzleId`` in the order of ``rows``.
    """
    path = None if split is None else feature_cache_path(split, len(rows), cache_dir=cache_dir)
    if path is not None and path.exists():
        table = pd.read_parquet(path)
        if table.index.tolist() == rows["PuzzleId"].astype(str).tolist():
            return table
    jobs = list(zip(rows["FEN"].tolist(), rows["Moves"].tolist()))
    bar = dict(total=len(jobs), desc="B2 features", unit="puzzle", mininterval=10)
    if processes > 1:
        with Pool(processes) as pool:
            records = list(tqdm(pool.imap(puzzle_features, jobs, chunksize=256), **bar))
    else:
        records = [puzzle_features(job) for job in tqdm(jobs, **bar)]
    table = pd.DataFrame(records, index=pd.Index(rows["PuzzleId"].astype(str).tolist(), name="PuzzleId"))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path)
    return table


def node_feature_summary(graphs) -> pd.DataFrame:
    """Sums and maxima of every node feature over each graph's main-line nodes.

    These are B2's graph-summary features: everything the G1 model sees on
    its nodes (piece types, squares, degrees under each relation, mobility,
    ...), added up or maximized over all piece copies of the main line, with
    the edges themselves only present through the degree columns.

    Args:
        graphs: A ``tactigraph.graphs.PuzzleGraphs`` or ``PuzzleGraphParts``
            dataset (e.g. from ``load_or_build_graphs``).

    Returns:
        One row per graph, indexed by puzzle ID, with columns
        ``sum_<feature>`` and ``max_<feature>`` for every name in
        ``NODE_COLUMN_NAMES``.
    """
    blocks = []
    for part in getattr(graphs, "parts", [graphs]):  # a cache saved in parts has one block per part
        x = part._data[PIECE].x.float()  # the part's nodes, stacked
        # node offset of each graph (PyG stores a one-graph block without slices)
        offsets = part.slices[PIECE]["x"] if part.slices is not None else torch.tensor([0, x.size(0)])
        graph_of_node = torch.repeat_interleave(torch.arange(len(offsets) - 1), offsets.diff())
        main_line = x[:, NODE_SLICES["is_branch"]].squeeze(1) == 0
        x, graph_of_node = x[main_line], graph_of_node[main_line]
        num_graphs = len(offsets) - 1
        sums = torch.zeros(num_graphs, NODE_DIM).index_add_(0, graph_of_node, x)
        maxima = torch.full((num_graphs, NODE_DIM), float("-inf")).scatter_reduce_(
            0, graph_of_node.unsqueeze(1).expand_as(x), x, reduce="amax"
        )
        blocks.append(torch.cat([sums, maxima], dim=1))
    columns = [f"sum_{name}" for name in NODE_COLUMN_NAMES] + [f"max_{name}" for name in NODE_COLUMN_NAMES]
    index = pd.Index(graphs.puzzle_ids, name="PuzzleId")
    return pd.DataFrame(torch.cat(blocks).numpy(), index=index, columns=columns)


def build_b2_features(
    rows: pd.DataFrame,
    split: str,
    processes: int = 1,
    graph_kwargs: dict | None = None,
    feature_cache_dir=FEATURE_CACHE_DIR,
) -> pd.DataFrame:
    """All of B2's features for one puzzle sample: hand-crafted plus node-feature summaries.

    The result is cached under ``cache/features/``, so only the first call is
    slow (it computes the hand-crafted features and loads the cached G1
    graphs, about 4 GB of memory for the 100k training sample).

    Args:
        rows: The puzzle sample, e.g. ``select_puzzles(table, "train", n=TRAIN_SAMPLE)``.
        split: Its split name (used in the cache file names).
        processes: Worker processes for anything that has to be built.
        graph_kwargs: Extra arguments for ``load_or_build_graphs`` when the
            G1 graphs have to be read: ``cache_dir`` and ``mmap``, so the
            test-set step reuses its own memory-mapped cache instead of
            building a second one. ``None`` keeps the defaults.
        feature_cache_dir: Root folder of the feature caches (the test step's
            validation check passes an empty folder, so everything is rebuilt).

    Returns:
        One row per puzzle, indexed by ``PuzzleId`` in the order of ``rows``.
    """
    path = feature_cache_path(split, len(rows), kind="b2", cache_dir=feature_cache_dir)
    if path.exists():
        table = pd.read_parquet(path)
        if table.index.tolist() == rows["PuzzleId"].astype(str).tolist():
            return table
    hand_crafted = build_feature_table(rows, processes, split=split, cache_dir=feature_cache_dir)
    graphs = load_or_build_graphs(rows, split, "g1", processes=processes, **(graph_kwargs or {}))
    graph_summary = node_feature_summary(graphs)
    table = hand_crafted.join(graph_summary)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path)
    return table


# ---------------------------------------------------------------------------
# B2 model
# ---------------------------------------------------------------------------


def train_lightgbm(X_train, y_train, X_val, y_val, params: dict, seed: int, threads: int = 0):
    """Train one LightGBM regressor, early-stopped on the validation subsample.

    Args:
        X_train: Training features (DataFrame).
        y_train: Training ratings.
        X_val: Validation features, same columns.
        y_val: Validation ratings (used only to choose the number of trees).
        params: Tuned parameters (keys of ``B2_SEARCH_SPACE``); merged over
            ``B2_FIXED_PARAMS``.
        seed: Random seed (bagging, feature subsampling).
        threads: LightGBM threads; 0 uses its default.

    Returns:
        The trained ``lightgbm.Booster``; ``best_iteration`` holds the number
        of trees kept.
    """
    settings = {**B2_FIXED_PARAMS, **params, "seed": seed, "num_threads": threads}
    train_set = lgb.Dataset(X_train, label=np.asarray(y_train, dtype=float))
    val_set = lgb.Dataset(X_val, label=np.asarray(y_val, dtype=float), reference=train_set)
    return lgb.train(
        settings,
        train_set,
        num_boost_round=MAX_BOOSTING_ROUNDS,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )


def predict_lightgbm(model, X) -> np.ndarray:
    """Predict ratings with a trained B2 model, using its best number of trees.

    Args:
        model: A booster from ``train_lightgbm``.
        X: Features with the training columns.

    Returns:
        Predicted ratings.
    """
    return model.predict(X, num_iteration=model.best_iteration)


def tune_lightgbm(X_train, y_train, X_val, y_val, trials: int = 20, search_seed: int = 0, threads: int = 0) -> tuple:
    """Random search over ``B2_SEARCH_SPACE``, scored by validation RMSE.

    The configurations come from ``tactigraph.train.sample_configurations``
    (the same sampler as the GNN search), and each is trained once, with
    seed 0. The number of trials is the tuning budget; the GNN search gets the
    same number.

    Args:
        X_train, y_train: Training features and ratings.
        X_val, y_val: Validation features and ratings.
        trials: Number of configurations to try.
        search_seed: Seed of the random draw of configurations.
        threads: LightGBM threads.

    Returns:
        ``(best_params, results)``: the best configuration, and a DataFrame
        with one row per trial (its parameters, ``rmse`` and ``trees``),
        sorted by RMSE.
    """
    rows = []
    for params in sample_configurations(B2_SEARCH_SPACE, trials, search_seed):
        model = train_lightgbm(X_train, y_train, X_val, y_val, params, seed=0, threads=threads)
        error = predict_lightgbm(model, X_val) - np.asarray(y_val, dtype=float)
        rows.append({**params, "rmse": float(np.sqrt(np.mean(error**2))), "trees": model.best_iteration})
    results = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    integer_settings = ("num_leaves", "min_data_in_leaf")
    best = {
        name: int(results.loc[0, name]) if name in integer_settings else float(results.loc[0, name])
        for name in B2_SEARCH_SPACE
    }
    return best, results
