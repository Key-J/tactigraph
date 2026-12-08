"""Figures that explain how a puzzle becomes a graph, drawn from the real builder output.

Every figure here is computed from ``puzzle_to_graph`` and ``graph_positions``
on one example puzzle, never drawn by hand, so a figure cannot drift from the
code: if the builder changes, rerunning ``uv run python run.py --figures``
redraws it. The example is a smothered mate, the puzzle of the blog's first
figure (``EXAMPLE_PUZZLE``; the same puzzle the tests check by hand).

The three figures, written to ``results/figures/`` as PDF (for LaTeX) and
PNG (for the blog):

* ``graph_positions`` (``plot_position_tree``): the positions each input
  variant contains. G0 is the setup move only, G1 the main line, and G2 adds
  Forcing branches (tempting wrong moves and the opponent's replies).
* ``graph_rule_edges`` (``plot_rule_edges``): the piece graph inside one
  position, with its ``attacks``, ``defends`` and ``xray`` edges on the board.
* ``graph_over_time`` (``plot_piece_timeline``): the whole G1 graph with one
  row per piece and one column per position. It shows the ``identity`` edges
  (to the next copy and to the s_0 hub), the ``move`` edges, and the position
  nodes that pooling reads out.

Colors follow one validated categorical palette (``EDGE_STYLES``): attacks red
and solid, defends blue and dashed, x-rays aqua and dotted, so edge types stay
distinguishable without color (print, color-vision deficiency). Solver pieces
are white nodes and opponent pieces black ones.

Every plotting function takes optional ``width`` (inches) and ``font_scale``
arguments. Their defaults draw paper-size figures (``TEXT_WIDTH_INCHES``, for
a paper-style write-up that is not part of this repository);
``tactigraph.blog_diagrams`` passes larger values to redraw the same figures
at blog size (wider, with larger type), without changing what they show. A
few more optional arguments serve the blog only (``plot_rule_edges``:
``files``, ``adjacent_rad``, ``name_move``; ``plot_position_tree``:
``move_styles``); at their defaults the paper-size figures are unchanged.

Typical use::

    from tactigraph.figures import make_figures
    paths = make_figures("results/figures")
"""

from pathlib import Path

import chess
import matplotlib

matplotlib.use("Agg")  # files only; no display needed
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from tactigraph.graphs import (  # noqa: E402
    MEMBERSHIP_EDGE,
    PIECE,
    decode_nodes,
    graph_positions,
    puzzle_to_graph,
)

# The example puzzle (the blog's first figure): Black's king is in double check
# (Qe6, Nh6); after the setup move ...Kh8 the solver plays Qg8+ Rxg8 Nf7#, a
# smothered mate.
EXAMPLE_PUZZLE = {
    "PuzzleId": "fig1",
    "FEN": "5rk1/6pp/4Q2N/8/8/8/6PP/6K1 b - - 0 1",
    "Moves": "g8h8 e6g8 f8g8 h6f7",
    "Rating": 1500,
}

# Text inks (the dataviz reference palette's light-mode tokens) and a white
# surface, so the figures blend into a printed page.
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
SURFACE = "#ffffff"
LIGHT_SQUARE = "#f1eee8"
DARK_SQUARE = "#d9d3c7"
HIGHLIGHT = "#f3d27a"  # squares of the move that led to a position

# Edge styles. Colors were checked with the dataviz skill's palette validator
# (red, blue, aqua: all checks pass; aqua sits below 3:1 contrast on white, so
# it always comes with a dotted line and a legend entry).
EDGE_STYLES = {
    "attacks": dict(color="#e34948", linestyle="-", label="attacks"),
    "defends": dict(color="#2a78d6", linestyle=(0, (4, 2)), label="defends"),
    "xray": dict(color="#1baf7a", linestyle=(0, (1, 1.5)), label="x-ray"),
    "identity": dict(color="#9a978f", linestyle="-", label="identity (next copy)"),
    "hub": dict(color="#9a978f", linestyle=(0, (3, 2)), label="identity (to the $s_0$ copy)"),
    "move": dict(color=INK, linestyle="-", label="move"),
}

# How each kind of move is drawn between positions in the position tree.
MOVE_STYLES = {
    "opponent": dict(color=INK_SECONDARY, linestyle="-"),
    "solution": dict(color=INK, linestyle="-"),
    "alternative": dict(color=INK, linestyle=(0, (4, 2))),
    "reply": dict(color=INK_SECONDARY, linestyle=(0, (1, 1.5))),
}

# Unicode chess glyphs (DejaVu Sans, matplotlib's default font, has them).
GLYPHS = {
    (chess.WHITE, piece_type): glyph for piece_type, glyph in zip(range(1, 7), "♙♘♗♖♕♔")
} | {(chess.BLACK, piece_type): glyph for piece_type, glyph in zip(range(1, 7), "♟♞♝♜♛♚")}

TEXT_WIDTH_INCHES = 5.5  # NeurIPS text width, so figures need no rescaling


def _position_label(time_step: int, branch_index=None) -> str:
    """Math-text label of a position: ``$s_{t}$`` on the main line, ``$b_{k}$`` for branch k."""
    if branch_index is None:
        return f"$s_{{{time_step}}}$"
    return f"$b_{{{branch_index}}}$"


def draw_board(ax, board: chess.Board, x0: float = 0.0, y0: float = 0.0, square: float = 1.0,
               highlight=(), glyph_size: float = 10.0, coordinates: bool = False,
               coordinate_size: float = 6.0, files: tuple = (0, 7)) -> None:
    """Draw a chess board with piece glyphs into an axis.

    Args:
        ax: Matplotlib axis (data coordinates; the caller sets limits).
        board: The position to draw (White at the bottom).
        x0, y0: Lower-left corner of the board in data coordinates (of the
            a-file, even when it is not drawn).
        square: Side length of one square.
        highlight: Squares to tint (e.g. the from- and to-square of the last move).
        glyph_size: Font size of the piece glyphs, in points.
        coordinates: Whether to print file letters and rank numbers.
        coordinate_size: Font size of those letters and numbers, in points.
        files: First and last file to draw (0 = a, 7 = h); the default draws
            the whole board, ``(3, 7)`` only files d-h (rank numbers then sit
            left of the d-file).
    """
    first, last = files
    for sq in chess.SQUARES:
        file, rank = chess.square_file(sq), chess.square_rank(sq)
        if not first <= file <= last:
            continue
        color = LIGHT_SQUARE if (file + rank) % 2 else DARK_SQUARE
        if sq in highlight:
            color = HIGHLIGHT
        ax.add_patch(Rectangle((x0 + file * square, y0 + rank * square), square, square,
                               facecolor=color, edgecolor="none", zorder=0))
        piece = board.piece_at(sq)
        if piece is not None:
            ax.text(x0 + (file + 0.5) * square, y0 + (rank + 0.47) * square,
                    GLYPHS[(piece.color, piece.piece_type)], ha="center", va="center",
                    fontsize=glyph_size, color=INK, zorder=2)
    ax.add_patch(Rectangle((x0 + first * square, y0), (last - first + 1) * square, 8 * square, facecolor="none",
                           edgecolor=INK_SECONDARY, linewidth=0.6, zorder=3))
    if coordinates:
        for i in range(8):
            if first <= i <= last:
                ax.text(x0 + (i + 0.5) * square, y0 - 0.28 * square, "abcdefgh"[i], ha="center",
                        va="center", fontsize=coordinate_size, color=INK_SECONDARY)
            ax.text(x0 + (first - 0.28) * square, y0 + (i + 0.5) * square, str(i + 1), ha="center",
                    va="center", fontsize=coordinate_size, color=INK_SECONDARY)


def _move_san(board: chess.Board, move: chess.Move) -> str:
    """Standard algebraic notation of a move, with an ellipsis before Black's moves."""
    san = board.san(move)
    return san if board.turn == chess.WHITE else f"\u2026{san}"


def plot_position_tree(row: dict = EXAMPLE_PUZZLE, path=None, width: float = TEXT_WIDTH_INCHES,
                       font_scale: float = 1.0, column_gap: float = 4.4, move_styles: dict | None = None):
    """Draw every position of the puzzle's G2 (Forcing) graph as a tree of small boards.

    The main line s_-1 ... s_T runs along the middle row, one column per time
    step. The branches of the first solver decision hang below it, those of
    the second above it, and so on alternately, so no arrow crosses a board:
    each alternative sits at t + 1 and its replies at t + 2, the first reply
    in the alternative's row and further replies in the next rows out. Arrows
    carry the move (SAN) and are styled by move type; a key in the free corner
    says which positions G0, G1 and G2 contain.

    Args:
        row: A puzzle row (``PuzzleId``, ``FEN``, ``Moves``).
        path: If given, the figure is saved there (the suffix picks the format).
        width: Figure width in inches; the boards and their piece glyphs grow
            with it (the default is the paper text width).
        font_scale: Factor on the size of every label (titles, moves, key).
        column_gap: Horizontal gap between boards, in squares; a wider gap
            leaves room for larger move labels (the boards shrink to fit).
        move_styles: Line style per move type, as ``MOVE_STYLES`` (the
            default); a style may also set ``linewidth`` (default 0.9).

    Returns:
        The matplotlib figure.
    """
    scale = width / TEXT_WIDTH_INCHES  # board size relative to the paper-size figure
    move_styles = MOVE_STYLES if move_styles is None else move_styles
    positions = graph_positions(row, "g2", branch_policy="forcing")
    boards, parents = positions["boards"], positions["parents"]
    moves, kinds, steps = positions["moves"], positions["move_types"], positions["time_steps"]
    num_main = positions["num_main"]

    # Grid slots (column = time step, row 0 = main line, positive rows below).
    slot = {i: (steps[i], 0) for i in range(num_main)}
    branch_number, next_row, direction = {}, {}, {}
    for i in range(num_main, len(boards)):
        if kinds[i] == "alternative":
            decision = parents[i]
            if decision not in direction:  # alternate sides: first decision below, next above, ...
                direction[decision] = 1 if len(direction) % 2 == 0 else -1
                next_row[decision] = 1
            slot[i] = (steps[i], direction[decision] * next_row[decision])
            next_row[decision] += 1
        else:  # a reply: first in its alternative's row, the rest further out
            alternative = parents[i]
            decision = parents[alternative]
            siblings = [j for j in range(num_main, i) if parents[j] == alternative]
            if not siblings:
                slot[i] = (steps[i], slot[alternative][1])
            else:
                slot[i] = (steps[i], direction[decision] * next_row[decision])
                next_row[decision] += 1
        branch_number[i] = len(branch_number) + 1

    first_step = min(steps)
    columns = max(steps) - first_step + 1
    top_row = min(r for _, r in slot.values())
    bottom_row = max(r for _, r in slot.values())
    board_size, gap_x, gap_y = 8.0, column_gap, 4.4  # data units: one square = 1
    pitch_x, pitch_y = board_size + gap_x, board_size + gap_y

    def corner(i):
        """Lower-left corner of board ``i`` in the figure's data units (one square = 1)."""
        column, row_index = slot[i]
        return (column - first_step) * pitch_x, -row_index * pitch_y

    fig, ax = plt.subplots(figsize=(width, scale * 0.95 * (bottom_row - top_row + 1) + 0.3))
    for i, board in enumerate(boards):
        x0, y0 = corner(i)
        highlight = () if moves[i] is None else (moves[i].from_square, moves[i].to_square)
        # glyphs follow the board size, which shrinks as the gaps widen
        draw_board(ax, board, x0, y0, highlight=highlight,
                   glyph_size=5.6 * scale * ((board_size + 4.4) / (board_size + gap_x)))
        ax.text(x0 + 4, y0 + 8.5, _position_label(steps[i], branch_number.get(i)), ha="center",
                va="bottom", fontsize=8 * font_scale, color=INK)
        if parents[i] is None:
            continue
        px, py = corner(parents[i])
        san = _move_san(boards[parents[i]], moves[i])
        style = {"linewidth": 0.9, **move_styles[kinds[i]], "zorder": 4}
        if slot[i][1] == slot[parents[i]][1]:  # same row: a straight arrow between the boards
            ax.add_patch(FancyArrowPatch((px + 8.3, py + 4), (x0 - 0.3, y0 + 4), arrowstyle="-|>",
                                         mutation_scale=7, **style))
            ax.text((px + 8 + x0) / 2, py + 4.6, san, ha="center", va="bottom", fontsize=6 * font_scale,
                    color=INK)
        else:  # another row: down (or up) from the parent, then right into the child
            below = slot[i][1] > slot[parents[i]][1]
            x_line = px + 4 if below else px + 6.3  # clear of the parent's title when going up
            y_start = py - 0.2 if below else py + 8.2
            ax.plot([x_line, x_line], [y_start, y0 + 4], **{k: v for k, v in style.items()})
            ax.add_patch(FancyArrowPatch((x_line, y0 + 4), (x0 - 0.3, y0 + 4), arrowstyle="-|>",
                                         mutation_scale=7, **style))
            ax.text(x_line + 0.5, (y_start + y0 + 4) / 2, san, ha="left", va="center",
                    fontsize=6.5 * font_scale, color=INK)

    # Key, in the empty corner above the start of the main line.
    key_x, key_y = -0.5, -top_row * pitch_y + 7.5 if top_row < 0 else 20.0
    ax.text(key_x, key_y, "G0: $s_{-1}$, $s_0$ (the setup move)\n"
            "G1: the main line $s_{-1}, \\dots, s_T$\n"
            "G2: G1 + the Forcing branches $b_k$", ha="left", va="top", fontsize=7 * font_scale, color=INK,
            linespacing=1.5)
    legend = [Line2D([0], [0], **{"linewidth": 0.9, **move_styles[kind]}, label=kind)
              for kind in ("opponent", "solution", "alternative", "reply")]
    ax.legend(handles=legend, fontsize=6.5 * font_scale, frameon=False, ncol=2, loc="upper left",
              bbox_to_anchor=(0.0, 0.80), title="moves", title_fontsize=6.5 * font_scale, alignment="left")
    ax.set_xlim(-1.0, columns * pitch_x - gap_x + 0.5)
    ax.set_ylim(-bottom_row * pitch_y - 0.8, -top_row * pitch_y + 9.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)
    if path is not None:
        fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.03)
    return fig


def _curved_edge(ax, start, end, rad, shrink, scale: float = 1.0, **style) -> None:
    """Draw one directed edge as a slightly curved arrow between two node centers.

    ``scale`` multiplies the arrow head and line width (1 for the paper-size figure).
    """
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7 * scale,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=shrink, shrinkB=shrink,
                                 linewidth=1.0 * scale, zorder=3, color=style["color"],
                                 linestyle=style["linestyle"]))


def _draw_piece_node(ax, x, y, piece_type: int, is_solver: bool, radius: float = 0.34,
                     fontsize: float = 7.0) -> None:
    """Draw a piece node: a white disc for the solver, a black one for the opponent."""
    face, text = ("white", INK) if is_solver else (INK, "white")
    ax.add_patch(plt.Circle((x, y), radius, facecolor=face, edgecolor=INK, linewidth=0.8, zorder=4))
    ax.text(x, y, chess.piece_symbol(piece_type).upper(), ha="center", va="center",
            fontsize=fontsize, color=text, fontweight="bold", zorder=5)


def plot_rule_edges(row: dict = EXAMPLE_PUZZLE, time_step: int = 1, path=None,
                    width: float = TEXT_WIDTH_INCHES, font_scale: float = 1.0, legend_below: bool = False,
                    files: tuple = (0, 7), adjacent_rad: float | None = None, name_move: bool = False):
    """Draw the piece graph inside one position: nodes on their squares, rule edges between them.

    Args:
        row: A puzzle row (``PuzzleId``, ``FEN``, ``Moves``).
        time_step: Which main-line position to draw. The default, s_1 (right after
            the queen sacrifice Qg8+), has all three rule relations: the queen is
            attacked by the rook and the king and defended by the knight.
        path: If given, the figure is saved there.
        width: Reference width in inches (the board figure is 0.78 of it); the
            board, nodes and node letters grow with it.
        font_scale: Factor on the size of the free labels (coordinates,
            position title, legend).
        legend_below: Put the legend in one row under the board instead of
            to its right (a narrower figure, for the blog).
        files: First and last file to draw (0 = a, 7 = h). Pieces on other
            files are not drawn, so only narrow the board to files that hold
            every piece of the position; the figure narrows with it, so the
            board is drawn larger at a fixed image width.
        adjacent_rad: Curvature of edges between neighboring squares (one
            king step apart), whose arrow heads would otherwise meet; ``None``
            curves them like the others.
        name_move: Write the move that led to the position after its label,
            e.g. "s_1 (after Qg8+)".

    Returns:
        The matplotlib figure.

    Raises:
        ValueError: If a piece of the position stands outside ``files``.
    """
    scale = width / TEXT_WIDTH_INCHES  # board size relative to the paper-size figure
    data = puzzle_to_graph(row, "g1")
    nodes = decode_nodes(data)
    position_index = time_step + 1  # node position 0 is s_-1
    in_position = {i for i, node in enumerate(nodes) if node[0] == position_index}

    first_file, last_file = files
    if any(not first_file <= chess.square_file(nodes[i][1]) <= last_file for i in in_position):
        raise ValueError(f"a piece of s_{time_step} stands outside files {files}")

    def center(i):
        """Plot coordinates of piece node ``i``: the center of its square."""
        square = nodes[i][1]
        return chess.square_file(square) + 0.5, chess.square_rank(square) + 0.5

    def neighbors(s, t):
        """Whether two nodes stand on squares one king step apart."""
        return chess.square_distance(nodes[s][1], nodes[t][1]) == 1

    x_limits = (first_file - 0.6, last_file + 1.1)
    # The same scale as the full board (8.7 squares across width * 0.78 inches), narrower with fewer files.
    fig, ax = plt.subplots(figsize=(width * 0.78 * (x_limits[1] - x_limits[0]) / 8.7, width * 0.68))
    board = chess.Board(None)  # empty board: the nodes stand in for the pieces
    draw_board(ax, board, coordinates=True, coordinate_size=6 * font_scale, files=files)
    shrink_points = 0.3 * 72 * (width * 0.68 / 9.5)  # node radius in points, roughly
    present = []
    for relation in ("attacks", "defends", "xray"):
        source, target = data[(PIECE, relation, PIECE)].edge_index
        for s, t in zip(source.tolist(), target.tolist()):
            if s in in_position and t in in_position:
                rad = adjacent_rad if adjacent_rad is not None and neighbors(s, t) else 0.18
                _curved_edge(ax, center(s), center(t), rad=rad, shrink=shrink_points, scale=scale,
                             **EDGE_STYLES[relation])
                if relation not in present:
                    present.append(relation)
    for i in in_position:
        _draw_piece_node(ax, *center(i), piece_type=nodes[i][2], is_solver=nodes[i][3], radius=0.3,
                         fontsize=7.5 * scale)
    legend = [Line2D([0], [0], linewidth=1.2 * scale, color=EDGE_STYLES[r]["color"],
                     linestyle=EDGE_STYLES[r]["linestyle"], label=EDGE_STYLES[r]["label"])
              for r in present]
    label = _position_label(time_step)
    if name_move:
        positions = graph_positions(row, "g1")
        step = position_index  # the move into s_t is the one stored with that position
        label += f" (after {_move_san(positions['boards'][step - 1], positions['moves'][step])})"
    ax.text((first_file + last_file + 1) / 2, 8.25, label, ha="center", va="bottom", fontsize=9 * font_scale,
            color=INK)
    if legend_below:
        ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(legend),
                  fontsize=7 * font_scale, frameon=False, handlelength=2.5)
    else:
        ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7 * font_scale,
                  frameon=False)
    ax.set_xlim(*x_limits)
    ax.set_ylim(-0.6, 8.9)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)
    if path is not None:
        fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.03)
    return fig


def _piece_groups(data, num_nodes: int) -> list:
    """Group piece copies into pieces by following ``identity`` edges (union-find).

    Args:
        data: A graph from ``puzzle_to_graph``.
        num_nodes: Number of piece nodes.

    Returns:
        A list with each node's group index (one group per physical piece).
    """
    parent = list(range(num_nodes))

    def find(i):
        """Root of node ``i``'s group, halving the path on the way."""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    source, target = data[(PIECE, "identity", PIECE)].edge_index
    for s, t in zip(source.tolist(), target.tolist()):
        parent[find(s)] = find(t)
    roots = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(num_nodes)]


def plot_piece_timeline(row: dict = EXAMPLE_PUZZLE, path=None, width: float = TEXT_WIDTH_INCHES,
                        font_scale: float = 1.0, last_position: int | None = None,
                        legend_below: bool = False):
    """Draw the whole G1 graph: one row per piece, one column per position.

    Each node is one copy of a piece in one position (labelled with its
    square). Gray lines are ``identity`` edges, solid to the piece's next copy
    and dashed to its copy in the hub s_0; thick black arrows are ``move``
    edges, labelled with the move. Each shaded column is one position: its
    piece copies are linked to a position node (the ``in`` membership edges)
    that the first pooling step fills. Rule edges, which stay within a
    column, are left out here (see ``plot_rule_edges``).

    Args:
        row: A puzzle row (``PuzzleId``, ``FEN``, ``Moves``).
        path: If given, the figure is saved there.
        width: Figure width in inches; nodes, lines and the labels inside
            nodes grow with it (the default is the paper text width).
        font_scale: Factor on the size of the free labels (squares, moves,
            position titles, legend).
        last_position: If given, only positions 0 ... ``last_position`` (0 is
            s_-1) and the edges among them are drawn, on the full figure's
            layout: the frames of an animation that builds the graph
            position by position. ``None`` (default) draws every position.
        legend_below: Put the legend under the position nodes instead of to
            the right (a narrower figure, for the blog).

    Returns:
        The matplotlib figure.
    """
    scale = width / TEXT_WIDTH_INCHES  # node size relative to the paper-size figure
    data = puzzle_to_graph(row, "g1")
    nodes = decode_nodes(data)
    groups = _piece_groups(data, len(nodes))
    positions = graph_positions(row, "g1")
    num_positions = len(positions["boards"])

    # Row order: solver pieces first, then the opponent's; by piece value (king
    # first), then by the square of the piece's first copy.
    first_copy = {}
    for i, node in enumerate(nodes):
        group = groups[i]
        if group not in first_copy or node[0] < nodes[first_copy[group]][0]:
            first_copy[group] = i
    value_order = {chess.KING: 0, chess.QUEEN: 1, chess.ROOK: 2, chess.BISHOP: 3, chess.KNIGHT: 4, chess.PAWN: 5}
    ordered = sorted(first_copy, key=lambda g: (not nodes[first_copy[g]][3],
                                                value_order[nodes[first_copy[g]][2]],
                                                nodes[first_copy[g]][1]))
    row_of = {group: r for r, group in enumerate(ordered)}
    last = num_positions - 1 if last_position is None else last_position

    def shown(i):
        """Whether piece node ``i`` belongs to a drawn position."""
        return nodes[i][0] <= last

    column_width, row_height = 1.6, 0.62
    def center(i):
        """Plot coordinates of piece node ``i``: its position's column, its piece's row."""
        return nodes[i][0] * column_width, -row_of[groups[i]] * row_height

    height = scale * (1.6 + 0.24 * len(ordered))
    fig, ax = plt.subplots(figsize=(width, height))
    node_radius = 0.2
    shrink = node_radius * 72 * height / (len(ordered) * row_height + 3.2)  # in points, roughly

    # Identity edges: consecutive copies (solid) or links to the s_0 hub (dashed, curved).
    # Each link is drawn once, left to right, so hub arcs always bow upward and
    # stay inside their piece's row (both directions exist in the model).
    source, target = data[(PIECE, "identity", PIECE)].edge_index
    for s, t in {tuple(sorted(pair, key=lambda i: nodes[i][0])) for pair in zip(source.tolist(), target.tolist())}:
        if not (shown(s) and shown(t)):
            continue
        step_gap = nodes[t][0] - nodes[s][0]
        style = EDGE_STYLES["identity"] if step_gap == 1 else EDGE_STYLES["hub"]
        ax.add_patch(FancyArrowPatch(center(s), center(t), arrowstyle="-", shrinkA=shrink, shrinkB=shrink,
                                     connectionstyle="arc3,rad=0" if step_gap == 1 else "arc3,rad=0.09",
                                     color=style["color"], linestyle=style["linestyle"],
                                     linewidth=0.7 * scale, zorder=1))

    # Move edges, labelled with the move in algebraic notation.
    source, target = data[(PIECE, "move", PIECE)].edge_index
    for s, t in zip(source.tolist(), target.tolist()):
        if not (shown(s) and shown(t)):
            continue
        ax.add_patch(FancyArrowPatch(center(s), center(t), arrowstyle="-|>", mutation_scale=8 * scale,
                                     shrinkA=shrink, shrinkB=shrink, connectionstyle="arc3,rad=0.35",
                                     color=INK, linewidth=1.4 * scale, zorder=2))
        step = nodes[s][0]
        san = _move_san(positions["boards"][step], positions["moves"][step + 1])
        (x0, y0), (x1, y1) = center(s), center(t)
        ax.text((x0 + x1) / 2 + 0.2, min(y0, y1) - 0.33, san, ha="center", va="top", fontsize=6 * font_scale,
                color=INK, zorder=6, bbox=dict(boxstyle="round,pad=0.1", facecolor=SURFACE,
                                                edgecolor="none"))

    # Piece nodes, labelled with their square.
    for i, node in enumerate(nodes):
        if not shown(i):
            continue
        x, y = center(i)
        _draw_piece_node(ax, x, y, piece_type=node[2], is_solver=node[3], radius=node_radius,
                         fontsize=6 * scale)
        ax.text(x + 0.2, y + 0.14, chess.square_name(node[1]), ha="left", va="bottom",
                fontsize=5.5 * font_scale, color=INK_SECONDARY, zorder=5)

    # Position nodes and their membership edges (what the second pooling step reads).
    y_positions = -len(ordered) * row_height - 0.55
    piece_index, position_index = data[MEMBERSHIP_EDGE].edge_index
    members = {}  # position -> the y of its piece copies
    for p, q in zip(piece_index.tolist(), position_index.tolist()):
        if q <= last:
            members.setdefault(q, []).append(center(p)[1])
    for q, ys in members.items():
        ax.add_patch(plt.Rectangle((q * column_width - 0.32, min(ys) - 0.3), 0.64, max(ys) - min(ys) + 0.6,
                                   facecolor="#f0ede6", edgecolor="none", zorder=-1))
        ax.add_patch(FancyArrowPatch((q * column_width, min(ys) - 0.3), (q * column_width, y_positions + 0.19),
                                     arrowstyle="-|>", mutation_scale=6 * scale, color=INK_SECONDARY,
                                     linewidth=0.7 * scale, zorder=1))
    for q in range(last + 1):
        ax.add_patch(Rectangle((q * column_width - 0.3, y_positions - 0.17), 0.6, 0.34,
                               facecolor="#efece6", edgecolor=INK_SECONDARY, linewidth=0.7, zorder=4))
        ax.text(q * column_width, y_positions, _position_label(q - 1), ha="center", va="center",
                fontsize=7 * scale, color=INK, zorder=5)
        ax.text(q * column_width, 0.62, _position_label(q - 1), ha="center", va="bottom", fontsize=8 * font_scale,
                color=INK)
    ax.text(-0.75, y_positions, "position\nnodes", ha="right", va="center", fontsize=6.5 * font_scale,
            color=INK_SECONDARY)
    ax.text(-0.75, (y_positions - (len(ordered) - 1) * row_height) / 2 + 0.05, "gated-sum\npooling",
            ha="right", va="center", fontsize=6 * font_scale, color=INK_SECONDARY)

    legend = [Line2D([0], [0], linewidth=0.8 * scale, color=EDGE_STYLES[k]["color"],
                     linestyle=EDGE_STYLES[k]["linestyle"], label=EDGE_STYLES[k]["label"])
              for k in ("identity", "hub")]
    legend.append(Line2D([0], [0], linewidth=1.4 * scale, color=INK, label="move"))
    if legend_below:
        ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=1,
                  fontsize=6.5 * font_scale, frameon=False, handlelength=2.5)
    else:
        ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.5 * font_scale,
                  frameon=False)
    ax.set_xlim(-1.2, (num_positions - 1) * column_width + 0.7)
    ax.set_ylim(y_positions - 0.4, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)
    if path is not None:
        fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.03)
    return fig


def make_figures(out_dir) -> list:
    """Write every graph-construction figure as PDF and PNG.

    Args:
        out_dir: Folder for the files (created if missing), e.g. ``results/figures``.

    Returns:
        The paths written.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, plot in (("graph_positions", plot_position_tree), ("graph_rule_edges", plot_rule_edges),
                       ("graph_over_time", plot_piece_timeline)):
        fig = plot()
        for suffix in (".pdf", ".png"):
            path = out_dir / f"{name}{suffix}"
            fig.savefig(path, facecolor=SURFACE, dpi=300 if suffix == ".png" else None,
                        bbox_inches="tight", pad_inches=0.03)
            paths.append(path)
        plt.close(fig)
    return paths
