"""Diagrams and code-output images for the blog post, drawn from the code they explain.

This module draws the pictures made for the blog post: the puzzle, the
pipeline, the graph, the model and two printouts of real code output. Each is
computed here from the code it shows:

* the boards and graphs come from ``tactigraph.graphs`` (the builder) and the
  graph figures of ``tactigraph.figures``, redrawn at blog size;
* the model diagrams read their sizes from the code: the tuned settings in
  ``results/tuning/gnn_best.json`` and a ``TactiGraphGNN`` built from them on
  the CPU (layers, hidden width, heads, relation combination, parameters), the
  graph schema constants (``NODE_DIM``, ``EDGE_DIMS``, ``EDGE_FEATURES``) and
  Maia-2's skill levels (``tactigraph.hybrid.SKILL_LEVELS``);
* the code-output images print what ``run.py --describe`` and
  ``print(puzzle_to_graph(row, "g1"))`` print for one real validation puzzle
  (``DESCRIBE_PUZZLE``). ``describe_text`` mirrors ``run.py``'s
  ``describe_puzzle`` from the same library functions; keep the two in sync.

Files written to ``out_dir`` (each name starts with a fixed figure ID; the
post shows its figures unnumbered and in its own order, and leaves some out):

* ``01_puzzle``: the example puzzle as the solver sees it (no rating);
* ``02_pipeline``: puzzle -> positions -> one HeteroData -> GNN -> pooling -> rating;
* ``03_rule_edges``, ``04_positions``, ``05_over_time``: ``figures.plot_rule_edges``
  (files d-h only, where every piece stands), ``plot_position_tree`` and
  ``plot_piece_timeline`` redrawn at blog size;
* ``06_build``: a GIF of the G1 graph built position by position, plus a PNG of
  its last frame (the same picture as ``05_over_time``: a static fallback
  where the GIF cannot be shown, not a figure of its own);
* ``24_message_passing``: a GIF of how far information travels through the
  layers: in the same rows-pieces / columns-positions layout, frame k marks
  the piece copies that can influence the mating knight's vector after k
  layers (a directed path of at most k edges over all ten relations,
  computed by ``message_reach`` and checked a second way), up to the
  reported model's number of layers; plus its last frame as a PNG;
* ``07_describe_output``: the start of ``run.py --describe`` on ``DESCRIBE_PUZZLE``;
* ``08_heterodata``: the printed ``HeteroData`` of the same puzzle (rearranged
  into columns, as a note in the image says);
* ``09_message_passing``: one layer's update of one piece, then the readout;
* ``23_edge_types``: every edge type at a glance, with its features (rule edges on a small real position);
* ``10_equations``: the attention weights and the layer update, set in Computer Modern (mathtext);
* ``11_model``: the whole model, with its sizes;
* ``16_fusion``: Maia-2's move probabilities appended to a move edge.

Format (shared by every blog figure): PNGs and the GIFs exactly ``BLOG_WIDTH_PX``
wide (Medium shows them at half that), white background, no figure titles
(the blog caption is the title; a figure in two parts, such as 09, has a
heading per part), and no text smaller than ``MIN_TEXT_PX`` pixels;
``save_blog_png`` and ``write_build_animation`` check both and raise
otherwise (``write_reach_animation`` too). Text is drawn in the ink colors only.

Typical use (``run.py --blog-figures`` is the entry point that runs it)::

    from tactigraph.blog_diagrams import make_blog_diagrams
    paths = make_blog_diagrams("results/figures/blog")
"""

import io
import json
import math
import textwrap
from pathlib import Path

import chess
import matplotlib
import numpy as np

matplotlib.use("Agg")  # files only; no display needed
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from PIL import Image  # noqa: E402  (Pillow, a matplotlib dependency)

from tactigraph import figures  # noqa: E402
from tactigraph.evaluate import SERIES_COLORS  # noqa: E402
from tactigraph.figures import EDGE_STYLES, EXAMPLE_PUZZLE, GLYPHS, INK, INK_SECONDARY, SURFACE  # noqa: E402
from tactigraph.graphs import (  # noqa: E402
    EDGE_DIMS,
    EDGE_FEATURES,
    EDGE_TYPES,
    MEMBERSHIP_EDGE,
    MOVE_TYPES,
    NODE_DIM,
    PIECE,
    RULE_RELATIONS,
    TEMPORAL_RELATIONS,
    check_graph,
    decode_nodes,
    describe_graph,
    graph_positions,
    puzzle_to_graph,
    solver_view_line,
)
from tactigraph.hybrid import SKILL_LEVELS  # noqa: E402
from tactigraph.model import TactiGraphGNN, count_parameters  # noqa: E402

# ---------------------------------------------------------------------------
# Format
# ---------------------------------------------------------------------------

BLOG_WIDTH_INCHES = 7.0  # drawing width; at BLOG_DPI this is BLOG_WIDTH_PX
BLOG_DPI = 200
BLOG_WIDTH_PX = round(BLOG_WIDTH_INCHES * BLOG_DPI)  # 1,400: Medium shows images about 700 px wide
MIN_TEXT_PX = 30  # smallest allowed text height in the PNG (about 15 px on screen)
GIF_WIDTH_PX = BLOG_WIDTH_PX  # the build animation, as wide as the PNGs so its text meets MIN_TEXT_PX
GIF_MAX_BYTES = 3_000_000  # a GIF has no compression to speak of; keep the page light
GIF_FRAME_MS = 1_200  # how long each position stays before the next appears
GIF_LAST_FRAME_MS = 3_000  # the finished graph stays longer
PAD_INCHES = 0.05  # white margin around figures saved with a tight bounding box

FONT_SIZE = 14  # body text, in points (39 px at BLOG_DPI)
LABEL_SIZE = 12  # labels inside diagram boxes
SMALL_SIZE = 11  # the smallest text (31 px at BLOG_DPI)
MONO_SIZE = 11  # code output
BLOG_RC = {
    "font.family": "DejaVu Sans",
    "font.size": FONT_SIZE,
    "mathtext.fontset": "dejavusans",
    "savefig.facecolor": SURFACE,
}

# Fills of diagram boxes: neutral for data, a light tint of the G2 blue for the
# graph model, and the purple of "G2 + move probabilities" for Maia-2's part.
DATA_FILL = "#f3f1ec"
MODEL_FILL = "#e3eefb"
MAIA_COLOR = "#7d5ccf"  # the blog palette's fifth series color: G2 + move probabilities
MAIA_FILL = "#ece6f8"
BOX_EDGE = "#898781"  # the palette's neutral grey
CODE_BACKGROUND = "#f6f5f1"
CODE_BORDER = "#e1e0d9"
GRAPH_COLOR = SERIES_COLORS[0]  # G2 Forcing's blue, for the graph model's own parts

# ---------------------------------------------------------------------------
# What the diagrams show
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
TUNED_SETTINGS_PATH = REPO_ROOT / "results" / "tuning" / "gnn_best.json"
# The reported GNNs are the "-aggrmax" runs: relations combined by an
# element-wise maximum (run.py's ARCH_VARIANTS["aggrmax"]); the tuned
# settings do not include it because the search ran with the sum.
REPORTED_ARCHITECTURE = {"relation_aggr": "max"}

# The real validation puzzle shown by the code-output figures (07, 08): Lichess
# puzzle 8Sxov of the pinned snapshot (split "val", rating deviation 78). It is
# what ``select_describe_puzzle`` returns on the full puzzle table, copied here
# so the figures can be drawn without the 1.4 GB download; ``split`` is the
# puzzle's split, which ``run.py --describe`` prints.
DESCRIBE_PUZZLE = {
    "PuzzleId": "8Sxov",
    "FEN": "r2q1rk1/ppp1N1pp/3b4/2p1N3/2Q1Pp2/7P/PPP2PP1/3bR1K1 b - - 1 18",
    "Moves": "g8h8 c4g8 f8g8 e5f7",
    "Rating": 1736,
    "split": "val",
}
DESCRIBE_LINES = 22  # lines of the --describe output shown in 07

# The piece whose update 09 shows: the queen right after the sacrifice Qg8+
# (time step 1), which receives messages over six of the ten relations.
MESSAGE_PASSING_PIECE = {"time_step": 1, "square": chess.G8}

# How moves are drawn in 04: as figures.MOVE_STYLES, but the opponent's moves
# dash-dotted and the solution's twice as thick, so the two main-line kinds
# differ in more than a shade of grey.
BLOG_MOVE_STYLES = figures.MOVE_STYLES | {
    "opponent": dict(color=INK_SECONDARY, linestyle=(0, (6, 2, 1, 2))),
    "solution": dict(color=INK, linestyle="-", linewidth=1.8),
}

# Graph figures of tactigraph.figures redrawn at blog size: the figure's own
# width (inches; boards, nodes and node letters grow with it), a factor on its
# free labels, and blog-only options. Saved with a tight bounding box scaled to
# BLOG_WIDTH_PX. 03 draws files d-h only (every piece of s_1 stands there), so
# the crowded corner around g8/h8 is drawn larger; edges between neighboring
# squares curve more, so their arrow heads do not meet.
REDRAWN_FIGURES = {
    "03_rule_edges.png": (figures.plot_rule_edges, {"width": 8.6, "font_scale": 1.3, "legend_below": True,
                                                     "files": (3, 7), "adjacent_rad": 0.6, "name_move": True}),
    "04_positions.png": (figures.plot_position_tree, {"width": 7.0, "font_scale": 1.5, "column_gap": 7.4,
                                                      "move_styles": BLOG_MOVE_STYLES}),
    "05_over_time.png": (figures.plot_piece_timeline, {"width": 7.0, "font_scale": 1.45, "legend_below": True}),
}

# Readable names of the relations (the reversed ones carry messages backwards).
RELATION_NAMES = {"attacks": "attacks", "defends": "defends", "xray": "x-ray", "identity": "identity", "move": "move"}


# ---------------------------------------------------------------------------
# Drawing and saving helpers
# ---------------------------------------------------------------------------


def _canvas(height: float):
    """A blank figure ``BLOG_WIDTH_INCHES`` wide whose data coordinates are inches.

    Args:
        height: Figure height in inches.

    Returns:
        ``(fig, ax)``; ``ax`` covers the whole figure, x from 0 to
        ``BLOG_WIDTH_INCHES`` and y from 0 (bottom) to ``height``.
    """
    fig = plt.figure(figsize=(BLOG_WIDTH_INCHES, height), facecolor=SURFACE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, BLOG_WIDTH_INCHES)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _wrap(text: str, width_inches: float, size: float, bold: bool = False) -> str:
    """Wrap text to a width, estimating DejaVu Sans at 0.56 em per character (0.62 em in bold)."""
    characters = max(4, int(width_inches * 72 / ((0.62 if bold else 0.56) * size)))
    return "\n".join(textwrap.fill(paragraph, characters) for paragraph in text.split("\n"))


def _text_height(text: str, size: float) -> float:
    """Approximate height in inches of a block of text (1.4 x the font size per line)."""
    return (text.count("\n") + 1) * size * 1.4 / 72 if text else 0.0


def _box(ax, x: float, y: float, width: float, height: float, title: str = "", body: str = "",
         fill: str = DATA_FILL, edge: str = BOX_EDGE, title_size: float = FONT_SIZE,
         body_size: float = LABEL_SIZE, tag: str = "") -> None:
    """A rounded box with a bold title and an optional body, centered inside it.

    Args:
        ax: An axis from ``_canvas`` (inch coordinates).
        x, y: Lower-left corner.
        width, height: Size in inches.
        title: Bold first line(s), wrapped to the box.
        body: Regular text under the title, wrapped to the box.
        fill, edge: Face and border colors.
        title_size, body_size: Font sizes in points.
        tag: Optional monospace note at the bottom of the box (e.g. the module
            that implements the step), in the secondary ink.
    """
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=fill, edgecolor=edge, linewidth=1.0, zorder=1))
    inner = width - 0.2
    title_text = _wrap(title, inner, title_size, bold=True) if title else ""
    body_text = _wrap(body, inner, body_size) if body else ""
    gap = 0.06 if title and body else 0.0
    tag_height = _text_height(tag, SMALL_SIZE) + 0.04 if tag else 0.0
    block = _text_height(title_text, title_size) + gap + _text_height(body_text, body_size)
    top = y + tag_height + (height - tag_height + block) / 2
    if title:
        ax.text(x + width / 2, top, title_text, ha="center", va="top", fontsize=title_size,
                fontweight="bold", color=INK, linespacing=1.2, zorder=2)
        top -= _text_height(title_text, title_size) + gap
    if body:
        ax.text(x + width / 2, top, body_text, ha="center", va="top", fontsize=body_size, color=INK,
                linespacing=1.2, zorder=2)
    if tag:
        ax.text(x + width / 2, y + 0.08, tag, ha="center", va="bottom", fontsize=SMALL_SIZE,
                family="DejaVu Sans Mono", color=INK_SECONDARY, zorder=2)


def _arrow(ax, start: tuple, end: tuple, color: str = INK_SECONDARY, width: float = 1.6,
           connection: str = "arc3", style: str = "-|>", linestyle="-") -> None:
    """An arrow between two points (inch coordinates)."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=16, color=color, linewidth=width,
                                 connectionstyle=connection, linestyle=linestyle, shrinkA=0, shrinkB=0, zorder=3))


def _piece_chip(ax, x: float, y: float, piece_type: int, is_solver: bool, radius: float = 0.15,
                size: float = LABEL_SIZE, alpha: float = 1.0) -> None:
    """A piece node as in ``tactigraph.figures``: white disc for the solver, black for the opponent.

    ``alpha`` below 1 draws the chip faded (a node that is present but not the point of the figure).
    """
    face, text = ("white", INK) if is_solver else (INK, "white")
    ax.add_patch(Circle((x, y), radius, facecolor=face, edgecolor=INK, linewidth=1.0, alpha=alpha, zorder=4))
    ax.text(x, y, chess.piece_symbol(piece_type).upper(), ha="center", va="center", fontsize=size,
            fontweight="bold", color=text, alpha=alpha, zorder=5)


def smallest_text_pixels(fig, dpi: float) -> tuple:
    """Height in pixels of the smallest visible text of a figure, at a given dpi.

    Chess glyphs are pictures of pieces, not text, so they are skipped.

    Args:
        fig: A matplotlib figure.
        dpi: The resolution it is saved at.

    Returns:
        ``(pixels, text)`` of the smallest text; ``(inf, "")`` if there is none.
    """
    glyphs = set(GLYPHS.values())
    smallest = (float("inf"), "")
    for text in fig.findobj(Text):
        content = text.get_text().strip()
        if not text.get_visible() or not content or set(content) <= glyphs:
            continue
        pixels = text.get_fontsize() * dpi / 72
        if pixels < smallest[0]:
            smallest = (pixels, content)
    return smallest


def save_blog_png(fig, path, tight: bool = False) -> Path:
    """Save a figure as a blog PNG exactly ``BLOG_WIDTH_PX`` wide, checking the text size.

    Args:
        fig: The figure. Without ``tight`` it must be ``BLOG_WIDTH_INCHES``
            wide (``_canvas``) and is saved at ``BLOG_DPI``.
        path: Where to write the PNG.
        tight: Crop to the drawn content (plus ``PAD_INCHES``) and pick the
            resolution that makes that crop ``BLOG_WIDTH_PX`` wide; used for
            the redrawn paper-size figures, whose width follows their content.
            A pixel of rounding is absorbed by the white margin.

    Returns:
        The path written.

    Raises:
        ValueError: If any text would be smaller than ``MIN_TEXT_PX``, or a
            non-tight figure is not ``BLOG_WIDTH_INCHES`` wide.
    """
    path = Path(path)
    if tight:
        bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        dpi = BLOG_WIDTH_PX / (bbox.width + 2 * PAD_INCHES)
    else:
        if abs(fig.get_figwidth() - BLOG_WIDTH_INCHES) > 1e-9:
            raise ValueError(f"{path.name}: figure is {fig.get_figwidth()} in wide, not {BLOG_WIDTH_INCHES}")
        dpi = BLOG_DPI
    pixels, text = smallest_text_pixels(fig, dpi)
    if pixels < MIN_TEXT_PX:
        raise ValueError(f"{path.name}: text {text!r} would be {pixels:.1f} px tall (minimum {MIN_TEXT_PX})")
    if not tight:
        fig.savefig(path, dpi=dpi, facecolor=SURFACE)
        return path
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor=SURFACE, bbox_inches="tight", pad_inches=PAD_INCHES)
    image = Image.open(buffer).convert("RGB")
    if image.width != BLOG_WIDTH_PX:  # rounding: trim or extend the right margin by a pixel or two
        canvas = Image.new("RGB", (BLOG_WIDTH_PX, image.height), SURFACE)
        canvas.paste(image.crop((0, 0, min(image.width, BLOG_WIDTH_PX), image.height)), (0, 0))
        image = canvas
    image.save(path)
    return path


# ---------------------------------------------------------------------------
# 01: the puzzle
# ---------------------------------------------------------------------------


def draw_puzzle(row: dict = EXAMPLE_PUZZLE):
    """The position the solver faces (s_0, after the setup move), as a board diagram.

    The setup move's squares are highlighted; no rating is shown (the blog
    asks the reader to guess it).

    Args:
        row: A puzzle row (``FEN``, ``Moves``).

    Returns:
        The figure.
    """
    boards, moves = solver_view_line(row["FEN"], row["Moves"])
    board, setup = boards[1], moves[0]  # s_0 and the move that led to it
    square = 0.52
    fig, ax = _canvas(5.0)
    x0, y0 = 0.55, 0.55
    figures.draw_board(ax, board, x0, y0, square=square, highlight=(setup.from_square, setup.to_square),
                       glyph_size=square * 72 * 0.82, coordinates=True, coordinate_size=SMALL_SIZE + 1)
    side = "White" if board.turn == chess.WHITE else "Black"
    ax.text(x0 + 8 * square + 0.4, y0 + 4 * square, f"{side} to play", ha="left", va="center",
            fontsize=FONT_SIZE + 3, color=INK)
    return fig


# ---------------------------------------------------------------------------
# 02: the pipeline
# ---------------------------------------------------------------------------

# The steps of the pipeline: (title, body, module that implements it).
PIPELINE_STEPS = (
    ("Lichess puzzle", "FEN + solution moves", "data.py"),
    ("Positions", "setup, solution line, tempting branches", "graphs.py"),
    ("One PyG HeteroData graph", "pieces as nodes; attacks, defends, x-ray, identity, move edges", "graphs.py"),
    ("Relational graph transformer", "message passing between pieces", "model.py"),
    ("Pooling", "pieces \u2192 positions\n\u2192 puzzle", "model.py"),
    ("Predicted rating", "one number per puzzle", "model.py"),
)


def draw_pipeline():
    """02: the pipeline as a flow chart, two rows of three boxes read left to right.

    Data and graph steps are neutral, model steps blue; each box names the
    module that implements it.

    Returns:
        The figure.
    """
    fig, ax = _canvas(4.85)
    width, height, gap, left = 2.03, 2.0, 0.4, 0.06
    rows_y = (2.77, 0.08)
    for i, (title, body, module) in enumerate(PIPELINE_STEPS):
        column, row = i % 3, i // 3
        x, y = left + column * (width + gap), rows_y[row]
        _box(ax, x, y, width, height, title, body, fill=DATA_FILL if i < 3 else MODEL_FILL,
             title_size=LABEL_SIZE + 1, tag=module)
        if column < 2:  # to the next box in the row
            _arrow(ax, (x + width + 0.06, y + height / 2), (x + width + gap - 0.06, y + height / 2))
    # From the end of the first row down to the start of the second.
    x_end, x_start = left + 2 * (width + gap) + width / 2, left + width / 2
    y_mid = (rows_y[0] + rows_y[1] + height) / 2
    ax.plot([x_end, x_end, x_start], [rows_y[0] - 0.06, y_mid, y_mid], color=INK_SECONDARY, linewidth=1.6,
            zorder=3)
    _arrow(ax, (x_start, y_mid), (x_start, rows_y[1] + height + 0.06))
    return fig


# ---------------------------------------------------------------------------
# 07, 08: code output
# ---------------------------------------------------------------------------


def select_describe_puzzle(puzzles):
    """Choose the validation puzzle that the code-output figures print.

    The rule: a validation puzzle with a reliable rating (deviation at most
    80), the "smotheredMate" theme (the pattern of the blog's example), a
    3-ply solution (so the printout stays short) and a rating between 1,400
    and 2,000; the first such puzzle by ID.

    Args:
        puzzles: Puzzle table with ``PuzzleId``, ``FEN``, ``Moves``, ``Rating``,
            ``RatingDeviation``, ``Themes`` and ``split`` (``load_puzzles()``).

    Returns:
        The chosen row (a pandas Series).
    """
    def themes(value):
        """A puzzle's themes as a list (the table stores a string or a list)."""
        return value.split() if isinstance(value, str) else list(value)

    plies = puzzles["Moves"].str.split().str.len() - 1  # the first move is the setup move
    keep = (
        (puzzles["split"] == "val")
        & (puzzles["RatingDeviation"] <= 80)
        & puzzles["Themes"].map(lambda value: "smotheredMate" in themes(value))
        & (plies == 3)
        & puzzles["Rating"].between(1400, 2000)
    )
    return puzzles[keep].sort_values("PuzzleId").iloc[0]


def describe_text(row, variant: str = "g1") -> str:
    """What ``run.py --describe`` prints for a puzzle, from the same functions.

    Mirrors ``run.py``'s ``describe_puzzle`` (which first looks the puzzle up
    in the full table): the puzzle line, the board from the solver's side,
    then ``describe_graph`` after ``check_graph`` has passed.

    Args:
        row: A puzzle row (``PuzzleId``, ``FEN``, ``Moves``, ``Rating``, ``split``).
        variant: Graph variant, as ``--graph`` (default ``"g1"``).

    Returns:
        The printed text.
    """
    board = chess.Board(row["FEN"])
    black_solves = board.turn == chess.WHITE  # the FEN's side to move plays the setup move
    lines = [
        f"{row['PuzzleId']}: rating {row['Rating']}, split {row['split']}, moves {row['Moves']}",
        f"solver: {'Black, so the board is mirrored' if black_solves else 'White'}; s_-1 from the solver's side:",
        str(board.mirror() if black_solves else board),
    ]
    graph = puzzle_to_graph(row, variant)
    check_graph(graph, row)
    lines.append(describe_graph(graph))
    return "\n".join(lines)


def _fit_line(line: str, width_inches: float, size: float = MONO_SIZE) -> str:
    """Trim a line of monospace text to a width, ending it with "…" when cut."""
    characters = int(width_inches * 72 / (0.602 * size))  # DejaVu Sans Mono: 0.602 em per character
    return line if len(line) <= characters else line[: characters - 1] + "\u2026"


def draw_code_output(command: str, sections: list, note: str = ""):
    """Render code output like a terminal screenshot: a command line, then the output.

    Args:
        command: The first line (e.g. ``"$ uv run python run.py --describe 8Sxov"``).
        sections: The output, top to bottom; each section is a list of one or
            two columns (lists of lines), and two columns are set side by side.
            Lines too long for their column are cut with "…".
        note: Optional last line in the secondary ink (e.g. how many lines
            were left out).

    Returns:
        The figure.
    """
    line = MONO_SIZE * 1.32 / 72  # line height in inches
    rows = sum(max(len(column) for column in section) for section in sections) + (1 if note else 0)
    height = 0.3 + 2 * line + rows * line + 0.25
    fig, ax = _canvas(height)
    ax.add_patch(FancyBboxPatch((0.04, 0.04), BLOG_WIDTH_INCHES - 0.08, height - 0.08,
                                boxstyle="round,pad=0,rounding_size=0.1", facecolor=CODE_BACKGROUND,
                                edgecolor=CODE_BORDER, linewidth=1.2))
    left, top = 0.25, height - 0.22
    mono = {"family": "DejaVu Sans Mono", "fontsize": MONO_SIZE, "va": "top", "ha": "left"}
    ax.text(left, top, _fit_line(command, BLOG_WIDTH_INCHES - 0.5), color=INK, fontweight="bold", **mono)
    ax.plot([left, BLOG_WIDTH_INCHES - left], [top - 1.45 * line] * 2, color=CODE_BORDER, linewidth=1.0)
    row = 2  # output starts two lines under the command
    for section in sections:
        column_width = (BLOG_WIDTH_INCHES - 2 * left) / len(section)
        for c, lines in enumerate(section):
            x = left + c * column_width
            for r, text in enumerate(lines):
                ax.text(x, top - (row + r) * line, _fit_line(text, column_width - 0.1), color=INK, **mono)
            if c:  # a thin divider between the columns
                ax.plot([x - 0.12] * 2, [top - (row - 0.1) * line, top - (row + len(lines) - 0.2) * line],
                        color=CODE_BORDER, linewidth=1.0)
        row += max(len(lines) for lines in section)
    if note:
        ax.text(left, top - row * line, note, color=INK_SECONDARY, **mono)
    return fig


def draw_describe_output(row: dict = DESCRIBE_PUZZLE):
    """07: the first ``DESCRIBE_LINES`` lines of ``run.py --describe`` for a real puzzle.

    The first line holds the puzzle's true rating. The rest of the edge list
    is left out, with a note saying how many lines.
    """
    lines = describe_text(row).splitlines()
    shown, rest = lines[:DESCRIBE_LINES], len(lines) - DESCRIBE_LINES
    note = f"\u2026 {rest} more lines (the rest of the edges)" if rest > 0 else ""
    return draw_code_output(f"$ uv run python run.py --describe {row['PuzzleId']}", [[shown]], note)


def draw_heterodata(row: dict = DESCRIBE_PUZZLE):
    """08: ``print(puzzle_to_graph(row, "g1"))`` for the same puzzle.

    The printout is set in three parts so it fits the width without cutting
    lines: the graph-level and node entries; the five relations beside their
    reverses (two columns, so each relation faces its reverse); and the
    membership edges that the readout uses. A note under it says it was
    rearranged.
    """
    lines = str(puzzle_to_graph(row, "g1")).splitlines()
    first_edge = next(i for i, text in enumerate(lines) if text.startswith("  ("))
    first_reverse = next(i for i, text in enumerate(lines) if text.startswith("  (piece, rev_"))
    membership = next(i for i, text in enumerate(lines) if text.startswith(f"  ({', '.join(MEMBERSHIP_EDGE)})"))
    sections = [
        [lines[:first_edge]],
        [lines[first_edge:first_reverse], lines[first_reverse:membership]],
        [lines[membership:]],
    ]
    return draw_code_output('>>> print(puzzle_to_graph(row, "g1"))', sections,
                            note="(printout rearranged: each reverse relation beside its relation)")


# ---------------------------------------------------------------------------
# 09: message passing on one piece
# ---------------------------------------------------------------------------


def incoming_edges(data, node: int) -> dict:
    """The in-neighbors of one piece node, grouped by relation, in ``EDGE_TYPES`` order.

    Args:
        data: A graph from ``puzzle_to_graph``.
        node: Index of the piece node.

    Returns:
        ``relation name -> list of source node indices``, only relations with
        at least one edge into ``node``.
    """
    groups = {}
    for edge_type in EDGE_TYPES:
        source, target = data[edge_type].edge_index
        sources = source[target == node].tolist()
        if sources:
            groups[edge_type[1]] = sources
    return groups


def _relation_label(relation: str) -> str:
    """Readable name of a relation, e.g. ``"rev_xray"`` -> ``"x-ray,\\nreversed"`` (two lines)."""
    if relation.startswith("rev_"):
        return f"{RELATION_NAMES[relation[4:]]},\nreversed"
    return RELATION_NAMES[relation]


def _relation_style(relation: str) -> dict:
    """Color and line style of a relation, as in ``tactigraph.figures`` (a reverse looks like its relation)."""
    return EDGE_STYLES[relation.removeprefix("rev_")]


def _illustrative_weights(count: int) -> list:
    """Attention weights to draw for ``count`` neighbors: exact (1) for one, else a made-up softmax.

    The weights of a trained model differ per puzzle and layer; the figure
    only shows that they are positive and sum to 1 within a relation.
    """
    scores = [math.exp(-0.45 * i) for i in range(count)]  # a softmax of decreasing scores
    return [score / sum(scores) for score in scores]


def model_summary() -> dict:
    """The sizes of the reported GNN, read from the tuned settings and a model built from them.

    The model is built on the CPU with ``TUNED_SETTINGS_PATH`` and
    ``REPORTED_ARCHITECTURE`` (other arguments at ``TactiGraphGNN``'s
    defaults, as ``run.py`` uses them) and inspected, so the diagrams
    describe the code rather than a copy of its settings.

    Returns:
        Dict with ``num_layers``, ``hidden``, ``heads``, ``head_width``,
        ``relation_aggr``, ``feed_forward`` (bool), ``head_hidden`` (the MLP
        head's hidden width), ``parameters`` (G1 inputs) and
        ``parameters_move_maia`` (with the move probabilities).
    """
    tuned = json.loads(TUNED_SETTINGS_PATH.read_text())
    arguments = {key: tuned[key] for key in ("hidden", "num_layers", "dropout", "feed_forward")}
    model = TactiGraphGNN(**arguments, **REPORTED_ARCHITECTURE)
    with_moves = TactiGraphGNN(**arguments, **REPORTED_ARCHITECTURE, move_maia_levels=len(SKILL_LEVELS))
    layer = model.layers[0]
    first_conv = layer.conv.convs[EDGE_TYPES[0]]
    return {
        "num_layers": len(model.layers),
        "hidden": model.encoder.out_features,
        "heads": first_conv.heads,
        "head_width": first_conv.out_channels,
        "relation_aggr": layer.conv.aggr,
        "feed_forward": layer.feed_forward is not None,
        "head_hidden": model.head[0].out_features,
        "parameters": count_parameters(model),
        "parameters_move_maia": count_parameters(with_moves),
    }


def draw_message_passing(row: dict = EXAMPLE_PUZZLE, piece: dict = MESSAGE_PASSING_PIECE):
    """09: how one layer updates one piece, and how the readout turns pieces into a rating.

    Top: the piece's incoming edges in the real G1 graph, grouped by relation
    (each relation has its own weights), an attention weight per edge within
    each relation, one message per relation, the per-feature combination over
    relations the reported models use, then the piece's own vector, residual
    and LayerNorm, and the feed-forward block if the model has one. Bottom:
    the readout. Words only; the equations are in 10.

    Args:
        row: A puzzle row.
        piece: ``time_step`` and ``square`` (solver view) of the piece to show.

    Returns:
        The figure.
    """
    summary = model_summary()
    data = puzzle_to_graph(row, "g1")
    nodes = decode_nodes(data)
    target = next(i for i, node in enumerate(nodes)
                  if node[0] == piece["time_step"] + 1 and node[1] == piece["square"])
    groups = incoming_edges(data, target)
    name = f"{chess.piece_symbol(nodes[target][2]).upper()}{chess.square_name(nodes[target][1])}"

    row_height, readout_height = 0.7, 2.35
    rows_top = readout_height + 0.35 + len(groups) * row_height
    height = rows_top + 1.2
    fig, ax = _canvas(height)
    ax.text(0.08, height - 0.3, f"One layer: how {name} in $s_{{{piece['time_step']}}}$ is updated", ha="left",
            va="center", fontsize=FONT_SIZE, fontweight="bold", color=INK)
    ax.text(0.08, height - 0.58, _wrap(f"Edges into {name}, grouped by relation. Bars: attention weights, which sum "
                                       "to 1 within each relation (values illustrative).", 6.8, SMALL_SIZE),
            ha="left", va="top", fontsize=SMALL_SIZE, color=INK_SECONDARY, linespacing=1.2)

    group_right, message_x, max_x = 3.86, 4.0, (4.52, 4.9)
    y_rows = [rows_top - (k + 0.5) * row_height for k in range(len(groups))]
    for (relation, sources), y in zip(groups.items(), y_rows):
        style = _relation_style(relation)
        ax.add_patch(FancyBboxPatch((0.08, y - row_height / 2 + 0.05), group_right - 0.08, row_height - 0.1,
                                    boxstyle="round,pad=0,rounding_size=0.06", facecolor=SURFACE,
                                    edgecolor=style["color"], linewidth=1.8, linestyle=style["linestyle"]))
        ax.text(0.2, y, _relation_label(relation), ha="left", va="center", fontsize=LABEL_SIZE, color=INK,
                linespacing=1.0)
        for k, (source, weight) in enumerate(zip(sources, _illustrative_weights(len(sources)))):
            x = 1.5 + k * 0.62
            node = nodes[source]
            _piece_chip(ax, x, y + 0.07, node[2], node[3], radius=0.15, size=SMALL_SIZE)
            label = chess.square_name(node[1])
            if node[0] != nodes[target][0]:  # a copy in another position
                label += f" $s_{{{node[0] - 1}}}$"
            ax.text(x + 0.19, y + 0.07, label, ha="left", va="center", fontsize=SMALL_SIZE, color=INK)
            ax.add_patch(Rectangle((x - 0.15, y - 0.2), 0.5 * weight, 0.07, facecolor=GRAPH_COLOR, edgecolor="none"))
            ax.add_patch(Rectangle((x - 0.15, y - 0.2), 0.5, 0.07, facecolor="none", edgecolor=BOX_EDGE,
                                   linewidth=0.6))
        # the relation's one message, then on to the combination over relations
        _arrow(ax, (group_right + 0.01, y), (message_x - 0.02, y), width=1.2)
        for cell in range(4):
            ax.add_patch(Rectangle((message_x + cell * 0.08, y - 0.07), 0.08, 0.14, facecolor=MODEL_FILL,
                                   edgecolor=GRAPH_COLOR, linewidth=0.8))
        _arrow(ax, (message_x + 0.34, y), (max_x[0] - 0.02, y), width=1.2)

    # The combination over relations, then the rest of the update, top to bottom.
    y_top, y_bottom = y_rows[0] + row_height / 2 - 0.05, y_rows[-1] - row_height / 2 + 0.05
    ax.add_patch(FancyBboxPatch((max_x[0], y_bottom), max_x[1] - max_x[0], y_top - y_bottom,
                                boxstyle="round,pad=0,rounding_size=0.06", facecolor=MODEL_FILL,
                                edgecolor=GRAPH_COLOR, linewidth=1.2))
    ax.text(sum(max_x) / 2, (y_top + y_bottom) / 2, f"{summary['relation_aggr']} over relations, per feature",
            rotation=90, ha="center", va="center", fontsize=LABEL_SIZE, color=INK)
    steps = [("add own vector", "(shared weight $W_0$), ReLU"), ("residual + LayerNorm", "")]
    if summary["feed_forward"]:
        steps.append(("feed-forward + LayerNorm", ""))
    steps.append((f"new vector of {name}", ""))
    box_x, box_w, box_gap = 5.08, 1.86, 0.24
    box_h = (y_top - y_bottom - box_gap * (len(steps) - 1)) / len(steps)
    for k, (title, body) in enumerate(steps):
        y = y_top - (k + 1) * box_h - k * box_gap
        last = k == len(steps) - 1
        _box(ax, box_x, y, box_w, box_h, title, body, fill=SURFACE if last else MODEL_FILL,
             edge=GRAPH_COLOR if last else BOX_EDGE, title_size=LABEL_SIZE, body_size=SMALL_SIZE)
        if k:
            _arrow(ax, (box_x + box_w / 2, y + box_h + box_gap - 0.02), (box_x + box_w / 2, y + box_h + 0.02),
                   width=1.2)
    _arrow(ax, (max_x[1] + 0.02, y_top - box_h / 2), (box_x - 0.02, y_top - box_h / 2), width=1.2)

    _draw_readout(ax, summary, height=readout_height)
    return fig


def _draw_readout(ax, summary: dict, height: float) -> None:
    """The readout panel at the bottom of 09: pieces -> positions -> puzzle -> rating.

    Args:
        ax: The figure's axis (inch coordinates).
        summary: ``model_summary()``, for the number of layers.
        height: Height of the panel, from y = 0.
    """
    ax.plot([0.08, BLOG_WIDTH_INCHES - 0.08], [height + 0.15, height + 0.15], color=CODE_BORDER, linewidth=1.0)
    ax.text(0.08, height - 0.15, f"After the {summary['num_layers']} layers: the readout", ha="left", va="center",
            fontsize=FONT_SIZE, fontweight="bold", color=INK)
    base, box_height = 0.06, height - 0.5
    stages = [  # (x, width, label)
        (0.08, 1.3, "pieces"),
        (1.98, 1.4, "positions"),
        (3.98, 1.62, "puzzle"),
        (6.1, 0.82, "rating"),
    ]
    centers = []
    for x, width, label in stages:
        ax.add_patch(FancyBboxPatch((x, base), width, box_height, boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=SURFACE if label == "rating" else DATA_FILL, edgecolor=BOX_EDGE,
                                    linewidth=1.0))
        text = _wrap(label, width - 0.1, LABEL_SIZE)
        ax.text(x + width / 2, base + box_height - 0.1, text, ha="center", va="top", fontsize=LABEL_SIZE,
                color=INK, linespacing=1.1)
        centers.append(base + (box_height - _text_height(text, LABEL_SIZE) - 0.1) / 2)
    # pieces: a few nodes in each of five positions
    for column in range(5):
        for r in range(4):
            y = centers[0] - 0.39 + r * 0.26
            ax.add_patch(Circle((0.27 + column * 0.23, y), 0.07, facecolor="white" if (r + column) % 2 else INK,
                                edgecolor=INK, linewidth=0.8))
    # positions: s_-1 ... s_3 of the example
    for k in range(5):
        y = centers[1] + 0.42 - k * 0.24
        ax.add_patch(Rectangle((2.25, y - 0.08), 0.42, 0.16, facecolor=MODEL_FILL, edgecolor=GRAPH_COLOR,
                               linewidth=0.8))
        ax.text(2.8, y, f"$s_{{{k - 1}}}$", ha="left", va="center", fontsize=SMALL_SIZE, color=INK)
    # puzzle: [main line || branches]
    for x, label, fill in ((4.1, "main\nline", MODEL_FILL), (4.86, "branches\n(G2)", SURFACE)):
        ax.add_patch(Rectangle((x, centers[2] + 0.12), 0.6, 0.2, facecolor=fill, edgecolor=GRAPH_COLOR,
                               linewidth=0.8))
        ax.text(x + 0.3, centers[2] + 0.04, label, ha="center", va="top", fontsize=SMALL_SIZE, color=INK,
                linespacing=1.0)
    ax.text(6.51, centers[3], "MLP\n\u2193\n$\\hat{y}$", ha="center", va="center", fontsize=LABEL_SIZE,
            color=INK, linespacing=1.3)
    for (x0, w0, _), (x1, _, _), label in zip(stages, stages[1:], ("gated\nsum", "gated\nsums", "")):
        y = centers[0]
        _arrow(ax, (x0 + w0 + 0.04, y), (x1 - 0.04, y), width=1.2)
        if label:
            ax.text((x0 + w0 + x1) / 2, y + 0.1, label, ha="center", va="bottom", fontsize=SMALL_SIZE,
                    color=INK_SECONDARY, linespacing=1.0)


# ---------------------------------------------------------------------------
# 10: the equations
# ---------------------------------------------------------------------------

ATTENTION_EQUATION = (
    r"$\alpha^{r}_{vu} = \mathrm{softmax}_{u \in \mathcal{N}_r(v)}"
    r"\left( (Q_r h_v)^{\top} (K_r h_u + E_r e_{uv}) \,/\, \sqrt{d} \right)$"
)
UPDATE_EQUATION = (
    r"$h_v \leftarrow \mathrm{LayerNorm}\left( h_v + \mathrm{ReLU}\left( W_0 h_v + "
    r"\max_{r} \sum_{u \in \mathcal{N}_r(v)} \alpha^{r}_{vu} (V_r h_u + E_r e_{uv}) \right) \right)$"
)


def draw_equations():
    """10: the per-relation attention weights (top) and the layer update (bottom), typeset as equations.

    Set in Computer Modern, matplotlib's ``cm`` math font, which looks like
    LaTeX and needs no TeX installation, so the equations read like those of a
    paper; the symbols are explained in the blog's caption, in the post's own
    font. Both equations share one font size, the largest at which the wider
    one fits the figure (measured, not guessed). The update uses a maximum
    over relations only if the reported models do
    (``model_summary()["relation_aggr"]``); otherwise the figure is refused,
    so it cannot show the wrong operator.

    Returns:
        The figure.

    Raises:
        ValueError: If the reported relation combination is not ``"max"``.
    """
    summary = model_summary()
    if summary["relation_aggr"] != "max":
        raise ValueError(f"the update equation shows a max over relations, the model uses {summary['relation_aggr']}")
    fig, ax = _canvas(2.0)
    texts = [ax.text(BLOG_WIDTH_INCHES / 2, y, equation, ha="center", va="center", color=INK, math_fontfamily="cm")
             for y, equation in ((1.45, ATTENTION_EQUATION), (0.6, UPDATE_EQUATION))]
    renderer = fig.canvas.get_renderer()
    usable = (BLOG_WIDTH_INCHES - 0.4) * fig.dpi  # 0.2 in of margin on each side
    size = FONT_SIZE + 2
    while size > SMALL_SIZE:  # shrink in half points until the wider equation fits
        for text in texts:
            text.set_fontsize(size)
        if max(text.get_window_extent(renderer).width for text in texts) <= usable:
            break
        size -= 0.5
    return fig


# ---------------------------------------------------------------------------
# 11: the model
# ---------------------------------------------------------------------------


def _edge_feature_summary() -> str:
    """Edge-feature widths from ``EDGE_DIMS``, relations of equal width together.

    E.g. ``"attacks, defends, x-ray: 2\\nidentity: 1 · move: 9"``.
    """
    by_width = {}
    for relation in RULE_RELATIONS + TEMPORAL_RELATIONS:
        by_width.setdefault(EDGE_DIMS[(PIECE, relation, PIECE)], []).append(RELATION_NAMES[relation])
    parts = [f"{', '.join(names)}: {width}" for width, names in by_width.items()]
    return parts[0] + "\n" + " \u00b7 ".join(parts[1:])


def draw_model():
    """11: the model from input features to the rating, with the sizes the code uses.

    Every number comes from ``model_summary()`` or the graph schema
    constants; the parameter count is that of the model on G1 graphs.

    Returns:
        The figure.
    """
    s = model_summary()
    heights, gap = (1.15, 1.3, 0.72, 0.95, 0.85, 0.95), 0.34
    fig, ax = _canvas(sum(heights) + gap * (len(heights) - 1) + 0.55)
    left, full = 0.1, BLOG_WIDTH_INCHES - 0.2
    half = (full - 0.3) / 2
    rows, y = [], fig.get_figheight() - 0.08
    for height in heights:  # (bottom, height) of each row, top to bottom
        y -= height
        rows.append((y, height))
        y -= gap
    split = [left + half / 2, left + half + 0.3 + half / 2]  # centers of a row of two boxes
    middle = left + full / 2

    y, h = rows[0]
    _box(ax, left, y, half, h, "Piece features", f"{NODE_DIM} per node \u2192 linear layer \u2192 {s['hidden']}")
    _box(ax, left + half + 0.3, y, half, h, "Edge features", _edge_feature_summary() + "\n(the same on reverse edges)",
         body_size=SMALL_SIZE)
    y, h = rows[1]
    layer = [f"{len(EDGE_TYPES)} relations (5 and their reverses), {s['heads']} attention heads each",
             f"{s['relation_aggr']} over relations; own vector ($W_0$), ReLU; residual + LayerNorm"]
    if s["feed_forward"]:
        layer.append("then a feed-forward block + LayerNorm")
    _box(ax, left, y, full, h, f"{s['num_layers']} \u00d7 relational transformer layer (width {s['hidden']})",
         "\n".join(layer), fill=MODEL_FILL, edge=GRAPH_COLOR)
    y, h = rows[2]
    _box(ax, left, y, full, h, "Gated-sum pooling: pieces \u2192 one vector per position", fill=MODEL_FILL)
    y, h = rows[3]
    _box(ax, left, y, half, h, "Main-line positions", "gated sum \u2192 one vector", fill=MODEL_FILL)
    _box(ax, left + half + 0.3, y, half, h, "Branch positions (G2)", "gated sum \u2192 one vector (zero in G0, G1)",
         fill=MODEL_FILL)
    y, h = rows[4]
    _box(ax, left, y, full, h, "MLP head on [main \u2016 branch]",
         f"{2 * s['hidden']} \u2192 {s['head_hidden']} \u2192 1", fill=MODEL_FILL)
    y, h = rows[5]
    _box(ax, left, y, full, h, r"Rating: $\hat{y} = \mu + s \cdot \mathrm{MLP}(\dots)$",
         r"$\mu$, $s$: mean and standard deviation of the training ratings", fill=SURFACE, edge=GRAPH_COLOR)

    # Arrows between the rows: (x of each arrow's start, x of its end).
    links = [(split, split), ([middle], [middle]), (split, split),
             (split, [middle - 0.4, middle + 0.4]), ([middle], [middle])]
    for (upper, _), (lower, lower_height), (starts, ends) in zip(rows, rows[1:], links):
        for x0, x1 in zip(starts, ends):
            _arrow(ax, (x0, upper - 0.04), (x1, lower + lower_height + 0.04))
    ax.text(BLOG_WIDTH_INCHES - 0.12, 0.1, f"{s['parameters']:,} parameters (G1 inputs)", ha="right",
            va="bottom", fontsize=SMALL_SIZE, color=INK_SECONDARY)
    return fig


# ---------------------------------------------------------------------------
# 16: the fusion with Maia-2's move probabilities
# ---------------------------------------------------------------------------

# Labels of the move edge's own feature columns, in EDGE_FEATURES["move"] order.
MOVE_FEATURE_LABELS = list(MOVE_TYPES) + ["capture", "captured value", "check", "mate", "material balance"]


def draw_fusion(row: dict = EXAMPLE_PUZZLE, move_index: int = 1):
    """16: Maia-2's log-probability of a move at each skill level, appended to that move edge's features.

    The position, the move edge and its feature values are read from the
    real G1 graph (``move_index`` 1 is the first solution move, Qg8+ in the
    example); the skill levels are ``SKILL_LEVELS``. The probability bars
    are illustrative: Maia-2 is not loaded here, so their heights only show
    the typical pattern (stronger players find the right move more often).

    Args:
        row: A puzzle row.
        move_index: Which move edge (0 is the setup move).

    Returns:
        The figure.

    Raises:
        ValueError: If ``MOVE_FEATURE_LABELS`` no longer matches the move edges' features.
    """
    if len(MOVE_FEATURE_LABELS) != sum(EDGE_FEATURES["move"].values()):
        raise ValueError("MOVE_FEATURE_LABELS no longer matches EDGE_FEATURES['move']")
    data = puzzle_to_graph(row, "g1")
    nodes = decode_nodes(data)
    move_edge = data[(PIECE, "move", PIECE)]
    source, target = move_edge.edge_index[:, move_index].tolist()
    values = move_edge.edge_attr[move_index].tolist()
    boards, moves = solver_view_line(row["FEN"], row["Moves"])
    board, move = boards[move_index], moves[move_index]
    san = board.san(move)

    fig, ax = _canvas(5.75)
    # The position the move is played from, read by frozen Maia-2.
    square, board_x, board_y = 0.2, 0.15, 3.75
    figures.draw_board(ax, board, board_x, board_y, square=square, glyph_size=square * 72 * 0.8)
    ax.text(board_x + 4 * square, board_y + 8 * square + 0.06, f"$s_{{{move_index - 1}}}$", ha="center",
            va="bottom", fontsize=LABEL_SIZE, color=INK)
    _arrow(ax, (1.85, 4.55), (2.15, 4.55))
    _box(ax, 2.2, 3.95, 1.75, 1.2, "Maia-2 (frozen)", "pretrained on human games", fill=MAIA_FILL, edge=MAIA_COLOR,
         body_size=SMALL_SIZE)
    _arrow(ax, (4.0, 4.55), (4.3, 4.55))
    ax.text(4.45, 5.55, f"P({san}) for players rated", ha="left", va="center", fontsize=LABEL_SIZE, color=INK)
    ax.text(4.45, 5.2, "(illustrative)", ha="left", va="center", fontsize=SMALL_SIZE, color=INK_SECONDARY)
    for k, level in enumerate(SKILL_LEVELS):
        x = 4.55 + k * 0.75
        bar = 0.3 + 0.25 * k  # illustrative heights
        ax.add_patch(Rectangle((x, 4.05), 0.45, bar, facecolor=MAIA_COLOR, edgecolor="none"))
        ax.text(x + 0.225, 3.98, f"{level:,}", ha="center", va="top", fontsize=SMALL_SIZE, color=INK)
    ax.plot([4.45, 6.75], [4.05, 4.05], color=BOX_EDGE, linewidth=0.8)

    # The move edge between the two copies of the moving piece.
    y_edge = 3.0
    for x, node in ((0.5, nodes[source]), (1.75, nodes[target])):
        _piece_chip(ax, x, y_edge, node[2], node[3], radius=0.17, size=LABEL_SIZE)
        ax.text(x, y_edge - 0.24, f"{chess.square_name(node[1])} in $s_{{{node[0] - 1}}}$", ha="center",
                va="top", fontsize=SMALL_SIZE, color=INK)
    ax.add_patch(FancyArrowPatch((0.5, y_edge), (1.75, y_edge), arrowstyle="-|>", mutation_scale=16, color=INK,
                                 linewidth=2.0, shrinkA=13, shrinkB=13))
    ax.text(1.125, y_edge + 0.12, san, ha="center", va="bottom", fontsize=LABEL_SIZE, color=INK)
    ax.text(2.3, y_edge, "its move edge carries these features:", ha="left", va="center", fontsize=LABEL_SIZE,
            color=INK)

    # The feature vector: the graph's own columns, then one column per skill level.
    cell, x0, y_cells = 0.5, 0.5, 1.75
    labels = MOVE_FEATURE_LABELS + [f"log p at {level:,}" for level in SKILL_LEVELS]
    texts = [f"{v:+g}" if label == "material balance" else f"{v:g}" for label, v in zip(MOVE_FEATURE_LABELS, values)]
    texts += ["log p"] * len(SKILL_LEVELS)
    for k, (label, text) in enumerate(zip(labels, texts)):
        added = k >= len(MOVE_FEATURE_LABELS)
        x = x0 + k * cell
        ax.add_patch(Rectangle((x, y_cells), cell, 0.42, facecolor=MAIA_FILL if added else DATA_FILL,
                               edgecolor=MAIA_COLOR if added else BOX_EDGE, linewidth=1.4 if added else 0.8,
                               zorder=2 if added else 1))
        ax.text(x + cell / 2, y_cells + 0.21, text, ha="center", va="center", fontsize=LABEL_SIZE, color=INK)
        ax.text(x + cell / 2 + 0.05, y_cells - 0.08, label, ha="right", va="top", rotation=55,
                rotation_mode="anchor", fontsize=SMALL_SIZE, color=INK)
    # Brackets naming the two groups of columns.
    own_end = x0 + len(MOVE_FEATURE_LABELS) * cell
    for start, end, text in ((x0, own_end, f"{len(MOVE_FEATURE_LABELS)} from the graph"),
                             (own_end, own_end + len(SKILL_LEVELS) * cell, f"{len(SKILL_LEVELS)} from Maia-2")):
        y = y_cells + 0.52
        ax.plot([start + 0.04, start + 0.04, end - 0.04, end - 0.04], [y - 0.05, y, y, y - 0.05],
                color=INK_SECONDARY, linewidth=1.0)
        ax.text((start + end) / 2, y + 0.05, text, ha="center", va="bottom", fontsize=SMALL_SIZE,
                color=INK_SECONDARY)
    _arrow(ax, (5.3, 3.85), (own_end + 1.5 * cell, y_cells + 0.88), color=MAIA_COLOR)
    ax.text(0.1, 0.08, "The same columns go on the reverse move edge, standardized like the other features.",
            ha="left", va="bottom", fontsize=SMALL_SIZE, color=INK_SECONDARY)
    return fig


# ---------------------------------------------------------------------------
# 06: the graph being built
# ---------------------------------------------------------------------------


def write_build_animation(gif_path, png_path, row: dict = EXAMPLE_PUZZLE) -> list:
    """06: the G1 graph of a puzzle appearing position by position, as a GIF (and its last frame as a PNG).

    Each frame is ``figures.plot_piece_timeline`` with ``last_position`` set,
    so all frames share one layout and the same crop (the finished figure's),
    and each frame's text is checked against ``MIN_TEXT_PX`` as in
    ``save_blog_png``. The PNG is the finished graph, the same picture as
    ``05_over_time.png``: a static fallback for the GIF.

    Args:
        gif_path: Where to write the GIF (``GIF_WIDTH_PX`` wide, at most ``GIF_MAX_BYTES``).
        png_path: Where to write the last frame as a blog PNG.
        row: A puzzle row.

    Returns:
        The two paths.

    Raises:
        ValueError: If a frame has text smaller than ``MIN_TEXT_PX``, or the
            GIF comes out larger than ``GIF_MAX_BYTES``.
    """
    plot, options = REDRAWN_FIGURES["05_over_time.png"]
    full = plot(row, **options)
    save_blog_png(full, png_path, tight=True)
    bbox = full.get_tightbbox(full.canvas.get_renderer()).padded(PAD_INCHES)
    plt.close(full)
    dpi = GIF_WIDTH_PX / bbox.width
    num_positions = len(solver_view_line(row["FEN"], row["Moves"])[0])
    frames = []
    for last in range(num_positions):
        fig = plot(row, **options, last_position=last)
        pixels, text = smallest_text_pixels(fig, dpi)
        if pixels < MIN_TEXT_PX:
            plt.close(fig)
            raise ValueError(f"{Path(gif_path).name}, frame {last}: text {text!r} would be {pixels:.1f} px tall "
                             f"(minimum {MIN_TEXT_PX})")
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi, facecolor=SURFACE, bbox_inches=bbox)
        plt.close(fig)
        frame = Image.open(buffer).convert("RGB")
        frames.append(frame.resize((GIF_WIDTH_PX, round(frame.height * GIF_WIDTH_PX / frame.width)))
                      if frame.width != GIF_WIDTH_PX else frame)
    durations = [GIF_FRAME_MS] * (len(frames) - 1) + [GIF_LAST_FRAME_MS]
    palette_frames = [frame.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for frame in frames]
    palette_frames[0].save(gif_path, save_all=True, append_images=palette_frames[1:], duration=durations, loop=0,
                           optimize=True)
    size = Path(gif_path).stat().st_size
    if size > GIF_MAX_BYTES:
        raise ValueError(f"{gif_path} is {size:,} bytes (limit {GIF_MAX_BYTES:,})")
    return [Path(gif_path), Path(png_path)]


# ---------------------------------------------------------------------------
# 24: how far information travels through the layers
# ---------------------------------------------------------------------------

# The piece copy whose receptive field 24 shows: the mating knight after
# 2.Nf7# (time step 3, the last position of the example's G1 graph).
REACH_PIECE = {"time_step": 3, "square": chess.F7}
# Halo colors by hop distance, darker = closer: four steps of the one-hue blue
# ramp of the paper-size figures (``evaluate._BLUES``), 0 = the focus copy itself.
HOP_COLORS = ("#0d366b", "#256abf", "#6da7ec", "#cde2fb")
HOP_EDGE_COLOR = "#3987e5"  # the newest hop's messages, drawn lightly
FADED_ALPHA = 0.28  # piece copies the focus cannot hear from yet
REACH_FRAME_MS = 2_000  # each layer stays long enough to read its sentence
REACH_LAST_FRAME_MS = 4_500


def reported_num_layers() -> int:
    """Number of message-passing layers of the reported GNN (``TUNED_SETTINGS_PATH``)."""
    return int(json.loads(TUNED_SETTINGS_PATH.read_text())["num_layers"])


def message_edges(data) -> set:
    """Every directed piece -> piece edge of a graph, over all ten relations of ``EDGE_TYPES``.

    Each relation sends messages from an edge's source to its target, and the
    model uses all ten (the five ``rev_`` relations make every edge two-way),
    so this union is the graph that information spreads over. Membership
    edges (piece -> position) are left out: they only serve the readout.

    Args:
        data: A graph from ``puzzle_to_graph``.

    Returns:
        A set of ``(source, target)`` piece-node index pairs.
    """
    edges = set()
    for edge_type in EDGE_TYPES:
        source, target = data[edge_type].edge_index
        edges.update(zip(source.tolist(), target.tolist()))
    return edges


def _hops_by_search(edges: set, focus: int, max_hops: int) -> dict:
    """Hop distance to ``focus`` of every node within ``max_hops``, by breadth-first search backwards along edges."""
    sources_into = {}
    for source, target in edges:
        sources_into.setdefault(target, []).append(source)
    distance, frontier = {focus: 0}, [focus]
    for hop in range(1, max_hops + 1):
        frontier = [u for v in frontier for u in sources_into.get(v, []) if u not in distance]
        for u in frontier:
            distance.setdefault(u, hop)
        frontier = list(dict.fromkeys(frontier))
    return distance


def _hops_by_matrix_powers(edges: set, num_nodes: int, focus: int, max_hops: int) -> dict:
    """The same distances from boolean matrix powers: ``u`` is within k hops iff ``(I + A)^k[u, focus]``."""
    adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)  # adjacency[u, v]: an edge u -> v
    if edges:
        source, target = zip(*edges)
        adjacency[list(source), list(target)] = True
    step = adjacency | np.eye(num_nodes, dtype=bool)
    power = np.eye(num_nodes, dtype=bool)
    distance = {focus: 0}
    for hop in range(1, max_hops + 1):
        power = (power.astype(np.int64) @ step.astype(np.int64)) > 0
        for u in np.flatnonzero(power[:, focus]).tolist():
            distance.setdefault(u, hop)
    return distance


def message_reach(data, focus: int, max_hops: int) -> dict:
    """Which piece copies can influence one copy's embedding after each number of layers.

    After k layers the focus copy's vector can depend on exactly the copies
    ``u`` with a directed path ``u -> ... -> focus`` of at most k edges in
    ``message_edges(data)``. The distances are computed twice, by a
    breadth-first search over edge lists and by powers of the boolean
    adjacency matrix, and must agree.

    Args:
        data: A graph from ``puzzle_to_graph``.
        focus: Index of the piece node whose embedding is followed.
        max_hops: Largest number of layers to consider.

    Returns:
        ``node index -> hop distance`` (0 for ``focus``) for every node within
        ``max_hops`` hops; nodes farther away are absent.

    Raises:
        ValueError: If the two computations disagree.
    """
    edges = message_edges(data)
    by_search = _hops_by_search(edges, focus, max_hops)
    by_powers = _hops_by_matrix_powers(edges, data[PIECE].num_nodes, focus, max_hops)
    if by_search != by_powers:
        raise ValueError(f"k-hop sets disagree: search {sorted(by_search.items())}, powers {sorted(by_powers.items())}")
    return by_search


def _timeline_rows(data, nodes: list) -> list:
    """Row of each piece node in ``figures.plot_piece_timeline``'s layout (one row per physical piece).

    The same order as that figure: the solver's pieces first, then the
    opponent's; by value (king first), then by the square of the first copy.
    """
    groups = figures._piece_groups(data, len(nodes))
    first_copy = {}
    for i, node in enumerate(nodes):
        if groups[i] not in first_copy or node[0] < nodes[first_copy[groups[i]]][0]:
            first_copy[groups[i]] = i
    value_order = {chess.KING: 0, chess.QUEEN: 1, chess.ROOK: 2, chess.BISHOP: 3, chess.KNIGHT: 4, chess.PAWN: 5}
    ordered = sorted(first_copy, key=lambda g: (not nodes[first_copy[g]][3], value_order[nodes[first_copy[g]][2]],
                                                nodes[first_copy[g]][1]))
    row_of = {group: r for r, group in enumerate(ordered)}
    return [row_of[group] for group in groups]


def _reach_sentence(hops: int, count: int, total: int, focus_name: str) -> str:
    """The line above a frame of 24, with the real counts."""
    if hops == 0:
        return f"Before the first layer: the {focus_name} depends only on itself"
    return f"After {hops} layer{'s' if hops > 1 else ''}: {count} of {total} piece copies can reach the {focus_name}"


def draw_message_reach(row: dict = EXAMPLE_PUZZLE, piece: dict = REACH_PIECE, max_hops: int | None = None) -> list:
    """24: how far information travels to one piece copy, one frame per number of layers.

    The example's real G1 graph in ``plot_piece_timeline``'s layout (rows =
    pieces, columns = positions). Every piece copy is drawn faded; in frame k
    the copies within k hops of the focus copy (``message_reach``) are drawn
    in full with a halo colored by hop distance, and the edges that carried
    the newest hop's messages (from a copy at distance k to one at k - 1, any
    relation) are drawn lightly. Move arrows and their moves stay in the
    background for orientation.

    Args:
        row: A puzzle row.
        piece: ``time_step`` and ``square`` (solver view) of the focus copy.
        max_hops: Number of layers to show; ``None`` = the reported model's
            (``reported_num_layers``).

    Returns:
        ``(figures, counts)``: one figure per k = 0 ... ``max_hops`` (all the
        same size, ``BLOG_WIDTH_INCHES`` wide) and the number of piece copies
        within k hops, per k.
    """
    max_hops = reported_num_layers() if max_hops is None else max_hops
    data = puzzle_to_graph(row, "g1")
    nodes = decode_nodes(data)
    focus = next(i for i, node in enumerate(nodes)
                 if node[0] == piece["time_step"] + 1 and node[1] == piece["square"])
    distance = message_reach(data, focus, max_hops)
    edges = message_edges(data)
    rows = _timeline_rows(data, nodes)
    num_rows, num_positions = max(rows) + 1, max(node[0] for node in nodes) + 1
    positions = graph_positions(row, "g1")
    focus_name = {chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen",
                  chess.KING: "king", chess.PAWN: "pawn"}[nodes[focus][2]]
    focus_label = (f"{chess.piece_symbol(nodes[focus][2]).upper()}{chess.square_name(nodes[focus][1])} "
                   f"in $s_{{{piece['time_step']}}}$")

    column_gap, row_gap, radius, halo = 1.3, 0.58, 0.15, 0.22
    legend_height, top_height = 1.3, 1.05  # inches below and above the rows
    height = legend_height + num_rows * row_gap + top_height
    x_of = lambda q: 0.85 + q * column_gap  # noqa: E731
    y_of = lambda r: legend_height + (num_rows - r - 0.5) * row_gap  # noqa: E731
    center = lambda i: (x_of(nodes[i][0]), y_of(rows[i]))  # noqa: E731
    shrink = halo * 72 + 1  # points: arrows stop at the halo

    counts, frames = [], []
    for hops in range(max_hops + 1):
        reached = {i: d for i, d in distance.items() if d <= hops}
        counts.append(len(reached))
        fig, ax = _canvas(height)
        ax.text(0.12, height - 0.3, _reach_sentence(hops, len(reached), len(nodes), focus_name), ha="left",
                va="center", fontsize=FONT_SIZE, color=INK)
        for q in range(num_positions):  # position columns, shaded as in 05
            ax.add_patch(Rectangle((x_of(q) - 0.3, legend_height + 0.02), 0.6, num_rows * row_gap - 0.04,
                                   facecolor="#f0ede6", edgecolor="none", zorder=0))
            ax.text(x_of(q), height - 0.78, figures._position_label(q - 1), ha="center", va="center",
                    fontsize=FONT_SIZE, color=INK)

        # Background: next-copy identity lines and the moves, as in 05 (faded).
        for s, t in edges:
            if rows[s] == rows[t] and nodes[t][0] == nodes[s][0] + 1:
                ax.plot(*zip(center(s), center(t)), color=EDGE_STYLES["identity"]["color"], linewidth=1.0,
                        alpha=0.5, zorder=1)
        source, target = data[(PIECE, "move", PIECE)].edge_index
        for s, t in zip(source.tolist(), target.tolist()):
            ax.add_patch(FancyArrowPatch(center(s), center(t), arrowstyle="-|>", mutation_scale=12, shrinkA=shrink,
                                         shrinkB=shrink, connectionstyle="arc3,rad=0.25", color=INK, linewidth=1.6,
                                         alpha=0.35, zorder=1))
            (x0, y0), (x1, y1) = center(s), center(t)
            san = figures._move_san(positions["boards"][nodes[s][0]], positions["moves"][nodes[s][0] + 1])
            # under the arrow, in the gap between the columns and above the next row's square labels
            ax.text((x0 + x1) / 2 + 0.1, min(y0, y1) - 0.28, san, ha="center", va="center", fontsize=SMALL_SIZE,
                    color=INK_SECONDARY, zorder=6, bbox=dict(boxstyle="round,pad=0.08", facecolor=SURFACE,
                                                             edgecolor="none", alpha=0.85))

        # The newest hop's messages: u (distance k) -> v (distance k - 1), any relation.
        for s, t in sorted(edges):
            if hops and distance.get(s) == hops and distance.get(t) == hops - 1:
                (x0, y0), (x1, y1) = center(s), center(t)
                if rows[s] == rows[t]:  # temporal: along the row, bowing down when it skips positions
                    rad = 0.0 if abs(nodes[t][0] - nodes[s][0]) == 1 else 0.14 * (1 if x1 > x0 else -1)
                else:  # rule edge within a position: bow to the left, about as far for any length
                    rad = min(0.4, 0.42 / abs(y1 - y0)) * (1 if y1 < y0 else -1)
                ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
                                             shrinkA=shrink, shrinkB=shrink, connectionstyle=f"arc3,rad={rad}",
                                             color=HOP_EDGE_COLOR, linewidth=1.5, alpha=0.8, zorder=2))

        # Piece copies: faded, or in full with a halo colored by hop distance.
        for i, node in enumerate(nodes):
            x, y = center(i)
            alpha = 1.0 if i in reached else FADED_ALPHA
            if i in reached:
                ax.add_patch(Circle((x, y), halo, facecolor=HOP_COLORS[reached[i]], edgecolor="none", zorder=3))
            else:  # an opaque backing, so lines behind a faded chip do not show through it
                ax.add_patch(Circle((x, y), radius, facecolor=SURFACE, edgecolor="none", zorder=3))
            _piece_chip(ax, x, y, node[2], node[3], radius=radius, size=SMALL_SIZE, alpha=alpha)
            ax.text(x + 0.24, y + 0.06, chess.square_name(node[1]), ha="left", va="bottom", fontsize=SMALL_SIZE,
                    color=INK_SECONDARY, alpha=alpha, zorder=5)

        # Legend: halo colors by hop distance, then the message arrows.
        legend_y = legend_height - 0.42
        entries = [f"the {focus_name}, {focus_label}"] + [f"{k} hop{'s' if k > 1 else ''}"
                                                        for k in range(1, max_hops + 1)]
        x, renderer = 0.3, fig.canvas.get_renderer()
        for k, label in enumerate(entries):
            ax.add_patch(Circle((x, legend_y), halo, facecolor=HOP_COLORS[k], edgecolor="none", zorder=3))
            artist = ax.text(x + 0.32, legend_y, label, ha="left", va="center", fontsize=SMALL_SIZE, color=INK)
            x += 0.32 + artist.get_window_extent(renderer).width / fig.dpi + 0.55  # measured, then a gap
        ax.add_patch(FancyArrowPatch((0.08, legend_y - 0.5), (0.52, legend_y - 0.5), arrowstyle="-|>",
                                     mutation_scale=13, color=HOP_EDGE_COLOR, linewidth=1.5, alpha=0.8, shrinkA=0,
                                     shrinkB=0))
        ax.text(0.62, legend_y - 0.5, "the newest hop's messages (any of the ten relations)", ha="left",
                va="center", fontsize=SMALL_SIZE, color=INK)
        frames.append(fig)
    return frames, counts


def write_reach_animation(gif_path, png_path, row: dict = EXAMPLE_PUZZLE) -> list:
    """24: ``draw_message_reach`` as a GIF (k = 0 ... layers, the last held longer) and its last frame as a PNG.

    Frames are checked like ``save_blog_png`` (width, text size) and the GIF
    is written like ``write_build_animation`` (a 64-color palette per frame).

    Args:
        gif_path: Where to write the GIF (``GIF_WIDTH_PX`` wide, at most ``GIF_MAX_BYTES``).
        png_path: Where to write the last frame as a blog PNG.
        row: A puzzle row.

    Returns:
        The two paths.

    Raises:
        ValueError: If a frame has text smaller than ``MIN_TEXT_PX`` or text
            running off the canvas, or the GIF is larger than ``GIF_MAX_BYTES``.
    """
    figs, _ = draw_message_reach(row)
    frames = []
    for k, fig in enumerate(figs):
        renderer = fig.canvas.get_renderer()
        for text in fig.findobj(Text):
            box = text.get_window_extent(renderer)
            if text.get_text().strip() and (box.x0 < 0 or box.x1 > fig.bbox.width):
                plt.close(fig)
                raise ValueError(f"{Path(gif_path).name}, frame {k}: text {text.get_text()!r} runs off the canvas")
        if k == len(figs) - 1:
            save_blog_png(fig, png_path)  # checks the width and the text size
        pixels, text = smallest_text_pixels(fig, BLOG_DPI)
        if pixels < MIN_TEXT_PX:
            plt.close(fig)
            raise ValueError(f"{Path(gif_path).name}, frame {k}: text {text!r} would be {pixels:.1f} px tall "
                             f"(minimum {MIN_TEXT_PX})")
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=BLOG_DPI, facecolor=SURFACE)
        plt.close(fig)
        frames.append(Image.open(buffer).convert("RGB"))
    durations = [REACH_FRAME_MS] * (len(frames) - 1) + [REACH_LAST_FRAME_MS]
    palette_frames = [frame.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for frame in frames]
    palette_frames[0].save(gif_path, save_all=True, append_images=palette_frames[1:], duration=durations, loop=0,
                           optimize=True)
    size = Path(gif_path).stat().st_size
    if size > GIF_MAX_BYTES:
        raise ValueError(f"{gif_path} is {size:,} bytes (limit {GIF_MAX_BYTES:,})")
    return [Path(gif_path), Path(png_path)]


# ---------------------------------------------------------------------------
# 23: the edge types at a glance
# ---------------------------------------------------------------------------

# A small position whose rule edges are exactly one of each rule relation
# (checked in draw_edge_types against graphs.rule_edges): (relation, from, to).
EDGE_EXAMPLE_FEN = "3k4/8/8/3pP3/8/5N2/8/3R2K1 w - - 0 1"
EDGE_EXAMPLES = (("attacks", chess.D1, chess.D5), ("defends", chess.F3, chess.E5), ("xray", chess.D1, chess.D8))
RULE_EDGE_TEXT = {
    "attacks": "a piece \u2192 an enemy piece it attacks (pins are ignored; attacking the king is check)",
    "defends": "a piece \u2192 a friendly piece it protects (a king is never the target)",
    "xray": "a bishop, rook or queen \u2192 the second piece along one of its lines, behind exactly one blocker; "
            "either color, but never its own king (pins, skewers, discovered attacks)",
}


def _styled_arrow(ax, start, end, style: dict, rad: float = 0.0, shrink: float = 9.0, width: float = 2.2) -> None:
    """An edge arrow in one of ``figures.EDGE_STYLES`` or ``figures.MOVE_STYLES`` (inch coordinates)."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, color=style["color"],
                                 linestyle=style["linestyle"], linewidth=width, shrinkA=shrink, shrinkB=shrink,
                                 connectionstyle=f"arc3,rad={rad}", zorder=3))


def _text_below(ax, x: float, top: float, text: str, width: float, size: float = LABEL_SIZE, **style) -> float:
    """Wrap ``text`` to ``width`` inches, draw it with its top at ``top``, and return its measured bottom (inches)."""
    artist = ax.text(x, top, _wrap(text, width, size), ha="left", va="top", fontsize=size, linespacing=1.25,
                     **{"color": INK, **style})
    box = artist.get_window_extent(ax.figure.canvas.get_renderer())
    return top - box.height / ax.figure.dpi


def draw_edge_types():
    """23: every edge type at a glance, with its features.

    Top: the three rule edges inside one position, drawn on a small real
    position (``EDGE_EXAMPLE_FEN``); every drawn edge is checked against
    ``graphs.rule_edges``, so the figure cannot show an edge the builder does
    not make. Bottom: the temporal edges across positions (identity, with its
    links to the s_0 copy, and move, for a solution move and a tempting
    alternative), the features each edge type carries (``EDGE_FEATURES``), and
    the reversed twins that make ten relations. Text blocks are measured as
    they are drawn and stacked top to bottom; the figure is then cropped to
    its content.

    Returns:
        The figure.

    Raises:
        ValueError: If the example position's rule edges are not exactly the
            drawn ones (so the board never hides an edge).
    """
    from tactigraph.graphs import rule_edges

    board = chess.Board(EDGE_EXAMPLE_FEN)
    built = rule_edges(board)
    drawn = {relation: [(source, target)] for relation, source, target in EDGE_EXAMPLES}
    if any(built[relation] != drawn.get(relation, []) for relation in built):
        raise ValueError(f"the example position's rule edges {built} are not exactly the drawn ones {drawn}")
    height = 9.0  # generous; cropped at the end
    fig, ax = _canvas(height)
    heading = {"ha": "left", "va": "top", "fontsize": FONT_SIZE, "fontweight": "bold", "color": INK}
    y = height - 0.1

    # Top: rule edges inside one position (board left, definitions right).
    ax.text(0.12, y, "Inside one position: rule edges", **heading)
    y -= 0.5
    square, first_file = 0.3, 3  # files d-g
    x0, y0 = 0.32 - first_file * square, y - 8 * square
    figures.draw_board(ax, board, x0, y0, square=square, glyph_size=square * 72 * 0.8, files=(first_file, 6))
    center = lambda sq: (x0 + (chess.square_file(sq) + 0.5) * square, y0 + (chess.square_rank(sq) + 0.5) * square)  # noqa: E731
    curve = {"attacks": 0.18, "defends": 0.0, "xray": -0.3}
    for relation, source, target in EDGE_EXAMPLES:
        _styled_arrow(ax, center(source), center(target), figures.EDGE_STYLES[relation], rad=curve[relation])
    left, column = 1.85, 6.9 - 1.85
    top = y
    for relation in RULE_RELATIONS:
        style = figures.EDGE_STYLES[relation]
        ax.add_line(plt.Line2D([left, left + 0.42], [top - 0.12] * 2, color=style["color"],
                               linestyle=style["linestyle"], linewidth=2.4, zorder=3))
        ax.text(left + 0.55, top - 0.12, style["label"], ha="left", va="center", fontsize=LABEL_SIZE,
                fontweight="bold", color=INK)
        top = _text_below(ax, left, top - 0.3, RULE_EDGE_TEXT[relation], column) - 0.2
    top = _text_below(ax, left, top, "Feature on each rule edge: its offset (\u0394file, \u0394rank), target minus source.", column,
                      color=INK_SECONDARY, style="italic")
    y = min(top, y0) - 0.45

    # Bottom: temporal edges across positions.
    ax.text(0.12, y, "Across positions: temporal edges", **heading)
    y -= 0.95
    columns = [0.45 + 0.85 * k for k in range(4)]
    for k, x in enumerate(columns):  # identity: next copy, plus links from the s_0 copy
        _piece_chip(ax, x, y, chess.ROOK, True, radius=0.17)
        ax.text(x, y - 0.32, "s" + chr(0x2080 + k), ha="center", va="top", fontsize=LABEL_SIZE, color=INK_SECONDARY)
    for a, b in zip(columns, columns[1:]):
        _styled_arrow(ax, (a, y), (b, y), figures.EDGE_STYLES["identity"], shrink=13)
    for b in columns[2:]:
        _styled_arrow(ax, (columns[0], y), (b, y), figures.EDGE_STYLES["hub"], rad=-0.45, shrink=13, width=1.8)
    start, solution, branch = (3.95, y), (5.05, y + 0.38), (5.05, y - 0.38)  # move: solution and alternative
    for chip in (start, solution, branch):
        _piece_chip(ax, *chip, chess.KNIGHT, True, radius=0.17)
    _styled_arrow(ax, start, solution, figures.MOVE_STYLES["solution"], shrink=13)
    _styled_arrow(ax, start, branch, figures.MOVE_STYLES["alternative"], shrink=13)
    ax.text(start[0], start[1] - 0.32, "s\u2080", ha="center", va="top", fontsize=LABEL_SIZE, color=INK_SECONDARY)
    ax.text(solution[0] + 0.27, solution[1], "solution (s\u2081)", ha="left", va="center", fontsize=LABEL_SIZE, color=INK)
    ax.text(branch[0] + 0.27, branch[1], "alternative (G2)", ha="left", va="center", fontsize=LABEL_SIZE, color=INK)
    y -= 0.75
    left_bottom = _text_below(ax, 0.12, y, "identity: a piece's copy \u2192 its next copy, and its s\u2080 copy \u2192 "
                              "every later copy (dashed): any two copies are at most two hops apart. "
                              "Feature: the time gap.", 3.3)
    right_bottom = _text_below(ax, 3.7, y, "move: the moving piece's copy before \u2192 after a move, alongside the identity "
                               "edge between the same two copies. Features: move type (solution, opponent, "
                               "alternative, reply), capture, captured value, check, mate, material balance "
                               "(solver minus opponent, after the move).", 3.2)
    y = min(left_bottom, right_bottom) - 0.25

    # Reversed twins and membership edges.
    note = ("Each of the five edge types also has a reversed twin with its own weights (rev_attacks, \u2026; "
            "offsets negated): ten relations. "
            "Membership edges (piece \u2192 position) serve only the readout.")
    note_top = y
    y = _text_below(ax, 0.3, note_top - 0.12, note, 6.4) - 0.12
    ax.add_patch(FancyBboxPatch((0.12, y), 6.76, note_top - y, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=DATA_FILL, edgecolor=BOX_EDGE, linewidth=1.0, zorder=0))

    # Crop to the content (1 inch per data unit is kept).
    bottom = y - 0.08
    fig.set_figheight(height - bottom)
    ax.set_ylim(bottom, height)
    return fig


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

# Figures drawn on a BLOG_WIDTH_INCHES canvas: file name -> function.
DRAWN_FIGURES = {
    "01_puzzle.png": draw_puzzle,
    "02_pipeline.png": draw_pipeline,
    "07_describe_output.png": draw_describe_output,
    "08_heterodata.png": draw_heterodata,
    "09_message_passing.png": draw_message_passing,
    "10_equations.png": draw_equations,
    "11_model.png": draw_model,
    "16_fusion.png": draw_fusion,
    "23_edge_types.png": draw_edge_types,
}


def make_blog_diagrams(out_dir) -> list[Path]:
    """Draw every blog diagram and code-output image into a folder.

    Args:
        out_dir: Folder for the files (created if missing), e.g. ``results/figures/blog``.

    Returns:
        The paths written, in figure-id order.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(BLOG_RC):
        for name, draw in DRAWN_FIGURES.items():
            fig = draw()
            paths.append(save_blog_png(fig, out_dir / name))
            plt.close(fig)
        for name, (plot, options) in REDRAWN_FIGURES.items():
            fig = plot(**options)
            paths.append(save_blog_png(fig, out_dir / name, tight=True))
            plt.close(fig)
        paths += write_build_animation(out_dir / "06_build.gif", out_dir / "06_build.png")
        paths += write_reach_animation(out_dir / "24_message_passing.gif", out_dir / "24_message_passing.png")
    return sorted(paths, key=lambda path: path.name)
