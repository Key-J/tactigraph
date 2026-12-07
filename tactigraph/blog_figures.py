"""The blog's result charts, drawn from the result tables.

Every number in these charts is read from the tables that ``run.py
--evaluate``, ``--analyze`` and ``--evaluate-test`` write under ``results/``,
never typed in, so a chart cannot drift from the results: rescoring a run and
rerunning ``make_blog_figures`` redraws it. The charts were drawn for the blog
post; each file name starts with a fixed figure ID, 12-15 and 17-22 (the post
shows its figures unnumbered and in its own order, and leaves some out):

* ``12_main_results.png`` (``plot_main_results``): validation RMSE of the ten
  main models at 100k training puzzles, graph models and baselines apart from
  the models that use Maia-2's pretrained human-move knowledge.
* ``13_ablations.png`` (``plot_input_ablations``): how much G1's RMSE rises
  when one input is hidden or removed.
* ``14_architectures.png`` (``plot_architectures``): the architecture choices
  tried on G1 (layer type, readout, combining relations, weight averaging).
* ``15_b2_maia_themes.png`` (``plot_b2_move_probabilities``): B2's RMSE per
  theme without and with Maia-2's move probabilities as features (from
  ``experiments/b2_maia_moves.py``).
* ``17_themes.png`` (``plot_themes``): RMSE by Lichess theme for G2 Forcing,
  B3 fine-tuned and G2 + move probabilities, on the themes where B3 and G2
  differ the most.
* ``18_bands.png`` (``plot_bands``): RMSE by 400-point rating band.
* ``19_learning_curve.png`` (``plot_learning_curve``): validation RMSE at
  30k, 100k and 300k training puzzles.
* ``20_reliance.png`` (``plot_reliance``): RMSE increase when one part of the
  input is removed at prediction time, raw and with the average shift removed.
* ``21_test_results.png`` (``plot_test_results``): RMSE on validation and on
  both held-out test sets.
* ``22_test_shift.png`` (``plot_test_shift``): how far each model's average
  prediction moves on the new puzzles, against how far the labels move.

Style (shared by every blog figure): PNGs exactly ``BLOG_WIDTH_PX`` (1,400) pixels
wide, since Medium shows images about 700 px wide; white background; text at
least 11 pt (about 30 px at ``BLOG_DPI``); no titles (the blog's caption is the
title). A model keeps one color in every chart (``MODEL_STYLES``: the
categorical palette of ``tactigraph.evaluate.SERIES_COLORS`` plus a fifth hue
for the fusion model, greys for the rest), and color never works alone: every
series also has a direct label, a marker shape or a legend entry. Printed values
are rounded half up (``format_value``).

Typical use::

    from tactigraph.blog_figures import make_blog_figures
    paths = make_blog_figures("results/figures/blog", "results")
"""

import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; no display needed
import matplotlib.image as mpimg  # noqa: E402  (after choosing the backend)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from tactigraph.evaluate import (  # noqa: E402
    LEARNING_CURVE_SIZES,
    SERIES_COLORS,
    run_family,
    summarize_runs,
    theme_label,
)

# ---------------------------------------------------------------------------
# Page geometry and type. Medium shows an image about 700 px wide, so charts
# are drawn at twice that (7 in at 200 dpi) and the smallest text, 11 pt, is
# about 30 px tall in the PNG (15 px on screen).

BLOG_WIDTH_IN = 7.0
BLOG_DPI = 200
BLOG_WIDTH_PX = round(BLOG_WIDTH_IN * BLOG_DPI)  # 1,400: checked after every save
FONT_BASE = 14  # axis labels
FONT_TICK = 13  # tick and row labels
FONT_VALUE = 12  # numbers printed next to marks, legends, group labels
FONT_NOTE = 11  # the smallest text allowed (about 30 px)
VALUE_GAP_PT = 9  # gap between a mark (bar end, whisker or seed dot) and its printed value, in points
END_LABEL_CHARS = 12  # longest line of a direct label at a line's end (figure 18; figure 19 adds the value)

# Surfaces and inks (the dataviz reference palette's light-mode tokens, as in
# ``tactigraph.figures``): text is always in ``INK`` or ``INK_SECONDARY``,
# never in a series color.
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
GREY = "#898781"  # baselines and models outside the five highlighted ones
FUSION_COLOR = "#7d5ccf"  # fifth categorical hue, for G2 + move probabilities

BLOG_RC = {
    "font.family": "DejaVu Sans",
    "font.size": FONT_BASE,
    "axes.labelsize": FONT_BASE,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.labelsize": FONT_TICK,
    "ytick.labelsize": FONT_TICK,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK,
    "legend.fontsize": FONT_VALUE,
    "axes.linewidth": 1.0,
    "lines.linewidth": 2.0,
    "hatch.linewidth": 1.2,
    "text.color": INK,
}

# Each model's name in the blog post, its short name for legends and direct
# labels, its color and its marker. Keys are run families at the default 100k
# training puzzles; the same model at another size (``b3-ema-n300k``) shares
# the style (``model_style``).
# Short names stay unambiguous within the blog: "G2 Forcing" and "B3
# fine-tuned", since "G2 Random" and "B3 from scratch" also appear.
# The colors: G2 Forcing, B3 fine-tuned, G1 and B2 take
# ``SERIES_COLORS`` in order, G2 + move probabilities the fifth hue, and the
# rest stay grey. The palette passes the dataviz validator's checks (adjacent
# CVD separation, normal-vision floor); green and yellow sit below 3:1 contrast
# on white, so every series is also labelled in text.
MODEL_STYLES = {
    "b1": dict(name="B1 training mean", short="B1", color=GREY, marker="o"),
    "b2": dict(name="B2 LightGBM", short="B2", color=SERIES_COLORS[3], marker="v"),
    "g0-aggrmax-ema": dict(name="G0 (setup move only)", short="G0", color=GREY, marker="o"),
    "g1-aggrmax-ema": dict(name="G1 (solution line)", short="G1", color=SERIES_COLORS[2], marker="^"),
    "g2-random-aggrmax-ema": dict(name="G2 Random branches", short="G2 Random", color=GREY, marker="o"),
    "g2-aggrmax-ema": dict(name="G2 Forcing branches", short="G2 Forcing", color=SERIES_COLORS[0], marker="o"),
    "b3-scratch-ema": dict(name="B3 from scratch", short="B3 from scratch", color=GREY, marker="o"),
    "b3-ema": dict(name="B3 fine-tuned", short="B3 fine-tuned", color=SERIES_COLORS[1], marker="s"),
    "g1-maiamoves-aggrmax-ema": dict(name="G1 + move probabilities", short="G1 + move probabilities",
                                     color=GREY, marker="o"),
    "g2-maiamoves-aggrmax-ema": dict(name="G2 + move probabilities", short="G2 + move probabilities",
                                     color=FUSION_COLOR, marker="D"),
}

# Figure 12: the ten main models at 100k training puzzles, in two groups. B3
# from scratch has no pretraining (it is the non-graph control), so it sits
# with the graph models and baselines.
MAIN_RESULT_GROUPS = (
    ("Graph models and baselines",
     ("b1", "b2", "g0-aggrmax-ema", "g1-aggrmax-ema", "g2-random-aggrmax-ema", "g2-aggrmax-ema", "b3-scratch-ema")),
    ("With pretrained human-move knowledge (Maia-2)",
     ("b3-ema", "g1-maiamoves-aggrmax-ema", "g2-maiamoves-aggrmax-ema")),
)

# Figure 13: G1 retrained with one input hidden or removed, against full G1.
ABLATION_REFERENCE = "g1-aggrmax-ema"
INPUT_ABLATIONS = (
    ("g1-nodeg-aggrmax-ema", "rule-edge counts hidden"),
    ("g1-notime-aggrmax-ema", "time step hidden"),
    ("g1-norule-aggrmax-ema", "rule edges removed"),
    ("g1-nomob-aggrmax-ema", "mobility counts hidden"),
)

# Figure 14: architecture choices on G1, in two groups of (run family, label).
# Plain G1 (``g1``: TransformerConv, sum over relations, no weight averaging)
# is the reference of both groups, so the same run appears in each; its
# second label says so.
ARCHITECTURE_GROUPS = (
    ("Layer type and readout (sum over relations, no weight averaging)",
     (("g1", "TransformerConv"), ("g1-gatv2", "GATv2"), ("g1-jk", "jumping-knowledge readout"))),
    ("Combining relations and weights",
     (("g1", "sum over relations\n(= TransformerConv above)"), ("g1-aggrmax", "max over relations"),
      ("g1-aggrmax-ema", "max + weight averaging (G1)"),
      ("g1-homogeneous-ema", "one relation type + weight averaging"))),
)

# Figure 17: the themes shown, among those with at least ``THEME_MIN_COUNT``
# validation puzzles: where B3 beats G2 by the most and where G2 beats B3.
# (``val_by_themes.csv`` keeps themes with at least 200 puzzles; 250 keeps
# zugzwang, where B3's lead is the largest.)
THEME_MODELS = ("g2-aggrmax-ema", "b3-ema", "g2-maiamoves-aggrmax-ema")
THEME_MIN_COUNT = 250
THEMES_B3_AHEAD = 6
THEMES_G2_AHEAD = 5

# Figures 18 and 19: the five models compared by rating band and by size.
COMPARED_MODELS = ("b2", "g1-aggrmax-ema", "g2-aggrmax-ema", "b3-ema", "g2-maiamoves-aggrmax-ema")

# Figure 20: the models whose reliance tables are drawn, and each removed
# part in plain words, in the order shown (rule edges, temporal edges,
# everything, then the branches and Maia-2's inputs). Conditions not listed
# here are appended after these with their CSV name.
RELIANCE_MODELS = ("g2-aggrmax-ema", "g2-maiamoves-aggrmax-ema")
RELIANCE_REFERENCE = "nothing removed"
RELIANCE_PARTS = {
    "no attacks": "attack edges",
    "no defends": "defend edges",
    "no x-rays": "x-ray edges",
    "no rule edges": "all rule edges",
    "no identity links": "identity links",
    "no move edges": "move edges",
    "no temporal edges": "all temporal edges",
    "no edges at all": "all edges",
    "no branches (G1 graphs)": "branches (G1 graphs)",
    "Maia-2 move probabilities at their mean": "Maia-2 move probabilities\n(set to their mean)",
}
RELIANCE_MISSING = "n/a (no Maia-2 inputs)"  # printed where a model lacks the removed part

# Figures 21 and 22: the models scored on the held-out test sets, and the
# evaluation sets with their labels and marker shapes.
TEST_RESULT_MODELS = ("b1", "b2", "g1-aggrmax-ema", "g2-aggrmax-ema", "b3-ema", "g1-maiamoves-aggrmax-ema",
                      "g2-maiamoves-aggrmax-ema",
                      "b3-ema-n300k", "g2-maiamoves-aggrmax-ema-n300k")
EVALUATION_SETS = (
    ("val", "Validation", "o"),
    ("test_indist", "In-distribution test", "s"),
    ("test_new", "New-puzzle test", "^"),
)


# ---------------------------------------------------------------------------
# Helpers


def round_half_up(value: float, digits: int = 1) -> float:
    """Round with halves away from zero: ``246.25`` -> ``246.3``, ``-0.05`` -> ``-0.1``.

    Python's ``round`` rounds exact halves to even and is at the mercy of
    binary representation (246.25 is exact, 2.675 is not), so a tiny
    sign-aware nudge comes first; it matches the rounding of the numbers in
    the blog post's text.

    Args:
        value: The number to round.
        digits: Decimal places to keep.

    Returns:
        The rounded number.
    """
    return round(value + math.copysign(1e-9, value), digits)


def format_value(value: float, digits: int = 1, sign: bool = False) -> str:
    """Format a number for a chart label, rounded half up (``format_value(0.26, sign=True)`` -> ``"+0.3"``).

    Args:
        value: The number.
        digits: Decimal places.
        sign: Whether to write ``+`` before positive numbers.

    Returns:
        The label text, with a true minus sign for negative numbers.
    """
    rounded = round_half_up(value, digits)
    if rounded == 0:
        rounded = 0.0  # no "-0.0"
    text = f"{rounded:{'+' if sign else ''}.{digits}f}"
    return text.replace("-", "−")


def base_family(family: str) -> str:
    """The model at the default training size: ``"b3-ema-n300k"`` -> ``"b3-ema"``.

    Args:
        family: A run family (run name without the seed).

    Returns:
        The family without a training-size suffix of ``LEARNING_CURVE_SIZES``.
    """
    for suffix in LEARNING_CURVE_SIZES:
        if suffix and family.endswith(suffix):
            return family[: -len(suffix)]
    return family


def model_style(family: str) -> dict:
    """The name, short name, color and marker of a model (``MODEL_STYLES``; grey if unlisted).

    Args:
        family: A run family, at any training size.

    Returns:
        A dict with ``name``, ``short``, ``color`` and ``marker``.
    """
    return MODEL_STYLES.get(base_family(family), dict(name=family, short=family, color=GREY, marker="o"))


def tint(color: str, amount: float) -> str:
    """Mix a color with white: ``amount`` 0 keeps it, 1 gives white.

    Args:
        color: Any matplotlib color.
        amount: The share of white.

    Returns:
        The lighter color as hex.
    """
    return to_hex([c + (1 - c) * amount for c in to_rgb(color)])


def seed_values(metrics: pd.DataFrame, family: str, column: str = "rmse") -> np.ndarray:
    """One model's per-seed values (e.g. the RMSE of ``g1_seed0``, ``g1_seed1``, ...).

    Args:
        metrics: ``metrics_val.csv`` indexed by run name.
        family: The run family.
        column: The metric.

    Returns:
        The values in seed order (empty if the model has no runs).
    """
    runs = sorted(run for run in metrics.index if run_family(run) == family)
    return metrics.loc[runs, column].to_numpy(dtype=float)


def read_val_metrics(results_dir) -> pd.DataFrame:
    """Read ``metrics_val.csv`` (one row per run) indexed by run name.

    Args:
        results_dir: The results folder.

    Returns:
        The per-run validation metrics.
    """
    return pd.read_csv(Path(results_dir) / "metrics_val.csv").set_index("run")


def read_val_summary(results_dir) -> pd.DataFrame:
    """Mean and s.d. over seeds per model on validation, computed from the per-run table.

    The means are recomputed from ``metrics_val.csv`` (four decimals per run)
    with ``evaluate.summarize_runs``, the function that wrote
    ``metrics_val_summary.csv``, rather than read from that summary: it is
    rounded to two decimals, and rounding a rounded value again for display can
    be off by 0.1 (246.2466 is stored as 246.25, which would print as 246.3).

    Args:
        results_dir: The results folder.

    Returns:
        One row per model, indexed by run family, with ``seeds``,
        ``rmse_mean``, ``rmse_sd``, ...
    """
    return summarize_runs(pd.read_csv(Path(results_dir) / "metrics_val.csv").set_index("run"))


def read_test_summary(results_dir) -> pd.DataFrame:
    """Mean and s.d. over seeds per model and test set, computed from ``metrics_test.csv`` (see ``read_val_summary``).

    Args:
        results_dir: The results folder.

    Returns:
        One row per model and test set, with columns ``model``, ``split``,
        ``seeds``, ``rmse_mean``, ``rmse_sd``, ...
    """
    runs = pd.read_csv(Path(results_dir) / "metrics_test.csv")
    parts = [summarize_runs(rows.drop(columns="split").set_index("run")).assign(split=split)
             for split, rows in runs.groupby("split", sort=False)]
    return pd.concat(parts).rename_axis("model").reset_index()


def model_stats(summary: pd.DataFrame, metrics: pd.DataFrame, family: str) -> dict:
    """A model's validation RMSE: mean, s.d. and seed count from the summary, seed values from the runs.

    Args:
        summary: The validation summary (``read_val_summary``), indexed by run family.
        metrics: ``metrics_val.csv`` indexed by run name.
        family: The run family.

    Returns:
        A dict with ``mean``, ``sd`` (0 for a single seed), ``seeds`` and
        ``values`` (the per-seed RMSEs).
    """
    row = summary.loc[family]
    sd = row["rmse_sd"]
    return dict(mean=float(row["rmse_mean"]), sd=0.0 if pd.isna(sd) else float(sd), seeds=int(row["seeds"]),
                values=seed_values(metrics, family))


def _style_axes(ax, grid_axis: str = "x") -> None:
    """Recessive grid behind the data, bottom and left axes only, no tick marks."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.tick_params(length=0, pad=6)


def _new_figure(height: float, **kwargs):
    """A blog-width figure (``BLOG_WIDTH_IN`` by ``height`` inches) with constrained layout.

    Args:
        height: Figure height in inches.
        **kwargs: Passed to ``plt.subplots`` (``ncols``, ``sharey``, ...).

    Returns:
        ``(figure, axes)`` as from ``plt.subplots``.
    """
    return plt.subplots(figsize=(BLOG_WIDTH_IN, height), facecolor=SURFACE, layout="constrained", **kwargs)


def save_blog_png(fig, path) -> Path:
    """Save a chart as a PNG at the blog's resolution and check its width.

    Args:
        fig: The figure (drawn at ``BLOG_WIDTH_IN`` inches wide).
        path: Where to write the PNG.

    Returns:
        The path written.

    Raises:
        ValueError: If the PNG is not ``BLOG_WIDTH_PX`` pixels wide.
    """
    path = Path(path)
    fig.savefig(path, dpi=BLOG_DPI, facecolor=SURFACE)
    plt.close(fig)
    width = mpimg.imread(path).shape[1]
    if width != BLOG_WIDTH_PX:
        raise ValueError(f"{path} is {width} px wide, expected {BLOG_WIDTH_PX}")
    return path


def _grouped_rows(groups, header_height: float = 1.0, gap: float = 0.5):
    """Vertical positions of rows in labelled groups (top to bottom, for an inverted y axis).

    Args:
        groups: ``(group label, rows)`` pairs; rows are any objects.
        header_height: Space taken by a group label.
        gap: Extra space between groups.

    Returns:
        ``(rows, headers)``: ``rows`` lists ``(y, row)`` and ``headers`` lists
        ``(y, group label)``.
    """
    rows, headers, y = [], [], 0.0
    for label, members in groups:
        headers.append((y, label))
        y += header_height
        for member in members:
            rows.append((y, member))
            y += 1
        y += gap
    return rows, headers


def _draw_group_headers(fig, ax, headers, separators: bool = True) -> None:
    """Write each group's label at the figure's left edge, with a thin rule above all but the first.

    Labels sit on a white box, so the axis line and grid do not run through
    them.

    Args:
        fig: The figure.
        ax: The axis whose (inverted) y coordinates the headers use.
        headers: ``(y, label)`` from ``_grouped_rows``.
        separators: Whether to draw a rule above each later group.
    """
    transform = blended_transform_factory(fig.transFigure, ax.transData)
    for i, (y, label) in enumerate(headers):
        ax.text(0.015, y + 0.15, label, transform=transform, ha="left", va="center", fontsize=FONT_VALUE,
                fontweight="bold", color=INK, clip_on=False, zorder=6,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2))
        if separators and i > 0:
            ax.plot([0.015, 0.985], [y - 0.45] * 2, transform=transform, color=AXIS, linewidth=1, clip_on=False)


def _seed_dots(ax, values, y, dy: float = 0.0) -> None:
    """Draw individual seed values as small ink dots with a white ring (nothing for a single seed).

    Args:
        ax: The axis (values on x, rows on y).
        values: The per-seed values.
        y: The row.
        dy: Vertical offset from the row, to keep the dots off a larger mark
            (on a colored bar the white ring would make a dot look hollow,
            which marks a single seed elsewhere).
    """
    if len(values) < 2:
        return
    ax.scatter(values, np.full(len(values), y + dy), s=22, color=INK_SECONDARY, edgecolors=SURFACE,
               linewidths=0.8, zorder=5)


def _mean_sd_label(stats: dict) -> str:
    """``"246.3 ± 0.3"`` for several seeds, ``"394.3 (1 seed)"`` for one (``stats`` from ``model_stats``)."""
    if stats["seeds"] > 1:
        return f"{format_value(stats['mean'])} ± {format_value(stats['sd'])}"
    return f"{format_value(stats['mean'])} (1 seed)"


def _keep_scored(groups, summary: pd.DataFrame, key=lambda member: member):
    """Drop group members (and then empty groups) whose model has no row in the summary."""
    kept = [(label, [m for m in members if key(m) in summary.index]) for label, members in groups]
    return [(label, members) for label, members in kept if members]


# ---------------------------------------------------------------------------
# Validation charts


def plot_main_results(summary: pd.DataFrame, metrics: pd.DataFrame, groups=MAIN_RESULT_GROUPS):
    """Figure 12: validation RMSE of the main models, horizontal bars in two groups.

    Each bar is the mean over seeds, with ± s.d. whiskers, the seeds as dots
    and the value printed; a single-seed model is drawn hollow and labelled
    "1 seed".

    Args:
        summary: The validation summary (``read_val_summary``), indexed by run family.
        metrics: ``metrics_val.csv`` indexed by run name (for the seed dots).
        groups: ``(group label, run families)`` pairs, top to bottom; models
            missing from the summary are skipped.

    Returns:
        The matplotlib ``Figure``.
    """
    rows, headers = _grouped_rows(_keep_scored(groups, summary))
    with plt.rc_context(BLOG_RC):
        fig, ax = _new_figure(0.42 * (rows[-1][0] + 1.5) + 0.9)
        right = 0.0
        for y, family in rows:
            stats, style = model_stats(summary, metrics, family), model_style(family)
            single = stats["seeds"] == 1
            ax.barh(y, stats["mean"], height=0.66, color=SURFACE if single else style["color"],
                    edgecolor=style["color"], linewidth=1.6 if single else 0)
            if not single:
                ax.errorbar(stats["mean"], y, xerr=stats["sd"], fmt="none", ecolor=INK, elinewidth=1.2, capsize=4,
                            zorder=4)
                _seed_dots(ax, stats["values"], y)
            end = max([stats["mean"] + stats["sd"], *stats["values"]])
            ax.annotate(_mean_sd_label(stats), (end, y), xytext=(VALUE_GAP_PT, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=FONT_VALUE)
            right = max(right, end)
        ax.set_yticks([y for y, _ in rows], [model_style(f)["name"] for _, f in rows])
        ax.set_ylim(rows[-1][0] + 0.6, -0.6)
        ax.set_xlim(0, right * 1.45)
        ax.set_xlabel("Validation RMSE (rating points; lower is better)", loc="right")
        _style_axes(ax)
        _draw_group_headers(fig, ax, headers)
    return fig


def plot_input_ablations(summary: pd.DataFrame, metrics: pd.DataFrame, reference: str = ABLATION_REFERENCE,
                         ablations=INPUT_ABLATIONS):
    """Figure 13: how much G1's validation RMSE rises when one input is hidden or removed.

    Bars show each retrained variant's mean RMSE minus full G1's mean RMSE,
    whiskers ± s.d. over the variant's seeds, and dots just below each bar
    each seed's RMSE minus full G1's mean.

    Args:
        summary: The validation summary (``read_val_summary``), indexed by run family.
        metrics: ``metrics_val.csv`` indexed by run name (for the seed dots).
        reference: The full model's run family.
        ablations: ``(run family, label)`` pairs, top to bottom; models
            missing from the summary are skipped.

    Returns:
        The matplotlib ``Figure``.
    """
    full = model_stats(summary, metrics, reference)
    rows = [(label, model_stats(summary, metrics, family)) for family, label in ablations if family in summary.index]
    color = model_style(reference)["color"]
    with plt.rc_context(BLOG_RC):
        fig, ax = _new_figure(0.62 * len(rows) + 1.5)
        lowest, highest = 0.0, 0.0
        for y, (_, stats) in enumerate(rows):
            increase, seeds = stats["mean"] - full["mean"], stats["values"] - full["mean"]
            ax.barh(y, increase, height=0.6, color=color)
            if stats["seeds"] > 1:
                ax.errorbar(increase, y, xerr=stats["sd"], fmt="none", ecolor=INK, elinewidth=1.2, capsize=4,
                            zorder=4)
                _seed_dots(ax, seeds, y, dy=0.38)  # just below the bar, as in figure 14
            end = max([increase + stats["sd"], *seeds])
            ax.annotate(format_value(increase, sign=True), (end, y), xytext=(VALUE_GAP_PT, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=FONT_VALUE)
            lowest, highest = min([lowest, increase - stats["sd"], *seeds]), max(highest, end)
        ax.axvline(0, color=INK_SECONDARY, linewidth=1)
        ax.set_yticks(range(len(rows)), [label for label, _ in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(lowest - 0.6, highest * 1.18 + 0.5)
        ax.set_xlabel("RMSE increase over full G1 (rating points)")
        ax.text(1.0, 1.02, f"full G1: {_mean_sd_label(full)}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FONT_NOTE, color=INK_SECONDARY)
        _style_axes(ax)
    return fig


def plot_architectures(summary: pd.DataFrame, metrics: pd.DataFrame, groups=ARCHITECTURE_GROUPS):
    """Figure 14: validation RMSE of the architecture choices on G1, as a dot plot in two groups.

    A large dot is a model's mean over seeds, whiskers ± s.d., small dots
    just below it the individual seeds; the chosen G1 is in its color, the
    alternatives in ink grey. Plain G1 is the reference of both groups, so
    the same run is drawn in each (its second label says so). The axis is
    zoomed (it does not start at zero) because the differences are a few
    points.

    Args:
        summary: The validation summary (``read_val_summary``), indexed by run family.
        metrics: ``metrics_val.csv`` indexed by run name (for the seed dots).
        groups: ``(group label, ((run family, label), ...))`` pairs; models
            missing from the summary are skipped.

    Returns:
        The matplotlib ``Figure``.
    """
    rows, headers = _grouped_rows(_keep_scored(groups, summary, key=lambda member: member[0]))
    with plt.rc_context(BLOG_RC):
        fig, ax = _new_figure(0.45 * (rows[-1][0] + 1.5) + 0.9)
        low, high = np.inf, -np.inf
        for y, (family, _) in rows:
            stats = model_stats(summary, metrics, family)
            color = model_style(family)["color"] if family in MODEL_STYLES else INK_SECONDARY
            mean, sd = stats["mean"], stats["sd"]
            if stats["seeds"] > 1:
                ax.errorbar(mean, y, xerr=sd, fmt="none", ecolor=color, elinewidth=1.6, capsize=4, zorder=3)
                _seed_dots(ax, stats["values"], y, dy=0.28)
            ax.scatter(mean, y, s=90, color=SURFACE if stats["seeds"] == 1 else color, edgecolors=color,
                       linewidths=1.6, zorder=5)
            end = max([mean + sd, *stats["values"]])
            ax.annotate(_mean_sd_label(stats), (end, y), xytext=(VALUE_GAP_PT, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=FONT_VALUE)
            low, high = min([low, mean - sd, *stats["values"]]), max(high, end)
        ax.set_yticks([y for y, _ in rows], [label for _, (_, label) in rows], linespacing=0.95)
        ax.set_ylim(rows[-1][0] + 0.6, -0.6)
        span = high - low
        ax.set_xlim(low - 0.15 * span, high + 0.6 * span)
        # Right-aligned: the zoomed axis is narrower than the label, which may run into the empty space below
        # the row labels.
        ax.set_xlabel("Validation RMSE (rating points; lower is better)", loc="right")
        _style_axes(ax)
        _draw_group_headers(fig, ax, headers)
    return fig


def select_themes(theme_table: pd.DataFrame, min_count: int = THEME_MIN_COUNT, b3_ahead: int = THEMES_B3_AHEAD,
                  g2_ahead: int = THEMES_G2_AHEAD) -> pd.DataFrame:
    """The themes of Figure 17: where B3 beats G2 by the most, and where G2 beats B3 by the most.

    Args:
        theme_table: ``results/analysis/val_by_themes.csv`` indexed by theme
            (columns ``n``, ``rmse_<model>``).
        min_count: Smallest number of validation puzzles a theme needs.
        b3_ahead: How many themes where B3's RMSE is lowest relative to G2's.
        g2_ahead: How many themes where G2's RMSE is lowest relative to B3's.

    Returns:
        Those rows with a ``gap`` column (B3's RMSE minus G2's), sorted by it
        (B3's largest leads first).
    """
    g2, b3 = THEME_MODELS[0], THEME_MODELS[1]
    table = theme_table[theme_table["n"] >= min_count].assign(gap=lambda t: t[f"rmse_{b3}"] - t[f"rmse_{g2}"])
    chosen = pd.concat([table.nsmallest(b3_ahead, "gap"), table.nlargest(g2_ahead, "gap")])
    return chosen[~chosen.index.duplicated()].sort_values("gap")


def _theme_row_label(tag: str, n: int) -> str:
    """A theme in words with its puzzle count: ``"zugzwang (1,234)"``, ``"mate (any, 6,732)"``."""
    label = theme_label(tag)
    return f"{label[:-1]}, {n:,})" if label.endswith(")") else f"{label} ({n:,})"


def plot_themes(theme_table: pd.DataFrame, models=THEME_MODELS):
    """Figure 17: RMSE by theme for G2, B3 and G2 + move probabilities, as a dot plot.

    One row per theme (``select_themes``), one marker per model (color and
    shape), each model a little higher or lower in the row so close values
    never hide each other, a thin line spanning the three, and B3's RMSE
    minus G2's printed at the right; rows are sorted by that difference.

    Args:
        theme_table: ``results/analysis/val_by_themes.csv`` indexed by theme.
        models: Run families, first G2 then B3 (whose difference sorts the
            rows), then any others to show.

    Returns:
        The matplotlib ``Figure``.
    """
    chosen = select_themes(theme_table)
    b3_lead_rows = int((chosen["gap"] < 0).sum())
    offsets = np.linspace(-0.2, 0.2, len(models))  # each model's height within the row
    with plt.rc_context(BLOG_RC):
        fig, ax = _new_figure(0.42 * len(chosen) + 1.6)
        for y, (_, row) in enumerate(chosen.iterrows()):
            values = [row[f"rmse_{m}"] for m in models]
            ax.plot([min(values), max(values)], [y, y], color=AXIS, linewidth=2, zorder=2)
            for model, value, offset in zip(models, values, offsets):
                style = model_style(model)
                ax.scatter(value, y + offset, s=80, marker=style["marker"], color=style["color"],
                           edgecolors=SURFACE, linewidths=0.8, zorder=4)
            ax.text(1.03, y, format_value(row["gap"], sign=True), transform=blended_transform_factory(
                ax.transAxes, ax.transData), ha="left", va="center", fontsize=FONT_VALUE)
        ax.text(1.03, -0.85, "B3 − G2", transform=blended_transform_factory(ax.transAxes, ax.transData),
                ha="left", va="center", fontsize=FONT_NOTE, color=INK_SECONDARY)
        if 0 < b3_lead_rows < len(chosen):
            ax.axhline(b3_lead_rows - 0.5, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_yticks(range(len(chosen)), [_theme_row_label(t, int(n)) for t, n in chosen["n"].items()])
        ax.set_ylim(len(chosen) - 0.5, -0.5)
        ax.set_xlabel("Validation RMSE (rating points; lower is better)")
        _style_axes(ax)
        handles = [Line2D([], [], linestyle="none", marker=model_style(m)["marker"], markersize=9,
                          color=model_style(m)["color"], label=model_style(m)["short"]) for m in models]
        fig.legend(handles=handles, loc="outside upper center", ncols=len(models), frameon=False,
                   handletextpad=0.3, columnspacing=1.2, labelcolor=INK)
    return fig


def plot_b2_move_probabilities(theme_table: pd.DataFrame, most: int = 7, least: int = 4):
    """Figure 15: B2's RMSE per theme without and with Maia-2's move probabilities as features.

    A diagnostic for why B3 beats the graph models on quiet puzzles
    (``experiments/b2_maia_moves.py``): if the gain from knowing which moves
    people find is largest on the themes where B3 leads, that knowledge is
    what B3 adds. One row per theme (at least ``THEME_MIN_COUNT`` puzzles): the
    ``most`` themes with the largest gains and the ``least`` with the
    smallest, separated by a dashed rule; an arrow from B2 to B2 with move
    probabilities, and the change printed at the right.

    Args:
        theme_table: ``results/experiments/b2_maia_moves_themes.csv`` (columns
            ``theme``, ``n``, ``b2``, ``b2_maia``, ``change``).
        most: Rows with the largest gains.
        least: Rows with the smallest gains.

    Returns:
        The matplotlib ``Figure``.
    """
    table = theme_table[theme_table["n"] >= THEME_MIN_COUNT].sort_values("change")
    chosen = pd.concat([table.head(most), table.tail(least)])
    color = model_style("b2")["color"]
    with plt.rc_context(BLOG_RC):
        fig, ax = _new_figure(0.42 * len(chosen) + 1.6)
        for y, row in enumerate(chosen.itertuples(index=False)):
            ax.annotate("", xy=(row.b2_maia, y), xytext=(row.b2, y),
                        arrowprops=dict(arrowstyle="-|>", color=INK_SECONDARY, linewidth=1.5, shrinkA=6, shrinkB=7))
            ax.scatter(row.b2, y, s=80, marker="o", facecolors=SURFACE, edgecolors=color, linewidths=2, zorder=4)
            ax.scatter(row.b2_maia, y, s=90, marker="D", color=color, edgecolors=SURFACE, linewidths=0.8, zorder=4)
            ax.text(1.03, y, format_value(row.change, sign=True), transform=blended_transform_factory(
                ax.transAxes, ax.transData), ha="left", va="center", fontsize=FONT_VALUE)
        ax.text(1.03, -0.85, "change", transform=blended_transform_factory(ax.transAxes, ax.transData),
                ha="left", va="center", fontsize=FONT_NOTE, color=INK_SECONDARY)
        if most and least and len(chosen) == most + least:
            ax.axhline(most - 0.5, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_yticks(range(len(chosen)), [_theme_row_label(r.theme, int(r.n)) for r in chosen.itertuples(index=False)])
        ax.set_ylim(len(chosen) - 0.5, -0.5)
        ax.set_xlabel("Validation RMSE (rating points; lower is better)")
        _style_axes(ax)
        handles = [Line2D([], [], linestyle="none", marker="o", markersize=9, markerfacecolor=SURFACE,
                          markeredgecolor=color, markeredgewidth=2, label="B2"),
                   Line2D([], [], linestyle="none", marker="D", markersize=9, color=color,
                          label="B2 + Maia-2 move probabilities")]
        fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False,
                   handletextpad=0.3, columnspacing=1.2, labelcolor=INK)
    return fig


def _band_name(band: str) -> str:
    """A rating band for a tick label: ``"400-800"`` -> ``"400–800"``, ``"2400+"`` -> ``"≥2400"``."""
    return "≥" + band.rstrip("+") if band.endswith("+") else band.replace("-", "–")


def _end_label(text: str, width: int) -> str:
    """A direct label at a line's end, wrapped at spaces to fit right of the lines.

    E.g. with ``width`` 12, ``"B3 fine-tuned"`` -> ``"B3\\nfine-tuned"`` and
    ``"G2 + move probabilities"`` -> ``"G2 + move\\nprobabilities"``; words
    are never split.

    Args:
        text: The label.
        width: Most characters per line (a longer word gets a line of its own).

    Returns:
        The label with line breaks.
    """
    return textwrap.fill(text, width, break_long_words=False, break_on_hyphens=False)


def spread_label_blocks(values, heights) -> np.ndarray:
    """Place labels of different heights near their values without overlaps (y axis, data units).

    Like ``tactigraph.evaluate.spread_labels``, but each label has its own
    height (a two-line label needs twice the room of a one-line label):
    neighbors are kept at least half of each one's height apart from center
    to center. Labels keep their order, and a group that had to be spread is
    centered on the mean of its values, so labels stay next to their lines.

    Args:
        values: The labels' natural positions (e.g. the lines' last values).
        heights: Each label's height, in the same units.

    Returns:
        The label centers, in the order of ``values``.
    """
    values, heights = np.asarray(values, dtype=float), np.asarray(heights, dtype=float)
    order = np.argsort(values)
    natural, size = values[order], heights[order]

    def layout(group):
        """Stack a group's labels edge to edge, centered on the mean of their values."""
        steps = np.concatenate([[0.0], np.cumsum((size[group][:-1] + size[group][1:]) / 2)])
        return natural[group].mean() + steps - steps.mean()

    groups = [[i] for i in range(len(natural))]
    merged = True
    while merged:  # merge neighboring groups whose labels would overlap
        merged = False
        for k in range(len(groups) - 1):
            lower, upper = layout(groups[k]), layout(groups[k + 1])
            top = lower[-1] + size[groups[k][-1]] / 2
            bottom = upper[0] - size[groups[k + 1][0]] / 2
            if bottom < top:
                groups[k] += groups.pop(k + 1)
                merged = True
                break
    placed = np.concatenate([layout(group) for group in groups])
    result = np.empty_like(placed)
    result[order] = placed
    return result


def _label_heights(texts, line: float) -> list:
    """Height of each label for ``spread_label_blocks``: ``line`` per line of text (a second line adds 0.9)."""
    return [line * (1 + 0.9 * text.count("\n")) for text in texts]


def plot_bands(band_table: pd.DataFrame, models=COMPARED_MODELS):
    """Figure 18: validation RMSE by 400-point rating band, one line per model.

    Lines carry each model's marker and a direct label at the right end
    (spread apart where they would collide, ``spread_label_blocks``), plus a
    legend; a second row of
    tick labels gives the puzzles per band.

    Args:
        band_table: ``results/analysis/val_by_band.csv`` indexed by band
            (columns ``n``, ``rmse_<model>``).
        models: Run families to draw; those missing from the table are skipped.

    Returns:
        The matplotlib ``Figure``.
    """
    models = [m for m in models if f"rmse_{m}" in band_table.columns]
    x = np.arange(len(band_table))
    with plt.rc_context(BLOG_RC):
        fig, ax = _new_figure(4.6)
        for model in models:
            style = model_style(model)
            ax.plot(x, band_table[f"rmse_{model}"], color=style["color"], marker=style["marker"], markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=1, label=style["short"], zorder=3)
        low, high = ax.get_ylim()
        ends = [band_table[f"rmse_{m}"].iloc[-1] for m in models]
        texts = [_end_label(model_style(m)["short"], END_LABEL_CHARS) for m in models]
        for text, y_label in zip(texts, spread_label_blocks(ends, _label_heights(texts, 0.08 * (high - low)))):
            ax.text(x[-1] + 0.15, y_label, text, va="center", ha="left", fontsize=FONT_VALUE, linespacing=0.95)
        ax.set_xlim(-0.3, x[-1] + 1.35)
        # The smallest allowed size: six band names such as "1200–1600" side by side.
        ax.set_xticks(x, [_band_name(band) for band in band_table.index], fontsize=FONT_NOTE, color=INK)
        for xi, n in zip(x, band_table["n"]):  # a second row of tick labels, a fixed distance below the first
            ax.annotate(f"{int(n):,}", xy=(xi, 0), xycoords=("data", "axes fraction"), xytext=(0, -26),
                        textcoords="offset points", ha="center", va="top", fontsize=FONT_NOTE, color=INK_SECONDARY)
        ax.set_xlabel("Rating band (second row: validation puzzles in the band)", labelpad=30)
        ax.set_ylabel("Validation RMSE (rating points)")
        _style_axes(ax, grid_axis="y")
        fig.legend(loc="outside upper center", ncols=len(models), frameon=False, handlelength=1.6,
                   handletextpad=0.4, columnspacing=1.0, labelcolor=INK)
    return fig


def learning_curve_table(summary: pd.DataFrame, family: str) -> pd.DataFrame:
    """One model's validation RMSE at each training size of ``LEARNING_CURVE_SIZES``.

    Args:
        summary: The validation summary (``read_val_summary``), indexed by run family.
        family: The run family at the default size (e.g. ``"b2"``); the
            other sizes are the families with a size suffix (``"b2-n30k"``).

    Returns:
        One row per size the model was run at, indexed by training puzzles,
        with ``seeds``, ``rmse_mean``, ``rmse_sd`` (0 for a single seed).
    """
    rows = {size: summary.loc[family + suffix, ["seeds", "rmse_mean", "rmse_sd"]]
            for suffix, size in LEARNING_CURVE_SIZES.items() if family + suffix in summary.index}
    columns = ["seeds", "rmse_mean", "rmse_sd"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).fillna({"rmse_sd": 0.0}).sort_index()


def plot_learning_curve(summary: pd.DataFrame, models=COMPARED_MODELS):
    """Figure 19: validation RMSE against training puzzles (log scale), one line per model.

    Points are means over seeds with ± s.d. whiskers (seed dots are left out:
    they would hide under the markers); a point from a single seed is hollow,
    a little smaller and drawn on top, so a filled marker it sits on stays
    visible around it. Each line ends in a direct label with its last value.

    Args:
        summary: The validation summary (``read_val_summary``), indexed by run family.
        models: Run families at the default size.

    Returns:
        The matplotlib ``Figure``.
    """
    sizes = list(LEARNING_CURVE_SIZES.values())
    with plt.rc_context(BLOG_RC):
        fig, ax = _new_figure(4.6)
        ends, any_single = [], False
        for model in models:
            curve = learning_curve_table(summary, model)
            if curve.empty:
                continue
            style = model_style(model)
            ax.plot(curve.index, curve["rmse_mean"], color=style["color"], zorder=2)
            ax.errorbar(curve.index, curve["rmse_mean"], yerr=curve["rmse_sd"], fmt="none", ecolor=style["color"],
                        elinewidth=1.2, capsize=3, zorder=2)
            for size, point in curve.iterrows():
                single = point["seeds"] == 1
                any_single |= single
                ax.plot(size, point["rmse_mean"], marker=style["marker"], markersize=7 if single else 9,
                        linestyle="none", markerfacecolor=SURFACE if single else style["color"],
                        markeredgecolor=style["color"], markeredgewidth=1.8 if single else 1.0,
                        zorder=5 if single else 4)
            ends.append((curve.index[-1], curve["rmse_mean"].iloc[-1], style["short"]))
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{n // 1000}k" for n in sizes])
        ax.minorticks_off()
        ax.set_xlim(min(sizes) * 0.8, max(sizes) * 3.4)
        low, high = ax.get_ylim()
        texts = [_end_label(f"{short} {format_value(y)}", END_LABEL_CHARS + 7) for _, y, short in ends]
        positions = spread_label_blocks([y for _, y, _ in ends], _label_heights(texts, 0.075 * (high - low)))
        for (x, _, _), text, y_label in zip(ends, texts, positions):
            ax.text(x * 1.13, y_label, text, va="center", ha="left", fontsize=FONT_VALUE, linespacing=0.95)
        if any_single:
            ax.text(0.01, 0.02, "hollow: 1 seed", transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=FONT_NOTE, color=INK_SECONDARY)
        ax.set_xlabel("Training puzzles (log scale)")
        ax.set_ylabel("Validation RMSE (rating points)")
        _style_axes(ax, grid_axis="y")
    return fig


def reliance_increases(table: pd.DataFrame, reference: str = RELIANCE_REFERENCE) -> pd.DataFrame:
    """RMSE increase per removed part, raw and with the average shift removed, averaged over seeds.

    For each seed run, the raw increase is the RMSE with the part removed
    minus the RMSE with nothing removed. Removing a part also shifts all
    predictions up or down (the bias); ``sqrt(max(RMSE² − bias², 0))`` is
    the RMSE left once that average shift is subtracted, and its increase over
    the same quantity with nothing removed is the shift-removed increase.

    Args:
        table: ``results/analysis/reliance_<model>.csv`` (columns ``run``,
            ``condition``, ``rmse``, ``bias``; one row per seed run and
            condition).
        reference: The condition with nothing removed.

    Returns:
        One row per condition other than the reference, in the table's order,
        with ``raw`` and ``shift_removed`` (means over seed runs).
    """
    table = table.assign(centered=np.sqrt(np.maximum(table["rmse"] ** 2 - table["bias"] ** 2, 0)))
    base = table[table["condition"] == reference].set_index("run")
    rows = table[table["condition"] != reference].copy()
    rows["raw"] = rows["rmse"] - rows["run"].map(base["rmse"])
    rows["shift_removed"] = rows["centered"] - rows["run"].map(base["centered"])
    order = list(dict.fromkeys(rows["condition"]))
    return rows.groupby("condition")[["raw", "shift_removed"]].mean().loc[order]


def plot_reliance(tables: dict):
    """Figure 20: RMSE increase when one part is removed at prediction time, one panel per model.

    Per removed part, a solid bar is the raw increase and a lighter hatched
    bar the increase with the average shift removed (``reliance_increases``),
    each with its value to one decimal. Panels share the rows
    (``RELIANCE_PARTS`` order) and the x axis; a part a model does not have
    (Maia-2's inputs for G2) is marked "n/a" in its panel.

    Args:
        tables: Run family -> its reliance table, e.g.
            ``{"g2-aggrmax-ema": pd.read_csv(...)}``, in panel order.

    Returns:
        The matplotlib ``Figure``.
    """
    increases = {model: reliance_increases(table) for model, table in tables.items()}
    present = list(dict.fromkeys(c for frame in increases.values() for c in frame.index))
    conditions = [c for c in RELIANCE_PARTS if c in present] + [c for c in present if c not in RELIANCE_PARTS]
    top = max(frame[["raw", "shift_removed"]].to_numpy().max() for frame in increases.values())
    with plt.rc_context(BLOG_RC):
        fig, axes = _new_figure(0.5 * len(conditions) + 1.7, ncols=len(increases), sharey=True, sharex=True,
                                squeeze=False)
        for ax, (model, frame) in zip(axes[0], increases.items()):
            style = model_style(model)
            for y, condition in enumerate(conditions):
                if condition not in frame.index:
                    ax.text(top * 0.02, y, RELIANCE_MISSING, va="center", ha="left", fontsize=FONT_NOTE,
                            color=INK_SECONDARY)
                    continue
                for offset, column, kwargs in (
                    (-0.2, "raw", dict(color=style["color"])),
                    (0.2, "shift_removed", dict(color=tint(style["color"], 0.7), edgecolor=style["color"],
                                                hatch="///", linewidth=0)),
                ):
                    value = frame.loc[condition, column]
                    ax.barh(y + offset, value, height=0.38, **kwargs)
                    ax.text(max(value, 0) + top * 0.02, y + offset, format_value(value), va="center",
                            ha="left", fontsize=FONT_NOTE)
            ax.axvline(0, color=INK_SECONDARY, linewidth=1)
            ax.set_title(style["name"], fontsize=FONT_TICK, color=INK)
            ax.set_xlim(0, top * 1.32)
            _style_axes(ax)
        axes[0][0].set_yticks(range(len(conditions)), [RELIANCE_PARTS.get(c, c) for c in conditions],
                              linespacing=0.95)
        axes[0][0].set_ylim(len(conditions) - 0.5, -0.6)
        fig.supxlabel("RMSE increase when the part is removed (rating points)", fontsize=FONT_BASE,
                      color=INK_SECONDARY)
        handles = [Patch(color=GREY, label="raw increase"),
                   Patch(facecolor=tint(GREY, 0.7), edgecolor=GREY, hatch="///", linewidth=0,
                         label="with the average shift removed")]
        fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False, labelcolor=INK)
    return fig


# ---------------------------------------------------------------------------
# Test-set charts (drawn once the test sets are scored)


def _test_rmse_table(test_summary: pd.DataFrame, summary: pd.DataFrame, models) -> pd.DataFrame:
    """Mean and s.d. of RMSE per model and evaluation set.

    Args:
        test_summary: The test summary (``read_test_summary``; columns ``model``,
            ``split``, ``seeds``, ``rmse_mean``, ``rmse_sd``).
        summary: The validation summary (``read_val_summary``), indexed by run family.
        models: Run families to keep, in order.

    Returns:
        One row per model scored on every set, indexed by model, with
        ``<set>_mean``, ``<set>_sd`` and ``<set>_seeds`` for each of
        ``EVALUATION_SETS``.
    """
    validation = summary.rename_axis("model").reset_index().assign(split="val")
    both = pd.concat([validation, test_summary], ignore_index=True)
    table = pd.DataFrame(index=pd.Index(models, name="model"))
    for split, _, _ in EVALUATION_SETS:
        rows = both[both["split"] == split].set_index("model")
        table[f"{split}_mean"] = rows["rmse_mean"]
        table[f"{split}_sd"] = rows["rmse_sd"].fillna(0.0)
        table[f"{split}_seeds"] = rows["seeds"]
    missing = table.index[table.isna().any(axis=1)]
    if len(missing):
        print(f"21_test_results: skipping models not scored on every set: {', '.join(missing)}")
    return table.dropna()


def _test_row_label(family: str) -> str:
    """A model's name, with a second line such as ``(300k training puzzles)`` for another training size."""
    size = next((n for suffix, n in LEARNING_CURVE_SIZES.items() if suffix and family.endswith(suffix)), None)
    name = model_style(family)["name"]
    return f"{name}\n({size // 1000}k training puzzles)" if size else name


def plot_test_results(test_summary: pd.DataFrame, summary: pd.DataFrame, models=TEST_RESULT_MODELS):
    """Figure 21: RMSE on validation and on both test sets, one row per model.

    Each row has three markers (shape = evaluation set, color = model) with
    ± s.d. whiskers, offset slightly in height so they never hide each other,
    and a small table of the three values at the right. A value from a
    single seed is drawn hollow (noted under the chart).

    Args:
        test_summary: The test summary (``read_test_summary``).
        summary: The validation summary (``read_val_summary``), indexed by run family.
        models: Run families, top to bottom; models not scored on every set
            are skipped.

    Returns:
        The matplotlib ``Figure``.
    """
    table = _test_rmse_table(test_summary, summary, models)
    offsets = np.linspace(-0.24, 0.24, len(EVALUATION_SETS))
    with plt.rc_context(BLOG_RC):
        fig, (ax, numbers) = _new_figure(0.55 * len(table) + 1.9, ncols=2, sharey=True,
                                         gridspec_kw={"width_ratios": [2.3, 1.45]})
        any_single = False
        for y, (model, row) in enumerate(table.iterrows()):
            color = model_style(model)["color"]
            for offset, (split, _, marker) in zip(offsets, EVALUATION_SETS):
                mean, sd = row[f"{split}_mean"], row[f"{split}_sd"]
                single = row[f"{split}_seeds"] == 1
                any_single |= single
                if sd > 0:
                    ax.errorbar(mean, y + offset, xerr=sd, fmt="none", ecolor=color, elinewidth=1.2, zorder=3)
                ax.scatter(mean, y + offset, s=60, marker=marker, facecolors=SURFACE if single else color,
                           edgecolors=color if single else SURFACE, linewidths=1.4 if single else 0.8, zorder=4)
            for x, (split, _, _) in enumerate(EVALUATION_SETS):
                numbers.text(x, y, format_value(row[f"{split}_mean"]), ha="center", va="center",
                             fontsize=FONT_VALUE)
        for x, (_, label, marker) in enumerate(EVALUATION_SETS):  # column heads: the set's marker
            numbers.plot(x, -0.85, marker=marker, markersize=9, color=INK_SECONDARY, linestyle="none")
        numbers.set_xlim(-0.55, len(EVALUATION_SETS) - 0.45)
        numbers.axis("off")
        ax.set_yticks(range(len(table)), [_test_row_label(m) for m in table.index], linespacing=0.95)
        ax.set_ylim(len(table) - 0.5, -1.2)
        ax.set_xlabel("RMSE (rating points; lower is better)", loc="right")
        if any_single:
            numbers.text(0.5, 0.0, "hollow: 1 seed", transform=numbers.transAxes, ha="center", va="top",
                         fontsize=FONT_NOTE, color=INK_SECONDARY)
        _style_axes(ax)
        handles = [Line2D([], [], linestyle="none", marker=marker, markersize=9, color=INK_SECONDARY, label=label)
                   for _, label, marker in EVALUATION_SETS]
        fig.legend(handles=handles, loc="outside upper center", ncols=len(EVALUATION_SETS), frameon=False,
                   handletextpad=0.3, columnspacing=1.2, labelcolor=INK)
    return fig


def plot_test_shift(shift: pd.DataFrame, models=TEST_RESULT_MODELS):
    """Figure 22: how far each model's average prediction moves on the new puzzles, against the labels.

    Bars are ``shift_pred`` (mean prediction on the new-puzzle test set minus
    on the in-distribution test set); the dashed line is the labels' move,
    ``shift_true``. A column right of zero prints each shift and the share of
    the labels' move it follows (``followed``).

    Args:
        shift: ``results/analysis/test_shift.csv`` indexed by model (columns
            ``shift_pred``, ``shift_true``, ``followed``; see
            ``tactigraph.heldout.shift_table``).
        models: Run families, top to bottom; those missing are skipped.

    Returns:
        The matplotlib ``Figure``.
    """
    shift = shift.loc[[m for m in models if m in shift.index]]
    labels_move = shift["shift_true"].mean()  # the same puzzles for every model, so one value
    values = np.append(shift["shift_pred"].to_numpy(dtype=float), [labels_move, 0.0])
    low, high = values.min(), values.max()
    span = high - low
    with plt.rc_context(BLOG_RC):
        fig, ax = _new_figure(0.55 * len(shift) + 1.9)
        text_x = max(high, 0) + 0.04 * span  # the value column, clear of every bar and of the labels' line
        for y, (model, row) in enumerate(shift.iterrows()):
            ax.barh(y, row["shift_pred"], height=0.6, color=model_style(model)["color"])
            text = f"{format_value(row['shift_pred'], sign=True)} ({format_value(100 * row['followed'], digits=0)}%)"
            ax.text(text_x, y, text, va="center", ha="left", fontsize=FONT_VALUE)
        ax.text(text_x, -0.75, "shift (% of labels')", va="center", ha="left", fontsize=FONT_NOTE,
                color=INK_SECONDARY)
        ax.axvline(0, color=INK_SECONDARY, linewidth=1)
        ax.axvline(labels_move, color=INK, linewidth=1.4, linestyle=(0, (5, 3)), zorder=5)
        ax.annotate(f"labels: {format_value(labels_move, sign=True)}", xy=(labels_move, 1), ha="center",
                    va="bottom", xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points",
                    fontsize=FONT_VALUE)
        ax.set_yticks(range(len(shift)), [_test_row_label(m) for m in shift.index], linespacing=0.95)
        ax.set_ylim(len(shift) - 0.5, -1.1)
        left, right = low - 0.08 * span, max(high, 0) + 0.6 * span
        ax.set_xlim(left, right)
        # Ticks only under the bars: the space right of them holds the value column.
        ax.set_xticks([t for t in MaxNLocator(4).tick_values(left, max(high, 0)) if left <= t <= max(high, 0)])
        ax.set_xlabel("Mean prediction on new puzzles minus\non the in-distribution test (rating points)",
                      loc="right")
        _style_axes(ax)
    return fig


# ---------------------------------------------------------------------------
# Entry point

# Every chart: file name, the tables it needs (relative to the results
# folder), and how to draw it from that folder. ``VAL_TABLES`` are the
# validation summary (means and s.d., as reported) and the per-run table (the
# seed dots).
VAL_TABLES = ("metrics_val.csv",)
BLOG_CHARTS = (
    ("12_main_results.png", VAL_TABLES, lambda r: plot_main_results(read_val_summary(r), read_val_metrics(r))),
    ("13_ablations.png", VAL_TABLES, lambda r: plot_input_ablations(read_val_summary(r), read_val_metrics(r))),
    ("14_architectures.png", VAL_TABLES, lambda r: plot_architectures(read_val_summary(r), read_val_metrics(r))),
    ("15_b2_maia_themes.png", ("experiments/b2_maia_moves_themes.csv",),
     lambda r: plot_b2_move_probabilities(pd.read_csv(r / "experiments/b2_maia_moves_themes.csv"))),
    ("17_themes.png", ("analysis/val_by_themes.csv",),
     lambda r: plot_themes(pd.read_csv(r / "analysis/val_by_themes.csv", index_col="themes"))),
    ("18_bands.png", ("analysis/val_by_band.csv",),
     lambda r: plot_bands(pd.read_csv(r / "analysis/val_by_band.csv", index_col="band"))),
    ("19_learning_curve.png", ("metrics_val.csv",), lambda r: plot_learning_curve(read_val_summary(r))),
    ("20_reliance.png", tuple(f"analysis/reliance_{m}.csv" for m in RELIANCE_MODELS),
     lambda r: plot_reliance({m: pd.read_csv(r / f"analysis/reliance_{m}.csv") for m in RELIANCE_MODELS})),
    ("21_test_results.png", ("metrics_test.csv", "metrics_val.csv"),
     lambda r: plot_test_results(read_test_summary(r), read_val_summary(r))),
    ("22_test_shift.png", ("analysis/test_shift.csv",),
     lambda r: plot_test_shift(pd.read_csv(r / "analysis/test_shift.csv", index_col="model"))),
)


def make_blog_figures(out_dir, results_dir) -> list[Path]:
    """Draw every blog chart whose input tables exist; skip the others with a note.

    Args:
        out_dir: Folder for the PNGs (created if missing), e.g.
            ``results/figures/blog``.
        results_dir: The results folder holding ``metrics_val.csv``,
            ``analysis/`` and, once the test sets are scored,
            ``metrics_test.csv``.

    Returns:
        The paths written.
    """
    out_dir, results_dir = Path(out_dir), Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, inputs, draw in BLOG_CHARTS:
        missing = [table for table in inputs if not (results_dir / table).exists()]
        if missing:
            print(f"{name}: skipped, missing {', '.join(missing)} in {results_dir}")
            continue
        written.append(save_blog_png(draw(results_dir), out_dir / name))
        print(f"{name} -> {written[-1]}")
    return written
