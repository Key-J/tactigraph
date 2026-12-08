"""Tests for ``tactigraph.explain`` on random graphs and a tiny LightGBM model.

Run with ``uv run pytest``.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from tactigraph.explain import (
    BRANCHLESS_CONDITION,
    NO_MAIA_CONDITION,
    RELATION_CONDITIONS,
    blank_relations,
    relation_reliance,
    score,
    shap_importance,
)
from tactigraph.graphs import EDGE_TYPES, POSITION, make_dummy_graph
from tactigraph.model import TactiGraphGNN
from torch_geometric.loader import DataLoader

torch.set_num_threads(4)


def test_blanking_empties_a_relation_and_its_reverse_only():
    """'attacks' empties attacks and rev_attacks; every other relation keeps its edges."""
    batch = next(iter(DataLoader([make_dummy_graph("g1", seed=i) for i in range(4)], batch_size=4)))
    before = {edge_type: batch[edge_type].edge_index.size(1) for edge_type in EDGE_TYPES}
    blank_relations(batch, ("attacks",))
    for edge_type in EDGE_TYPES:
        expected = 0 if edge_type[1] in ("attacks", "rev_attacks") else before[edge_type]
        assert batch[edge_type].edge_index.size(1) == expected, edge_type
        assert batch[edge_type].edge_attr.size(0) == expected, edge_type


def test_score_matches_a_direct_computation():
    """score's RMSE and bias equal those of the model's predictions computed by hand."""
    graphs = [make_dummy_graph("g1", seed=i) for i in range(10)]
    torch.manual_seed(0)
    model = TactiGraphGNN(hidden=16, num_layers=1, heads=2, dropout=0.0, target_mean=1500, target_sd=400).eval()
    with torch.no_grad():
        predictions = model(next(iter(DataLoader(graphs, batch_size=10))))
    error = predictions - torch.cat([g.y for g in graphs])
    rmse, bias = score(model, graphs, batch_size=3)
    assert abs(rmse - float(error.pow(2).mean().sqrt())) < 1e-3 and abs(bias - float(error.mean())) < 1e-3


def test_reliance_conditions_fit_the_model():
    """Graph models get every relation condition; G2 adds the branchless one; Maia-only models only the
    Maia condition; the reference row has zero increase."""
    graphs = [make_dummy_graph("g2", seed=i) for i in range(6)]
    for graph in graphs:
        graph[POSITION].maia = torch.randn(graph[POSITION].num_nodes, 1024).half()
    g1_like = [make_dummy_graph("g1", seed=i) for i in range(6)]
    for graph in g1_like:
        graph[POSITION].maia = torch.randn(graph[POSITION].num_nodes, 1024).half()
    plain = TactiGraphGNN(hidden=16, num_layers=1, heads=2)
    table = relation_reliance(plain, graphs, branchless=g1_like)
    assert list(table["condition"]) == list(RELATION_CONDITIONS) + [BRANCHLESS_CONDITION]
    assert table.loc[0, "increase"] == 0.0
    maia_only = TactiGraphGNN(hidden=16, num_layers=1, heads=2, position_input="maia")
    assert list(relation_reliance(maia_only, graphs)["condition"]) == ["nothing removed", NO_MAIA_CONDITION]
    hybrid = TactiGraphGNN(hidden=16, num_layers=1, heads=2, position_input="hybrid")
    assert relation_reliance(hybrid, graphs)["condition"].iloc[-1] == NO_MAIA_CONDITION


def test_shap_values_rank_the_informative_feature_first():
    """On data where only 'signal' matters, it gets by far the largest mean |SHAP|; contributions are in
    the target's units."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"noise": rng.normal(size=2000), "signal": rng.normal(size=2000)})
    y = 1500 + 300 * X["signal"] + rng.normal(scale=10, size=2000)
    booster = lgb.train({"objective": "regression", "verbose": -1, "num_threads": 2}, lgb.Dataset(X, y), 50)
    booster.best_iteration = 50
    table = shap_importance(booster, X)
    assert table.loc[0, "feature"] == "signal"
    assert table.loc[0, "mean_abs"] > 100 > table.loc[1, "mean_abs"]


def test_reliance_runs_every_condition_on_a_move_probability_model():
    """Blanking the move relations also drops their Maia-2 rows, so every condition runs; the extra
    condition sets the probabilities to their training mean."""
    from tactigraph.explain import NO_MOVE_MAIA_CONDITION
    from tactigraph.hybrid import WithMoveProbabilities

    graphs = [make_dummy_graph("g2", seed=i) for i in range(6)]
    counts = [int(g["piece", "move", "piece"].edge_index.size(1)) for g in graphs]
    offsets = torch.zeros(7, dtype=torch.long)
    offsets[1:] = torch.tensor(counts).cumsum(0)
    table = {"log_probs": -torch.rand(sum(counts), 3), "offsets": offsets, "puzzle_ids": [g.puzzle_id for g in graphs]}
    dataset = WithMoveProbabilities(graphs, table)
    model = TactiGraphGNN(hidden=16, num_layers=1, heads=2, move_maia_levels=3,
                          move_maia_stats=(torch.full((3,), -0.5), torch.ones(3)))
    result = relation_reliance(model, dataset)
    assert list(result["condition"]) == list(RELATION_CONDITIONS) + [NO_MOVE_MAIA_CONDITION]
    assert np.isfinite(result["rmse"]).all()


def test_feature_statistics_unwraps_nested_wrappers():
    """Both Maia-2 wrappers at once still give the statistics of the underlying graphs."""
    from tactigraph.graphs import load_or_build_graphs  # noqa: F401  (the real caches are not needed here)
    from tactigraph.model import feature_statistics

    class Base(list):
        """A list standing in for a graph dataset, with one collated ``_data`` block."""

    base = Base()
    base._data = next(iter(DataLoader([make_dummy_graph("g1", seed=i) for i in range(3)], batch_size=3)))

    class Wrap:
        """A wrapper that exposes its dataset as ``.graphs``, like the Maia-2 wrappers."""

        def __init__(self, graphs):
            """Keep the wrapped dataset."""
            self.graphs = graphs

    stats_direct = feature_statistics(base)
    stats_nested = feature_statistics(Wrap(Wrap(base)))
    assert torch.equal(stats_direct["node"][0], stats_nested["node"][0])
