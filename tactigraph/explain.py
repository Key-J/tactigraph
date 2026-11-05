"""Explainability: which inputs trained models rely on.

Two analyses (``run.py --explain``):

* **Reliance of a GNN on parts of its graph.** A trained model scores the
  validation subsample with nothing removed, then with one relation (and its
  reverse) emptied at prediction time, then with whole groups emptied (all
  rule edges, all temporal edges, every edge). For a G2 model, it also scores
  the same puzzles' G1 graphs: G2's main line is exactly G1's graph, so this
  removes the branches and nothing else. For a model with Maia-2 position
  embeddings (``tactigraph.hybrid``), it also scores them replaced by zeros;
  for a model with Maia-2 move probabilities on its move edges, with every
  probability set to its training mean (no information).
  The rise in RMSE says how much the trained model *relies* on that part.
* **SHAP values for B2.** LightGBM's own per-feature contributions
  (``predict(..., pred_contrib=True)``, exact TreeSHAP) on the validation
  subsample: the mean absolute contribution of each feature.

Reliance is not value. Removing a relation at prediction time shows the model
inputs it never saw in training, so the RMSE rise overstates what the
relation is worth; a model retrained without it (an ablation such as H1,
``run.py --ablation norule``) measures that. Report the two together: a large
reliance with a small ablation cost means the model uses the relation but
could learn to do without it.

Typical use::

    from tactigraph.explain import relation_reliance

    table = relation_reliance(model, val_graphs, branchless=g1_val_graphs)
    # one row per condition: condition, rmse, bias
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from tactigraph.graphs import POSITION, RULE_RELATIONS, TEMPORAL_RELATIONS
from tactigraph.model import MOVE_RELATIONS
from tactigraph.train import split_output

# Conditions of relation_reliance: name -> relations emptied (each with its reverse).
RELATION_CONDITIONS = {
    "nothing removed": (),
    "no attacks": ("attacks",),
    "no defends": ("defends",),
    "no x-rays": ("xray",),
    "no identity links": ("identity",),
    "no move edges": ("move",),
    "no rule edges": RULE_RELATIONS,
    "no temporal edges": TEMPORAL_RELATIONS,
    "no edges at all": RULE_RELATIONS + TEMPORAL_RELATIONS,
}
BRANCHLESS_CONDITION = "no branches (G1 graphs)"
NO_MAIA_CONDITION = "Maia-2 embeddings zeroed"
NO_MOVE_MAIA_CONDITION = "Maia-2 move probabilities at their mean"


def blank_relations(batch, relations: tuple):
    """Empty the given relations and their reverses in a batch, in place.

    Args:
        batch: A batch of puzzle graphs.
        relations: Relation names, e.g. ``("attacks", "xray")``.

    Returns:
        The same batch.
    """
    names = set(relations) | {f"rev_{relation}" for relation in relations}
    for edge_type in batch.edge_types:
        if edge_type[1] in names:
            store = batch[edge_type]
            store.edge_index = store.edge_index[:, :0]
            if "edge_attr" in store:
                store.edge_attr = store.edge_attr[:0]
            if "maia" in store:  # Maia-2 move probabilities travel with their edges
                store.maia = store.maia[:0]
    return batch


@torch.no_grad()
def score(
    model,
    graphs,
    relations: tuple = (),
    zero_maia: bool = False,
    neutral_moves: bool = False,
    batch_size: int = 256,
    num_workers: int = 0,
) -> tuple:
    """RMSE and bias of a model on a graph dataset, optionally with parts removed.

    Args:
        model: A trained ``TactiGraphGNN``.
        graphs: A graph dataset (with ``data["position"].maia`` if the model
            uses Maia-2 embeddings).
        relations: Relations to empty (with their reverses) in every batch.
        zero_maia: Replace the Maia-2 embeddings by zeros.
        neutral_moves: Set every Maia-2 move probability to the model's
            training mean (standardized to zero).
        batch_size: Graphs per batch.
        num_workers: DataLoader worker processes (``run.py --explain`` uses 4).

    Returns:
        ``(rmse, bias)`` in rating points (bias = mean prediction minus mean rating).
    """
    model.eval()
    where = next(model.parameters()).device  # wherever the model is
    squared, errors, count = 0.0, 0.0, 0
    for batch in DataLoader(graphs, batch_size=batch_size, num_workers=num_workers):
        batch = blank_relations(batch.to(where), relations)
        if zero_maia:
            batch[POSITION].maia = torch.zeros_like(batch[POSITION].maia)
        if neutral_moves:
            for edge_type in MOVE_RELATIONS:
                batch[edge_type].maia = model.move_maia_mean.expand_as(batch[edge_type].maia).clone()
        ratings, _ = split_output(model(batch))
        error = ratings.float() - batch.y
        squared += float((error**2).sum())
        errors += float(error.sum())
        count += batch.y.numel()
    return (squared / count) ** 0.5, errors / count


def relation_reliance(model, graphs, branchless=None, num_workers: int = 0) -> pd.DataFrame:
    """Score a model with nothing removed and under every removal that applies to it.

    The relation conditions (``RELATION_CONDITIONS``) apply to models that
    pass messages over pieces; ``BRANCHLESS_CONDITION`` when ``branchless``
    graphs are given (the G1 graphs of a G2 model's puzzles, in the same
    order); ``NO_MAIA_CONDITION`` to models with Maia-2 position embeddings;
    ``NO_MOVE_MAIA_CONDITION`` to models with Maia-2 move probabilities.

    Args:
        model: A trained ``TactiGraphGNN``.
        graphs: The validation graphs it was trained for.
        branchless: Optional G1 graphs of the same puzzles.
        num_workers: DataLoader worker processes.

    Returns:
        DataFrame with one row per condition: ``condition``, ``rmse``,
        ``bias``, ``increase`` (RMSE minus the RMSE with nothing removed).
    """
    conditions = dict(RELATION_CONDITIONS) if model.position_input != "maia" else {"nothing removed": ()}
    rows = []
    for name, relations in conditions.items():
        rows.append((name, *score(model, graphs, relations, num_workers=num_workers)))
    if branchless is not None:
        rows.append((BRANCHLESS_CONDITION, *score(model, branchless, num_workers=num_workers)))
    if model.position_input != "graph":
        rows.append((NO_MAIA_CONDITION, *score(model, graphs, zero_maia=True, num_workers=num_workers)))
    if model.move_maia_levels:
        rows.append((NO_MOVE_MAIA_CONDITION, *score(model, graphs, neutral_moves=True, num_workers=num_workers)))
    table = pd.DataFrame(rows, columns=["condition", "rmse", "bias"])
    table["increase"] = table["rmse"] - table.loc[table["condition"] == "nothing removed", "rmse"].iloc[0]
    return table


def shap_importance(booster, features: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP value of every feature of a LightGBM model.

    Args:
        booster: A trained ``lightgbm.Booster`` (e.g. B2's).
        features: The rows to explain (e.g. the validation subsample's B2
            features), with the training columns in order.

    Returns:
        DataFrame sorted by importance: ``feature``, ``mean_abs`` (mean
        absolute contribution in rating points) and ``mean`` (signed mean).
        The contributions of each row plus LightGBM's expected value add up to
        its prediction.
    """
    contributions = booster.predict(features, num_iteration=booster.best_iteration, pred_contrib=True)
    values = np.asarray(contributions)[:, :-1]  # the last column is the expected value
    table = pd.DataFrame(
        {"feature": list(features.columns), "mean_abs": np.abs(values).mean(0), "mean": values.mean(0)}
    )
    return table.sort_values("mean_abs", ascending=False, ignore_index=True)
