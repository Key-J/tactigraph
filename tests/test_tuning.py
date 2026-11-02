"""Tests for the hyperparameter search helpers (``tactigraph.train``).

Both searches (B2's LightGBM and the GNN's) draw their configurations with
``sample_configurations``, and the GNN search records each trial as soon as it
finishes so that an interrupted search can resume. Run with ``uv run pytest``.
"""

import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader

from tactigraph.graphs import make_dummy_graph
from tactigraph.model import TactiGraphGNN
from tactigraph.train import (
    append_trial,
    finished_trials,
    sample_configurations,
    set_seed,
    train_model,
)

torch.set_num_threads(4)  # keep CPU tests light (see tests/test_model.py)

SPACE = {"a": [1, 2, 3], "b": ["x", "y"], "c": [0.1, 0.2]}


def test_sample_configurations_is_deterministic_and_never_repeats():
    """The same seed gives the same draws; no configuration appears twice."""
    first = sample_configurations(SPACE, trials=10, seed=0)
    assert first == sample_configurations(SPACE, trials=10, seed=0)
    assert len({tuple(sorted(c.items())) for c in first}) == 10
    assert all(set(c) == set(SPACE) and all(c[k] in SPACE[k] for k in SPACE) for c in first)


def test_sample_configurations_rejects_impossible_requests():
    """Asking for more distinct configurations than exist raises instead of looping forever."""
    with pytest.raises(ValueError):
        sample_configurations(SPACE, trials=13, seed=0)  # only 3 * 2 * 2 = 12 exist


def test_b2_draws_are_unchanged():
    """The shared sampler reproduces the 20 LightGBM configurations B2 was tuned with."""
    from tactigraph.baselines import B2_SEARCH_SPACE

    path = "results/tuning/b2_search.csv"
    try:
        searched = pd.read_csv(path)
    except FileNotFoundError:  # pragma: no cover
        pytest.skip(f"{path} not found")
    drawn = sample_configurations(B2_SEARCH_SPACE, trials=20, seed=0)
    as_tuples = {tuple(float(c[k]) for k in B2_SEARCH_SPACE) for c in drawn}
    recorded = {tuple(float(v) for v in row) for row in searched[list(B2_SEARCH_SPACE)].itertuples(index=False)}
    assert as_tuples == recorded


def test_trials_are_recorded_and_resumed(tmp_path):
    """append_trial writes one row per finished trial; finished_trials reads their numbers back."""
    path = tmp_path / "search.csv"
    assert finished_trials(path) == set()
    append_trial(path, {"trial": 0, "a": 1, "rmse": 300.0})
    append_trial(path, {"trial": 1, "a": 2, "rmse": 290.0})
    assert finished_trials(path) == {0, 1}
    assert list(pd.read_csv(path)["rmse"]) == [300.0, 290.0]


def test_cosine_schedule_lowers_the_learning_rate():
    """With schedule="cosine" the learning rate decays towards zero over max_epochs."""
    set_seed(0)
    graphs = [make_dummy_graph("g1", seed=i) for i in range(16)]
    model = TactiGraphGNN(hidden=16, num_layers=1, heads=4, target_mean=1500, target_sd=400)
    history = train_model(
        model,
        DataLoader(graphs, batch_size=8, shuffle=True),
        DataLoader(graphs, batch_size=16),
        target_sd=400.0,
        max_epochs=4,
        patience=4,
        schedule="cosine",
        device="cpu",
    )
    assert list(history["lr"]) == sorted(history["lr"], reverse=True)
    assert history["lr"].iloc[0] == pytest.approx(1e-3)
    assert history["lr"].iloc[-1] < 1e-3
