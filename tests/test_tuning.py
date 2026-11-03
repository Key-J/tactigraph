"""Tests for the hyperparameter search helpers (``tactigraph.train``).

Both searches (B2's LightGBM and the GNN's) draw their configurations with
``sample_configurations``, and the GNN search records each trial as soon as it
finishes so that an interrupted search can resume. The training-loop options
the searches choose between (the cosine schedule, the weight average) are
tested here too. Run with ``uv run pytest``.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader

from tactigraph.graphs import make_dummy_graph
from tactigraph.model import TactiGraphGNN
from tactigraph.train import (
    append_trial,
    WeightAverage,
    finished_trials,
    predict,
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


def test_weight_average_follows_the_ema_formula():
    """WeightAverage applies average <- d_t * average + (1 - d_t) * value, with the warm-up decay."""
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(0.0)
    average = WeightAverage(model, decay=0.9)
    expected = torch.zeros_like(model.weight)
    for step in range(1, 30):
        with torch.no_grad():
            model.weight.fill_(float(step))
        average.update(model)
        decay = min(0.9, (1 + step) / (10 + step))
        expected = decay * expected + (1 - decay) * float(step)
    assert torch.allclose(average.state_dict()["weight"], expected)
    with pytest.raises(ValueError):
        WeightAverage(model, decay=1.0)


def test_training_with_ema_returns_the_averaged_weights(tmp_path):
    """With ema_decay, validation, checkpoint and returned model use the averaged weights."""
    set_seed(0)
    graphs = [make_dummy_graph("g1", seed=i) for i in range(32)]
    ratings = torch.cat([g.y for g in graphs])
    model = TactiGraphGNN(hidden=16, num_layers=1, heads=4, dropout=0.0, target_mean=float(ratings.mean()),
                          target_sd=float(ratings.std()))
    history = train_model(
        model,
        DataLoader(graphs, batch_size=8, shuffle=True),
        DataLoader(graphs, batch_size=32),
        target_sd=float(ratings.std()),
        max_epochs=6,
        patience=6,
        ema_decay=0.9,
        checkpoint_path=tmp_path / "best.pt",
        device="cpu",
    )
    assert "val_rmse_raw" in history and history["val_rmse_raw"].notna().all()
    assert not np.allclose(history["val_rmse"], history["val_rmse_raw"])  # two different sets of weights
    preds = predict(model, DataLoader(graphs, batch_size=32), device="cpu")
    rmse = float(((torch.tensor(preds["y_pred"].to_numpy()) - ratings) ** 2).mean().sqrt())
    assert abs(rmse - history["val_rmse"].min()) < 1e-3  # the model holds the best averaged weights
    saved = torch.load(tmp_path / "best.pt", map_location="cpu")
    assert all(torch.equal(saved[name], value) for name, value in model.state_dict().items())
