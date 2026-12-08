"""Training loop shared by every neural model.

The loop works with ANY ``torch.nn.Module`` that maps a batch to predicted
ratings (a float tensor [batch size]), or to ``(ratings, auxiliary_loss)``
when the model has an extra training objective (B3's Maia-2 cross-entropy
term), and any loaders whose batches carry the true ratings in ``batch.y``
and the puzzle IDs in ``batch.puzzle_id`` and have a ``.to(device)`` method. The GNNs
and the Maia-2 baseline (B3) therefore train with the same optimizer, loss,
early stopping and seeds. (The tuning budgets still differ: see each model's
search in ``run.py``.)

What the loop does:

* AdamW with gradient-norm clipping, and optionally a cosine learning-rate
  schedule.
* Loss: mean squared error on standardized ratings, ``((y_hat - y) / s_y)^2``
  with s_y the training standard deviation, so the loss is on the same scale
  for every model.
* After every epoch, RMSE on the validation subsample; the best epoch's
  weights are kept (saved to a checkpoint) and training stops after
  ``patience`` epochs without improvement.
* Optionally (``ema_decay``), an exponential moving average of the weights
  is kept alongside the trained ones, updated after every optimizer step.
  Validation, early stopping, the checkpoint and the returned model then use
  the averaged weights, which smooths out the epoch-to-epoch noise of the
  validation RMSE; the raw weights' RMSE is logged next to it.

Typical use::

    from torch_geometric.loader import DataLoader
    from tactigraph.train import predict, set_seed, train_model

    set_seed(0)
    history = train_model(
        model,
        DataLoader(train_graphs, batch_size=128, shuffle=True),
        DataLoader(val_graphs, batch_size=256),
        target_sd=395.0,
        checkpoint_path="checkpoints/g1_seed0/best.pt",
    )
    predictions = predict(model, DataLoader(val_graphs, batch_size=256))  # puzzle_id, y_pred

Checkpoints go under ``checkpoints/`` (gitignored); load them with
``torch.load(path, map_location="cpu")``.

Hyperparameter searches (B2's and the GNN's) share three helpers:
``sample_configurations`` draws distinct random configurations from a grid
reproducibly, ``append_trial`` records each finished trial at once, and
``finished_trials`` tells an interrupted search which trials to skip.
"""

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"


def split_output(output) -> tuple:
    """Separate a model's output into predicted ratings and an optional auxiliary loss.

    Args:
        output: Either the predicted ratings (tensor [B]) or a pair
            ``(ratings, auxiliary_loss)``.

    Returns:
        ``(ratings, auxiliary_loss)``, the latter ``None`` if there is none.
    """
    if isinstance(output, tuple):
        return output
    return output, None


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and GPU) for a reproducible run.

    GPU scatter operations are not bit-for-bit deterministic, so two runs
    with the same seed can still differ slightly; the three-seed mean and
    standard deviation absorb that.

    Args:
        seed: The run's seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model: nn.Module, loader, device: str = device) -> pd.DataFrame:
    """Predict the ratings of every puzzle in a loader.

    Args:
        model: A trained model.
        loader: Batches with ``puzzle_id`` (list of str); not shuffled, so
            the output follows the dataset order.
        device: Where to run the model.

    Returns:
        DataFrame with columns ``puzzle_id`` and ``y_pred``, ready for
        ``tactigraph.evaluate.write_predictions``.
    """
    model.eval()
    ids, outputs = [], []
    for batch in loader:
        ratings, _ = split_output(model(batch.to(device)))
        outputs.append(ratings.float().cpu())
        ids.extend(batch.puzzle_id)
    return pd.DataFrame({"puzzle_id": ids, "y_pred": torch.cat(outputs).numpy()})


def _rmse(model: nn.Module, loader, device: str) -> float:
    """Validation RMSE of a model over a loader, in rating points."""
    model.eval()
    squared, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            ratings, _ = split_output(model(batch))
            squared += float(((ratings - batch.y) ** 2).sum())
            count += batch.y.numel()
    return (squared / count) ** 0.5


class WeightAverage:
    """Exponential moving average of a model's weights (EMA).

    After every optimizer step, each floating-point entry of the model's
    ``state_dict`` (parameters and float buffers) moves the average towards
    its current value: ``average <- decay_t * average + (1 - decay_t) * value``,
    with ``decay_t = min(decay, (1 + t) / (10 + t))`` at step t, so the average
    follows the weights closely at first instead of remembering the random
    initialization. Integer buffers (e.g. BatchNorm's batch counter) are
    copied as they are.

    Args:
        model: The model being trained.
        decay: Long-run decay; 0.999 averages over roughly the last 1,000
            steps (about 1.3 epochs of 100k puzzles at batch size 128).

    Raises:
        ValueError: If ``decay`` is not strictly between 0 and 1.
    """

    def __init__(self, model: nn.Module, decay: float):
        """Start the average at a copy of the model's current weights."""
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema_decay must be in (0, 1), got {decay}")
        self.decay, self.steps = decay, 0
        self.average = {name: value.detach().clone() for name, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Move the average one step towards the model's current weights."""
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for name, value in model.state_dict().items():
            if value.is_floating_point():
                self.average[name].lerp_(value.detach(), 1.0 - decay)
            else:
                self.average[name].copy_(value)

    def state_dict(self) -> dict:
        """A copy of the averaged weights, loadable with ``model.load_state_dict``."""
        return {name: value.clone() for name, value in self.average.items()}


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    target_sd: float,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 40,
    patience: int = 5,
    clip_norm: float = 1.0,
    schedule: str = "none",
    ema_decay: float | None = None,
    checkpoint_path=None,
    device: str = device,
) -> pd.DataFrame:
    """Train a model with early stopping on validation RMSE; keep the best epoch.

    Args:
        model: Maps a batch to predicted ratings, float tensor [batch size],
            or to ``(ratings, auxiliary_loss)``; an auxiliary loss is added to
            the training loss (not to the validation RMSE).
        train_loader: Shuffled training batches with targets in ``batch.y``.
        val_loader: Validation batches (the 30k subsample).
        target_sd: Training standard deviation of the ratings (s_y); the loss
            is the MSE of ``(y_hat - y) / target_sd``.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        max_epochs: Upper limit on epochs.
        patience: Stop after this many epochs without a better validation RMSE.
        clip_norm: Gradient-norm clipping threshold.
        schedule: ``"none"`` keeps the learning rate constant; ``"cosine"``
            decays it along a half cosine from ``lr`` to 0 over ``max_epochs``
            (so a run stopped early never reaches the low end).
        ema_decay: ``None`` (default) validates and keeps the trained weights
            themselves; a number in (0, 1), e.g. 0.999, keeps a
            ``WeightAverage`` with that decay and validates, checkpoints and
            returns the averaged weights instead.
        checkpoint_path: Where to save the best weights (``state_dict``);
            ``None`` keeps them in memory only.
        device: Where to train.

    Returns:
        One row per epoch: ``epoch``, ``lr`` (the learning rate used in that
        epoch), ``train_loss`` (standardized MSE), ``aux_loss`` (mean
        auxiliary loss, 0 for models without one), ``val_rmse`` (of the
        averaged weights when ``ema_decay`` is set), ``val_rmse_raw`` (only
        with ``ema_decay``: the trained weights' RMSE, for comparison),
        ``seconds``, ``best`` (whether this epoch is the best so far). On
        return, ``model`` holds the best epoch's weights (averaged ones with
        ``ema_decay``).

    Raises:
        ValueError: For an unknown ``schedule`` or an ``ema_decay`` outside (0, 1).
    """
    if schedule not in ("none", "cosine"):
        raise ValueError(f"schedule must be 'none' or 'cosine', got {schedule!r}")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    average = WeightAverage(model, ema_decay) if ema_decay is not None else None
    best_rmse, best_state, epochs_without_gain, history = float("inf"), None, 0, []
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        epoch_lr = optimizer.param_groups[0]["lr"]
        model.train()
        total, auxiliary_total, count = 0.0, 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            ratings, auxiliary = split_output(model(batch))
            loss = (((ratings - batch.y) / target_sd) ** 2).mean()
            total += loss.item() * batch.y.numel()
            if auxiliary is not None:
                auxiliary_total += auxiliary.item() * batch.y.numel()
                loss = loss + auxiliary
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()
            if average is not None:
                average.update(model)
            count += batch.y.numel()
        if scheduler is not None:
            scheduler.step()  # once per epoch
        extra = {}
        if average is None:
            val_rmse = _rmse(model, val_loader, device)
            epoch_state = None
        else:
            # Score the trained weights, then the average (swapped in and
            # back out, so training continues from the trained weights).
            extra["val_rmse_raw"] = _rmse(model, val_loader, device)
            trained_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            epoch_state = average.state_dict()
            model.load_state_dict(epoch_state)
            val_rmse = _rmse(model, val_loader, device)
            model.load_state_dict(trained_state)
        improved = val_rmse < best_rmse
        if improved:
            best_rmse, epochs_without_gain = val_rmse, 0
            if epoch_state is None:
                epoch_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            best_state = epoch_state
            if checkpoint_path is not None:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, checkpoint_path)
        else:
            epochs_without_gain += 1
        history.append(
            {
                "epoch": epoch,
                "lr": epoch_lr,
                "train_loss": total / count,
                "aux_loss": auxiliary_total / count,
                "val_rmse": val_rmse,
                **extra,
                "seconds": time.perf_counter() - start,
                "best": improved,
            }
        )
        raw = f" (raw {extra['val_rmse_raw']:7.2f})" if extra else ""
        print(
            f"epoch {epoch:3d}  train loss {total / count:.4f}  val RMSE {val_rmse:7.2f}{raw}"
            f"  ({history[-1]['seconds']:.0f} s){'  *' if improved else ''}",
            flush=True,
        )
        if epochs_without_gain >= patience:
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(history)


# ---------------------------------------------------------------------------
# Hyperparameter search helpers (shared by the B2 and GNN searches)
# ---------------------------------------------------------------------------


def sample_configurations(space: dict, trials: int, seed: int = 0) -> list:
    """Draw distinct random configurations from a grid, reproducibly.

    Each configuration picks one value per setting, uniformly at random, and
    a configuration is never drawn twice. The same ``space``, ``trials`` and
    ``seed`` always give the same list, so a search can be rerun or resumed.

    Args:
        space: Setting name -> list of candidate values (the order of the
            names and values matters for reproducibility).
        trials: How many configurations to draw.
        seed: Seed of the draw.

    Returns:
        List of ``trials`` dicts, setting name -> value.

    Raises:
        ValueError: If the grid has fewer than ``trials`` distinct configurations.
    """
    size = 1
    for values in space.values():
        size *= len(values)
    if trials > size:
        raise ValueError(f"asked for {trials} distinct configurations, but the grid only has {size}")
    rng = random.Random(seed)
    configurations, seen = [], set()
    while len(configurations) < trials:
        configuration = {name: rng.choice(values) for name, values in space.items()}
        key = tuple(configuration.values())
        if key not in seen:  # draw without repeats
            seen.add(key)
            configurations.append(configuration)
    return configurations


def append_trial(path, row: dict) -> None:
    """Append one finished trial to a search's results CSV (creating it if needed).

    Writing each trial as soon as it finishes means an interrupted search
    loses at most the trial in progress; ``finished_trials`` tells a rerun
    which ones to skip.

    Args:
        path: The search's CSV, e.g. ``results/tuning/gnn_search.csv``.
        row: The trial's values; must include ``"trial"`` (its index in the
            list from ``sample_configurations``). Every row of one file has
            the same keys.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def finished_trials(path) -> set:
    """Indices of the trials already recorded in a search's results CSV.

    Args:
        path: The search's CSV (it may not exist yet).

    Returns:
        Set of trial indices (empty if the file does not exist).
    """
    path = Path(path)
    if not path.exists():
        return set()
    return set(pd.read_csv(path)["trial"].astype(int))
