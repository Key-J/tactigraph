"""Training loop shared by every neural model.

The loop works with ANY ``torch.nn.Module`` that maps a batch to predicted
ratings (a float tensor [batch size]) and any loaders whose batches carry the
true ratings in ``batch.y`` and the puzzle IDs in ``batch.puzzle_id``. The GNN
and, later, the Maia-2 baseline therefore train with the same optimizer, loss,
early stopping and seeds, which is what makes "equally tuned" true.

What the loop does:

* AdamW with gradient-norm clipping.
* Loss: mean squared error on standardized ratings, ``((y_hat - y) / s_y)^2``
  with s_y the training standard deviation, so the loss is on the same scale
  for every model.
* After every epoch, RMSE on the validation subsample; the best epoch's
  weights are kept (saved to a checkpoint) and training stops after
  ``patience`` epochs without improvement.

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
"""

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"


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
        outputs.append(model(batch.to(device)).float().cpu())
        ids.extend(batch.puzzle_id)
    return pd.DataFrame({"puzzle_id": ids, "y_pred": torch.cat(outputs).numpy()})


def _rmse(model: nn.Module, loader, device: str) -> float:
    """Validation RMSE of a model over a loader, in rating points."""
    model.eval()
    squared, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            squared += float(((model(batch) - batch.y) ** 2).sum())
            count += batch.y.numel()
    return (squared / count) ** 0.5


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
    checkpoint_path=None,
    device: str = device,
) -> pd.DataFrame:
    """Train a model with early stopping on validation RMSE; keep the best epoch.

    Args:
        model: Maps a batch to predicted ratings, float tensor [batch size].
        train_loader: Shuffled training batches with targets in ``batch.y``.
        val_loader: Validation batches (the 30k subsample).
        target_sd: Training standard deviation of the ratings (s_y); the loss
            is the MSE of ``(y_hat - y) / target_sd``.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        max_epochs: Upper limit on epochs.
        patience: Stop after this many epochs without a better validation RMSE.
        clip_norm: Gradient-norm clipping threshold.
        checkpoint_path: Where to save the best weights (``state_dict``);
            ``None`` keeps them in memory only.
        device: Where to train.

    Returns:
        One row per epoch: ``epoch``, ``train_loss`` (standardized MSE),
        ``val_rmse``, ``seconds``, ``best`` (whether this epoch is the best so
        far). On return, ``model`` holds the best epoch's weights.
    """
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_rmse, best_state, epochs_without_gain, history = float("inf"), None, 0, []
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            loss = (((model(batch) - batch.y) / target_sd) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()
            total += loss.item() * batch.y.numel()
            count += batch.y.numel()
        val_rmse = _rmse(model, val_loader, device)
        improved = val_rmse < best_rmse
        if improved:
            best_rmse, epochs_without_gain = val_rmse, 0
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            if checkpoint_path is not None:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, checkpoint_path)
        else:
            epochs_without_gain += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / count,
                "val_rmse": val_rmse,
                "seconds": time.perf_counter() - start,
                "best": improved,
            }
        )
        print(
            f"epoch {epoch:3d}  train loss {total / count:.4f}  val RMSE {val_rmse:7.2f}"
            f"  ({history[-1]['seconds']:.0f} s){'  *' if improved else ''}",
            flush=True,
        )
        if epochs_without_gain >= patience:
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(history)
