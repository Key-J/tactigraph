"""Baseline B3: the Maia-2 + GRU network at the core of the 2025 contest winner (planned for after the milestone).

Maia-2 (Tang et al., NeurIPS 2024) is a 23.3M-parameter model of human chess
moves. Björkqvist's winning entry in the FedCSIS 2025 puzzle-difficulty
challenge fine-tunes it and pools its per-position embeddings with a
bidirectional GRU. We keep that core and leave out his engine features,
hand-crafted features and ensemble.

The network is run two ways on our splits, each tuned as much as the GNN:

* Fine-tuned from the pretrained Maia-2 weights (``--model b3``): the
  state-of-the-art reference. It starts from a model that has learned from a
  very large corpus of human games, so it is not a like-for-like comparison
  with the GNN.
* Trained from scratch (``--model b3-scratch``): the non-graph control, with
  the same inputs and data as the GNN and no pretraining.

Planned contents:

* Board encoding for up to five positions along the solution (Maia-2's 18
  input planes).
* The model: Maia-2 backbone -> one 1024-dimensional embedding per position
  -> 2-layer bidirectional GRU (hidden size 512) -> linear head predicting the
  standardized rating. The GRU and head add about 9.5M parameters.

It trains through the shared loop in ``tactigraph.train`` and writes the same
prediction CSV as every other model.

Using the ``maia2`` package (0.11.0, MIT license):

* It declares ``torch<2.9`` and Python ``<3.13``, so a plain ``uv add maia2``
  fails, although the package runs correctly under our pins. Add it together
  with ``override-dependencies = ["torch==2.11.0"]`` under ``[tool.uv]`` in
  ``pyproject.toml``. In Colab it needs
  ``pip install --no-deps --ignore-requires-python maia2==0.11.0`` plus its
  small dependencies ``einops``, ``gdown`` and ``pyzstd``.
* ``maia2.model.from_pretrained`` downloads a 280 MB weights file from Google
  Drive.
* Maia-2 was not trained on the first 10 plies of a game, so its outputs on
  opening positions are unreliable.
"""
