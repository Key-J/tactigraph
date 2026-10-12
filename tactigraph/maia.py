"""Baseline B3: the Maia-2 + GRU network at the core of the 2025 contest winner (planned for after the milestone).

Maia-2 (Tang et al., NeurIPS 2024) is a 23.3M-parameter model of human chess
moves. Björkqvist's winning entry in the FedCSIS 2025 puzzle-difficulty
challenge fine-tunes it and reads the positions of a puzzle with a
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
  input planes). The skill inputs of Maia-2 are set to a constant, because the
  solver is unknown.
* The per-position input to the GRU, three parts concatenated as in the paper:

  1. Maia-2's 1024-dimensional position embedding.
  2. The cross-entropy losses of Maia-2's move head and auxiliary head against
     the known solution move: how surprised a model of human play is by the
     correct move.
  3. An embedding of the solution move, from a 2-layer MLP.

* The model: those inputs -> 2-layer bidirectional GRU (hidden size 512) ->
  linear head predicting the standardized rating. The GRU and head add roughly
  10M parameters.

It trains through the shared loop in ``tactigraph.train`` and writes the same
prediction CSV as every other model. Two training details of the paper are not
part of that loop and are left to decide when implementing: a small extra
cross-entropy term that keeps Maia-2's move and auxiliary predictions from
drifting, and weighting each puzzle's loss by the inverse of its rating
deviation.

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
