# Progress log

Where the project stands, for the whole team. Add an entry when something lands
that the others should know about: a new capability, a result, a decision, or a
change to a shared interface. Newest entries go first; mention the commit or PR
when there is one.

## Status

Milestone target (from the proposal): pipeline, splits, pilot, B1/B2 and G0/G1.

- [x] Repo, pinned environment and module skeleton
- [ ] Data: pinned download, rating-deviation filter, new-puzzle test set, game-ID splits
- [ ] Graphs: `puzzle_to_graph` for G0 and G1
- [ ] 5k-puzzle pilot (graph sizes and speed)
- [ ] Baselines B1 (training mean) and B2 (LightGBM)
- [ ] GNN on G0 and G1: model, training loop, evaluation

After the milestone: B3 (Maia-2 + GRU, fine-tuned and from scratch), H1 (G1
without rule edges), G2 branches and H2 (pilot-gated), error analysis, blog
post, final Colab. Stretch: further graph ablations, then a GlickFormer
baseline.

## Log

### 2026-10-12: baseline B3 is now Maia-2

- **Decision.** B3 changes from GlickFormer to the Maia-2 + GRU network at the
  core of the 2025 contest winner. It is run two ways: fine-tuned from
  pretrained weights (the state-of-the-art reference) and trained from scratch
  (a non-graph control). GlickFormer moves to the end of the stretch list. The
  proposal draft was edited to match.
- **Why.** GlickFormer placed 11th in the 2024 contest and has no public code,
  so it is neither state of the art nor cheap to reproduce faithfully. Maia-2
  has public PyTorch code and weights. The from-scratch run keeps a
  like-for-like comparison, because the pretrained model has already learned
  from a very large corpus of human games.
- **Repo.** `glickformer.py` is replaced by `maia.py` (still a stub), and
  `run.py` accepts `--model b3-scratch`.
- **Checked** in a throwaway environment, not the project's:
  - The `maia2` package (0.11.0) declares `torch<2.9` and Python `<3.13`.
    Under our pins it still gives the same move predictions, to four decimals,
    as under its declared versions.
  - A plain `uv add maia2` fails. It resolves with
    `override-dependencies = ["torch==2.11.0"]` under `[tool.uv]`. It is not in
    `pyproject.toml` yet, since B3 comes after the milestone.
  - Training speed on an RTX 5070 Ti laptop GPU: about 1,300 puzzles per
    second (128 puzzles of 5 positions per step, mixed precision, 1.5 GB of GPU
    memory). That is roughly 1.3 minutes per epoch of 100k puzzles, counting
    model time only.
  - Not checked: installing it in Colab.
- **Good to know.** Maia-2 was not trained on the first 10 plies of a game, so
  its outputs on opening positions are unreliable. On the puzzle in the
  proposal's Fig. 1 it gives the solution Qg8+ 45% at a 1100 rating and 84% at
  1900, with the tempting Nf7+ at 32% and 11%.

### 2026-10-12: repo setup

- Created the repo on GitHub with a README, the Python `.gitignore` and an MIT
  license (`a9b5702`).
- Added the project scaffold and the pinned environment (`c999699`):
  - `pyproject.toml` and `uv.lock`: Python 3.13 with versions pinned to
    Colab's runtime; torch comes from the CUDA 12.8 index on Linux and Windows.
  - `tactigraph/`: a stub for each module, plus the graph schema and a working
    `make_dummy_graph()` in `graphs.py`, so the model can be built before the
    real graph builder exists.
  - `run.py`: parses `--model`, `--graph` and `--seed`; no model is wired in
    yet.
- Checked the environment on WSL2 with an RTX 5070 Ti: `uv sync` installs
  cleanly, CUDA is available, and a batch of dummy graphs runs forward and
  backward through a `HeteroConv` of `TransformerConv` layers on the GPU.
  macOS and native Windows are untested so far.
- Reorganized the README around a layout section and started this log
  (`4e8e95e`).
- Made `notebooks/` a local scratch pad: its contents are gitignored, so
  scratch notebooks are never committed (`456579c`).

Things to know from the setup:

- The node and edge feature layout in `graphs.py` is a first draft. Change it
  freely; code should read sizes from its constants (`NODE_DIM`, `EDGE_DIMS`,
  `EDGE_TYPES`) so it follows along.
- `TransformerConv` allocates `lin_skip` weights even with
  `root_weight=False` and never uses them. Leave them out of reported
  parameter counts.
