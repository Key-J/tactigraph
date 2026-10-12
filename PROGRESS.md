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

After the milestone: B3 (GlickFormer), H1 (G1 without rule edges), G2 branches
and H2 (pilot-gated), error analysis, blog post, final Colab.

## Log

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
  scratch notebooks are never committed.

Things to know from the setup:

- The node and edge feature layout in `graphs.py` is a first draft. Change it
  freely; code should read sizes from its constants (`NODE_DIM`, `EDGE_DIMS`,
  `EDGE_TYPES`) so it follows along.
- `TransformerConv` allocates `lin_skip` weights even with
  `root_weight=False` and never uses them. Leave them out of reported
  parameter counts.
