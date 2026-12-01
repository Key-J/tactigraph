# TactiGraph

**Predicting chess puzzle difficulty with graph-of-graphs neural networks.**
Stanford CS224W (Machine Learning with Graphs) course project, Autumn 2026, by
Yikun Wang, Yuchen Wang and Xinyu Li.

A generated chess puzzle has no reliable difficulty rating until people have
attempted it. TactiGraph predicts a Lichess puzzle's Glicko-2 rating from the
position and its known solution alone, with no attempt data. Each puzzle becomes
one heterogeneous PyG graph: pieces are nodes, `attacks` / `defends` / `x-ray`
edges connect them inside a position, and `identity` / `move` edges link the
copies of a piece across the positions of the solution line and of tempting
wrong moves. A relational graph transformer with gated pooling regresses the
rating.

- Blog post: _coming soon_
- How to reproduce our results: [below](#reproducing-the-results)
- Where we are: [PROGRESS.md](PROGRESS.md)

## Setup

The project uses [uv](https://docs.astral.sh/uv/), which installs Python and
every pinned dependency for you.

1. Install uv (once):

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   ```powershell
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. From the repo root:

   ```bash
   uv sync
   ```

   This installs Python 3.13, creates `.venv/`, installs the pinned versions
   from `uv.lock`, and installs `tactigraph/` as an editable package. Run things
   with `uv run ...`, or activate `.venv`.

3. Check that the package imports:

   ```bash
   uv run python -c "from tactigraph.graphs import make_dummy_graph; print(make_dummy_graph(seed=0))"
   ```

4. On a machine with an NVIDIA GPU, check that torch sees it:

   ```bash
   uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
   ```

   The printed list should include your GPU's architecture (for the newest
   NVIDIA cards, `sm_120`).

To add a package, run `uv add <pkg>` and commit both `pyproject.toml` and
`uv.lock`.

**Platform notes**

- Linux and Windows get the CUDA 12.8 build of torch, which also runs on CPU
  when there is no NVIDIA GPU. macOS (Apple Silicon) gets the standard build.
- Intel Macs cannot install current torch; use a Linux machine or VM.
- On macOS, LightGBM needs `brew install libomp`.
- PyG's GPU support on Apple's MPS is incomplete: develop on CPU with the
  5k-puzzle pilot and do real runs on a VM.

**On a Slurm cluster** (tried on the Alliance's Narval for G1 runs,
2026-11-22; PROGRESS.md, 2026-12-01)

- Compute nodes there have no internet access. On a login node, run
  `uv sync` and download the data:

  ```bash
  uv run python -c "from tactigraph.data import download_snapshot, LABEL_REVISION, OLD_REVISION; [download_snapshot(r) for r in (LABEL_REVISION, OLD_REVISION)]"
  ```

  Then set `HF_HUB_OFFLINE=1` in every job, so that the data step reads those
  files instead of contacting Hugging Face.
- Keep the repo, `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` on the scratch
  file system rather than in a small home quota.
- Build the split table and the graph caches once, in a CPU job
  (`run.py --data`, then `run.py --graphs --graph g1`), and start the GPU jobs
  after it (`sbatch --dependency=afterok:<job id>`), so that no two jobs build
  the same cache at once.
- Run a model's seeds one after another in one GPU job, so that they share a
  machine (PROGRESS.md, 2026-11-18). `timeout -s KILL` ends a run that hangs
  (PROGRESS.md, 2026-11-19).
- B3 and `--move-maia` download Maia-2's weights on their first run (step 5),
  which needs internet access too; not tried on a cluster yet.

A GPU job for one model then looks like this (`<account>` is your
allocation; `a100` is Narval's GPU type):

```bash
#!/bin/bash
#SBATCH --account=<account>
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
export HF_HUB_OFFLINE=1
for SEED in 0 1 2; do
  timeout -s KILL 2h uv run --frozen python run.py --model gnn --graph g1 --arch gatv2 --seed "$SEED" --workers 8 || exit 1
done
```

## Reproducing the results

Every result in the blog post comes from a `run.py` command. The steps, in
order (rows fill in as the project progresses):

| Step | Command | Writes | Status |
|---|---|---|---|
| 1. Data and splits | `uv run python run.py --data` | `results/data_split_sizes.csv`, `results/data_rating_histograms.png` (and `.pdf`, the report's Fig. 1) | works |
| 2. Graphs and pilot | `uv run python run.py --pilot`, then `uv run python run.py --graphs --graph g1` (likewise `g0`; for G2 `--graph g2 --branches forcing`, likewise `random`) | `results/pilot_graphs.csv`; graph caches in `cache/graphs/` | works: pilot about 1 min; caches about 3.5 min (G1) and 2.5 min (G0) with 12 processes, 3.8 GB and 1.3 GB on disk, peak RAM 15 GB while building G1; G2 about 10 min per policy (13 parts of 10k graphs, about 45 s each), 6.9 GB (Forcing) and 7.3 GB (Random) on disk, at least 15 GB of 24 GB RAM free while building |
| 3. Baselines B1, B2 | `uv run python run.py --model b1`; `--model b2 --tune`, then `--model b2 --seed 0` (1, 2) | `results/preds/b1_seed0.csv`, `results/preds/b2_seed0.csv`, ...; `results/tuning/b2_search.csv`, `b2_best.json` | works: B1 seconds; B2 features about 1.5 min the first time (12 processes), search about 2 min, each seed under 1 min |
| 4. GNN | `uv run python run.py --model gnn --tune` (search on G1), then the report's runs, `uv run python run.py --model gnn --graph g1 --arch aggrmax --ema --seed 0` (likewise `g0`, seeds 1 and 2; G2: `--graph g2 --branches forcing`, likewise `random`; H1: `--graph g1 --ablation norule`). Without `--arch aggrmax --ema`, the same commands give the runs with summed relations and no weight averaging (the search's settings) | `results/tuning/gnn_search.csv`, `results/tuning/gnn_best.json`; `results/preds/g1-aggrmax-ema_seed0.csv`, `results/logs/g1-aggrmax-ema_seed0.csv`, `checkpoints/g1-aggrmax-ema_seed0/` | works: with the tuned settings 12–20 min per run (about 70 s per epoch, early stopping after 10–20 epochs); the search (20 trials) took 4.9 GPU-hours; a G2 run takes about 4.3 min per epoch and 80–100 min in all, holding about 7 GB of graphs in RAM |
| 5. Baseline B3 | the report's runs, `uv run python run.py --model b3 --ema --seed 0` (likewise seeds 1 and 2, and `b3-scratch`); without `--ema`, the runs without weight averaging | `results/preds/b3-ema_seed0.csv`, `results/logs/b3-ema_seed0.csv`, `checkpoints/b3-ema_seed0/` | implemented and tested; the first run downloads Maia-2's 280 MB weights into `cache/maia2/`; about 140 s per epoch, about 25 min per run with early stopping. Learning rate tuned (2026-11-04): `--model b3 --tune` (likewise `b3-scratch`) tries 3 learning rates per variant (`B3_LR_GRID` in `run.py`) and writes `results/tuning/b3_search.csv` and `b3_best.json`, which later runs use; about 1.5 h per variant. The winners, 1e-4 (fine-tuned) and 3e-4 (from scratch), are the first-run values |
| 6. Metrics, tables, figures | `uv run python run.py --evaluate`, then `uv run python run.py --analyze` | `results/metrics_val.csv`, `results/metrics_val_summary.csv`, `results/metrics_val_ensembles.csv`, `results/metrics_val_bands.csv`; `results/analysis/` (errors by band, solution length, solver color and theme; figures, including the report's `report_results.pdf` and `report_g2_vs_b3.pdf`) | works on the validation subsample (about a minute); test-set scoring comes at the end |
| 7. Graph-construction figures | `uv run python run.py --figures` | `results/figures/graph_positions.pdf`, `graph_rule_edges.pdf`, `graph_over_time.pdf` (and PNGs) | works: seconds; drawn from the graph builder's output for the example puzzle (Fig. 1) |
| 8. Learning curve | `uv run python run.py --model gnn --graph g1 --arch aggrmax --ema --train-size 30000 --seed 0` (likewise `300000`); `--model b2 --train-size 30000 --seed 0` (seeds 0–2, likewise `300000`) | `results/preds/g1-aggrmax-ema-n30k_seed0.csv`, `b2-n300k_seed0.csv`, …; then step 6 | done (2026-11-03): validation RMSE at 30k / 100k / 300k training puzzles: G1 268.2 / 246.0 / 228.8 (one seed at 30k and 300k), B2 287.3 / 281.2 / 276.3 (3 seeds); G1 at 300k takes about 2.5 h. At 300k, one seed each: G2 Forcing 213.0 (`--graph g2 --arch aggrmax --ema --train-size 300000 --mmap-graphs`, about 6 h; caches larger than memory: see Graphs) and fine-tuned B3 214.7 (`--model b3 --ema --train-size 300000`, about 1 h). Stage 2 (2026-11-06), one seed each: at 30k, G2 Forcing 257.4, fine-tuned B3 254.8 and G2 + move probabilities 230.3 (`--graph g2 --arch aggrmax --ema --move-maia --train-size 30000`); G2 + move probabilities at 300k 196.4 (likewise with `--train-size 300000 --mmap-graphs`, about 7 h). Stage 3 (2026-11-19), seeds 1–2 (`--seed 1`, `--seed 2`): three-seed means at 30k G1 267.4 ± 0.7, G2 Forcing 257.2 ± 1.1, G2 + move probabilities 230.1 ± 0.2; G2 + move probabilities at 300k 195.4 ± 0.9 |
| 9. Exploration for the final report | input ablations `--model gnn --graph g1 --arch aggrmax --ema --ablation nodeg --seed 0` (likewise `nomob`, `notime`; seeds 0–2); `--arch homogeneous --ema` (G1, seeds 0–2); `--graph g2 --branches allreplies --arch aggrmax --ema` (seed 0); Maia-2 inputs `--graph g2 --arch aggrmax --ema --move-maia --seed 0` (likewise `g1`; seeds 0–2) and `--position-input hybrid` (G1 and G2) or `maia` (G2), seed 0; architecture variants `--model gnn --graph g1 --arch gatv2 --seed 0` (likewise `jk`; seeds 0–2) | `results/preds/g2-maiamoves-aggrmax-ema_seed0.csv`, `results/preds/g1-gatv2_seed0.csv`, …; then step 6 | done (2026-11-05): G1 runs 20–40 min, G2 runs 1.5–3 h (about 5 min per epoch; `allreplies` builds its own graph cache first). Maia-2's move probabilities are computed once per sample: about 2 min (G1) and 8 min (G2) for the training sample. Its position embeddings: about 1 min (G1) and 3.5 min (G2), 4 GB on disk for G2's training sample; a G2 hybrid run holds about 15 GB in memory. Architecture variants (seed 0 on 2026-11-02; seeds 0–2 on 2026-11-23, on an A100): GATv2 256.7 ± 1.0 and jumping knowledge 256.1 ± 1.7, against 254.7 ± 1.5 for G1 with the same settings; 11–25 min per run (about 1 min per epoch) |
| 10. Explainability | `uv run python run.py --explain g2-aggrmax-ema g2-random-aggrmax-ema g1-aggrmax b2`, then `--explain g2-maiamoves-aggrmax-ema` | `results/analysis/reliance_<run>.csv`, `results/analysis/b2_shap.csv` | done (2026-11-05 and 11-06): about 30 min for the first four, 15 min for G2 + move probabilities |
| 11. Held-out test sets (once, at the end) | first `uv run python run.py --predict-test --check-on-val --mmap-graphs --graph-cache-dir <dir>` (the whole step on the validation subsample: every run must reproduce its saved predictions; no test puzzle is read), then `--predict-test --mmap-graphs --graph-cache-dir <dir>` and `--evaluate-test` | `results/analysis/test_step_check.csv`; `results/preds_test/<split>/<run>.csv` and `manifest.json` (commit and checkpoint SHA-256s); `results/metrics_test.csv`, `metrics_test_summary.csv`, `metrics_test_bands.csv`, `results/analysis/test_shift.csv`, `test_pairs.csv` | built and tested (2026-11-22); not run yet. Predicts the 33 runs of `TEST_MODELS` in `run.py` on both test sets (300,811 and 509,595 puzzles) from their checkpoints, retraining B2 (checked against its saved predictions); each test set's graph caches are built on `<dir>` and deleted after use (G2 for the new puzzles needs about 27 GB). The check rebuilds every input from scratch; `--predict-test` refuses unless it passed for the same runs on the same committed code, and checks free disk first; `--evaluate-test` refuses to score a second time |

Hardware, run times and the exact list of runs behind each table will be added
here as the experiments land.

### Data

The first run of step 1 downloads the Lichess puzzle database from Hugging
Face at two pinned commits (about 1.4 GB, into the gitignored `data/` folder),
assigns every puzzle to a split and caches the result. That takes a few
minutes; later runs reuse the files. It prints the size of each split and
writes `results/data_split_sizes.csv` and `results/data_rating_histograms.png`.

In code:

```python
from tactigraph.data import TRAIN_SAMPLE, VAL_SAMPLE, load_puzzles, select_puzzles

puzzles = load_puzzles()                                  # all 6.1M puzzles, with a `split` column
train = select_puzzles(puzzles, "train", n=TRAIN_SAMPLE)  # the 100k training sample, filtered and shuffled
pilot = select_puzzles(puzzles, "train", n=5_000)         # the first 5k of the same sample
val = select_puzzles(puzzles, "val", n=VAL_SAMPLE)        # the 30k subsample used for tuning
```

The splits are `test_new` (the primary test set: puzzles added since September
2025) and `train`, `val` and `test_indist` (the older puzzles, split 80/10/10).
Everyone gets the same splits, because they come from a hash and not from a
random seed. Filters such as the rating-deviation limit are applied afterwards
by `select_puzzles`, so changing a filter can remove puzzles but never moves
one between splits. Copies of the same puzzle, including color-mirrored ones,
always share a split. The top of `tactigraph/data.py` explains the details.

**The splits are frozen** as of 2026-11-01: rating deviation at most 80, no
play-count filter. Every model trains on the same 100k training sample
(`TRAIN_SAMPLE`) and is tuned and early-stopped on the same 30k validation
subsample (`VAL_SAMPLE`); the test sets are evaluated once, at the end.

### Models

```bash
uv run python run.py --model gnn --graph g1 --seed 0
```

`--model` is one of `b1`, `b2`, `b3`, `b3-scratch`, `gnn`; `--graph` is one of
`g0`, `g1`, `g2`. Each run trains on the 100k training sample and writes its
predictions for the 30k validation subsample to
`results/preds/<run name>.csv` (columns `puzzle_id, y_pred`). Then

```bash
uv run python run.py --evaluate
```

scores every file in `results/preds/` with `tactigraph/evaluate.py` (RMSE,
MAE, Spearman's rho, bias, RMSE by 400-point rating band) and averages runs
that differ only in their seed. Prediction files are not committed, so each
machine holds only its own runs: `--evaluate` and `--analyze` update the
shared tables in `results/` in place, rescoring the runs whose files are
present and keeping the recorded results of all others. Pull before scoring,
then commit the updated tables.

- **B2** first needs its settings: `uv run python run.py --model b2 --tune`
  tries 20 LightGBM configurations on the validation subsample and saves the
  best to `results/tuning/b2_best.json`; then `--model b2 --seed 0` (1, 2)
  trains with them. Its features (`tactigraph/baselines.py`) are cached under
  `cache/features/`.
- **GNN** (`--model gnn --graph g0|g1`) loads the cached graphs (built
  automatically if missing), trains the relational graph transformer in
  `tactigraph/model.py` with the shared loop in `tactigraph/train.py`, keeps
  the epoch with the best validation RMSE (`checkpoints/<run>/best.pt`, with
  the settings used in `settings.json` next to it), and logs every epoch to
  `results/logs/<run>.csv`.
- **GNN settings** come from a search on G1: `uv run python run.py --model
  gnn --tune` tries 20 configurations of `GNN_SEARCH_SPACE` in `run.py`
  (dropout, weight decay, learning rate and schedule, width, depth, a
  feed-forward block), the same budget B2 got. Each finished trial is saved
  at once to `results/tuning/gnn_search.csv`, so an interrupted search
  resumes where it stopped. The winner, `results/tuning/gnn_best.json`, is
  then used by every GNN run, G0 and G1 alike; until it exists, runs use
  `GNN_SETTINGS`.
- **Architecture variants** (`--arch`): `aggrmean` and `aggrmax` combine the
  relations' messages by mean or max instead of a sum; `gatv2` uses a GATv2
  attention per relation instead of the transformer convolution; `jk` pools
  every layer's embeddings (jumping knowledge). Each is one change on top of
  the tuned settings; runs are named e.g. `g1-aggrmean_seed0`.
- **B3** (`--model b3`, `--model b3-scratch`) is the Maia-2 + bidirectional
  GRU core of the 2025 contest winner (`tactigraph/maia.py`), fine-tuned from
  Maia-2's published weights or trained from scratch, through the same
  training loop as the GNN. Each position of the puzzle's line goes through
  Maia-2 exactly as Maia-2 was trained (from the side to move); the tests in
  `tests/test_maia.py` check this against the `maia2` package itself.
- **G2** (`--graph g2`) adds branches: tempting wrong moves at the solver's
  decisions and the opponent's replies to them. `--branches forcing` (the
  default: checks, then captures) or `--branches random` (the same number of
  random legal moves); runs are named `g2_seed0` and `g2-random_seed0`. G2
  graphs are about 3.5 times larger than G1's, so their caches are built and
  stored in compact parts.
- **Weight averaging** (`--ema`, with `gnn`, `b3` or `b3-scratch`): keeps an
  exponential moving average of the weights (decay 0.999, about the last
  1.3 epochs) and validates, early-stops and predicts with it, which smooths
  the epoch-to-epoch noise of the validation RMSE. The log records both
  RMSEs per epoch (`val_rmse` averaged, `val_rmse_raw` trained). Runs are
  named e.g. `g1-ema_seed0`.
- **Training-sample size** (`--train-size N`, default 100,000): trains on the
  first N puzzles of the training split's fixed shuffle, so samples are
  nested (the 30k sample is the start of the 100k one, which is the start of
  the 300k one) and the validation subsample stays the same. Graph and
  feature caches are kept per size. A non-default size is added to the run
  name, e.g. `g1-aggrmax-ema-n300k_seed0`. Searches (`--tune`) stay on the
  default sample.
- **Seed ensembles**: `--evaluate` also averages the predictions of every
  model's seeds per puzzle and scores that as one predictor
  (`results/metrics_val_ensembles.csv`). It is a separate row, never a
  replacement for the per-seed mean ± s.d.
- **Ablations** (`--ablation`): `norule` is the proposal's H1, G1 without the
  attacks, defends and x-ray edges (all node features kept, including how
  many pieces each piece attacks or defends); its graphs are cached
  separately (`uv run python run.py --graphs --graph g1 --ablation norule`).
  `nomob`, `nodeg` and `notime` hide one group of node features from the
  model (the mobility counts; the in/out-degrees under the rule relations,
  while the edges stay; the time step) by zeroing those columns after
  standardization, and use the standard graphs. Runs are named e.g.
  `g1-norule-aggrmax-ema_seed0`, `g1-nodeg-aggrmax-ema_seed0`.
- **One relation type** (`--arch homogeneous`): a single `TransformerConv`
  over all the edges instead of one per relation. Each edge carries its
  relation as a one-hot code next to its own attributes (padded to a common
  width), so the model sees the same information with under a third of the
  parameters (1.2M instead of 4.2M). Runs are named e.g. `g1-homogeneous-ema_seed0`.
- **All replies** (`--branches allreplies`, G2 only): Forcing branches, but
  when the opponent has at most 6 legal replies to a tempting wrong move,
  every reply is kept instead of 2, so a position where every move loses
  (zugzwang) is visible. Runs are named e.g. `g2-allreplies-aggrmax-ema_seed0`.
- **Pretrained knowledge from Maia-2** (`tactigraph/hybrid.py`), two ways,
  both computed once by the frozen pretrained Maia-2 (the network inside B3)
  and cached under `cache/`:
  - `--move-maia` adds to every move edge Maia-2's log-probability of that
    move among the legal moves of its position, at three skill levels (1100,
    1500 and 1900), standardized with training statistics. The model learns
    how to use the three numbers. Runs are named e.g.
    `g2-maiamoves-aggrmax-ema_seed0`. It works with `--mmap-graphs` (the
    probabilities themselves are small: about 70 MB for the 300k G2 sample).
  - `--position-input hybrid` adds a learned projection of Maia-2's
    1024-number embedding of each position to that position's pooled vector;
    `--position-input maia` uses the projection alone, without message
    passing (the control). Runs are named e.g. `g2-hybrid-aggrmax-ema_seed0`
    and `g2-maiaonly-aggrmax-ema_seed0`.
- **Explainability** (`--explain RUN ...`, `tactigraph/explain.py`): for each
  named run family (a run name without `_seed<k>`), scores every saved
  checkpoint on the validation subsample with one part of the graph removed
  at prediction time (each relation, the branches, the Maia-2 inputs) and
  writes the RMSE increase to `results/analysis/reliance_<run>.csv`; it first
  checks that removing nothing reproduces the recorded RMSE. `--explain b2`
  writes B2's per-feature SHAP values to `results/analysis/b2_shap.csv`.

### Graphs

```python
from tactigraph.graphs import check_graph, describe_graph, puzzle_to_graph

graph = puzzle_to_graph(train.iloc[0], "g1")  # a PyG HeteroData of piece copies and positions
print(describe_graph(graph))                  # every edge in words, e.g. "s0  Qe6 -defends-> Nh6"
check_graph(graph, train.iloc[0])             # raises if the graph disagrees with the board
```

Or from the command line: `uv run python run.py --describe <puzzle id>`
prints the board (from the solver's side) and every edge. The node and edge
features are documented at the top of `tactigraph/graphs.py`; every puzzle is
seen from the solver's side (mirrored when Black solves).

Model runs load graphs from a cache: `uv run python run.py --graphs --graph g1`
builds the G1 graphs of the 100k training sample and the 30k validation
subsample once (`tactigraph.graphs.load_or_build_graphs`) and saves them
under `cache/graphs/`. The folder name includes the data revision and the
versions of the split and of the builder, so a stale cache is never reused.

Caches larger than memory, such as G2 at `--train-size 300000` (about 17 GB
with the validation graphs), can be memory-mapped with `--mmap-graphs`: the
tensors stay in the cache files and the operating system reads in what each
batch needs, so training sees exactly the same values while using little
memory. `--graph-cache-dir DIR` keeps the caches in another folder; under WSL,
mapped caches belong on the Linux file system, not on a Windows drive under
`/mnt/`, where mapped reads are slow.

```
uv run python run.py --graphs --graph g2 --train-size 300000 --mmap-graphs --graph-cache-dir ~/tactigraph-cache/graphs
uv run python run.py --model gnn --graph g2 --arch aggrmax --ema --train-size 300000 \
    --mmap-graphs --graph-cache-dir ~/tactigraph-cache/graphs --seed 0
```

This works on Linux, where `DataLoader` workers are forked and share the
mapping. On macOS and Windows the workers are spawned and would receive a copy
of the whole dataset, so a mapped cache raises an error there instead (see
"Caches larger than memory" in `tactigraph/graphs.py`). Without `--mmap-graphs`
nothing changes on any system.

## Layout

All shared code lives in the `tactigraph/` package, and `run.py` drives it. A
run flows through the modules in this order:

1. **Data** (`data.py`): download the Lichess puzzles at a pinned revision,
   keep the ones with settled ratings, and assign each puzzle to the train,
   validation or test split.
2. **Graphs** (`graphs.py`): turn each puzzle into one PyG `HeteroData` graph.
   The variants differ in how much of the puzzle they include: G0 is the setup
   move only, G1 adds the solution line, G2 adds tempting wrong moves.
3. **Models**: `model.py` defines the relational graph transformer and its
   pooling, and `train.py` trains it. `hybrid.py` computes frozen Maia-2's
   move probabilities and position embeddings for the GNN's inputs, and
   `explain.py` measures what a trained GNN relies on. The baselines it is compared against are
   in `baselines.py` (B1: the training mean; B2: LightGBM on hand-crafted
   features) and `maia.py` (B3: the Maia-2 + GRU network at the core of the
   2025 contest winner, trained with the same loop). B3 is run twice:
   fine-tuned from pretrained weights as the state-of-the-art reference, and
   from scratch as a non-graph comparison on the same data (it reads the
   same line of moves, though not every piece of information G1 encodes).
4. **Evaluation** (`evaluate.py`): every model writes its predictions to a CSV
   under `results/preds/`, and the metrics are computed from those files alone.

```
tactigraph/
├── pyproject.toml     # uv project with pinned versions
├── uv.lock            # committed lockfile
├── tactigraph/
│   ├── data.py         # download, splits, rating-deviation filter, samples
│   ├── graphs.py       # puzzle -> HeteroData (G0/G1/G2)
│   ├── model.py        # GNN layers + pooling
│   ├── train.py        # training loop (any model + DataLoader)
│   ├── baselines.py    # B1 (training mean), B2 (features + LightGBM)
│   ├── maia.py         # B3 (Maia-2 + GRU, fine-tuned and from scratch)
│   ├── hybrid.py       # frozen Maia-2 inputs for the GNN (move probabilities, embeddings)
│   ├── explain.py      # what a trained GNN relies on; SHAP for B2
│   └── evaluate.py     # metrics from prediction CSVs only
├── tests/             # pytest checks: `uv run pytest`
├── run.py             # entry point: data preparation and every experiment
├── results/           # metric CSVs, prediction CSVs, figures
├── scratch/           # personal scratch space, never committed
└── PROGRESS.md        # progress log
```

`scratch/` is a personal scratch space for notebooks, scripts and drafts:
everything in it is gitignored, so experiment there freely. Anything worth
sharing goes into the package as code or into `results/` as a figure or table.

`.venv/`, `data/`, `cache/` and `checkpoints/` are gitignored too. Large files
go in the shared bucket or Drive folder; GitHub rejects files over 100 MB.

## Day-one agreements

1. **One graph interface.** `graphs.py` exposes
   `puzzle_to_graph(row, variant) -> HeteroData`. Until it is implemented,
   `make_dummy_graph()` returns a random graph with the same node types, edge
   types and feature sizes, so the model can be built without waiting. The
   schema is documented at the top of `graphs.py`; read sizes from its
   constants (`NODE_DIM`, `EDGE_DIMS`, `EDGE_TYPES`) rather than hard-coding
   them.
2. **One prediction format.** Every model, baselines included, writes a CSV
   with columns `puzzle_id, y_pred`, one file per run, named by run (e.g.
   `results/preds/g1_seed0.csv`). `evaluate.py` reads only these files, so all
   methods are scored identically.
3. **One training loop.** The loop in `train.py` takes any `nn.Module` plus a
   DataLoader, so the Maia-2 baseline trains with the same optimizer, early
   stopping and seeds as the GNN.

## Code rules

This repository is the project's code deliverable: readers should be able to
understand the code from its documentation and rerun every result from this
README. So:

- Every module starts with a docstring saying what it does, and every class
  and function has a docstring (arguments, return value, and anything
  non-obvious).
- Modules in `tactigraph/` only define functions, classes and constants.
  Anything that runs (downloads, training, evaluation) is started from
  `run.py`, and each step is listed under
  [Reproducing the results](#reproducing-the-results).
- Use `device = "cuda" if torch.cuda.is_available() else "cpu"`, and load
  checkpoints with `torch.load(path, map_location="cpu")`.
- Scratch work imports the shared code
  (`from tactigraph.graphs import puzzle_to_graph`) instead of keeping private
  copies.

Run the tests with `uv run pytest` before committing changes to the package.

Workflow: pull often and commit small. When something lands that the rest of
the team should know about, add an entry to [PROGRESS.md](PROGRESS.md).

## License

MIT; see [LICENSE](LICENSE).
