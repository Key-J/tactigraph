# TactiGraph

**Predicting chess puzzle difficulty with graph-of-graphs neural networks.**

A new chess puzzle has no reliable difficulty rating until many people have
tried it. TactiGraph predicts a Lichess puzzle's Glicko-2 rating from the
position and its known solution alone (no attempt data), with heterogeneous
graph neural networks in PyTorch Geometric. Each puzzle becomes one PyG
`HeteroData` graph that holds every position of the puzzle, a "graph of
graphs": piece nodes are linked inside a position by `attacks`, `defends` and
`x-ray` edges, and across positions by `identity` edges (copies of the same
piece) and `move` edges (the move that changed it). Three inputs grow the
graph step by step: G0 is the setup move only, G1 adds the solution line, and
G2 adds branches with tempting wrong moves at the solver's decisions and the
opponent's replies to them. A relational graph transformer with gated pooling
regresses the rating. Our best model on validation fuses the graph with
knowledge from Maia-2, a pretrained model of human chess moves: Maia-2's
probability of every move becomes a feature of that move's edge.

Team: Yikun (Jackie) Wang, Yuchen Wang, Xinyu Li (Stanford CS224W, Autumn
2026). Blog post: *TactiGraph: What Makes a Chess Puzzle Hard?* (Medium; the
link will be added here once it is published).

**Contents:** [Results](#results) ·
[Quick start](#quick-start-no-gpu-a-few-minutes) · [Setup](#setup) ·
[Reproducing the results](#reproducing-the-results) ·
[Released artifacts](#released-artifacts) · [Code map](#code-map) ·
[Design and tests](#design-and-tests) · [Data and credits](#data-and-credits)

## Results

Validation RMSE in rating points (lower is better), mean ± s.d. over three
seeds, on a fixed subsample of 30,000 validation puzzles. The same subsample
was also used for early stopping and tuning, so these numbers are somewhat
optimistic; the held-out test sets below are the unbiased estimate. For
scale, the validation ratings have a standard deviation of about 395.

**At 100k training puzzles** (every model trains on the same sample):

| Model | What it sees | RMSE | Spearman ρ |
|---|---|---|---|
| B1: training mean | nothing | 394.3 (one deterministic run) | – |
| B2: LightGBM | hand-crafted features + sums and maxima of G1's node features | 281.2 ± 0.1 | 0.69 |
| G0: GNN | setup move only | 358.0 ± 0.6 | 0.41 |
| G1: GNN | + solution line | 246.2 ± 0.3 | 0.78 |
| G2 Random: GNN | + random wrong moves as branches | 247.9 ± 0.5 | 0.78 |
| G2 Forcing: GNN | + tempting wrong moves (checks, then captures) as branches | 232.5 ± 0.8 | 0.81 |
| B3 from scratch | the solution line, Maia-2 + GRU network, no pretraining | 314.3 ± 0.2 | 0.60 |
| B3 fine-tuned | the same network from pretrained Maia-2 weights | 227.4 ± 0.1 | 0.83 |
| G1 + move probabilities | G1 + frozen Maia-2's probability of each move | 222.4 ± 0.3 | 0.83 |
| G2 + move probabilities | G2 Forcing + frozen Maia-2's probability of each move | **210.9 ± 0.3** | **0.85** |

B3 is a strong pretrained reference: our implementation of the core of the
2025 Lichess puzzle-rating contest winner (Björkqvist, FedCSIS 2025), a
Maia-2 backbone read by a bidirectional GRU, without his engine features,
hand-crafted features and ensemble. Fine-tuned, it starts from a model trained
on a very large corpus of human games, so it is not a like-for-like comparison
with the GNNs; trained from scratch, it is the non-graph control on the same
data. All GNN rows use the settings of one search on G1 (20 configurations,
the same budget B2 got), with the relations' messages combined by a maximum
and an exponential moving average of the weights.

**More training data** (30k / 100k / 300k training puzzles, nested samples):

| Model | 30k | 100k | 300k |
|---|---|---|---|
| B2 | 287.3 ± 0.3 | 281.2 ± 0.1 | 276.3 ± 0.3 |
| G1 | 267.4 ± 0.7 | 246.2 ± 0.3 | 228.8 (1 seed) |
| G2 Forcing | 257.1 ± 1.1 | 232.5 ± 0.8 | 213.0 (1 seed) |
| B3 fine-tuned | 255.6 ± 1.1 | 227.4 ± 0.1 | 214.3 ± 0.3 |
| G2 + move probabilities | 230.1 ± 0.2 | 210.9 ± 0.3 | **195.4 ± 0.9** |

The headline validation number is **G2 + move probabilities at 300k training
puzzles: RMSE 195.4 ± 0.9** (MAE 148.5, Spearman 0.87).

Other results on validation (all in `results/metrics_val_summary.csv`):
removing the rule edges from G1 (H1) costs 3.8 points (250.1 ± 0.3), while
hiding the per-piece mobility counts costs 10.4 (256.7 ± 0.4); swapping the
per-relation transformer for GATv2 or adding a jumping-knowledge readout does
not help. Errors by rating band, theme and solution length are in
`results/analysis/`, and what the trained GNNs rely on in
`results/analysis/reliance_*.csv`.

### Held-out test sets

The two test sets (older puzzles split like training, 300,811 puzzles; puzzles
added to Lichess since September 2025, 509,595 puzzles, rated about 100 points
lower on average) were scored once, at the end (git tag `test-step`), with
every analysis declared in advance in `PROGRESS.md` on 2026-12-04 (git tag
`prereg`). RMSE, mean ± s.d. over seeds:

| Model | Validation | In-distribution test | New-puzzle test |
|---|---|---|---|
| B1: training mean | 394.3 (1 run) | 394.5 (1 run) | 448.3 (1 run) |
| B2: LightGBM | 281.2 ± 0.1 | 282.8 ± 0.1 | 294.1 ± 0.2 |
| G0 | 358.0 ± 0.6 | 359.0 ± 0.5 | 390.2 ± 2.2 |
| G1 | 246.2 ± 0.3 | 247.6 ± 0.3 | 252.6 ± 0.9 |
| G2 Forcing | 232.5 ± 0.8 | 232.2 ± 1.0 | 233.8 ± 0.5 |
| B3 fine-tuned | 227.4 ± 0.1 | 227.5 ± 0.3 | 228.4 ± 0.5 |
| G1 + move probabilities | 222.4 ± 0.3 | 223.1 ± 0.2 | 229.4 ± 0.2 |
| G2 + move probabilities | 210.9 ± 0.3 | 211.0 ± 0.3 | 213.3 ± 0.6 |
| B2 (300k) | 276.3 ± 0.3 | 277.6 ± 0.2 | 287.4 ± 0.3 |
| G1 (300k) | 228.8 (1 run) | 230.2 (1 run) | 231.7 (1 run) |
| G2 Forcing (300k) | 213.0 (1 run) | 212.4 (1 run) | 212.0 (1 run) |
| B3 fine-tuned (300k) | 214.3 ± 0.3 | 213.4 ± 0.6 | 212.5 ± 0.5 |
| G2 + move probabilities (300k) | 195.4 ± 0.9 | 195.5 ± 0.6 | 194.6 ± 0.9 |

The in-distribution test set reproduces validation within 2 points and keeps
its ranking. On the new puzzles, the ranking within each training size holds
with one exception: G1 + move probabilities (229.4) falls just behind
fine-tuned B3 (228.4), every seed of B3 ahead. (Across sizes, G2 + move
probabilities at 100k, 213.3, also falls just behind G2 Forcing and B3 at
300k, 212.0 and 212.5.) Measured as new-puzzle test RMSE minus in-distribution
test RMSE, the trained GNNs from G1 on and B3 lose at most 6.3 points on the
new puzzles, B2 about 11 (10 at 300k), G0 31 and the training mean 54 (its
prediction is about 100 points too high on new puzzles). The pre-registered
analyses (seed ensembles, averages of G2 and B3, gaps within strata of
solution length and mate-or-not, the shift of the average prediction) are in
`results/metrics_test_*.csv` and `results/analysis/test_*.csv`.

## Quick start (no GPU, a few minutes)

After installing uv ([Setup](#setup), step 1):

```bash
uv sync                          # Python 3.13 and every pinned dependency
uv run pytest                    # the test suite; tests that need the data or Maia-2's weights skip
uv run python run.py --demo      # CPU smoke test: trains a small G1 on 1,000 bundled puzzles and compares it with B1
```

The demo needs no download and no GPU; its training takes under a minute. Importing torch and PyG
can take a while on a slow disk, so the first command of every `uv run` may
pause.

**Platforms.** The demo and the data-free tests run on Linux, macOS and
Windows (WSL2). The full pipeline needs Linux or WSL2, because the graph
caches are built with `fork`, and an NVIDIA GPU for training.

## Setup

The project uses [uv](https://docs.astral.sh/uv/), which installs Python and
every pinned dependency.

1. Install uv (once):

   ```bash
   # macOS / Linux / WSL2
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   ```powershell
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. From the repository root:

   ```bash
   uv sync
   ```

   This installs Python 3.13, creates `.venv/`, installs the exact versions
   in `uv.lock`, and installs `tactigraph/` as an editable package. Run
   things with `uv run ...`, or activate `.venv`.

3. Check that the package imports:

   ```bash
   uv run python -c "from tactigraph.graphs import make_dummy_graph; print(make_dummy_graph(seed=0))"
   ```

4. With an NVIDIA GPU, check that torch sees it:

   ```bash
   uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
   ```

   The printed list should include your GPU's architecture.

**torch builds.** On Linux and Windows, uv installs the CUDA 12.8 build of
torch 2.11.0, which also runs on the CPU when there is no NVIDIA GPU; on
macOS (Apple Silicon) it installs the standard build. Intel Macs cannot
install current torch. On macOS, LightGBM needs `brew install libomp`. PyG's
support for Apple's MPS backend is incomplete, so on a Mac run the demo and
tests on the CPU. The `maia2` package declares an older torch;
`pyproject.toml` overrides that pin (`[tool.uv] override-dependencies`), and
the tests check that its outputs are unchanged.

**Requirements for the full pipeline:** Linux or WSL2, an NVIDIA GPU, about
16 GB of RAM, and about 15 GB of free disk to start (the G2 caches, the
300k runs and the test step need more; see below).

### Data

```bash
uv run python run.py --data
```

The first run downloads the Lichess puzzle database from Hugging Face
(`Lichess/chess-puzzles`, about 1.4 GB, into the gitignored `data/` folder) at
two pinned commits: `bde6256fd0fb` (7 September 2026) supplies every puzzle
and its rating, and `c9eca7483e39` (4 September 2025) tells which puzzles are
new since then. It then assigns every puzzle to a split, caches the result,
and writes `results/data_split_sizes.csv`, the rating histograms and
`results/data_label_noise.csv` (how noisy the ratings themselves are). That
takes a few minutes; later runs reuse the files.

The splits come from a hash of each puzzle's game ID, not from a random seed,
so everyone gets the same ones. Older puzzles are split 80/10/10 into
`train`, `val` and `test_indist`; puzzles new since September 2025 form
`test_new`, the primary test set. Copies of the same puzzle, including
color-mirrored ones, always share a split, and older puzzles that copy a new
one are excluded. We keep puzzles whose rating deviation is at most 80
(settled ratings): 2,403,229 train, 300,955 validation, 300,811 in-distribution
test and 509,595 new-puzzle test puzzles. Every model trains on the same
nested samples of the training split and is tuned on the same 30k validation
subsample:

```python
from tactigraph.data import TRAIN_SAMPLE, VAL_SAMPLE, load_puzzles, select_puzzles

puzzles = load_puzzles()                                  # all 6.1M puzzles, with a `split` column
train = select_puzzles(puzzles, "train", n=TRAIN_SAMPLE)  # the 100k training sample, filtered and shuffled
val = select_puzzles(puzzles, "val", n=VAL_SAMPLE)        # the 30k validation subsample
```

The top of `tactigraph/data.py` explains the splits in detail.

### Maia-2 weights

Fine-tuning B3 (`--model b3`) and computing Maia-2's move probabilities
(`--move-maia`) or position embeddings (`--position-input`) need Maia-2's
pretrained "rapid" weights (280 MB). So do the test step (`--predict-test`),
which computes the move probabilities of the test puzzles for the
move-probability runs; `experiments/b2_maia_moves.py` (unless the G1
move probabilities are already cached; its `--dry-run` always computes
them); and explaining a move-probability run (`--explain
g2-maiamoves-aggrmax-ema`) if the G2 or G1 move probabilities of the
validation subsample are not cached yet. B3 from scratch, B1, B2 and every
other GNN run do not, and neither does predicting with a saved B3
checkpoint, which holds the whole fine-tuned network. On first use, the
`maia2` package downloads them from Google Drive into `cache/maia2/` and
checks their SHA-256. If that download fails (on an offline machine, for
example), download `rapid_model.pt` by hand from
<https://drive.google.com/uc?id=1gbC1-c7c0EQOPPAVpGWubezeEW8grVwc> (the link
in `maia2`'s source) and place it at `cache/maia2/rapid_model.pt`; `maia2`
verifies the checksum of an existing file before using it. The tests that need the weights
skip until the file is there.

### Running on a cluster

- If compute nodes have no internet access, download the data on a login
  node and set `HF_HUB_OFFLINE=1` in every job, so the data step reads the
  downloaded files instead of contacting Hugging Face:

  ```bash
  uv run python -c "from tactigraph.data import download_snapshot, LABEL_REVISION, OLD_REVISION; [download_snapshot(r) for r in (LABEL_REVISION, OLD_REVISION)]"
  ```

  Download Maia-2's weights there too if you need them (above).
- Build the split table and the graph caches once, in a CPU job
  (`run.py --data`, then `run.py --graphs --graph g1`, and so on), and start
  the GPU jobs after it finishes, so that no two jobs build the same cache at
  once.
- Run all seeds of one model one after another in a single GPU job, so that
  they share a machine. `timeout -s KILL` ends a run that hangs.
- Keep the repository and uv's caches (`UV_CACHE_DIR`,
  `UV_PYTHON_INSTALL_DIR`) on a file system with enough space.

## Reproducing the results

Every number and figure comes from a command in the table below, all of them
`run.py` commands except the two scripts of step 14; `uv run python run.py
--help` lists every option. Each model run trains on the training sample
(100k unless `--train-size` says otherwise), keeps the epoch with the best
validation RMSE, and writes:

- `results/preds/<run>.csv`: its predictions for the 30k validation subsample
  (`puzzle_id, y_pred`);
- `results/logs/<run>.csv`: the validation RMSE of every epoch;
- `checkpoints/<run>/best.pt` and `settings.json`: the weights and settings.

Run names encode the options, e.g. `g2-maiamoves-aggrmax-ema-n300k_seed1` is
G2 + move probabilities, max over relations, weight averaging, 300k training
puzzles, seed 1. Prefix every command below with `uv run python run.py`
(step 14 gives its commands in full).
Times are for one run unless stated otherwise.

| Step | Command | Writes | Time |
|---|---|---|---|
| 1. Data and splits | `--data` | `results/data_split_sizes.csv`, `results/data_rating_histograms.png` (and `.pdf`), `results/data_label_noise.csv` (how noisy the ratings are: the RMS rating deviation, the RMS rating change between the two snapshots, and the rating difference within pairs of identical puzzles with the noise per rating it implies, about 94 points) | a few minutes |
| 2. Pilot and graph caches | `--pilot`; `--graphs --graph g1` (likewise `g0`; `--graph g2 --branches forcing`, likewise `random`) | `results/pilot_graphs.csv`; caches in `cache/graphs/` | pilot about 1 min; caches about 3.5 min (G1), 2.5 min (G0), 10 min per G2 policy. Model runs build a missing cache themselves |
| 3. B1 and B2 | `--model b1`; `--model b2 --tune` (20 LightGBM configurations), then `--model b2 --seed 0` (likewise 1, 2) | `results/preds/b1_seed0.csv`, `b2_seed*.csv`; `results/tuning/b2_search.csv`, `b2_best.json` | B1 seconds; B2 features about 1.5 min the first time, search about 2 min, each seed under 1 min |
| 4. GNN settings | `--model gnn --tune` (20 configurations on G1; resumable) | `results/tuning/gnn_search.csv`, `gnn_best.json` (used by every GNN run) | about 5 GPU-hours in all |
| 5. GNNs at 100k | `--model gnn --graph g1 --arch aggrmax --ema --seed 0` (likewise seeds 1, 2; `--graph g0`; `--graph g2` for Forcing branches, `--graph g2 --branches random`) | `results/preds/g1-aggrmax-ema_seed0.csv`, … | G0, G1 12–20 min; G2 80–100 min |
| 6. B3 | `--model b3 --tune` and `--model b3-scratch --tune` (3 learning rates each); then `--model b3 --ema --seed 0` (likewise 1, 2, and `--model b3-scratch`) | `results/tuning/b3_best.json`, `b3-scratch_best.json`; `results/preds/b3-ema_seed0.csv`, … | about 1.5 h per search; about 25 min per run |
| 7. Maia-2 move probabilities | `--model gnn --graph g2 --arch aggrmax --ema --move-maia --seed 0` (likewise 1, 2; `--graph g1`) | `results/preds/g2-maiamoves-aggrmax-ema_seed0.csv`, …; probabilities cached in `cache/` | computing the probabilities once: about 2 min (G1), 8 min (G2) for the training sample; then G1 20–40 min, G2 1.5–3 h per run |
| 8. Learning curve | add `--train-size 30000` or `--train-size 300000` to the training commands (not `--tune`) of the models in the learning-curve table: B2 (step 3), G1 and G2 Forcing (step 5), fine-tuned B3 (step 6), G2 + move probabilities (step 7); at 300k, G2 and G2 + move probabilities also take `--mmap-graphs --graph-cache-dir DIR` | `results/preds/<run>-n30k_seed0.csv`, `…-n300k_seed0.csv` | at 300k: B3 about 1 h, G1 about 2.5 h, G2 about 6 h, G2 + move probabilities about 7 h |
| 9. Ablations and variants (G1 unless noted) | `--model gnn --graph g1 --arch aggrmax --ema --ablation norule` (H1; likewise `nomob`, `nodeg`, `notime`); `--arch homogeneous --ema`; `--model gnn --graph g1` and `--model gnn --graph g1 --arch aggrmax` (seeds 0–2: sum and max over relations, no averaging; step 12 reads `g1-aggrmax`); `--arch gatv2`, `--arch jk` (sum, no averaging; compare with plain `g1`); `--graph g2 --branches allreplies --arch aggrmax --ema`; `--position-input hybrid` (G1, G2) or `maia` (G2) with `--arch aggrmax --ema` | `results/preds/g1-norule-aggrmax-ema_seed0.csv`, … | G1 runs 11–40 min, G2 runs 1.5–3 h |
| 10. Metrics and error analysis | `--evaluate`, then `--analyze` | `results/metrics_val.csv`, `metrics_val_summary.csv`, `metrics_val_ensembles.csv`, `metrics_val_bands.csv`; `results/analysis/` (errors by band, solution length, solver color and theme; figures) | about a minute |
| 11. Graph-construction figures | `--figures` | `results/figures/graph_positions.pdf`, `graph_rule_edges.pdf`, `graph_over_time.pdf` (and PNGs) | seconds |
| 12. Explainability | `--explain g2-aggrmax-ema g2-random-aggrmax-ema g1-aggrmax b2`, then `--explain g2-maiamoves-aggrmax-ema` | `results/analysis/reliance_<run>.csv`, `results/analysis/b2_shap.csv` | about 30 min, then 15 min |
| 13. Held-out test sets (once, at the end) | `--predict-test --check-on-val --mmap-graphs --graph-cache-dir DIR` (a dry run on the validation subsample), then `--predict-test --mmap-graphs --graph-cache-dir DIR`, then `--evaluate-test`; to re-score released predictions after the official scoring, `--evaluate-test --out-dir DIR` | `results/analysis/test_step_check.csv` and `test_step_check.json`; `results/preds_test/<split>/<run>.csv` and `manifest.json`; `results/metrics_test.csv`, `metrics_test_summary.csv`, `metrics_test_bands.csv`, `metrics_test_ensembles.csv`; in `results/analysis/`: `test_averages.csv` and `val_averages.csv`, `test_indist_by_themes.csv`, `test_new_by_themes.csv`, `test_*_by_solution_plies.csv`, `test_shift.csv`, `test_pairs.csv`, `test_pairs_by_stratum.csv`, `test_pairs_adjusted.csv` (the analyses pre-registered in `PROGRESS.md`, 2026-12-04) | the G2 cache of the new puzzles needs about 27 GB of free disk |
| 14. Diagnostics in `experiments/` (B2 + Maia-2 move probabilities; bias on training puzzles) | `uv run python experiments/b2_maia_moves.py`; `uv run python experiments/bias_check.py` (see `experiments/README.md`) | `results/experiments/*.csv` | on a GPU: `b2_maia_moves.py` a few minutes, `bias_check.py` about 10 minutes once the G1 and G2 graph caches exist |
| 15. Blog figures | `--blog-figures` (after steps 10, 13 and 14, whose tables the charts read) | `results/figures/blog/*.png` and the GIFs `06_build.gif` and `24_message_passing.gif`, 1,400 px wide | a few minutes on a CPU |

**Notes on the steps.**

- **Seeds and summaries.** `--evaluate` scores every file in `results/preds/`
  with `tactigraph/evaluate.py` (RMSE, MAE, Spearman's ρ, bias, RMSE per
  400-point rating band) and summarizes runs that differ only in their seed as
  mean ± s.d. It also scores each model's seed ensemble (its seeds'
  predictions averaged per puzzle) as a separate row, never in place of the
  per-seed mean. It updates the tables in `results/` in place: runs whose
  prediction files are present are rescored, and the recorded results of
  the others are kept.
- **Architecture options** (`--arch`): `aggrmax` / `aggrmean` combine the
  relations' messages by maximum / mean instead of a sum; `gatv2` uses a
  GATv2 attention per relation; `jk` pools every layer's embeddings (jumping
  knowledge); `homogeneous` uses one `TransformerConv` over all edges, with
  the relation type as an edge feature. `--ema` validates, early-stops and
  predicts with an exponential moving average of the weights (decay 0.999).
- **Ablations** (`--ablation`): `norule` (H1) builds G1 without the
  `attacks`, `defends` and `x-ray` edges, keeping every node feature, in its
  own cache; `nomob`, `nodeg` and `notime` hide the mobility counts, the rule
  in/out-degrees or the time step from the model, on the standard graphs.
- **Branch policies** (`--branches`, G2 only): `forcing` (default: up to 3
  alternatives, checks first, then captures by captured value), `random` (the
  same number of random legal moves), `allreplies` (Forcing, but every
  opponent reply when there are at most 6).
- **Maia-2 inputs** (`tactigraph/hybrid.py`), computed once by the frozen
  pretrained Maia-2 and cached: `--move-maia` adds Maia-2's log-probability
  of each move at skill levels 1100, 1500 and 1900 to its `move` edge;
  `--position-input hybrid` adds a projection of Maia-2's embedding of each
  position to the pooled position vector, and `--position-input maia` uses
  the projection alone (no message passing; the control).
- **Explorations** (`--exp`, with `--move-maia`): four one-change variants of
  G2 + move probabilities at 30k (`policy`, `summary`, `elo2300`, `lr3e-4`;
  `EXPERIMENTS` in `run.py`; unrelated to the `experiments/` folder of step
  14), run after the test step on validation only, e.g.
  `uv run python run.py --model gnn --graph g2 --arch aggrmax --ema --move-maia --train-size 30000 --exp policy --seed 0`
  (run name `g2-maiamoves-xpolicy-aggrmax-ema-n30k_seed0`).
  They are not part of the reported results; PROGRESS.md (2026-12-05)
  records them.
- **Training-set size** (`--train-size N`): the first N puzzles of a fixed
  shuffle of the training split, so the 30k sample lies inside the 100k one,
  which lies inside the 300k one; searches stay on the 100k sample.
- **Caches larger than memory.** `--mmap-graphs` memory-maps the graph caches
  (the G2 caches at 300k take about 17.6 GB with the validation graphs), so
  training reads the same values while using little memory, and
  `--graph-cache-dir DIR` puts them in another folder (under WSL2, choose a
  folder on the Linux file system, not under `/mnt/`). It needs forked
  `DataLoader` workers, so it works on Linux and WSL2 only.
- **Processes** (`--workers N`): how many processes the CPU-bound steps use
  (building the split table, the graph caches and B2's features, and
  encoding the boards for Maia-2's tables), and how many threads LightGBM
  uses; the default is half the CPU cores. The data loaders that feed the
  GPU always use four workers.
- **Looking at one graph.** `--describe <puzzle id>` prints the board (from
  the solver's side) and every edge in words, for checking a graph by eye.
- **The test step** predicts both test sets with the 33 runs of
  `TEST_MODELS` in `run.py` (B1; B2, G0, G1, G2, fine-tuned B3, G1 + move
  probabilities and G2 + move probabilities at 100k, three seeds each; at
  300k, three seeds each of B2, B3 and G2 + move probabilities and one seed
  each of G1 and G2), from their checkpoints and with the code that made their
  validation predictions; B2 is retrained and must reproduce its saved
  validation predictions first. `--check-on-val` first runs the whole step on
  the validation subsample, rebuilding every input from scratch, and stops
  unless every run reproduces its saved predictions; the real run refuses
  unless that check passed on the same committed code. Each test set's graph
  caches are deleted after use (`--keep-test-caches` keeps them), and
  `--evaluate-test` refuses to score a second time into `results/`.

## Released artifacts

Prediction files, logs and checkpoints are not committed (they are large and
`.gitignore` excludes them); the metric tables and figures in `results/` are.
The GitHub Release
[`submission`](https://github.com/Key-J/tactigraph/releases/tag/submission)
holds them as four archives, which unzip into place from the repository root:

- `test_predictions.zip`: `results/preds_test/` (the 33 test runs on both test
  sets, and `manifest.json` with the code commit and checkpoint fingerprints);
- `validation_predictions.zip`: `results/preds/` (89 of the 95 validation
  runs; for the six weight-averaged runs of H1 and B3 from scratch,
  `g1-norule-aggrmax-ema` and `b3-scratch-ema` seeds 0–2, their prediction
  files were not kept with the other runs' predictions, so they are not in
  the release; their rows in the committed tables stand as recorded);
- `test_checkpoints.zip`: `checkpoints/` for the 26 trained runs of the test
  step, so `--predict-test` can be rerun without training (the B3
  checkpoints hold the whole fine-tuned network, but the move-probability
  runs still need Maia-2's pretrained weights; see
  [Maia-2 weights](#maia-2-weights));
- `training_logs.zip`: `results/logs/`, one row per epoch;

plus `SHA256SUMS`. The downloads are public and need no GitHub account. From
the repository root:

```bash
release=https://github.com/Key-J/tactigraph/releases/download/submission
for name in SHA256SUMS test_predictions.zip validation_predictions.zip test_checkpoints.zip training_logs.zip; do
  curl -fLO "$release/$name"
done
sha256sum -c SHA256SUMS
```

You can also download them from the release page in a browser, or with the
GitHub CLI, which needs a GitHub login (then check them with
`sha256sum -c SHA256SUMS` as above):

```bash
gh release download submission --repo Key-J/tactigraph
```

**Re-score without a GPU:**

1. `uv run python run.py --data` (the true ratings and splits).
2. `unzip test_predictions.zip` and `unzip validation_predictions.zip` in the
   repository root.
3. `uv run python run.py --evaluate-test --out-dir rescore` writes the test
   tables under `rescore/` (allowed because the committed
   `results/metrics_test.csv` shows the official scoring is done);
   `uv run python run.py --evaluate` and `--analyze` rewrite the validation
   tables in `results/`.
4. Compare: `cmp rescore/metrics_test.csv results/metrics_test.csv` (and the
   other `rescore/` tables against `results/`), and
   `git diff --stat -- 'results/*.csv'` for validation (no output means
   every table is reproduced). Rerunning `--data` and `--analyze` also
   redraws the committed PDF figures (`results/data_rating_histograms.pdf`,
   `results/analysis/report_*.pdf`), which then differ only in their
   embedded creation date, so `git status` lists them as modified.

## Code map

All shared code is in the `tactigraph/` package; library modules only define
functions, classes and constants, and `run.py` runs them.

| File | What it does |
|---|---|
| `tactigraph/data.py` | Downloads the puzzles at the pinned revisions, finds new and duplicate puzzles, assigns splits, filters by rating deviation and draws nested samples (`load_puzzles`, `select_puzzles`). |
| `tactigraph/graphs.py` | **Puzzle → PyG `HeteroData`** (`puzzle_to_graph`): solver-view piece nodes, rule and temporal edges, G0/G1/G2 and the branch policies; the graph schema at the top; checks (`check_graph`, `describe_graph`), caching (`PuzzleGraphs`, an `InMemoryDataset`; memory-mapped parts) and the pilot. |
| `tactigraph/model.py` | **The GNN** (`TactiGraphGNN`): `RelationalTransformerLayer` = a `HeteroConv` of one `TransformerConv` per relation (edge features in attention and messages, shared root weight, LayerNorm), with the GATv2, jumping-knowledge and one-relation variants; **`GatedSumPool`** pools pieces into positions and positions into main-line and branch vectors; feature standardization and parameter counts. |
| `tactigraph/train.py` | The training loop shared by every neural model (AdamW, MSE on standardized ratings, early stopping, optional cosine schedule and weight averaging), prediction, seeding, and the configuration sampler of the searches. |
| `tactigraph/baselines.py` | B1 (training mean) and B2 (hand-crafted and graph-summary features, LightGBM, its search). |
| `tactigraph/maia.py` | B3: the Maia-2 backbone + bidirectional GRU, fine-tuned or from scratch, with Maia-2's own input encoding. |
| `tactigraph/hybrid.py` | Frozen Maia-2 inputs for the GNN: **`WithMoveProbabilities`** puts Maia-2's move log-probabilities on the `move` edges; `WithPositionEmbeddings` puts Maia-2's position embeddings on the position nodes. |
| `tactigraph/explain.py` | Reliance of a trained GNN on each relation, the branches and the Maia-2 inputs (removed at prediction time); SHAP values for B2. |
| `tactigraph/evaluate.py` | The prediction CSV format and every metric, computed from prediction files only: RMSE, MAE, Spearman, bias, rating bands, seed summaries and ensembles, breakdowns and result figures. |
| `tactigraph/heldout.py` | Helpers for the test step: checkpoint fingerprints, the reproduction check, test-cache cleanup, and the distribution-shift and model-pair tables. |
| `tactigraph/figures.py` | The graph-construction figures, drawn from the builder's output for the example puzzle. |
| `tactigraph/blog_figures.py` | The blog's result charts (`run.py --blog-figures`), drawn from the result tables in `results/`, so no number is typed in by hand. |
| `tactigraph/blog_diagrams.py` | The blog's diagrams (`run.py --blog-figures`), drawn from the code they show: the example puzzle, the pipeline, the graph, the model, two printouts of real code output, and the GIFs of the graph being built and of how far messages travel through the layers. |
| `tactigraph/demo.py` | The CPU smoke test behind `run.py --demo`: B1 and a small G1 model on the 1,300 puzzles in `demo/puzzles.csv`, with the project's own graph builder, training loop and metrics. |
| `run.py` | The command line: data, graph caches, every model run, searches, evaluation, analysis, explainability, figures and the test step. |
| `experiments/` | Two diagnostic scripts behind statements in the blog post, run on their own with `uv run python experiments/<script>.py` (see `experiments/README.md`). |
| `tests/` | The test suite (see [Design and tests](#design-and-tests)). |
| `demo/` | The 1,300 bundled puzzles of `run.py --demo` (`demo/puzzles.csv`), and a README on what they are and how they were drawn. |
| `results/` | The committed outputs of the steps above: data summaries, metric tables, analyses, search records, figures and the test step's `manifest.json`. Predictions and training logs are in the release (see [Released artifacts](#released-artifacts)). |
| `scratch/` | Personal scratch space; its contents are ignored by git. |

## Design and tests

Three interfaces keep the parts independent and every method comparable:

1. **One graph interface.** `graphs.py` exposes
   `puzzle_to_graph(row, variant) -> HeteroData`, and
   `make_dummy_graph(variant, seed)` returns a random graph with the same node
   types, edge types and feature sizes, so a model can be built and tested
   without data. The schema (node type `piece` with `NODE_DIM` features, ten
   piece-to-piece relations in `EDGE_TYPES` with `EDGE_DIMS` edge features, and
   `position` nodes for the second pooling step) is documented at the top of
   `graphs.py`; code reads sizes from these constants.
2. **One prediction format.** Every model, baselines included, writes a CSV
   with columns `puzzle_id, y_pred`, one file per run, and `evaluate.py` reads
   only these files, so every method is scored by the same code.
3. **One training loop.** `train.train_model` takes any `nn.Module` and data
   loaders, so the GNNs and B3 train with the same optimizer, loss, early
   stopping and seeds.

**Tests** (`uv run pytest`):

| File | What it checks |
|---|---|
| `tests/test_graphs.py` | The graph builder: every edge of every position of the example puzzle (the smothered mate drawn in the figures) derived by hand; castling, en passant and promotion; mirror invariance; G0 as the start of G1; G2 branch policies; on real puzzles, `check_graph` and an independent re-implementation of the rule edges from board geometry. |
| `tests/test_model.py` | The GNN, pooling and training loop on random graphs (CPU, seconds). |
| `tests/test_baselines.py` | B1 and B2's hand-crafted features against values worked out by hand. |
| `tests/test_maia.py` | B3's inputs equal the `maia2` package's own preprocessing; reference move probabilities; batching does not change predictions. |
| `tests/test_hybrid.py` | Maia-2 embeddings and move probabilities line up with the graph's positions and move edges. |
| `tests/test_evaluate.py` | Metrics, rating bands and the prediction CSV format. |
| `tests/test_explain.py` | Removing relations at prediction time and the SHAP values. |
| `tests/test_explore.py` | The `--exp` explorations: Maia-2's policy statistics and the puzzle-level summary features against hand counts; the summary head starts at exactly zero, gets gradients, and runs in training mode on a batch of one graph; run names, and the refusal without `--move-maia`; the policy table gets its own move-table cache, and a cached table of the wrong width is refused; building the move table keeps no autograd graph (CPU, no data download). |
| `tests/test_figures.py` | The figures draw from the real graph. |
| `tests/test_blog_figures.py` | The blog's charts draw from the committed result tables without importing torch, and its diagrams draw on the CPU, every PNG 1,400 px wide; the piece copies that the message-passing GIF marks as reached within k layers follow the graph's edges and match the counts quoted in the blog. No data download. |
| `tests/test_demo.py` | The demo sample: drawn correctly from a synthetic puzzle table, and the shipped `demo/puzzles.csv` has the expected size and no repeats; one epoch of the demo end to end in a fresh process (CPU, no data download). |
| `tests/test_heldout.py` | The test step: the right runs, the same code path as validation, only test caches deleted, no second scoring; end to end on a few validation puzzles. |
| `tests/test_heldout_analyses.py` | The analyses pre-registered for the test sets (the lists of runs, averages of two runs, offset-adjusted RMSE, pair gaps within strata), checked by hand; rehearsals of `--evaluate-test` on synthetic puzzles write every table with the right numbers, or nothing when a step fails; `--out-dir` needs the official scoring first. Torch-free, no data download. |
| `tests/test_run.py` | Command-line options and run names (the names of existing runs must not change). |
| `tests/test_tuning.py` | The search helpers, resumable searches, the cosine schedule and weight averaging. |

Without the data (`run.py --data`), the real-puzzle tests in
`test_graphs.py`, `test_run.py` and `test_heldout.py` skip; without Maia-2's
weights, the tests that load them in `test_maia.py` and `test_hybrid.py` skip.
`TACTIGRAPH_TEST_PUZZLES=5000` checks 5,000 real puzzles instead of 300.

## Data and credits

- **Data:** the [Lichess puzzle database](https://database.lichess.org/#puzzles)
  (CC0), read through Hugging Face
  ([`Lichess/chess-puzzles`](https://huggingface.co/datasets/Lichess/chess-puzzles))
  at pinned commits.
- **Maia-2:** Tang et al., "Maia-2: A Unified Model for Human-AI Alignment in
  Chess", NeurIPS 2024; the [`maia2`](https://github.com/CSSLab/maia2) package
  (MIT) and its pretrained weights.
- **B3** follows the core of Björkqvist's winning entry in the FedCSIS 2025
  challenge on predicting chess puzzle difficulty.
- **[PyTorch Geometric](https://pyg.org/)** for the graphs and the graph
  layers, and [python-chess](https://python-chess.readthedocs.io/) for the
  chess rules.

We used Claude (Anthropic) as a coding and writing assistant; the team
designed the experiments and checked the code and results.

**License:** MIT; see [LICENSE](LICENSE).
