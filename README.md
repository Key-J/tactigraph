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
- Colab: _coming soon_ (`final.ipynb`)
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

   An RTX 50-series card needs `sm_120` in the printed list.

To add a package, run `uv add <pkg>` and commit both `pyproject.toml` and
`uv.lock`.

**Platform notes**

- Linux and Windows get the CUDA 12.8 build of torch, which also runs on CPU
  when there is no NVIDIA GPU. macOS (Apple Silicon) gets the standard build.
- Intel Macs cannot install current torch; use Colab or a VM.
- On macOS, LightGBM needs `brew install libomp`.
- PyG's GPU support on Apple's MPS is incomplete: develop on CPU with the
  5k-puzzle pilot and do real runs on a VM.

**Colab.** Versions are pinned to Colab's default runtime (as of 2026-10-12),
so a notebook only needs the two packages Colab lacks. Never reinstall torch
there.

```python
!pip install -q torch_geometric==2.8.1 chess==1.11.2
```

## Data

```bash
uv run python run.py --data
```

The first run downloads the Lichess puzzle database from Hugging Face at two
pinned commits (about 1.4 GB, into the gitignored `data/` folder), assigns
every puzzle to a split and caches the result. That takes a few minutes; later
runs reuse the files. It prints the size of each split and writes
`results/data_split_sizes.csv` and `results/data_rating_histograms.png`.

In code:

```python
from tactigraph.data import load_puzzles, select_puzzles

puzzles = load_puzzles()                             # all 6.1M puzzles, with a `split` column
train = select_puzzles(puzzles, "train", n=100_000)  # filtered and shuffled
pilot = select_puzzles(puzzles, "train", n=5_000)    # the first 5k of the same sample
val = select_puzzles(puzzles, "val")
```

The splits are `test_new` (the primary test set: puzzles added since September
2025) and `train`, `val` and `test_indist` (the older puzzles, split 80/10/10).
Everyone gets the same splits, because they come from a hash and not from a
random seed. Filters such as the rating-deviation limit are applied afterwards
by `select_puzzles`, so changing a filter can remove puzzles but never moves
one between splits. The top of `tactigraph/data.py` explains the details.

**The splits are provisional** until the team has fixed the filters; see
[PROGRESS.md](PROGRESS.md).

## Running experiments

```bash
uv run python run.py --model gnn --graph g1 --seed 0
```

`--model` is one of `b1`, `b2`, `b3`, `b3-scratch`, `gnn`; `--graph` is one of
`g0`, `g1`, `g2`. Apart from `--data`, the entry point only parses its options
so far; models get wired in as they land.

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
   pooling, and `train.py` trains it. The baselines it is compared against are
   in `baselines.py` (B1: the training mean; B2: LightGBM on hand-crafted
   features) and `maia.py` (B3: the Maia-2 + GRU network at the core of the
   2025 contest winner, trained with the same loop). B3 is run twice:
   fine-tuned from pretrained weights as the state-of-the-art reference, and
   from scratch as a like-for-like non-graph comparison.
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
│   └── evaluate.py     # metrics from prediction CSVs only
├── run.py             # entry point: data preparation and every experiment
├── notebooks/         # local scratch notebooks, not committed
├── results/           # metric CSVs, prediction CSVs, figures
├── PROGRESS.md        # progress log
└── final.ipynb        # the Colab, assembled near the end
```

`notebooks/` is a scratch pad: everything in it is gitignored, so experiment
there freely. Anything worth sharing goes into the package as code or into
`results/` as a figure or table.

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

The final Colab is assembled by pasting each module into a notebook cell, so:

- Every class and function has a docstring.
- Library files only define functions and classes; anything that runs goes in
  `run.py` or a notebook. Don't rely on `if __name__ == "__main__":` in library
  files (in a notebook `__name__` is `"__main__"`, so that code would run).
- Top-level names are unique across modules (in a notebook a later definition
  silently overwrites an earlier one).
- Use `device = "cuda" if torch.cuda.is_available() else "cpu"`, and load
  checkpoints with `torch.load(path, map_location="cpu")`.
- Scratch notebooks import the shared code
  (`from tactigraph.graphs import puzzle_to_graph`) instead of keeping private
  copies.

Workflow: pull often and commit small. When something lands that the rest of
the team should know about, add an entry to [PROGRESS.md](PROGRESS.md).

## License

MIT; see [LICENSE](LICENSE).
