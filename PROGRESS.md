# Progress log

A dated lab notebook kept during the project (newest first). Numbers in older
entries were superseded by later ones; README.md and results/ hold the final
tables.

References to the proposal and to the milestone and final reports are to
course documents that are not part of this repository.

## Status

Milestone target (from the proposal): pipeline, splits, pilot, B1/B2 and G0/G1.

- [x] Repo, pinned environment and module skeleton
- [x] Data: pinned download, rating-deviation filter, new-puzzle test set, game-ID splits
  (splits frozen on 2026-11-01)
- [x] Graphs: `puzzle_to_graph` for G0 and G1 (2026-11-01; G2 branches 2026-11-02)
- [x] 5k-puzzle pilot (graph sizes and speed) (2026-11-01, `results/pilot_graphs.csv`)
- [x] Baselines B1 (training mean) and B2 (LightGBM) (2026-11-01)
- [x] Evaluation: `evaluate.py` scores prediction files (validation subsample)
- [x] GNN on G0 and G1: model, training loop, evaluation (tuned, 3 seeds each, 2026-11-02)

After the milestone:
- [x] H1, G1 without rule edges (3 seeds, 2026-11-02)
- [x] Error analysis on validation: bands, solution length, themes, solver
  color (2026-11-02)
- [x] B3, Maia-2 + GRU, fine-tuned and from scratch: 3 seeds each with EMA
  (2026-11-03); learning rate tuned (2026-11-04)
- [x] G2 branches and H2, Forcing vs. Random: 3 seeds each with max + EMA
  (2026-11-03)
- [x] Learning curve, stage 1: G1 and B2 at 30k and 300k training puzzles
  (2026-11-03); G2 Forcing and fine-tuned B3 at 300k, one seed each
  (2026-11-04)
- [x] Milestone report (2026-11-04)
- [x] Exploration at 100k for the final report (2026-11-05): Maia-2 move
  probabilities (3 seeds), input ablations, one relation type (3 seeds),
  all replies, position embeddings, explainability
- [x] Learning curve, stage 2 (2026-11-06): G2 + move probabilities at 300k
  (seed 0), and G2, B3 and G2 + move probabilities at 30k
- [x] Learning curve, stage 3 (2026-11-19): seeds 1–2 of G1, G2 and G2 + move
  probabilities at 30k, and of G2 + move probabilities at 300k (195.4 ± 0.9);
  the other final runs were Xinyu's and Yuchen's shares (next two items)
- [x] Xinyu's share scored (2026-11-22): fine-tuned B3 at 30k and 300k, 3 seeds
  each; G0, G1 and B3 at 100k retrained; every checkpoint on the test-set list
  is now on one machine
- [x] Yuchen's share scored (2026-11-23): GATv2 and jumping knowledge, 3 seeds
  each
- [x] Held-out test sets: predicted and scored once (2026-12-04, tag
  `test-step`), with the analyses pre-registered (tag `prereg`)
- [x] The README's reproduction steps, a CPU demo (`run.py --demo`), the
  diagnostics in `experiments/` and the blog's figures (`run.py
  --blog-figures`); the blog post, *TactiGraph: What Makes a Chess Puzzle
  Hard?*, will be linked from the README once it is published

Stretch (closed): the further graph ablations (mobility, architecture
variants) were run and scored; the GlickFormer baseline was not built.

## Log

### 2026-12-07: blog figure 24 and cleanup for the public release

- **Blog figure 24:** message passing on the example puzzle's G1 graph,
  layer by layer. After 0, 1, 2 and 3 layers, information from 1, 4, 15 and
  27 of its 43 piece copies has reached the mating knight (the knight
  included). It is drawn as a GIF and a still image, and
  `tests/test_blog_figures.py` checks the counts.
- **README:** the release downloads use plain `curl`, which needs no GitHub
  account once the repository is public.
- **Wording:** machine details and references to internal documents were
  reworded in the docs and code comments.
- **Explorations merged:** the `--exp` explorations of the 2026-12-05 entry
  are now on `main` (squashed from a separate exploration branch, with the
  notes reworded). They are opt-in; default runs are unchanged.
- **Final review:** the label-noise estimate behind the blog's "about 94
  points per rating" is now computed by `run.py --data`, which writes
  `results/data_label_noise.csv`; it reproduces the 2026-11-04 entry's
  7,864 pairs of identical kept puzzles (132.8 points RMS, 93.9 per
  rating). Docstrings and the README were completed.
- No reported result, checkpoint or test-set number changed.

### 2026-12-05: explorations on top of G2 + move probabilities at 30k (validation only)

Run after the test sets were scored: nothing here touches them, the
pre-registered claims or `TEST_MODELS`, and none of these runs will be added to
the test step. `run.py --exp <name>` makes one change to the control
`--model gnn --graph g2 --arch aggrmax --ema --move-maia --train-size 30000`;
run names get `-x<name>` after `-maiamoves`. All 11 runs ran on one GPU.

| `--exp` | the one change | val RMSE (seeds 0 / 1 / 2) | mean ± s.d. | vs. control mean |
|---|---|---|---|---|
| (control) | none | 231.88 / 229.78 / 230.06 | 230.57 ± 1.14 | |
| `policy` | each move edge also gets, per skill level, the entropy of Maia-2's distribution over the legal moves, the log-ratio to the best other legal move (capped at 20) and the log of the move's rank, plus the log legal-move count (13 columns instead of 3) | 227.63 / 227.67 / 225.86 | **227.05 ± 1.03** | **−3.5** |
| `summary` | a puzzle-level summary of the move probabilities (solver surprise sum, mean and max, the opponent's mean surprise, the alternatives' max and total probability, the temptation gap, counts) through a zero-initialized MLP head added to the prediction | 229.65 / 231.80 / 229.99 | 230.48 ± 1.16 | −0.1 |
| `elo2300` | a fourth skill level, 2300 (Maia-2's top bucket, ≥ 2000) | 230.42 / – / – | | −0.2 |
| `lr3e-4` | learning rate 3e-4 instead of 1e-3 | 236.67 / – / – | | +6.1 |

- **`policy` helps at 30k:** every seed beats every control seed. `summary`
  looked 2.2 better on seed 0 and is noise on three seeds.
- **Comparisons stay inside this batch:** the control's three seeds in this batch
  average 230.57, against 230.1 ± 0.2 for the same command on 11-19.
- **Bug found on the way:** inserting `policy_statistics` dropped the
  `@torch.no_grad()` of `move_log_probabilities`, so building the move table
  kept Maia-2's autograd graph and ran out of GPU memory. Restored, with
  a regression test in `tests/test_explore.py`.
- **Next:** `policy` vs. the control at 100k, seed 0 each, on one GPU. Maia-2's
  gain over G2 shrinks with data (27.1 points at 30k, 17.6 at 300k), so the
  30k gain may not carry over.
- **Where things are:** code in `run.py` (`EXPERIMENTS`, `--exp`),
  `tactigraph/hybrid.py` (`policy_statistics`; policy tables get their own
  cache folder) and `tactigraph/model.py` (`maia_summary_features`, the
  summary head); default runs are unchanged. The runs' predictions, logs
  and checkpoints are not in `results/` or the release; the numbers above are
  as recorded.

### 2026-12-04: held-out test sets scored once; demo, experiments, blog figures

- **Test predictions:** made at `fd66831` after `--check-on-val` passed for all
  33 runs (every input rebuilt). The new-puzzle set hung once on the GPU, the
  same pattern as on 11-19 (no output, GPU idle). The run was stopped and
  resumed with the identical command; finished files were kept, and the
  resume re-checked the commit and the checkpoint fingerprints. All 33
  fingerprints in `results/preds_test/manifest.json` match hashes taken
  before the batch.
- **Scoring:** `--evaluate-test` ran once, at `4c59d24` (commit `063e08c`,
  tag `test-step`). The validation averages reproduce 194.9 and 0.66, as
  pre-registered. RMSE, mean ± s.d. over seeds (validation → in-distribution
  test → new puzzles):
  - B1 394.3 → 394.5 → 448.3;
  - B2 281.2 → 282.8 → 294.1;
  - G1 246.2 → 247.6 → 252.6;
  - G2 232.5 → 232.2 → 233.8;
  - B3 227.4 → 227.5 → 228.4;
  - G2 + move probabilities 210.9 → 211.0 → 213.3;
  - at 300k:
    - B3 214.3 → 213.4 → 212.5;
    - G2 + move probabilities 195.4 → 195.5 → **194.6 ± 0.9** (the headline).
  - The G2 + B3 average at 300k (one seed each) scores 194.7 on new puzzles.
  - The full table is in the README.
- **Pre-registered claims** (every seed of A beats every seed of B):
  - On both test sets, at 100k, B3 beats G2 and G2 + move probabilities beats both; at 300k G2 + move probabilities beats B3 (G2 at 300k is one seed, so it is not ranked). G1 + move probabilities, ahead of B3 on validation, falls just behind it on new puzzles (229.4 vs 228.4).
  - New puzzles are rated 97.5 points lower; the trained models' average prediction drops by 71–81 points (73–83%), G0's by 34.
  - The move probabilities' gain over G2 (21.2, then 20.5) changes by at most 3.2 points within any stratum of solution length × mate. B3's lead over G2 does not shrink (4.7, then 5.4). This is evidence, not proof, that Maia-2's help is not memorized games.
- **Rounding:** every mean is now rounded from the per-run values (four decimals), not from the two-decimal summary tables; the blog charts and the README do so. Three reported validation numbers change by 0.1:
  - G1 246.2 (not 246.3);
  - H1's s.d. 0.3 (not 0.4);
  - G2 at 30k 257.1 (not 257.2).
- **Also:**
  - `run.py --demo`: CPU, 1,000 bundled puzzles, G1 357.5 vs B1 391.0, under a minute of training.
  - `experiments/b2_maia_moves.py`: B2 281.2 → 239.3 ± 0.3 with Maia-2's move probabilities, largest gains on pawn endgames, zugzwang, defensive and quiet moves.
  - `experiments/bias_check.py`: each model's offset is the same on training and validation puzzles.
  - `run.py --blog-figures`.
  - The regression check passes: re-scoring validation leaves every committed table byte-identical.

### 2026-12-04: after the pre-registration (before any test score exists)

- **Tolerance.** The test step's checkpoint tolerance was raised from 0.5 to
  1.0 rating point (`fd66831`) after the first full `--check-on-val`, before
  any test-set prediction existed. Four fine-tuned B3 runs trained elsewhere
  differed by up to 0.58; every GNN reproduced within 0.006 and B1/B2 within
  0.005. The second check passed for all 33 runs.
- **Clarifications of the pre-registered analyses**, made while the test
  predictions were being computed and before any test metric existed. They
  come from an independent review of the scoring code. No model, seed, pair
  or metric changed.
  - *Offset-adjusted gap:* the written formula governs, `sqrt(RMSE² − bias² +
    (bias − bias_val)²)`, i.e. each run's validation bias is subtracted from
    its predictions (the prose "replaced by" was imprecise).
  - *Strata:* reported overall ("all"), as marginals (solution length; mate
    or not) and as crossed cells (length × mate), each with at least 1,000
    puzzles. Within each, the claim rule is checked seed by seed
    (`a_better_every_seed`, `b_better_every_seed`).
  - *Validation averages:* written by `--evaluate-test` with the test tables
    (`analysis/val_averages.csv`). The code reproduces 194.9 and 0.66 for
    G2 + B3 at 300k (checked on the validation predictions before scoring).
  - *Safeguards:* `--evaluate-test` refuses before reading any test file if the
    prediction step has not finished, a prediction file or a validation bias
    is missing, or a pre-registered run is absent; it writes
    `metrics_test.csv` last and atomically; `--out-dir` (re-scoring into
    another folder) works only after the official scoring.

### 2026-12-04: pre-registration of the held-out test analyses (before any test score exists)

Written while `run.py --predict-test --check-on-val` runs (started 00:39),
before any test-set prediction exists, and pushed with the annotated tag
`prereg`. No test metric has been computed. Any later change to these
definitions will be logged here as a deviation.

**Models and test sets.** The 33 runs of `TEST_MODELS` (decided 2026-11-18):
at 100k training puzzles, B1 (one run) and three seeds each of B2, G0, G1, G2,
fine-tuned B3, G1 + move probabilities and G2 + move probabilities; at 300k,
three seeds each of B2, B3 and G2 + move probabilities, and one seed each of
G1 and G2. Test sets: older puzzles split like training (in-distribution,
300,811) and puzzles new since September 2025 (509,595), both RD ≤ 80.

**Headline.** G2 + move probabilities at 300k: mean ± s.d. of its three
seeds' RMSE on the new-puzzle test set, reported next to B1, fine-tuned B3 at
300k and the G2 + B3 average at 300k, whatever the order.

**Tables, all reported whatever they show:**
1. Per run and test set: RMSE, MAE, Spearman, bias, mean prediction and mean
   label; per model, mean ± s.d. over seeds; RMSE per 400-point band.
2. Seed ensembles (a model's seeds averaged per puzzle), in their own table,
   never compared with per-seed means.
3. Equal-weight prediction averages, with the correlation of the two members'
   errors: G2 + B3 at 300k (seed 0 with seed 0); G2 + B3 at 100k (seed k with
   seed k); G2 + move probabilities with B3 at 100k and at 300k (seed k with
   seed k). The same averages on validation (G2 + B3 at 300k must reproduce
   194.9 and 0.66).
4. Breakdowns per test set by theme and by solution length, with the
   validation definitions (themes with at least 1,000 puzzles).
5. Distribution shift: each model's average prediction on new vs older
   puzzles, against the labels' move.
6. Gaps between the pairs in `TEST_PAIRS` (B3 − G2, G2 + move probabilities
   − G2, and G2 + move probabilities − B3 at 100k and at 300k) on each test
   set, overall and within strata of solution length (1, 3, 5, 7+ plies) and
   mate vs non-mate (at least 1,000 puzzles per stratum); plus, as a labelled
   diagnostic only, an offset-adjusted gap in which each run's test bias is
   replaced by its validation bias: sqrt(RMSE² − bias² + (bias − bias_val)²).
   Raw RMSE stays the headline.

**Claim rules.** "A beats B" on a test set only if every seed of A beats every
seed of B; otherwise "level". Single-seed results (G1 and G2 at 300k, the
G2 + B3 average at 300k) are reported but not ranked, and G2 and B3 at 300k
stay unordered (decision of 2026-11-18). The new puzzles' source games are
probably, but not verifiably, newer than Maia-2's training games: an
advantage of a Maia-2-based model that holds within the strata above on the
new puzzles is evidence, not proof, that it does not come from memorized
games; a shrink seen only in the aggregate is attributed to the change in the
puzzle mix.

**No adjustment.** No bias correction or recalibration on test; no model,
seed, pair or metric is added or dropped after scoring.

### 2026-12-01: how the GATv2 / jumping-knowledge runs were made

For the record only: the six runs were scored on 2026-11-23 (the entry below),
and no number changes.

- **Code:** `main` at `2f065b5`. The code came from GitHub's zip download,
  so each run's `manifest.json` says the commit is unknown; the zip records
  it.
- **Setup:** torch 2.11.0+cu128. The three seeds of each model ran one after
  another on one GPU.
- **Commands:** those of the 2026-11-18 entry,
  `uv run python run.py --model gnn --graph g1 --arch gatv2 --seed 0/1/2`
  (likewise `--arch jk`), plus `--workers 8`, with the settings in
  `results/tuning/gnn_best.json`.
- **Before the runs,** on the CPU (13 min in all): `run.py --data`,
  `run.py --graphs --graph g1`, and `uv run pytest`: 129 passed, 5 skipped.
  Maia-2's weights were not downloaded, and the tests that need them skip.
- **Checks** (2026-11-18 entry), seed 0 against the reference runs, and the
  length of each run:

  | | epoch 1 | best, seed 0 | epochs, seeds 0/1/2 | minutes per run |
  |---|---|---|---|---|
  | GATv2 | 315.0 (reference 292.3) | 256.3 (253.4) | 15 / 13 / 11 | 17 / 13 / 11 |
  | jumping knowledge | 289.1 (281.1) | 255.9 (257.2) | 23 / 19 / 23 | 25 / 19 / 23 |

  GATv2's first epoch is 22.7 points above the reference, inside the 30-point
  limit, and its best is 2.9 points away, so both models passed and seeds 1–2
  ran.
- Every prediction file covers the 30,000 validation puzzles, its RMSE
  recomputed from the file equals its log's best epoch, and every checkpoint
  loads.
- **Time:** about 56 s per epoch (GATv2) and 59 s (jumping knowledge);
  1.8 GPU-hours for all six runs.
- **Hand-off:** the runs were handed over in the repo's layout, with each
  run's `manifest.json` and the console output of both models' runs.
- **Running on a cluster:** the README's section of that name collects the
  setup notes from these runs.

### 2026-11-23: Yuchen's runs scored; the held-out test-set step is ready

**Yuchen's runs.** GATv2 and jumping knowledge, seeds 0–2 (2026-11-18 entry),
checked and scored on the 30k validation subsample: every prediction file
covers exactly the 30,000 validation puzzles, each log's best epoch matches its
predictions, and the settings equal ours.

| model (G1, sum over relations, no weight averaging) | 3 seeds | before |
|---|---|---|
| plain G1 | 254.7 ± 1.5 | |
| GATv2 per relation | 256.7 ± 1.0 | 253.4 (1 seed) |
| jumping-knowledge readout | 256.1 ± 1.7 | 257.2 (1 seed) |

Neither change helps (+2.0 and +1.5 against plain G1); GATv2's single seed had
looked slightly better. Seed 0 lands 2.9 (GATv2) and 1.3 (jumping knowledge)
from the same seed on the other machine; GNN training on a GPU is not exactly
reproducible even with a seed. The other machine's two seed-0 runs are kept
aside (every model's seeds come from one machine). The six checkpoints are kept
outside the repo; the test sets don't need them.

**The test-set step** (`tactigraph/heldout.py`, new options in `run.py`,
`tests/test_heldout.py`; README step 13). Not run yet.

- `run.py --predict-test --mmap-graphs --graph-cache-dir <dir>` predicts both
  test sets (300,811 and 509,595 puzzles) with the 33 runs of `TEST_MODELS`
  (the list decided on 2026-11-18), from their checkpoints and with the same
  code that made their validation predictions. B2's models were never saved:
  each seed is retrained and must reproduce its saved validation predictions
  first. It computes no metric. Each test set's graph caches are built on
  `<dir>` one variant at a time and deleted after use (G2 for the new puzzles
  needs about 27 GB); predictions go to `results/preds_test/<split>/<run>.csv`
  with a manifest (commit, and a SHA-256 of every checkpoint and B2 input).
  Resumable.
- `--predict-test --check-on-val` runs the whole step on the validation
  subsample instead, rebuilding every input from scratch (graphs, Maia-2 move
  probabilities, B2's features) in a temporary folder. Every run must reproduce
  its saved predictions: B1 and B2 within 0.01, checkpoints within 0.5 rating
  points (GPU arithmetic moves B3 by a few hundredths with the batch size; a
  wrong input would move predictions by tens of points). The real run refuses
  unless this check passed for the same runs on the same committed code.
- `--evaluate-test` scores the test sets once (it refuses a second time):
  per run, per model (mean ± s.d.) and per band, plus how far each model's
  average prediction follows the new puzzles' lower ratings, and whether the
  Maia-2-based models keep their advantage on new puzzles.
- Checked: 9 new tests (including the whole pipeline on validation puzzles
  with throwaway models of every kind), the full suite (143 passed), and an
  independent review, whose robustness fixes are in.

### 2026-11-22: Xinyu's runs scored: B3 at 30k and 300k on three seeds; G0, G1 and B3 at 100k retrained

Xinyu's 15 runs (the entry below) were checked and scored on the 30k
validation subsample: every file matches its manifest, every prediction file
covers exactly the 30,000 validation puzzles, each log's best epoch matches
its predictions, the settings equal ours, and every checkpoint loads into its
model.

| model | before | now (3 seeds) |
|---|---|---|
| G0 at 100k | 361.0 ± 0.2 | 358.0 ± 0.6 |
| G1 at 100k | 246.0 ± 1.0 | 246.3 ± 0.3 |
| fine-tuned B3 at 100k | 227.5 ± 0.5 | 227.4 ± 0.1 |
| fine-tuned B3 at 30k | 254.8 (1 seed) | 255.6 ± 1.1 |
| fine-tuned B3 at 300k | 214.7 (1 seed) | 214.3 ± 0.3 |

- The 100k runs replace the 11-03 ones, whose checkpoints are gone; the test
  sets will use these.
- The same seed on two machines: B3's seed 0 gives 254.74 against 254.78 at
  30k and 214.49 against 214.74 at 300k. The other machine's two seed-0 runs
  are kept aside, not in the tables (every model's seeds come from one
  machine).
- G0 lands 3 points lower than on 11-03, more than either set's seed spread,
  while G1 and B3 don't move. The only change on G0's code path since 11-03 is
  how the feature means and standard deviations are computed (blockwise, for
  memory-mapped caches), which should have moved G1 too; the runs also came
  from a different machine. No conclusion changes: G1 is 112 points better.
- What moves in the report: G1's lead over B2 is 35.0 (was 35.2); against G1,
  hiding the degree counts costs +0.3, the time step +0.9, removing the rule
  edges +3.8 and hiding mobility +10.4; B3's learning curve is 255.6 / 227.4 /
  214.3, against G2's 213.0 at 300k (one seed; no claim about their order, as
  decided); B3's per-theme and per-band numbers move by at most 2 points.
- `--evaluate` and `--analyze` refreshed `results/`.

### 2026-11-22: Xinyu's final runs are uploaded (100k checkpoints, B3 at 30k and 300k)

Status only; no results are committed (2026-11-18 entry). Jackie scores the
uploaded runs.

- **Retrained, not re-uploaded.** The 11-03 runs of G0, G1 and B3 at 100k
  kept their checkpoints only on the machine that trained them, which is no
  longer available (only the preds and logs were downloaded). So all nine were trained again
  with the same commands (`--model gnn --graph g0/g1 --arch aggrmax --ema`,
  `--model b3 --ema`, seeds 0–2), from `main` at `f8d0fb1`. Their validation
  preds replace the 11-03 ones when the shared tables are rescored.
- **Setup:** every seed of a model ran on the same machine, and B3 at 30k
  and 300k runs there too, from seed 0.
- **Uploaded** in the repo's layout
  (`results/preds/<run>.csv`, `results/logs/<run>.csv`, `checkpoints/<run>/`),
  plus the run's stdout and a `manifest.json` with file sizes:
  `b3-ema_seed0-2`, `g1-aggrmax-ema_seed0-2`, `g0-aggrmax-ema_seed0-2`.
- **Checks** from the 11-18 entry passed for all three models: epoch 1 and
  seed 0 against the 11-03 runs. B3 and G1 land within a point of their
  11-03 seeds; G0 lands a few points lower, more than the 11-03 seed spread,
  so it's worth a look when scoring.
- `pytest` passed on that machine (134 tests).
- **B3 at 30k** (`--model b3 --ema --train-size 30000`, seeds 0–2, same
  machine) is uploaded too: `b3-ema-n30k_seed0-2`. Seed 0 lands within a
  point of Jackie's reference run; the checks passed.
- **B3 at 300k** (`--model b3 --ema --train-size 300000`, seeds 0–2, same
  machine) is uploaded too: `b3-ema-n300k_seed0-2`. Seed 0 lands within a
  point of Jackie's reference run; the checks passed.
- All 15 runs are done, none flagged.
  `<run>/manifest.json` records the commit and the file sizes.

### 2026-11-19: G2 + move probabilities at 300k on three seeds (195.4); the 30k points on three seeds

Jackie's share of the final runs (2026-11-18 entry), run from `main` at
`1249b8a` (code unchanged since `085d1f4`). Scored on the 30k validation
subsample (test sets untouched).

| model | 30k | 100k | 300k |
|---|---|---|---|
| G1 | 267.4 ± 0.7 | 246.0 ± 1.0 | 228.8 (1 seed) |
| G2 Forcing | 257.2 ± 1.1 | 232.5 ± 0.8 | 213.0 (1 seed) |
| G2 + move probabilities | 230.1 ± 0.2 | 210.9 ± 0.3 | **195.4 ± 0.9** |
| fine-tuned B3 | 254.8 (1 seed; seeds 0–2 with Xinyu) | 227.5 ± 0.5 | 214.7 (1 seed; seeds 0–2 with Xinyu) |
| B2 | 287.3 ± 0.3 | 281.2 ± 0.1 | 276.3 ± 0.3 |

- G2 + move probabilities at 300k: seeds 196.4, 194.7 and 195.1; MAE 148.5,
  Spearman 0.87, bias −9.3 ± 2.3. Seed 1 trained the full 40 epochs (best at
  epoch 35, then 5 epochs without improvement, so the cap did not cut it
  short); seed 2 stopped at epoch 31 (best at 26). Averaging the three seeds'
  predictions gives 189.9.
- The move probabilities' lead over G2 shrinks as data grows: 27.1 points at
  30k, 21.6 at 100k, 17.6 at 300k (G2 at 300k is one seed).
- At 30k, seeds 1–2 land within about 2 points of seed 0 for every model.
- `--evaluate` and `--analyze` refreshed `results/` (summary, per-seed and
  per-band tables, seed ensembles, the breakdowns and `report_results.pdf`).

**If a run stops making progress.** A GPU error at 00:28 left one run
(G2 at 30k, seed 1) stuck for 7.5 h after epoch 13: the process kept one CPU
core at 100% while the GPU sat idle with its memory still allocated, and
nothing more was printed. A normal stop signal does not end such a process;
`kill -9` does, and the GPU works again afterwards. That seed was rerun from
scratch (256.0, against 257.4 for seed 0). If your run prints nothing for
much longer than an epoch takes, check the GPU's utilization: 0% with the
memory still held means this; kill the run with `kill -9` and rerun that
seed.

### 2026-11-18: the final runs, who runs what

**Decisions** (for the final report):
- No calibration. Every table reports each model's bias in its own column.
- We won't claim an ordering of G2 and B3 at 300k. All-replies, frozen
  embeddings and one relation type stay as single-seed results, flagged as
  such.
- The test sets get scored once, at the end, on one machine: B1, B2, G0, G1,
  G2, B3, G1 + move probabilities and G2 + move probabilities at 100k (3 seeds
  each), plus the 300k runs.
- Every model's seeds run on one machine, as on 11-02. A model whose seed 0
  ran on another machine is rerun from seed 0, and the comparison of the two
  seed-0 runs shows how much the machine itself changes the results.

| runs | command: `uv run python run.py` + … | run names | who | time per run (reference runs) |
|---|---|---|---|---|
| B3 at 30k | `--model b3 --ema --train-size 30000 --seed 0/1/2` | `b3-ema-n30k_seed*` | Xinyu | ~10 min |
| B3 at 300k | `--model b3 --ema --train-size 300000 --seed 0/1/2` | `b3-ema-n300k_seed*` | Xinyu | ~53 min |
| GATv2 | `--model gnn --graph g1 --arch gatv2 --seed 0/1/2` | `g1-gatv2_seed*` | Yuchen | ~18 min |
| Jumping knowledge | `--model gnn --graph g1 --arch jk --seed 0/1/2` | `g1-jk_seed*` | Yuchen | ~33 min |
| G1, G2, G2 + move probabilities at 30k | `--model gnn --graph g1/g2 --arch aggrmax --ema [--move-maia] --train-size 30000 --seed 1/2` | `…-n30k_seed*` | Jackie | 10–32 min |
| G2 + move probabilities at 300k | `--model gnn --graph g2 --arch aggrmax --ema --move-maia --train-size 300000 --mmap-graphs --seed 1/2` | `g2-maiamoves-aggrmax-ema-n300k_seed*` | Jackie | ~7.4 h |

Xinyu also uploads the 100k checkpoints the test sets need: G0, G1 and B3
with weight averaging, seeds 0–2.

**How to run**
- Run from the latest `main` (the code is unchanged since `085d1f4`). Run
  `uv sync` and `uv run pytest` first.
- One run at a time, with nothing else heavy on the machine. Don't let the
  machine sleep during a run.
- A machine new to the project needs:
  - Linux or WSL2, because the graph caches are built with `fork`;
  - an NVIDIA GPU;
  - about 16 GB of RAM and 15 GB of free disk;
  - one `uv run python run.py --data` before the first run.
- **Checks.**
  - At epoch 1 of each seed-0 run, the validation RMSE should be near ours:
    B3 279.6 at 30k and 223.0 at 300k, GATv2 292.3, jumping knowledge 281.1.
    If it's more than 30 points higher, stop and report it.
  - Seed 0's best RMSE should be within about 5 points of ours (254.8, 214.7,
    253.4, 257.2) before you run seeds 1–2.
- **Hand-off.**
  - For each run, hand over `results/preds/<run>.csv`,
    `results/logs/<run>.csv` and the folder `checkpoints/<run>/`, one folder
    per run.
  - Report the commit the runs used (`git rev-parse --short HEAD`).
  - Don't commit or push results this time: every run is scored on one
    machine.

### 2026-11-06: G2 + move probabilities at 300k; three models at 30k

Scored on the 30k validation subsample (test sets untouched). The 100k values
are 3-seed means; the 30k and 300k values are one seed each (seed 0). The
code change in this push lets `--move-maia` run with `--mmap-graphs`, which
the 300k run needs: the move probabilities themselves are small (about 70 MB
for the 300k G2 sample), and building them now keeps at most two chunks
per worker process in flight, instead of letting finished chunks pile up.

- **G2 + move probabilities at 300k: 196.4** (MAE 149.5, Spearman 0.870,
  bias −7.9; best of 32 epochs at epoch 27, about 7 h), against 213.0 for G2
  and 214.7 for fine-tuned B3 at 300k. It beats B3 in every rating band but
  800–1200 (170.3 vs. 169.2), most of all above 2000 (2000–2400: 262 vs. 299
  for B3 and 307 for G2). Seeds 1–2 are still to run.
- **Learning curves**, validation RMSE at 30k / 100k / 300k training puzzles:

  | | 30k | 100k | 300k |
  |---|---|---|---|
  | G2 + move probabilities | 230.3 | 210.9 | 196.4 |
  | Fine-tuned B3 | 254.8 | 227.5 | 214.7 |
  | G2 Forcing | 257.4 | 232.5 | 213.0 |

  The move probabilities help most when data is scarce (27.1, 21.6 and 16.5
  better than G2), and G2 + move probabilities leads B3 at every size. B3 is
  ahead of plain G2 at 30k and 100k but gains less from more data (27.3, then
  12.8), so G2 passes it at 300k; that gap (1.7) rests on one seed each.
- **What G2 + move probabilities relies on** (`--explain
  g2-maiamoves-aggrmax-ema`, the three 100k seeds; RMSE increase when a part
  is removed at prediction time, plain G2 in brackets): all rule edges +68.0
  (+146.9), attack edges +42.5 (+102.8), branches +86.5 (+101.9), the move
  probabilities set to their mean +297.0. With the probabilities the model
  leans half as much on the rule edges, while the branches keep most of their
  weight. The +297 overstates their share: solution moves are usually far
  more likely than the mean over all move edges, so this setting makes every
  solution look unnatural and the model rates puzzles about 400 points
  harder.
- `results/analysis/report_results.pdf` now includes G2 and B3 at 30k. The
  README's steps 8 and 12 list these runs.

### 2026-11-05: exploration results at 100k

Every run below trains on the 100k sample with max over relations and weight
averaging, as in the milestone's Table 2, and is scored on the 30k validation
subsample (test sets untouched). References: G1 246.0 ± 1.0, G2 Forcing
232.5 ± 0.8, fine-tuned B3 227.5 ± 0.5. The code was on the local branch
`explore`; each piece passed hand-derived tests, checks on real puzzles, an
independent review and a smoke run before its first real run. It is merged
into `main` with this entry.

- **Maia-2's move probabilities on the move edges give our best model.**
  `--move-maia` adds three numbers to every move edge: frozen Maia-2's
  log-probability of that move at skill 1100, 1500 and 1900. G2 + move
  probabilities: **210.9 ± 0.3** (3 seeds, Spearman 0.85); G1 + move
  probabilities: 222.4 ± 0.3. Both beat fine-tuned B3, which fine-tunes all
  of Maia-2, and G2 + move probabilities at 100k also beats G2 (213.0) and
  B3 (214.7) trained on 300k (one seed each). Branches still help on top
  (G2 vs. G1: 11.5 lower).
  - **By theme**, it beats B3 everywhere except the three themes the idea
    targeted, where it closes most of plain G2's gap: zugzwang 264 (G2 323,
    B3 238), pawn endgames 266 (315, 253), quiet moves 219 (253, 218).
  - **By rating band**, the gain is in the hard puzzles: 272 on 2000–2400
    (G2 339, B3 316); from 800 to 1600 it is about 5 worse than B3.
  - **Bias** +3.5 ± 5.0 (G2: −23.6).
  - **Not a leak, but worth a paragraph in the report:** the probabilities
    come from Maia-2's pretraining on human games, not from puzzle attempts
    or ratings, and B3 uses the same network.
- **Frozen Maia-2 position embeddings do not help** (`--position-input`,
  seed 0): G2 + embeddings 236.7, G1 + embeddings 249.5, both slightly worse
  than without; the embeddings alone, with no message passing, 284.3 (near
  B2's 281.2).
- **Input ablations** (G1, 3 seeds each): without the mobility counts 256.7
  ± 0.4 (+10.7); without the degree counts 246.5 ± 0.1 (+0.5); without the
  time step 247.2 ± 1.4 (+1.1). With H1 (rule edges off, counts kept: 250.1
  ± 0.3), the edges and the degree counts largely substitute for each
  other, while the mobility counts carry something the model does not
  rebuild.
- **One relation type instead of ten** (`--arch homogeneous`, G1, 3 seeds):
  251.8 ± 0.9 (+5.8) with 1.2M instead of 4.2M parameters. All three seeds
  stopped at the 40-epoch cap, so the gap may be slightly overstated.
- **All replies when the opponent has at most 6 moves** (`--branches
  allreplies`, G2, seed 0): 232.2 vs. 231.7 for G2's seed 0, and no gain on
  zugzwang (326 vs. 323) or pawn endgames. A negative result.
- **What the models rely on** (`--explain`; RMSE increase when a part is
  removed at prediction time, mean over 3 seeds): G2 Forcing without its
  branches +101.9, without attack edges +102.8, without defend edges +8.9,
  without x-rays +2.0; G2 Random without its branches +44.4; G1 (max, no weight averaging)
  without attack edges +41.9. This measures reliance, not necessity: a model
  trained without a part can make up for it (H1). B2's largest SHAP values:
  the number of quiet moves (neither check nor capture) in the solution (93.4
  rating points on average), whether it ends in mate (59.0), and the summed
  legal-move counts of the main line's pieces (49.7).
- The README lists the new options and the commands of these runs (steps 9
  and 12).

### 2026-11-05: exploration for the final report begins

- **The milestone report is final.** New results from here on go into the
  final write-up.
- **Plan for 11-05/06: exploratory runs at 100k**, not more seeds. The 300k
  × 3-seed completion runs can be split among us later. All new code is on
  the local branch `explore` and is reviewed before it is merged:
  - **Input ablations:** mobility off; degree features off; time step off.
  - **A hybrid:** frozen Maia-2 position embeddings inside G2, with a
    Maia-only control and G1 + Maia.
  - **Explainability:** which relations and branches G2 relies on; SHAP
    for B2.
  - **All replies** when the opponent has few moves (zugzwang).
  - **One relation type instead of ten.**

### 2026-11-04: milestone report restructured and checked again

- **The report now follows its questions.** Section 1 asks five questions:
  does the solution help, do graphs beat summaries, do rule edges help (H1),
  do branches help and does it matter which (H2), and how close we come to
  the pretrained B3, also with more data. Section 4 defines every model and
  control before Table 2. Section 5 holds the metrics, the tuning and the two
  changes made after the search (max over relations, weight averaging).
  Section 6 answers the questions in order; 6.4 gives the evidence for the
  two changes.
- **Checks.** Four independent reviews: the order in which things are
  introduced, every number against `results/`, every method description
  against the code, and the figures and claims. They found no wrong numbers.
  The wording fixes are in the report.
- **The low bias comes mainly with weight averaging.** Without averaging, G1
  (max) has a bias of −1.5 and B3 from scratch −1.7 (one run). With it, they
  have −8.3 and −48.1. Fine-tuned B3 is at −44.8 even without it (one run).
  At 300k (one run each, all averaged): B3 −53.0, G1 −26.6, G2 −19.8. The
  cause is not found yet. Separately, every model over-predicts the puzzles
  rated below 1,200 and under-predicts those above 1,600
  (`results/analysis/val_by_band.csv`).
- **README:** steps 5 and 6 now give the commands of the report's runs
  (`--arch aggrmax --ema` for the GNNs, `--ema` for B3). The commands without
  these flags give the runs with summed relations and no weight averaging.
- **Label noise with the frozen splits,** as the report uses it: 7,864 pairs
  of identical kept puzzles differ by 133 points RMS, about 94 per rating.
  The 2026-10-12 entry's 6,662 pairs, 130 and 92 were measured on the
  provisional splits.

### 2026-11-04: the report's figures come from run.py

- `run.py --analyze` now also draws the milestone report's two results
  figures as PDFs at their printed size: `results/analysis/report_results.pdf`
  (validation RMSE against training-set size, and by rating band) and
  `report_g2_vs_b3.pdf` (G2 minus B3 RMSE by theme at 100k and 300k, and the
  two 300k models' per-puzzle errors, with their correlation and the RMSE of
  their average). The second needs the two 300k prediction files, so it is
  redrawn only where they are. New functions in `tactigraph/evaluate.py`:
  `plot_results_overview`, `plot_model_comparison`, `spread_labels`,
  `theme_label`.
- `run.py --data` draws the rating histograms at the report's width and also
  writes `results/data_rating_histograms.pdf` (the report's Fig. 1).
- Every figure keeps one color per model: G2 blue, B3 orange, G1 green, B2
  yellow (`REPORT_FIGURE_MODELS`; `BAND_FIGURE_MODELS` reordered to match).
- Milestone report: corrections from a full fact-check against `results/`
  and the code.
- Tests: label spreading, theme names, both report figures; the whole suite
  passes (89 tests).

### 2026-11-04: G2 and fine-tuned B3 at 300k; B3's learning rate tuned

**Validation RMSE at 300k training puzzles** (30k subsample, one seed each,
max + EMA for G2):

| model | 100k | 300k | MAE (300k) | Spearman (300k) | bias (300k) |
|---|---|---|---|---|---|
| G2 Forcing | 232.5 ± 0.8 | **213.0** | 161.1 | 0.846 | −19.8 |
| B3 fine-tuned | 227.5 ± 0.5 | 214.7 | 164.8 | 0.853 | −53.0 |
| G1 | 246.0 ± 1.0 | 228.8 | 175.6 | 0.818 | −26.6 |
| B2 | 281.2 ± 0.1 | 276.3 ± 0.3 | 221.1 | 0.708 | 0.7 |

- **G2 at 300k is our best model**, 1.8 points ahead of fine-tuned B3 at
  equal data, which leads on rank correlation (0.853 vs 0.846). With one seed
  each the gap is suggestive, not settled (seed s.d. was 0.5–0.8 at 100k).
  More data helped G2 by 19.6 points; the branches' lead over G1 held (15.8
  at 300k, 13.5 at 100k).
- **The two make different mistakes:** their errors correlate 0.66, and
  averaging their predictions 50/50 (weights fixed, not fitted) gives 194.9,
  18 points better than either. B3's low bias grew at 300k (−53.0, from
  −47.5); G2's did not (−19.8).
- **B3's learning rate, searched** (`run.py --model b3 --tune`, likewise
  `b3-scratch`; 3 rates per variant, EMA on, patience 3; at 100k):
  fine-tuned 1e-5 233.2, 3e-5 229.6, **1e-4 227.7**; from scratch 1e-4
  316.1, **3e-4 314.8**, 1e-3 320.8. The winners are the first-run values,
  so the existing B3 numbers stand, now as tuned. Fine-tuned B3's winner is
  the largest rate tried, so a larger one is untested. The search replaces
  the planned 20-configuration search (decided 2026-11-04); report wording:
  "B3's learning rate was tuned". Björkqvist's paper does not report his
  learning rate (Schedule-Free AdamW, about 4.1M puzzles, inverse-RD
  weighting).
- G2 at 300k ran from the memory-mapped cache (`--mmap-graphs`): about 12
  min per epoch, 30 epochs, about 6 h. Fine-tuned B3 at 300k: about 6.6 min
  per epoch, best at epoch 3, about 1 h.
- Tests: the B3 search trains each rate once with EMA and the short patience,
  resumes and saves the winner; each grid holds its first-run value. The
  whole suite passes (85 tests).

### 2026-11-03: memory-mapped graph caches (`--mmap-graphs`), for caches larger than memory

- **What:** `run.py --mmap-graphs` loads the graph caches memory-mapped
  instead of reading them into memory (`load_or_build_graphs(..., mmap=True)`,
  `PuzzleGraphs(path, mmap=True)`), and `--graph-cache-dir DIR` keeps the
  caches in another folder. The tensors stay in the cache files; the operating
  system reads in what each batch needs and keeps recently used pages in its
  file cache, which the loader workers share. Batches are identical to an
  in-memory load (tested, also through forked workers), so results don't
  change. The README describes both options under "Notes on the steps"
  (item "Caches larger than memory").
- **Why:** G2's cache at `--train-size 300000` is 15.9 GB, plus 1.5 GB of
  validation graphs, too large to read into memory next to a training run on
  every machine.
- **`feature_statistics`** (the input standardization) no longer stacks every
  row in float32, which would have needed about 30 GB for G2 at 300k:
  `model.column_mean_std` accumulates the moments chunk by chunk in float64.
  It agrees with the old values to float32 rounding (tested), so earlier runs
  are unaffected beyond rounding.
- **Linux only, for now.** It relies on `DataLoader` workers being forked, as
  on Linux (WSL included). On macOS and Windows the workers are spawned and
  receive the dataset pickled, which would copy the whole mapped cache into
  memory, so a mapped dataset raises an error there instead. **If you want to
  run large caches on macOS or Windows, feel free to implement a compatible
  version**, e.g. have each worker map the files itself from their paths on
  first access instead of receiving mapped tensors (see "Caches larger than
  memory" in `tactigraph/graphs.py`). Without `--mmap-graphs` nothing changes
  on any system.
- **Next:** G2 Forcing at 300k training puzzles, one seed
  (`g2-aggrmax-ema-n300k_seed0`); its cache is built.
- **Checked on the real cache** (CPU only): the 300k + 30k G2 graphs load
  mapped in 6 s, the statistics take 14 s, and the 4 loader workers deliver
  about 28–36 batches per second, about ten times what training consumes.
- Tests: a mapped cache gives the same graphs, batches (forked workers) and
  statistics as an in-memory one and refuses to be pickled; the streamed
  statistics equal those of all rows stacked; the new options leave run names
  unchanged. The whole suite passes (83 tests).

### 2026-11-03: learning curve, stage 1: the GNN is data-limited, B2 much less

`--train-size N` trains on the first N puzzles of the training split's fixed
shuffle, so samples are nested and the validation subsample stays the same;
run names get `-n30k`, `-n300k`. Validation RMSE on the 30k subsample, G1 with
max + EMA, B2 with its tuned settings:

| training puzzles | B2 (3 seeds) | G1 | G1's lead |
|---|---|---|---|
| 30k | 287.3 ± 0.3 | 268.2 (1 seed) | 19.1 |
| 100k | 281.2 ± 0.1 | 246.0 ± 1.0 (3 seeds) | 35.2 |
| 300k | 276.3 ± 0.3 | 228.8 (1 seed) | 47.5 |

- G1 gains 17–22 points per tripling of the data, B2 only 5–6, so the graph
  model's lead grows with data. One G1 seed per size is enough here: the
  seed-to-seed spread is about 1 point.
- G1 at 300k (228.8) is within 1.3 points of fine-tuned B3 at 100k (227.5)
  and ahead of G2 at 100k (232.5). Its best epoch was 34; early stopping
  ended it at epoch 39 (of at most 40), after about 2.5 h. It predicts 26.6
  too low on average (bias −26.6, against −8.3 at 100k).
- The proposal retrains every model at the larger size if the models look
  data-limited. Which models to retrain at 300k is open for the team.

### 2026-11-03: milestone report updated with all 21 runs; the band figure follows it

- **Report:** the tables, the band figure, the abstract and the results text
  now come from the 21 milestone runs (max + EMA), and every claim was
  checked against `results/` and the code.
- **`run.py --analyze`:** the band figure (`results/analysis/val_band_rmse.png`)
  now draws the report's four models, B2, G1, G2 Forcing and fine-tuned B3,
  from their milestone runs (`BAND_FIGURE_MODELS` in `run.py`). Before, it
  drew the first sum / no-EMA runs of B1, B2, G0 and G1.
  `evaluate.plot_band_rmse` takes legend labels for this. Rerunning
  `--analyze` changed only the figure; the analysis tables came out
  byte-identical.
- **Duplicate counts in the `data.py` docstring:** with the solver-view
  (mirrored) key of the frozen splits, 59,629 puzzles in 21,229 sets
  (largest 106) share a position and solution. The old 47,134 in 17,594 sets
  counted exact copies only.
- Tests: a new one for the legend labels; the whole suite passes (71 tests).

### 2026-11-03: G0, G1, H1 and B3 milestone runs done (all 21 runs are in)

**Xinyu's part of the milestone rerun**, 3 seeds each: G0, G1 and H1 with
`--arch aggrmax --ema`, B3 and B3 from scratch with `--ema` (code at
`ba28190`). Validation RMSE on the 30k subsample, scored with `evaluate.py`:

| model | seed 0 | seed 1 | seed 2 | mean ± s.d. | 3-seed ensemble | bias |
|---|---|---|---|---|---|---|
| B3 fine-tuned (`b3-ema`) | 227.0 | 227.6 | 227.9 | **227.5 ± 0.5** | 225.1 | −47.5 ± 2.3 |
| G1 (`g1-aggrmax-ema`) | 247.1 | 245.5 | 245.4 | **246.0 ± 1.0** | 241.1 | −8.3 ± 4.4 |
| H1 (`g1-norule-aggrmax-ema`) | 250.4 | 250.1 | 249.7 | **250.1 ± 0.3** | 245.5 | −6.5 ± 4.6 |
| B3 from scratch (`b3-scratch-ema`) | 314.2 | 314.2 | 314.6 | **314.3 ± 0.2** | 309.7 | −48.1 ± 3.3 |
| G0 (`g0-aggrmax-ema`) | 360.8 | 361.1 | 361.1 | **361.0 ± 0.2** | 358.3 | +2.0 ± 3.3 |

- **Max + EMA helps G1 by 8.7 points** over the sum without EMA (254.7 ± 1.5),
  and EMA alone by 4.2 over `g1-aggrmax` (250.2 ± 1.8).
- **B3 fine-tuned is still the best model:** 5.0 points better than G2 Forcing
  (232.5 ± 0.8), and 2.1 between their ensembles (225.1 and 227.2).
- **H1 now costs G1 4.1 points,** against 2.3 in the first sum / no-EMA runs,
  and the gap is well beyond the seed spread.
- **Bias, following up the G2 note:** EMA doesn't push every model low. G1 went
  from −1.5 to −8.3 and B3 from scratch from −1.7 (one seed) to −48.1, but G0
  stays near zero, and B3 fine-tuned was already at −44.8 without EMA (one
  seed). B3's two models predict about 48 low, the largest bias in the table.
- Scored into the shared tables with `--evaluate`; `val_band_rmse.png` is
  unchanged, since it only draws B1, B2, G0 and G1 from their first runs.

### 2026-11-03: `--evaluate` and `--analyze` update the shared tables instead of rewriting them

Prediction files are not committed, so each machine has only its own runs,
but the tables in `results/` are shared. Until now both commands rewrote the
tables from the local files alone, so scoring on a machine with only some
runs would have dropped everyone else's results.
- Now the runs (and models) with prediction files on the machine are
  rescored, and every other recorded row (`results/metrics_val*.csv`) or
  model column (`results/analysis/val_by_*.csv`) is kept
  (`keep_unscored_rows` and `keep_unscored_columns` in `evaluate.py`).
- `metrics_val.csv` now keeps 4 decimals per run, so the summary comes out
  the same on every machine. No earlier number changed except one rounding
  tie (the GATv2 run's bias, 2.65 → 2.64).
- A model with only some of its seeds on a machine keeps its recorded
  ensemble and analysis columns, and a note is printed. The scatter figure is
  redrawn only where B2's and G1's seed-0 files exist.
- Checked: scoring from a copy that holds only the six G2 prediction files
  gives byte-identical tables to a full rescore with every file. New tests in
  `tests/test_evaluate.py`; the whole suite passes (70 tests).

### 2026-11-03: G2 milestone runs done (max + EMA), and two explorations

**G2 Forcing and G2 Random, 3 seeds each**, Jackie's part of the milestone
rerun (`--arch aggrmax --ema`, G1's tuned settings, code at `ba28190`).
Validation RMSE on the 30k subsample, scored with `evaluate.py`:

| model | seed 0 | seed 1 | seed 2 | mean ± s.d. | 3-seed ensemble |
|---|---|---|---|---|---|
| G2 Forcing (`g2-aggrmax-ema`) | 231.7 | 232.7 | 233.2 | **232.5 ± 0.8** | 227.2 |
| G2 Random (`g2-random-aggrmax-ema`) | 248.3 | 247.4 | 247.9 | **247.9 ± 0.5** | 242.0 |

- Both beat the first sum / no-EMA runs by 6–7 points (seed 0: G2 Forcing
  238.5, G2 Random 255.7).
- H2: Forcing beats Random by 15.4 points, about 20 times the seed spread. The
  gain comes from which moves the branches show, not from the extra positions.
- Both predict low on average (bias −23.6 ± 5.6 and −14.4 ± 5.8; the first
  runs, without EMA, were within 4 of zero). It costs only about 1 point of
  RMSE, but worth checking whether the other EMA runs show it too.
- Each run took 1.5–2 hours and stopped early (best epochs 15–22).
- Scored into the shared tables (`results/metrics_val*.csv`,
  `results/analysis/`); the prediction files and training logs stay local.

**Exploration 1: which relations the trained G1 relies on.** The three
`g1-aggrmax` checkpoints (sum of relations replaced by max, no EMA), with one
relation and its reverse removed at prediction time:

| removed | val RMSE | rise |
|---|---|---|
| nothing | 250.2 | — |
| x-ray | 251.9 | +1.7 |
| defends | 264.9 | +14.7 |
| attacks | 292.1 | +41.9 |
| all rule edges | 309.3 | +59.1 |
| all temporal edges (identity + move) | 507.8 | +257.6 |

- The trained model leans on attacks, then defends, and hardly on x-rays.
- But H1, trained without rule edges, lost only 2.4 points. H1 still gives
  every piece its rule counts (how many pieces it attacks, defends and x-rays,
  and how many do so to it), computed from the same edges. So knowing *which*
  pieces attack which adds little over knowing *how many*. Whether rule
  information as a whole matters is untested: that needs H1 without the count
  features too.
- Without temporal edges the model is lost (worse than B1): they carry the
  solution. Removing edges the model was never trained without exaggerates
  the damage, so these rises measure reliance, not value.

**Exploration 2: do square features help B2?** A cheap test of a
post-milestone idea: the graph has piece nodes only, while quiet moves,
zugzwang and pawn endgames are about squares (king escape squares, the path
of a passed pawn). Added 17 square features (king-zone control, escape
squares, passed pawns, distance to promotion) to B2, with B2's tuned settings
and 3 seeds:

| puzzles | count | B2 | B2 + squares | change |
|---|---|---|---|---|
| all | 30,000 | 281.2 | 279.1 | −2.1 |
| zugzwang | 292 | 334.2 | 325.8 | −8.4 |
| pawn endgame | 905 | 351.4 | 345.8 | −5.6 |
| sacrifice | 2,456 | 270.0 | 265.6 | −4.4 |
| mate | 6,732 | 248.5 | 244.5 | −4.0 |
| quiet move | 995 | 300.5 | 297.4 | −3.1 |
| pin | 2,221 | 282.7 | 279.7 | −3.1 |
| defensive move | 1,666 | 320.8 | 319.9 | −0.9 |
| fork | 4,192 | 268.6 | 267.7 | −0.9 |

- The gains are largest where the idea predicts (zugzwang, pawn endgames) but
  small overall. On zugzwang, G1 with max (332.1) is no better than plain B2
  (334.2), and B3 is at 242.8.
- The theme groups are small (zugzwang has 292 puzzles), so these need a
  bootstrap before anyone builds square nodes on them. For the team to
  discuss after the milestone.
- Both explorations were one-off scripts outside the package; they move into
  it if the results are reported.

### 2026-11-02: milestone rerun with max aggregation + EMA — who runs what

**Decision (team, 2026-11-02):** the milestone's numbers come from one
training setup for every model: relations combined by max (`--arch aggrmax`)
and an average of the weights (`--ema`, decay 0.999). Hyperparameters are
G1's tuned settings for the GNNs and the first-run settings for B3, not
retuned. B1 and B2 are unchanged. The earlier sum / no-EMA numbers stay as
the architecture and training-method comparison. Checked: the two options
combine correctly (a 2-epoch test through `run.py`; the averaged weights
beat the raw ones each epoch).

**The 21 runs, 3 seeds each, split completely between the two of us:**

| model | command: `uv run python run.py` + … + `--seed 0` / `1` / `2` | run names | who |
|---|---|---|---|
| G0 | `--model gnn --graph g0 --arch aggrmax --ema` | `g0-aggrmax-ema_seed*` | Xinyu |
| G1 | `--model gnn --graph g1 --arch aggrmax --ema` | `g1-aggrmax-ema_seed*` | Xinyu |
| H1 | `--model gnn --graph g1 --ablation norule --arch aggrmax --ema` | `g1-norule-aggrmax-ema_seed*` | Xinyu |
| B3 fine-tuned | `--model b3 --ema` | `b3-ema_seed*` | Xinyu |
| B3 from scratch | `--model b3-scratch --ema` | `b3-scratch-ema_seed*` | Xinyu |
| G2 Forcing | `--model gnn --graph g2 --branches forcing --arch aggrmax --ema` | `g2-aggrmax-ema_seed*` | Jackie |
| G2 Random | `--model gnn --graph g2 --branches random --arch aggrmax --ema` | `g2-random-aggrmax-ema_seed*` | Jackie |

**How to run**
- Run one model at a time, all three seeds, so each model is complete
  before the next starts.
- Each graph cache builds on its model's first run, in a few minutes. B3
  downloads Maia-2's weights on its first run (280 MB).
- The code needs Linux (WSL2 works): the graph caches are built with
  `fork`.

**Rules**
- Run from the latest `main` (code unchanged since `3351a8f`), and give the
  commit hash in the results commit message.
- Prediction files and training logs stay on the machine that made them;
  don't commit them.
- When a model's three seeds are done: `git pull`, then
  `uv run python run.py --evaluate` and `uv run python run.py --analyze`.
  Both update the shared tables in `results/` in place: they score the runs
  whose prediction files are on your machine and keep everyone else's
  recorded results. Commit the updated tables (`results/metrics_val*.csv`,
  `results/analysis/`) with a short PROGRESS entry and push right away. If
  the push is rejected: `git pull --rebase`; if `results/` conflicts, take
  main's version (`git checkout origin/main -- results/`), rerun both
  commands, then `git add results/` and `git rebase --continue`.
- Every model's seeds stay on one machine, and we don't report run times
  measured on different machines.

**After all 21 runs:** the shared tables hold every run, and the milestone
report's tables are updated from them (due Tue Nov 10).

### 2026-11-02: architecture exploration results (G1 variants)

- **Validation results** (30k subsample; each variant changes one thing in
  the tuned G1 model and keeps its settings; `results/metrics_val_summary.csv`):

  | model | runs | RMSE | MAE | parameters |
  |---|---|---|---|---|
  | G1 (relations summed) | 3 seeds | 254.7 ± 1.5 | 200.8 | 4,214,401 |
  | **`aggrmax`** (relations combined by max) | 3 seeds | **250.2 ± 1.8** | **196.8** | 4,214,401 |
  | `gatv2` (GATv2 attention per relation) | 1 | 253.4 | 199.6 | 3,114,241 |
  | `jk` (jumping knowledge) | 1 | 257.2 | 201.8 | 4,362,049 |

- **`aggrmax` is a real, modest improvement:** 4.5 points better.
  - Every one of its seeds (251.9, 250.4, 248.3) beats every G1 seed (253.0
    to 255.9).
  - With seeds averaged, it is better in every rating band and on 43 of 44
    themes with at least 200 puzzles; bishop endgames are the exception.
  - It costs no extra parameters or time.
  - Letting the strongest relation win, rather than adding all ten up, suits
    this task. Whether it becomes the main model is a team decision (made
    the same day: the milestone rerun combines relations by max; see the
    entry above).
- **`gatv2` ties with G1** using 26% fewer parameters, but its validation
  curve is noisier, and each epoch is only about 10% faster.
- **`jk` is worse overall** (one seed). It is better at the extreme bands
  but worse in the middle, and it trained slowly with a noisy curve.
- **`aggrmean` was skipped:** every graph carries all 10 relations, so the
  mean is the sum divided by 10, a near no-op.
- **Seed ensembles** (`results/metrics_val_ensembles.csv`, new with the EMA
  merge): averaging the three seeds' predictions per puzzle gives G1 245.1,
  `aggrmax` 243.1, H1 249.4, G0 360.3 and B2 280.6. The GNN seeds disagree
  enough that averaging three gains about 10 points; B2's seeds barely
  differ. Ensembles are reported next to the per-seed mean, never instead of
  it.
- **Two runs were interrupted by GPU errors and rerun:** the first `aggrmax`
  run, and seed 2's first attempt, which failed while tests were using the
  GPU at the same time. Rule: no other GPU jobs during training.

### 2026-11-02: architecture exploration running (G1, seed 0)

- **Running now**, one after another, about 15–20 min each.
  Each run changes one design choice of the tuned G1 model (254.7 ± 1.5)
  and keeps G1's tuned settings.
  - `g1-aggrmax_seed0` (`--arch aggrmax`): the 10 relations' outputs are
    combined by an element-wise maximum instead of a sum, so the strongest
    relation wins rather than all adding up.
  - `g1-gatv2_seed0` (`--arch gatv2`): GATv2 attention per relation instead
    of `TransformerConv`. Edge features enter only the attention scores
    there, not the messages, so this changes two things at once.
  - `g1-jk_seed0` (`--arch jk`): jumping knowledge. The input embedding and
    all three layers' outputs are concatenated and projected back to width
    192 before pooling.
- **Skipped:** `aggrmean`. Every graph carries all 10 relations, and a
  relation with no edges at a piece contributes zeros, so the mean is the sum
  divided by 10, a near no-op that the weights can learn to undo.
- **How to read the results:** one seed each, so only differences well
  beyond G1's seed spread (more than about 3 points) count; promising
  variants get seeds 1–2. All reuse G1's tuned settings, which slightly
  favors the default architecture. Parameter counts are reported with the
  results.

### 2026-11-02: weight averaging (`--ema`) and seed ensembles (branch `ema-ensemble`)

- **Why.** Validation RMSE moves by ±4–5 between epochs (G2 Forcing), and
  every GNN configuration peaks within 3–13 epochs, so early stopping picks
  a noisy best epoch. Two cheap ways to get a steadier predictor:
  - `--ema` (`gnn`, `b3`, `b3-scratch`): `train_model(..., ema_decay=0.999)`
    keeps an exponential moving average of the weights (`WeightAverage` in
    `tactigraph/train.py`). Validation, early stopping, the checkpoint and the
    predictions use the average; the trained weights' RMSE is logged next to
    it (`val_rmse_raw`), so one run shows both. Runs are named
    `g1-ema_seed0` etc., and default runs are unchanged.
  - `--evaluate` now also scores each model's **seed ensemble** (its seeds'
    predictions averaged per puzzle) in `results/metrics_val_ensembles.csv`.
    The existing files already give it for B2, G0, G1 and H1. It is a
    separate row: an ensemble of three models is a bigger predictor than
    one, so the main tables keep the per-seed mean ± s.d.
- **Tests:** the EMA update matches its formula; a run with `ema_decay`
  returns, checkpoints and scores the averaged weights; ensembles average per
  puzzle regardless of row order and reject files with different puzzles.
- **Partial run (on CPU, ~17 min/epoch, stopped being tracked at epoch 9):**
  `g1-ema_seed0` best val RMSE 252.4 (epoch 9) vs 255.1 for the same run's raw
  weights and 254.7 ± 1.5 for G1. The raw weights swing between epochs
  (263 at epoch 7, 278 at epoch 9); the average improved every epoch.
- **Still to run (GPU):** `g1-ema` seeds 0–2 to completion; then the two best
  models, G2 Forcing (238.5) and B3 (233.4), with `--ema`.

### 2026-11-02: graph-construction figures, drawn from the builder

- `uv run python run.py --figures` writes three figures to `results/figures/`
  (PDF for LaTeX, PNG for the blog), all computed from `puzzle_to_graph` on
  the Fig. 1 smothered mate. They are for the report's appendix and the
  blog.
  - `graph_positions`: the positions in G0, G1 and G2 (Forcing branches as a
    tree of small boards).
  - `graph_rule_edges`: the attacks, defends and x-ray edges inside s_1,
    right after Qg8+.
  - `graph_over_time`: the whole G1 graph, one row per piece and one column
    per position, with identity, hub and move edges and the position nodes.
- The edge colors pass the dataviz palette validator, and every edge type
  also has its own line style, so the figures work in print and for
  color-vision deficiency.
- `tactigraph/figures.py`, with `tests/test_figures.py`: the files are
  written, and the identity edges group the example's 43 node copies into
  its 9 pieces.

### 2026-11-02: G2 and H2 results (seed 0, G1's tuned settings)

- **Validation results** (the 30k subsample; the same 100k training puzzles).
  The other rows are scored from copies of their prediction files
  (`overnight-2` and `b3-maia2`), by the same `--evaluate`.

  | model | runs | RMSE | MAE | bias |
  |---|---|---|---|---|
  | G1, solution line | 3 seeds | 254.7 ± 1.5 | 200.8 | +0 |
  | **G2 Forcing** (checks, then captures) | 1 | **238.5** | **185.0** | −4 |
  | G2 Random (same branch counts) | 1 | 255.7 | 200.8 | −1 |
  | B3, Maia-2 fine-tuned (untuned) | 1 | 233.4 | 180.8 | −45 |

- **G2 Forcing gains 16 RMSE over G1.** That is the largest gain from any
  graph change so far.
  - It is better in every rating band (by 9–31) and at every solution
    length (by 6–17).
  - It beats fine-tuned B3 in the 1600–2000 band (213 vs 234), on one-move
    puzzles (186 vs 201), on sacrifices and on most mate themes. It is
    nearly unbiased (−4, against B3's −45).
  - It gains most on mating attacks (mate in 2 and 3, back-rank mates,
    about −25) and gains about −15 on quiet moves, zugzwang and pawn
    endgames. There it is still far behind B3 (+32, +79, +58). How the
    graph could represent these themes better was an open team decision at
    the time.
- **H2: the choice of moves is what matters, not the graph size.**
  - G2 Random has exactly as many alternatives at each decision as Forcing,
    so its graphs are just as large. It scores 255.7, level with G1, and is
    worse than Forcing on every theme.
  - This is also the proposal's shortcut check: the branch count alone
    explains none of Forcing's gain.
  - Random is better than G1 by about 5 on quiet moves, zugzwang and
    defensive moves (its branches are the only ones with quiet
    alternatives). That is small and within one-seed noise, but it points
    to the same themes as the gap above.
- **Training.** Forcing's validation RMSE kept improving, with epoch-to-epoch
  noise of ±4–5: best 238.5 at epoch 13, stopped after epoch 18. Random was
  best at epoch 13 and stopped after 18. Each run took 80–90 min at 4.3–5
  min per epoch, holding about 7 GB of graphs in RAM.
  - G2 Forcing may still be undersold by the shared stopping rule, and the
    learning rate stays constant (an open team decision at the time).
- **To do:** seeds 1–2 for both policies, and B3's tuning, before these go
  in a final table.

### 2026-11-02: G2 caches build in bounded memory

- **Problem.** The first full G2 build (100k training and 30k validation
  puzzles, Forcing) nearly ran out of memory. It was stopped before anything
  crashed.
  - The parts were built and saved in the main process, whose heap kept the
    freed tensors of earlier parts.
  - The training cache was loaded (5.3 GB) before the validation parts were
    built.
  - Each part's 12 workers were forked from that 11 GB process, and each
    added about 1 GB of its own.
- **Fix** (`load_or_build_graphs`): each part is built and saved in a
  short-lived child process (`_build_cache_part`), so the calling process
  never holds graphs, and its memory goes back to the system after every
  part.
  - A part that fails raises `RuntimeError` and leaves no cache behind (new
    test).
  - The child runs PyTorch on one thread. A forked child that inherits an
    OpenMP thread pool already in use deadlocks in its first parallel
    region, here the collation before saving. The full test suite hit this,
    because earlier tests had used PyTorch. The cache test now starts the
    thread pool first, and it deadlocks without the guard.
  - Measured with 12 workers: the main process stays at 3.0 GB while parts
    are built, and most of the memory stays free.
- **Also fixed:** `run.py --graphs` reported a cache's size from its
  single-file name, so it failed on caches saved in parts. It now adds up
  the parts.
- **Sizes:** a 10k-graph G2 part takes about 45 s to build with 12 workers
  and 0.53 GB on disk (compact storage). The 100k training cache is 5.3 GB,
  the 30k validation cache 1.6 GB.

### 2026-11-02: B3's first real runs (seed 0, untuned first-run settings)

- **Validation results** (the 30k subsample; the same 100k training puzzles).
  The other models' rows come from the tuned runs on `overnight-2`, whose
  prediction files were copied in and scored by the same `--evaluate`.

  | model | runs | RMSE | MAE | Spearman ρ | bias |
  |---|---|---|---|---|---|
  | B2, LightGBM | 3 seeds | 281.2 ± 0.1 | 225.6 | 0.69 | +2 |
  | G1, graph model | 3 seeds | 254.7 ± 1.5 | 200.8 | 0.77 | +0 |
  | **B3, Maia-2 fine-tuned** | 1 | **233.4** | **180.8** | **0.82** | **−45** |
  | B3 from scratch | 1 | 315.5 | 252.8 | 0.59 | −2 |

- **Reading.**
  - **Fine-tuned B3 is the strongest model** so far, 21 RMSE below G1. That
    fits its role as a strong pretrained reference: Maia-2 has learned from
    millions of human games, which G1 never sees.
  - **From scratch, B3 is 61 RMSE worse than G1**, although it has the same
    puzzles and 8× the parameters (33.3M against 4.2M). Without pretraining,
    the graph model is the better design.
  - **Where B3 beats G1 most:** zugzwang (−95), pawn endgames (−72),
    defensive moves (−47) and quiet moves (−47). Those are non-forcing
    solutions, where a human-move prior knows how surprising the right move
    is. The proposal expects G2's branches to help most on the same puzzles.
  - **Where it doesn't:** on one-move puzzles (201 vs 202) and mates in one,
    it ties with G1. It is worse than G1 in the 1600–2000 band (234 vs 222).
  - **Fine-tuned B3 under-predicts by 45 points on average,** from +87 in the
    800–1200 band to −403 above 2400. That is more than the other models'
    usual pull towards the mean. It is a single, untuned run, stopped
    early at epoch 3, so treat it as provisional.
- **Runs:** each epoch takes about 140 s (100k puzzles).
  - Fine-tuned: best at epoch 3, stopped after 8; 25 minutes.
  - From scratch: 10 epochs; 25 minutes.
  - Both overfit quickly (the training loss keeps falling, validation rises).
- **Still open for the team:** B3's tuning (about 20 GPU-hours per variant)
  and seeds 1–2.

### 2026-11-02: H1 (G1 without rule edges)

- **Result** (validation subsample, tuned G1 settings, 3 seeds): H1 scores
  **257.0 ± 1.6** RMSE (MAE 202.4), against G1's 254.7 ± 1.5.
- **Reading.** H1 keeps every node feature, including how many pieces each
  piece attacks, defends and x-rays; it only loses the message passing along
  those relations. That costs 2.3 RMSE, a small effect (about 1.5 seed
  standard deviations). Most of what G1 knows comes from the per-piece
  features (counts, mobility) and the temporal edges across the solution
  line. The rule edges add a little on top. The test sets, and more seeds,
  would show whether that small gap holds.

### 2026-11-02: milestone results: tuned G0 and G1, three seeds each

- **Validation results** (the 30k subsample; training on the 100k sample;
  `results/metrics_val_summary.csv`):

  | model | runs | RMSE | MAE | Spearman ρ |
  |---|---|---|---|---|
  | B1, training mean | 1 | 394.3 | 327.0 | – |
  | B2, LightGBM (tuned, 20 configurations) | 3 seeds | 281.2 ± 0.1 | 225.6 ± 0.1 | 0.69 |
  | G0, setup move only (tuned settings) | 3 seeds | 365.0 ± 0.5 | 297.3 ± 0.6 | 0.37 |
  | **G1, + solution line (tuned, 20 configurations)** | 3 seeds | **254.7 ± 1.5** | **200.8 ± 2.2** | **0.77** |

- **The two core comparisons of the proposal:**
  - **Seeing the solution helps:** G0 → G1 cuts RMSE from 365 to 255.
  - **Graphs beat graph summaries:** G1 beats B2 by 26.5 RMSE (9%) with the
    same information and the same tuning budget. That is far more than the
    seed spread (±1.5) or the spread of either search.
- **Where G1 wins** (`results/analysis/`; seeds averaged):

  | RMSE by band | 400–800 | 800–1200 | 1200–1600 | 1600–2000 | 2000–2400 | 2400+ |
  |---|---|---|---|---|---|---|
  | B1 | 821 | 511 | 178 | 265 | 615 | 920 |
  | B2 | 374 | 300 | 232 | 231 | 397 | 574 |
  | G0 | 642 | 442 | 218 | 263 | 564 | 837 |
  | G1 | **327** | **249** | 219 | **222** | **352** | **538** |

  - G1 is best at every solution length (1 ply: 202 vs B2's 208; 3: 250 vs
    278; 5: 268 vs 296; 7: 279 vs 307).
  - It is best on every theme with at least 200 puzzles except zugzwang
    (+3).
  - The largest gains are on intermezzos (−57), pins (−43), back-rank mates
    (−42), mates in 3 (−36) and kingside attacks (−36). One-move mates gain
    least (−7).
  - Every model still pulls predictions towards the mean (over-rating easy
    puzzles, under-rating hard ones), G1 the least.
- **Runs:** each takes 12–20 minutes. The seeds
  vary by ±1.5 RMSE. Repeating seed 0 gave 255.9 here against 254.8 in the
  search, so GPU non-determinism alone moves a run by about a point.
- **Next:** H1 (G1 without rule edges) is running with the same settings,
  then B3's first runs.

### 2026-11-02: GNN search finished (20 configurations on G1)

- **Result** (`results/tuning/gnn_search.csv`, per-trial histories in
  `results/tuning/gnn_trials/`; about 4.9 GPU-hours in all). Best
  five by validation RMSE:

  | trial | val RMSE | width | layers | feed-forward | dropout | weight decay | lr | schedule |
  |---|---|---|---|---|---|---|---|---|
  | 1 | 254.76 | 192 | 3 | on | 0.2 | 0.001 | 0.001 | none |
  | 15 | 255.73 | 192 | 3 | on | 0.1 | 0.0001 | 0.001 | none |
  | 13 | 257.16 | 128 | 4 | on | 0.1 | 0.01 | 0.001 | cosine |
  | 11 | 257.25 | 64 | 3 | off | 0.3 | 0.01 | 0.001 | cosine |
  | 5 | 257.38 | 192 | 3 | on | 0.3 | 0.0001 | 0.0003 | cosine |

- **Winner** (`results/tuning/gnn_best.json`, now used by every GNN run):
  width 192, 3 layers, the feed-forward block, dropout 0.2, weight decay
  1e-3, learning rate 1e-3, no schedule. That is 4,214,401 parameters, against
  2,201,601 in the first run.
- **The search is mostly flat.** 17 of the 20 configurations fall between
  254.8 and 261.2, much like B2's 281.3–285.0. The three worst (263.4, 267.8,
  267.8) are all the smallest model (width 64, 3 layers, no feed-forward
  block) with the slow learning rate 3e-4. Patterns:
  - The top two are both width 192 with 3 layers and the feed-forward block.
  - 3 layers do slightly better than 4, although the pilot's hop distances
    suggested 4.
  - Weight decay 0.01 tends to sit at the bottom.

  Every configuration peaks within 3–13 epochs, so the 100k training puzzles
  (and label noise) are probably the limit rather than the settings.
- **Next:** G1 and G0 with these settings, seeds 0–2 (running now), then H1.

### 2026-11-02: H1 and architecture variants ready to run

- **H1** (`--ablation norule`), from the proposal: G1 without the attacks,
  defends and x-ray edges, but with every node feature kept (including how
  many pieces each piece attacks or defends). It tests whether passing
  messages along chess relations helps, beyond knowing the counts. Its
  caches and 3 seeds are queued right after the tuned G0/G1 seeds.
- **Architecture variants** (`--arch`, our own extras after the proposal's
  experiments), each one change on top of the tuned G1 settings:
  - `aggrmean`, `aggrmax`: combine the relations' messages by mean or max
    instead of a sum;
  - `gatv2`: GATv2 attention per relation instead of the transformer
    convolution;
  - `jk`: jumping-knowledge readout.

  Tested (they train, and the default model is unchanged: still 2,201,601
  parameters); not run yet.
### 2026-11-02: baseline B3 implemented (on branch `b3-maia2`, merged into `main` 2026-11-02)

- **What landed** (on the branch `b3-maia2`):
  - `tactigraph/maia.py`: the Maia-2 + GRU core of the 2025 contest winner.
    - Every position of the puzzle's line (s₋₁ with the setup move, then the
      solution positions, up to 10) goes through Maia-2 exactly as Maia-2
      was trained: from the side to move, mirrored when Black is to move.
    - The bidirectional GRU (2 layers, hidden 512) reads, per position:
      Maia-2's 1024-d embedding; how surprised Maia-2's move and auxiliary
      heads are by the move played (their cross-entropies); and a move
      embedding.
    - A linear head predicts the rating, like the GNN. A small auxiliary
      cross-entropy term (weight 0.1) keeps Maia-2's move predictions from
      drifting during fine-tuning.
  - `run.py --model b3` fine-tunes the published Maia-2 weights;
    `--model b3-scratch` trains the same 33.4M-parameter network from
    scratch.
  - `maia2` is added to `pyproject.toml` with a torch override, because the
    package declares `torch<2.9` but runs correctly under our torch.
  - The shared training loop now also accepts models that return
    `(ratings, auxiliary_loss)`; GNN training is unchanged.
- **How it was checked** (`tests/test_maia.py`):
  - The board tensors and legal-move masks equal the `maia2` package's own
    preprocessing, for puzzles solved by White and by Black.
  - On the Fig. 1 puzzle, our forward pass reproduces maia2's own move
    probabilities and the numbers measured on 2026-10-12 (Qg8+ 45% at Elo
    1100, 84% at 1900).
  - A puzzle and its color-mirrored twin give identical inputs.
  - Batching does not change predictions.
  - **An independent reviewer** found no corrupting bug.
    - Our inputs match maia2's training pipeline in 24,188 of 24,188 positions
      (4,378 puzzles, including every castling, en passant and promotion
      puzzle in the training sample, under mirroring).
    - The GRU's final states equal per-puzzle unpadded runs, and batching
      leaves predictions unchanged.
    - The training loop is unchanged for the GNN.
    - Its fixes are in:
      - the whole line is used (a cap at 10 positions cut 0.4% of puzzles
        short);
      - the documentation now describes the surprise features exactly;
      - Maia-2's unused value head is left out of the parameter count.
- **Differences from G1 to report**, faithful to the original architecture:
  - B3 never sees the position after the last move, and gets no explicit
    capture, check or mate flags.
  - Through the auxiliary loss, it gets extra supervision from the solution
    moves that the GNN does not.
- **Smoke run** (2,000 training puzzles, 2 epochs, sharing the GPU with
  another job): it works end to end. Fine-tuned B3 reached 343 validation
  RMSE, from scratch 410. Measured about 400 puzzles/s, i.e. about 4 minutes
  per 100k-puzzle epoch.
- **Tuning:** `run.py --model b3 --tune` (likewise `b3-scratch`) runs the
  same kind of resumable 20-configuration search as the GNN: learning rate,
  weight decay, dropout, auxiliary weight, GRU size and schedule. **Compute
  warning:** one B3 trial takes about an hour, so a full
  search is about 20 GPU-hours per variant. The team should decide where to
  run it.
- **Not done yet:** real runs and B3's tuning, after the GNN's core runs. The provisional choices
  (10 positions, constant Elo 1500, auxiliary weight 0.1, learning rates) are
  listed for the team to confirm.
### 2026-11-02: G2 graphs with branches (on branch `g2-branches`, merged into `main` 2026-11-02)

- **What landed** (on the branch `g2-branches`):
  - `puzzle_to_graph(row, "g2", branch_policy="forcing" | "random")` adds the
    proposal's branches: at each solver decision, up to 3 wrong
    alternatives, each followed by up to 2 opponent replies.
    - **Forcing:** checks first, then captures by captured value, ties broken
      in UCI order.
    - **Random:** the same number of random legal moves, seeded by puzzle ID.
    - Both exclude the solution and any mating move.
    - Branch positions have their own rule edges, `alternative`/`reply` move
      edges, and identity edges to the position they branch from and to s₀.
  - `run.py --graph g2 [--branches random]`.
- **Pilot** (5k puzzles, Forcing), mean per graph:

  | | G1 | G2 |
  |---|---|---|
  | positions | 5.8 | 19.9 |
  | piece nodes | 103 | 356 |
  | edges (with reverses) | 573 | 2,264 |
  | build time | 3.2 ms | 12.4 ms |
  | memory | 29 KB | 106 KB |

  67% of connected piece pairs are more than 3 hops apart in G2 (53% in G1).
- **Memory.** A G2 cache for 100k + 30k puzzles would need about 14 GB at
  32-bit, and far more while building it in one go. New caches are therefore
  built in parts of 10k graphs and stored compactly (exact float16 features,
  int32 indices; converted back when read), which roughly halves memory.
  Existing G0/G1 caches are unaffected.
- **How it was checked:**
  - Fig. 1's branches match a hand derivation.
    - At s₀: Nf7+, with replies ...Rxf7 and ...Kg8.
    - At s₂: Nxg8, with replies ...Kxg8 and ...g5.
  - G2's main line equals G1 exactly. The refactored builder also reproduces
    6,000 cached G0/G1 graphs bit for bit.
  - Mating alternatives are never chosen, and Random matches Forcing's
    counts and is reproducible.
  - `check_graph` now covers branches (positions, moves, identity links,
    time steps) and passes for both policies, with mirror invariance, on the
    5k pilot puzzles (0 failures; Forcing adds 70,148 branch positions,
    about 14 per puzzle).
  - **An independent reviewer** re-implemented the branch rules and the
    branch encoding from the specification alone and found no bug.
    - Forcing matched exactly at all 32,061 decisions of 16,358 puzzles
      (62,696 alternatives, 118,982 replies, including checks that capture,
      underpromotions, en passant, stalemates and mating moves).
    - The Random checks all passed: same counts, legal, reproducible across
      processes, uniform.
    - All 3,910 G2 graphs compared were identical, with branch features,
      edges and identity links included.
    - G0/G1 graphs are unchanged from before G2.
    - Its wording notes are applied, and `describe_graph` now labels branch
      positions `b<k>@t<t>`.
- **Open for the team at the time:** ties are broken by UCI string
  order, as agreed, but this makes the promotion letters sort b < n < q < r.
  So underpromotions are picked before the queen promotion (80% of chosen
  promotions), and alphabetical order favors a-file moves among quiet checks
  and replies. A chess-aware tie-break (queen first, cheapest piece first)
  is an option before G2 is cached.
- **Not done yet:** G2's caches and runs (after the G1/G0/H1/B3 runs).

### 2026-11-01: the real cause of the training memory blow-up, fixed

- **Cause.** PyG's `InMemoryDataset.get` keeps a copy of every graph it has
  returned. With DataLoader workers, each worker gradually fills its own
  copy of the whole 3 GB training set. That is what exhausted memory earlier
  tonight; the earlier explanation in this log (workers copying the parent
  process's memory) was wrong.
- **Fix.** `PuzzleGraphs.get` now cuts each graph out of the collated
  tensors without caching it. Measured with 4 workers: memory stays flat
  (+2.9 GB over two epochs, against +1.5–2 GB more per epoch before).
- **Effect.** GNN training loads batches with 4 workers in parallel with the
  GPU (`LOADER_WORKERS` in `run.py`) instead of spending about 40 s per epoch
  in the main process. The GNN search was restarted to use it; no trial had
  finished yet.

### 2026-11-01: GNN search started, and a first error analysis

- **GNN search** (`uv run python run.py --model gnn --tune`):
  - 20 configurations, the same budget B2 got: dropout, weight decay,
    learning rate (with or without a cosine schedule), width 64/128/192, 3 or
    4 layers, and an optional feed-forward block. The grid leans towards
    regularization because the first G1 run overfit after 7 epochs.
  - It runs on G1; the winner is reused for G0 and every later GNN variant,
    as the team decided.
  - Each finished trial goes straight into `results/tuning/gnn_search.csv`,
    so an interrupted search resumes where it stopped. The winner goes to
    `results/tuning/gnn_best.json`, which later `--model gnn` runs pick up.
  - B2's search now uses the same configuration sampler and draws the same
    20 configurations as before.
- **Error analysis** (`uv run python run.py --analyze`, about a minute;
  `results/analysis/`). It is preliminary: G1 is still the single untuned
  run, against B2's 3-seed mean.
  - **Rating band** (`val_band_rmse.png`):
    - G1 is best in every band except 1200–1600, where B1 wins (178)
      because it always predicts the mean, which sits in that band.
    - All models over-rate easy puzzles and under-rate hard ones (G1's bias:
      +265 at 400–800, −512 at 2400+), i.e. they pull predictions towards
      the mean.
    - G1 does this less than B2; see the spread along the diagonal in
      `val_pred_vs_true.png`.
  - **Solution length:** G1 beats B2 at every length (1 ply: 199 vs 208;
    3 plies: 254 vs 278; 5: 272 vs 296; 7: 287 vs 307).
  - **Solver color:** Black 255 vs White 261 for G1, no real difference. As
    expected, since boards are mirrored.
  - **Themes** (at least 200 puzzles each): G1 beats B2 on every theme.
    - Largest gains: intermezzo −54, back-rank mate −49, **pin −40**,
      mate in 3 −31, kingside attack −31, quiet move −29.
    - Smallest: zugzwang −3, mate in 1 −10, skewer −10.
    - The pin result is a hint that the x-ray edges matter; H1 (G1 without
      rule edges) will test that.

### 2026-11-01: independent review of the graph encoding, and one fix

- **Review.** Three independent reviewers (separate Claude agents, each
  working from the written specification rather than from the code or our
  conclusions) checked the encoding:
  1. **By hand:** every edge and feature of the Fig. 1 puzzle in all five
     positions, and five real puzzles (including two where Black solves, en
     passant, an underpromotion and a pin) matched.
  2. **An independent re-implementation** written from the docstrings alone
     produced exactly the builder's graphs for G0 and G1 of all 130,000
     training and validation puzzles (260,000 comparisons), plus 92 hand-made
     adversarial cases.
  3. **An exhaustive sweep** of the 130k graphs, the caches (identical to
     fresh builds), batching (no edge crosses graphs, labels stay aligned),
     prediction files and leak control (no two puzzles in different splits
     have the same G1 graph) found no problem.
- **The one problem they found** (two reviewers independently): the
  "checking moves" mobility count was inflated for the side **not** to move
  whenever the side to move is in check. That side's moves are counted on a
  turn-flipped board, where the enemy king is already in check, so almost
  every move "gave check". In Fig. 1 after Qg8+, White's pawns had 2 checking
  moves each; the true number is 0.
  - It affected about 11% of piece nodes. Nothing was corrupted: labels,
    splits and the G1-vs-B2 comparison were unaffected, since B2 uses the same
    function.
  - **Fix:** a move now counts as checking only if it creates a new check,
    from the moved piece or by opening a line (`piece_mobility`). Nothing
    changes for the side to move.
  - Graphs and B2 features are versioned, so old caches are not reused:
    `BUILDER_VERSION = 2`, `FEATURE_VERSION = 2`. **Rebuild your caches**
    with `uv run python run.py --graphs --graph g1` (and `g0`).
- **Re-verified after the fix:**
  - The tests, plus the 5k gate.
  - Two of the reviewers' scripts, updated to the new definition, on all 130k
    puzzles: 0 mismatches.
  - New tests pin the corrected counts for Fig. 1 and a minimal case.
- **`check_graph` now also checks** rule edges and offsets against the board,
  identity edges against the piece tracking, move types and material balance,
  the value and time-step columns, both sides' mobility totals, and `y` and
  `puzzle_id`. The x-ray definition in the docs now says exactly what the
  code does: the target is the second piece on the line at any distance; the
  first may be any piece, kings included; never the slider's own king.
- **Results regenerated** (30k validation subsample; G0/G1 are still single,
  untuned runs):

  | model | RMSE before → after | MAE after | Spearman ρ |
  |---|---|---|---|
  | B1 | 394.3 (unchanged) | 327.0 | – |
  | B2, 3 seeds | 281.4 ± 0.3 → 281.2 ± 0.1 | 225.6 | 0.69 |
  | G0, seed 0 | 367.0 → 365.8 | 297.6 | 0.37 |
  | G1, seed 0 | 259.1 → 258.4 | 202.6 | 0.75 |

  The changes are within seed noise. G1 still beats B2 in every rating
  band (`results/metrics_val_bands.csv`).

### 2026-11-01: first results on the validation subsample (B1, B2, G0, G1)

- **What landed.**
  - Baseline B2 (`tactigraph/baselines.py`): LightGBM on 125 features. 55
    are hand-crafted: solution length and move kinds, the setup move,
    material and piece counts, and legal, safe, checking and capturing moves
    at s₀ and over the solver's decisions. The other 70 are sums and maxima
    of the G1 graph's node features.
  - The GNN (`tactigraph/model.py`) and the shared training loop
    (`tactigraph/train.py`), with tests in `tests/test_model.py` and
    `tests/test_baselines.py`.
  - Commands: `run.py --model b2 --tune`, `--model b2 --seed k` and
    `--model gnn --graph g0|g1 --seed k`.
- **Results** (`uv run python run.py --evaluate`; the 30k validation
  subsample; training on the 100k sample):

  | model | runs | RMSE | MAE | Spearman ρ | bias |
  |---|---|---|---|---|---|
  | B1, training mean | 1 | 394.3 | 327.0 | – | +3 |
  | B2, LightGBM | 3 seeds | 281.4 ± 0.3 | 225.9 ± 0.2 | 0.69 | +2 |
  | G0, setup move only | seed 0 | 367.0 | 299.3 | 0.37 | +32 |
  | **G1, + solution line** | seed 0 | **259.0** | **204.4** | **0.75** | +5 |

  RMSE by rating band (`results/metrics_val_bands.csv`):

  | band | puzzles | B1 | B2 (seed 0) | G0 | G1 |
  |---|---|---|---|---|---|
  | 400–800 | 421 | 821 | 375 | 664 | 329 |
  | 800–1200 | 6,449 | 511 | 300 | 470 | 261 |
  | 1200–1600 | 9,841 | 178 | 232 | 245 | 226 |
  | 1600–2000 | 9,055 | 265 | 231 | 242 | 227 |
  | 2000–2400 | 3,923 | 615 | 397 | 531 | 349 |
  | 2400+ | 311 | 920 | 577 | 811 | 523 |

- **What it says so far.** These are first runs, not tuned results.
  - **G0 vs G1:** seeing the solution line cuts the error from 367 to 259.
    The setup move alone tells the model little.
  - **G1 vs B2:** the graph model beats the graph-summary baseline by 22 RMSE
    with the same information. It wins in every rating band, by the most at
    the extremes (2000–2400: 349 vs 397; 400–800: 329 vs 375).
  - **Every model is worst at the extremes**, where few puzzles exist. This
    is the limitation we expected.
  - **G1 overfits quickly.** The best epoch is 7 of 12; after it the training
    loss keeps falling while the validation RMSE rises. More regularization
    (dropout, weight decay), a learning-rate schedule or more training data
    are the obvious things to tune. G0 peaks at epoch 4.
  - **B2 is well tuned:** all 20 search configurations land between 281.4
    and 285.2.
- **Settings of these GNN runs** (`GNN_SETTINGS` in `run.py`, provisional):
  - Hidden width 128, 4 layers, 4 heads, dropout 0.1.
  - AdamW with learning rate 1e-3 and weight decay 1e-4; batches of 128.
  - At most 40 epochs, patience 5.
  - 2,201,601 parameters, the same for G0 and G1.
  - About 86 s per epoch; 13–17 minutes per run.
- **Still to do for the milestone table:** seeds 1 and 2 for G0 and G1, after
  the team agrees on the GNN tuning budget (20 configurations, like B2).
- **Good to know.**
  - Training assembles batches in the main process. Forked DataLoader
    workers copied the parent's memory, and memory ran out within two
    epochs.
  - Running the CPU tests next to a GPU training run overloaded the CPU.
    The model tests now use 4 CPU threads; avoid running CPU-heavy jobs side
    by side.

### 2026-11-01: pilot on 5k puzzles, and cached graphs

- **Pilot** (`uv run python run.py --pilot`, about 1 minute; full table in
  `results/pilot_graphs.csv`). These are the first 5,000 puzzles of the
  training sample; medians, with 95th percentiles in brackets:

  | | positions | piece nodes | edges (with reverses) | build time | memory per graph |
  |---|---|---|---|---|---|
  | G0 | 2 | 38 [56] | 156 [284] | 1.9 ms | 9.6 KB |
  | G1 | 5 [9] | 100 [172] | 540 [1,094] | 3.1 ms | 29 KB |

  - Build times are for one process. With 12 processes, 5k G1 graphs take
    6 s.
  - Per G1 graph (means): 30 attack, 90 defend, 30 x-ray, 131 identity and 5
    move edges, plus as many reverse edges.
  - **Hop distances.** Among pairs of piece nodes connected at all, 53% of G1
    pairs (32% in G0) are more than 3 hops apart, and 27% more than 4.
    Following a rule set before the pilot ("4 layers if more than 10% are
    beyond 3 hops"), the first runs use **4 layers**. This is provisional;
    the tuning can revisit it. On average 10% of G1 piece pairs are not
    connected at all, typically pieces with no attack or defense relation
    in any position.
- **Graph caches.** `uv run python run.py --graphs --graph g1` (and `g0`)
  builds the graphs of the 100k training sample and the 30k validation
  subsample and caches them under `cache/graphs/` (gitignored):
  - G1: 2.9 GB + 0.9 GB, about 3.5 minutes with 12 processes.
  - G0: 1.0 GB + 0.3 GB, about 2.5 minutes.
  - Training loads a cache in seconds.
  - **Memory warning:** building the 100k G1 graphs peaked at about 15 GB of
    RAM, because all graphs are held in memory before they are collated.
    A larger training sample, or the test sets (300k and 510k puzzles),
    needs building in chunks first.

### 2026-11-01: graph builder for G0 and G1, with tests

- **What landed.** `puzzle_to_graph(row, "g0" | "g1")` in
  `tactigraph/graphs.py` builds the solver-view graph described in the
  proposal. The module docstring documents every node and edge feature. The
  details the team settled on 2026-11-01:
  - **Solver view.** When Black solves, all boards and moves are mirrored
    first, so the solver always plays White's pieces up the board. A puzzle
    and its color-mirrored twin give identical graphs (`side` = 1 marks the
    solver's pieces).
  - **Rule edges** (attribute: Δfile, Δrank, target minus source):
    - `attacks` uses python-chess's attack sets: pins are ignored, pawns attack
      diagonally, and an attack on the king is a check.
    - `defends` never points into a king.
    - `xray` goes from a bishop, rook or queen to the piece right behind the
      first piece on its line, either color, except the slider's own king.
  - **Temporal edges** point forward in time:
    - `identity` links each piece copy to its next copy, plus the s₀ copy to
      every later copy, deduplicated. Any two copies are at most two hops
      apart. Castling moves the rook along its identity edge, and a promoted
      pawn keeps its identity.
    - `move` has one edge per move (the king's, for castling), carrying the
      move type, capture, captured value, check, mate and material balance.
  - **Reverse relations** negate offsets, so attributes always mean target
    minus source. Move features are copied unchanged.
  - **New node features: mobility.** Each piece gets its legal, safe and
    checking moves. Pieces of the side not to move are counted as if it were
    their turn. `NODE_DIM` is now 35. `puzzle_to_graph(..., mobility=False)`
    zeroes these columns, for an ablation.
  - `describe_graph(graph)` lists every edge in words, and
    `uv run python run.py --describe <puzzle id>` prints the board plus that
    listing. `check_graph(graph, row)` re-checks a graph against
    python-chess.
- **How it was checked** (`tests/test_graphs.py`, `uv run pytest`). Nothing
  gets cached or trained until all of these pass, and they all pass:
  1. **The proposal's Fig. 1 puzzle**, completed into a legal puzzle
     (`5rk1/6pp/4Q2N/8/8/8/6PP/6K1 b`, moves `g8h8 e6g8 f8g8 h6f7`). Every
     attack, defend and x-ray edge of all five positions is written out by
     hand in the test, along with the four moves and the identity links.
     Please check the hand derivation in `FIG1_RULE_EDGES`; the graph matches
     it exactly.
  2. **Castling, en passant and promotion**, on small constructed puzzles.
  3. **On the 5k pilot puzzles, G0 and G1:**
     - The board rebuilt from the node features equals python-chess's board,
       square for square.
     - Every move edge matches its move's squares and flags.
     - The degree features match the edges, and reverse edges are exact flips.
     - Copies of a piece are at most two hops apart.
     - Per-piece legal and checking moves add up to python-chess's totals.
     - Every mirrored twin gives the identical graph.
  4. **An independent re-implementation** of attacks, defends and x-rays from
     plain board geometry, with no python-chess attack tables, produces exactly
     the builder's edges on all 5k pilot puzzles.
  5. **Deliberately broken builders are caught:** defending into the king,
     x-rays into one's own king, no x-rays, mobility counting king captures,
     no checking moves, and a wrong en-passant capture.
  6. **Five real puzzles were read edge by edge** against the board. Run
     `uv run python run.py --describe <id>` to see them:
     - `nMU7n`: Black castles queenside; the rook follows its identity edge.
     - `mY0uN`: en passant.
     - `fZEAu`: promotion, Black to solve.
     - `8APeC`: a pin, Black to solve.
     - `4bi4k`: the back-rank x-ray Rd1 through d5 to d8.
- **Good to know.** Building one G1 graph takes a few milliseconds of
  python-chess work (the pilot will measure it). G2 raises
  `NotImplementedError` for now. `make_dummy_graph` follows the new feature
  layout.

### 2026-11-01: evaluation code and baseline B1

- **What landed.**
  - `tactigraph/evaluate.py` defines the prediction file format
    (`write_predictions`, `read_predictions`) and the metrics: RMSE, MAE,
    Spearman's rho, bias (mean of prediction minus truth), and RMSE by
    400-point rating band. `summarize_runs` averages runs that differ only in
    their seed (`g1_seed0`, `g1_seed1`, ... → `g1`). `label_noise_diagnostics`
    gives RMS(RD) and the RMS rating change between snapshots.
  - Baseline B1 (`tactigraph/baselines.py`, `predict_training_mean`).
  - `run.py --model b1` writes `results/preds/b1_seed0.csv`;
    `run.py --evaluate` scores every file in `results/preds/` on the 30k
    validation subsample and writes `results/metrics_val*.csv`.
  - `tests/` with pytest (`uv run pytest`); `pytest` is in the dev
    dependency group, so `uv sync` installs it.
- **B1 on the frozen splits.** The training-sample mean is 1548.0.
  - On the 30k validation subsample: RMSE 394.3, MAE 327.0.
  - On the full validation set (300,955 puzzles), as a one-off check: RMSE
    394.7, MAE 327.3, the same as the number computed by a throwaway script on
    the old splits.
  - By rating band on the subsample (puzzles, RMSE): 400–800: 421, 821;
    800–1200: 6,449, 511; 1200–1600: 9,841, 178; 1600–2000: 9,055, 265;
    2000–2400: 3,923, 615; 2400+: 311, 920.
- **Good to know.** A prediction file must cover every puzzle of the set it
  is scored on (the scorer raises otherwise), and extra rows are ignored, so
  one file can later hold validation and test predictions. Prediction files
  are not committed yet; the metric tables are.

### 2026-11-01: filters settled, splits frozen (mirrored duplicate check)

- **Decisions.** The team settled the open data questions:
  - Keep rating deviation ≤ 80; no play-count filter. Every kept puzzle
    already has at least 29 attempts.
  - "The September 2025 snapshot" is the 4 September 2025 upload
    (`c9eca7483e39`), as the code already assumed.
  - Every model trains on the same 100k training sample and is tuned and
    early-stopped on the same **30k validation subsample**
    (`tactigraph.data.TRAIN_SAMPLE`, `VAL_SAMPLE`). With about 395 points of
    rating spread, RMSE on 30k puzzles is precise to about ±1.6, below the
    seed-to-seed noise. The test sets are scored once, at the end.
  - The graphs will show every puzzle from the solver's side: when Black
    solves, the board is mirrored (colors swapped, ranks flipped). See the
    next point for what that means for the splits.
- **What changed in the code.** The duplicate check now compares puzzles from
  the solver's side too, so a puzzle and its color-mirrored twin, which get
  identical graphs, always land in the same split. Before, 5,511 kept puzzles
  had a mirrored twin in another split (about 0.25% of each test set).
  - The split table's file name now carries a version
    (`..._tactigraph-v1_v2.parquet`). Your old table is simply ignored, and
    the first `uv run python run.py --data` builds the new one (about 3
    minutes); you can delete the old file.
  - The hash salt is unchanged, so only the merged groups moved: 6,921
    puzzles changed split, 3,699 of them kept by the filter. Most moved to
    `excluded`, because mirrored copies of new puzzles now count as
    duplicates. The 100k training sample keeps 99,891 of its old puzzles.
  - Checked: no game ID, no duplicate key (solver's side) and no old
    real-orientation key appears in two splits; the sampling order is
    unchanged.
- **Split sizes now** (filter: rating deviation ≤ 80):

  | split | all puzzles | kept by the filter | mean rating (s.d.) of kept |
  |---|---|---|---|
  | `train` | 4,234,976 | 2,403,229 | 1548 (395) |
  | `val` | 530,140 | 300,955 | 1548 (395) |
  | `test_indist` (in-distribution test) | 529,163 | 300,811 | 1547 (395) |
  | `test_new` (primary test) | 791,075 | 509,595 | 1450 (437) |
  | `excluded` | 15,606 | 8,265 | |

### 2026-10-28: no final notebook; the repo is the code deliverable

- **Decision.** The repo, not a notebook, is the code deliverable; the blog
  post links to it.
- **What changed.**
  - The README has a "Reproducing the results" section: one row per step,
    with its `run.py` command, what it writes and its status. Fill in your
    row when a step lands.
  - The code rules that only served pasting modules into a notebook are gone
    (unique top-level names across modules, avoiding
    `if __name__ == "__main__":`). Docstrings on every module, class and
    function stay, since readers now learn the code from the repo itself.
  - `notebooks/` is renamed `scratch/`, since it is everyone's personal
    scratch space for notebooks, scripts and drafts; nothing in it is ever
    committed. Move any local files you had in `notebooks/` over.

### 2026-10-28: report drafts stay outside the repo

`writeup/` is gitignored, so report drafts never enter this repository.

### 2026-10-12: data pipeline and provisional splits

- **What landed.** `tactigraph/data.py` downloads the puzzles at two pinned
  Hugging Face commits, assigns every puzzle to a split, and applies the
  filters. `uv run python run.py --data` runs it (about 1.4 GB of downloads
  and a few minutes, once) and writes `results/data_split_sizes.csv` and
  `results/data_rating_histograms.png`. The README shows how to use it from
  code.
- **Split sizes** with the proposal's filter (rating deviation ≤ 80):

  | split | all puzzles | kept by the filter | mean rating (s.d.) of kept |
  |---|---|---|---|
  | `train` | 4,238,514 | 2,405,169 | 1548 (395) |
  | `val` | 530,626 | 301,189 | 1548 (395) |
  | `test_indist` (in-distribution test) | 529,695 | 301,045 | 1547 (395) |
  | `test_new` (primary test) | 791,075 | 509,595 | 1450 (437) |
  | `excluded` | 11,050 | 5,857 | |

- **The splits are provisional.** Please don't build shared caches or report
  numbers on them until the open decisions below are settled. Changing a filter
  later is safe by design: splits are assigned first, from a hash of the game
  ID, and filters only remove puzzles afterwards. The 100k training set is a
  sample; larger ones contain it (`select_puzzles(puzzles, "train", n=...)`).
- **What the data showed.**
  - **Every puzzle comes from a different game** (6,100,960 puzzles, 6,100,960
    game IDs). Splitting by game ID is therefore the same as splitting at
    random, and does not prevent leaks by itself.
  - **The same puzzle does occur several times.** 47,134 puzzles (17,594 sets,
    the largest of 61) share the position after the setup move and the
    solution with another puzzle, mostly endgames and opening positions. The
    pipeline keeps each set in one split. Older puzzles that duplicate a new
    one are dropped (the `excluded` row), so the primary test set cannot leak
    into training.
  - **The filter keeps 58% of the puzzles and removes the extremes.** It keeps
    1% of the puzzles rated below 600, 1% of those rated 2600 to 2800, and 2 of
    the 18,875 rated above 2800. Kept ratings run from 423 to 2811, with a
    standard deviation of 395 among the older puzzles; unfiltered ratings run
    from 399 to 3322 with a standard deviation of 548. A model that always
    predicts the training mean therefore scores an RMSE of about 395 on the
    in-distribution test set, not 550.
  - **The threshold sits on a steep part of the distribution.** Rating
    deviations bunch between 74 and 80 (the median is 79). Lowering the
    threshold from 80 to 79 removes 251k puzzles; raising it to 81 adds 201k.
  - **New puzzles are rated about 100 points lower** than older ones and are
    more spread out (right panel of the histogram figure). The primary test
    set is a real distribution shift.
  - **Label noise.** Among kept puzzles the RMS rating deviation is 77. For
    the 2.82M puzzles settled in both snapshots, ratings moved by 67 points
    RMS in a year. The 6,662 pairs of identical kept puzzles differ by 130
    points RMS, which corresponds to noise of about 92 points in each rating.
    That figure comes mostly from endgames and opening positions, so it may
    not hold for typical puzzles.
- **Open decisions.**
  - The filters: the rating-deviation threshold, and whether to add a
    play-count filter (`select_puzzles` takes `max_rd` and `min_plays`).
  - Which Hugging Face commit "the September 2025 snapshot" means. The code
    uses the upload of 4 September 2025 (`c9eca7483e39`), the only one that
    month.
  - How much of the validation and test sets to use. With 100k training
    puzzles they are 3 to 5 times larger than the training set, and every
    evaluated puzzle needs a graph.
- **Good to know.**
  - `GameId` holds more than the game ID, e.g. `787zsVup/black#48`; the game
    ID is its first 8 characters.
  - The cached split table (`data/splits/`) is 108 MB, over GitHub's file
    limit. The released version will need to be slimmer.
  - The table uses pandas' pyarrow dtypes to fit six million rows in about
    1.3 GB. Use `.to_numpy()` for arrays and `.tolist()` on `Themes`.

### 2026-10-12: baseline B3 is now Maia-2

- **Decision.** B3 changes from GlickFormer to the Maia-2 + GRU network at the
  core of the 2025 contest winner. It is run two ways: fine-tuned from
  pretrained weights (a strong pretrained reference) and trained from scratch
  (a non-graph control). GlickFormer moves to the end of the stretch list. The
  proposal draft was edited to match.
- **Why.** GlickFormer placed 11th in the 2024 contest and has no public code,
  so it is neither the strongest available reference nor cheap to reproduce
  faithfully. Maia-2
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
  - Training speed: about 1,300 puzzles per
    second (128 puzzles of 5 positions per step, mixed precision, 1.5 GB of GPU
    memory). That is roughly 1.3 minutes per epoch of 100k puzzles, counting
    model time only.
  - Not checked: installing it in a hosted notebook environment.
- **Good to know.** Maia-2 was not trained on the first 10 plies of a game, so
  its outputs on opening positions are unreliable. On the puzzle in the
  proposal's Fig. 1 it gives the solution Qg8+ 45% at a 1100 rating and 84% at
  1900, with the tempting Nf7+ at 32% and 11%.

### 2026-10-12: repo setup

- Created the repo on GitHub with a README, the Python `.gitignore` and an MIT
  license (`a9b5702`).
- Added the project scaffold and the pinned environment (`c999699`):
  - `pyproject.toml` and `uv.lock`: Python 3.13 with versions pinned to
    a common hosted runtime of the time; torch comes from the CUDA 12.8
    index on Linux and Windows.
  - `tactigraph/`: a stub for each module, plus the graph schema and a working
    `make_dummy_graph()` in `graphs.py`, so the model can be built before the
    real graph builder exists.
  - `run.py`: parses `--model`, `--graph` and `--seed`; no model is wired in
    yet.
- Checked the environment on a CUDA GPU: `uv sync` installs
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
