# Diagnostic experiments

Two one-question scripts behind statements in the blog post. Unlike the steps
of `run.py`, they train no reported model: they reuse the package's functions
and the saved runs to answer a single question each, and write their tables
to `results/experiments/`. Both read only the training sample and the
validation subsample; the test sets are never touched. The module docstring of
each script gives the full method.

**`b2_maia_moves.py`: do Maia-2's move probabilities explain B3's lead on quiet
moves?** The fine-tuned Maia-2 baseline (B3) beats the graph models most on
quiet moves, defensive moves, zugzwang and pawn endgames. The script adds to
B2's features 15 numbers from frozen Maia-2 (the log-probability of the
solver's first, least likely and average move, of the setup move and of the
opponent's average move, each at 1100, 1500 and 1900 Elo), retrains LightGBM
with B2's tuned settings on three seeds, and compares it with plain B2 overall
and per theme, next to G2 and B3. Run `uv run python experiments/b2_maia_moves.py`
(or add `--dry-run` for a plumbing check on 2,000 / 1,000 puzzles on the CPU
that writes nothing). It needs B2's three runs (`run.py --model b2 --seed k`)
and `run.py --analyze`. Output: `results/experiments/b2_maia_moves.csv`
(metrics per feature set and seed) and `b2_maia_moves_themes.csv` (RMSE per
theme). It takes a few minutes: computing Maia-2's move probabilities for the
130,000 puzzles takes about three minutes on a GPU (much longer on a CPU) and
is cached under `cache/maia_moves/`; each LightGBM fit takes under a minute on
the CPU.

**`bias_check.py`: is the models' average offset a property of the trained
models or of the data?** The trained models rate validation puzzles too low on
average. The script loads nine saved checkpoints (`GNN_RUNS` and `B3_RUNS` in
the script: G1 at 300k and 30k training puzzles, seed 0 each, and at 100k
without weight averaging, seeds 0 and 1; G2 at 300k, seed 0, and at 100k,
seeds 0–2; B3 at 300k, seed 0) and measures the mean signed error and
RMSE on the validation subsample and on the first 30,000 training puzzles,
which every run trained on. The same offset on both means it belongs to the
trained model. For B3 it also re-estimates the BatchNorm statistics of Maia-2
with the final weights and scores again. Run
`uv run python experiments/bias_check.py`; it needs those runs' checkpoints in
`checkpoints/`. Six of the nine are in the release's `test_checkpoints.zip`
(see "Released artifacts" in the main README); the other three
(`g1-aggrmax-ema-n30k_seed0`, `g1-aggrmax_seed0` and `g1-aggrmax_seed1`) are
retrained with steps 8 and 9 of the README's reproduction table. Output:
`results/experiments/bias_check.csv` (bias and RMSE per run, condition and
split; the committed file holds the reported result). It needs a GPU in
practice and takes about ten minutes when the G1 and G2 graph caches already
exist; building missing caches adds several minutes of CPU work.
