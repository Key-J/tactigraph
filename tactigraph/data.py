"""Dataset download, filtering and splits (owner: A).

Planned contents:

* Download the Lichess puzzle database from Hugging Face
  (``Lichess/chess-puzzles``), with labels pinned to revision ``bde6256``
  (7 September 2026) so everyone trains on identical ratings.
* Keep puzzles with rating deviation RD <= 80; report rating histograms before
  and after the filter.
* Primary test set: puzzles absent from the September 2025 snapshot, with
  their 2026 labels.
* Older puzzles: 80/10/10 train / validation / in-distribution test, split by
  the 8-character game ID, with checks that no game and no FEN-solution pair
  spans two splits.
* A 5k-puzzle pilot subset and the 100k-puzzle starting training set.

``NbPlays``, ``Popularity`` and RD are never model inputs; themes are used for
error analysis only.

Downloads and derived tables go under ``data/`` (gitignored).
"""
