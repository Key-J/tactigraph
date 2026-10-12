"""Baseline B3: GlickFormer, retrained on our splits (planned for after the milestone).

GlickFormer (Milosz & Kapusta 2024, arXiv:2410.11078) is a transformer over up
to 5 boards along the solution.

Planned contents:

* Board-plane encoding: each board is a 16x8x8 binary tensor (12 piece
  channels + 4 marking the from/to squares of the previous and next move),
  mirrored when Black is to move.
* The model: a transformer with a factorized temporal encoder over the boards.

It trains through the shared loop in ``tactigraph.train`` and writes the same
prediction CSV as every other model.
"""
