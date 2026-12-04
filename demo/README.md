# Demo puzzles

`puzzles.csv` holds the 1,300 chess puzzles that `run.py --demo` trains and
evaluates on, so the whole pipeline can be checked on a CPU in a few minutes
without downloading the full data (see `tactigraph/demo.py`).

## What the file is

- **1,000 training and 300 validation puzzles** from the Lichess puzzle
  database, as published on Hugging Face (`Lichess/chess-puzzles`, revision
  `bde6256fd0fb`, the revision every experiment uses).
- They are the first 1,000 puzzles of the project's 100,000-puzzle training
  sample and the first 300 of its 30,000-puzzle validation subsample, so they
  pass the same filter (rating deviation at most 80) and come from the same
  splits as the reported runs. No test-set puzzle is included.
- One row per puzzle, training puzzles first, with the columns:

  | column     | meaning                                                                                  |
  |------------|------------------------------------------------------------------------------------------|
  | `PuzzleId` | Lichess puzzle ID (`https://lichess.org/training/<PuzzleId>`)                            |
  | `split`    | `train` or `val`                                                                         |
  | `Rating`   | the puzzle's Glicko-2 rating, the target                                                 |
  | `FEN`      | the position before the opponent's setup move                                            |
  | `Moves`    | the setup move, then the solution, in UCI notation, separated by spaces                  |
  | `Themes`   | Lichess theme tags, separated by spaces (used for error analysis only, never as input)   |

  The other Lichess columns (play counts, popularity, rating deviation, game
  links) are left out: the models never use them.

## How it was made

```
uv run python run.py --demo --rebuild-sample
```

This calls `make_demo_sample(load_puzzles())` from `tactigraph/demo.py`, which
needs the full data (`run.py --data`). Because the training sample and the
validation subsample are fixed by a hash (see `tactigraph/data.py`), rebuilding
gives the same file on every machine.

## Licence

The Lichess puzzle database is released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (public domain),
and so is this extract.
