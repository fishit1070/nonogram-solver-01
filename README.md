# Nonogram solver — make.fun nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/fishit1070/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/fishit1070/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

## Solver

Single-file Node 22 solver (`main.ts`, no dependencies) for the
nonogram-solver-01-run-20261202 bounty: 10 puzzles per set, 100,000 points
per puzzle whose grid satisfies every row and column clue.

How it works:

- **Exact line propagation.** Each row/column is solved with a DP over the
  block automaton: forward/backward reachability over line states yields
  exactly the cells that are filled (or empty) in *every* valid completion
  of that line. Forced cells are applied, crossing lines re-queued, iterated
  to a fixpoint. A line with zero completions is a contradiction.
- **Line-branching search.** When propagation stalls, the solver branches on
  the row or column with the fewest completions (> 1, enumeration capped),
  tries each completion with propagation + recursion, and backtracks on
  contradiction. If every line has too many completions it falls back to
  branching on a single cell.
- **Bounded probing.** At the top level, tentatively setting an unknown cell
  and propagating both values forces the cell when one side contradicts.
- **Time management.** One global deadline (~52 s from process start, grader
  wall is 60 s for all 10 puzzles). Each puzzle gets a soft slice of the
  remaining budget (large 60+ puzzles protected); on slice expiry the solver
  writes its current best-effort grid and moves on so later puzzles still
  score.
- **Self-verification.** Every finished grid is checked against all row and
  column clues before writing; on any mismatch it falls back to an all-`.`
  grid of the correct size. Malformed input never crashes the run — each
  instance still gets a correctly-sized `solution.txt` when its size is
  known.

## Run

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output node main.ts
```

Input: `<input>/<id>/puzzle.txt` — first line `<width> <height>`, then
height row-clue lines, then width column-clue lines (`0` = empty clue).
Output: `<output>/<id>/solution.txt` — height lines of exactly width
characters (`#` filled, `.` empty).
