# nonogram-solver-01-run-20261202

A nonogram solver for the make.fun competition `nonogram-solver-01-run-20261202`.

## How it works

`main.ts` (Node 22, no dependencies) reads `/input/<id>/puzzle.txt` for the
ten instances and writes `/output/<id>/solution.txt` for each:

1. **Exact line solving** — forward/backward placement DP over each row and
   column, iterated to a fixed point.
2. **Probing** — single-cell probing (both values tried with propagation) and
   line-placement probing for lines with few feasible placements, until a
   round settles almost nothing.
3. **Search** — depth-first search that branches on whole lines (every
   feasible placement of the most constrained line) and falls back to the most
   balanced single cell when a line has too many placements.

All budgets are counted in line solves, never the wall clock, so two runs on
the same set write byte-identical outputs.

## Local check

```
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Practice set (kit): 6 of 10 solved, score 600,000 (house baseline
line-guess 1.0.0 scores 200,000).
