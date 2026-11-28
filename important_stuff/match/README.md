# Matches against other engines (UCI)

UCI builds of the serial and parallel engines, so they can play each other and
other engines (Stockfish) through a match runner (fastchess).

The engines' sources are **included unchanged** (`#include "../main.cpp"`, with
their own `main()` renamed out of the way). The engine that plays games is
exactly the one benchmarked in `../parallel/results/` and `../parallel/large_n/`.
The only additions, in `uci.h`, are:

- the UCI protocol (`uci`, `isready`, `ucinewgame`, `position`, `go`, `setoption name Threads`, `quit`);
- **iterative deepening with a clock**: search depth 1, 2, 3, ... with the unchanged
  `search_root()`, and start the next depth only if it is predicted to finish in this
  move's budget (remaining time / 30 + 3/4 of the increment). `search_root()` cannot be
  interrupted, so the prediction is cautious (it uses the larger of the last two
  growth factors, at least 3×).
- for the parallel engine, rank 0 reads stdin and broadcasts each line (`MPI_Bcast`),
  and rank 0 decides whether to search another depth, so every rank makes the same
  collective calls.

## Setup

```bash
make              # builds chess_uci and chess_uci_parallel
./get_tools.sh    # builds fastchess, downloads Stockfish and the 8moves_v3 opening book into tools/
```

## Matches

```bash
./run_match.sh threads 8                 # parallel, 1 rank × 8 threads, vs serial: 200 games at 10+0.1
./run_match.sh mpi 4 100                 # parallel, 4 ranks × 1 thread, vs serial
./run_match.sh stockfish skill0          # serial vs Stockfish "Skill Level 0"
./run_match.sh stockfish 1500 200 10+0.1 threads8   # parallel (8 threads) vs Stockfish at UCI_Elo 1500
```

Arguments: `mode arg [games] [tc] [engine]`. `tc` is fastchess syntax (`10+0.1` = 10 s
per game + 0.1 s per move). PGNs and logs go to `games/`. fastchess prints the Elo
difference with a 95% error bar at the end.

Games are played in pairs from the same opening with colours swapped. The engines are
deterministic, so without the opening book every game would be the same.

The runner adjudicates draws (3-fold repetition, 50 moves, both scores near 0 for 8
moves after move 40) and resignations (|score| ≥ 1000 for 4 moves). The engine itself
knows nothing about repetitions or the 50-move rule.

When either side is multithreaded, games run one at a time (`-concurrency 1`), so the
threads have the cores to themselves. Serial vs Stockfish runs 4 games at once.

## The ladder used in the report

```bash
./run_ladder.sh     # 2/4/8/16 threads and 4 MPI ranks vs serial, serial vs Stockfish Skill 0 (~3 h)
OUT=games/ladder/sf_elo1320 ./run_match.sh stockfish 1320 100   # first rating anchor (~7 min)
OUT=games/ladder/sf_elo1550 ./run_match.sh stockfish 1550 200   # closer anchor, ~50% score (~17 min)
python3 analyze.py  # -> results/matches.md, matches.csv, elo_by_workers.png
```

`run_ladder.sh` can be stopped and rerun: finished matches are skipped. Raw PGNs and logs stay in
`games/ladder/` (git-ignored). The summary and figure in `results/` are what the report uses
(Section V.F, Table IV, Fig. 5).

Results at 10 s + 0.1 s per move (full table in `results/matches.md`):

| match | Elo | extra depth |
|---|---|---|
| 2 threads vs serial | +56 ± 32 | 0.21 ply |
| 4 threads vs serial | +104 ± 35 | 0.40 ply |
| 8 threads vs serial | +72 ± 32 | 0.39 ply |
| 16 threads vs serial | +70 ± 37 | 0.30 ply |
| 4 MPI ranks vs serial | +44 ± 34 | 0.29 ply |
| serial vs Stockfish Skill Level 0 | +308 ± 87 | |
| serial vs Stockfish UCI_Elo 1320 | +246 ± 101 | |
| serial vs Stockfish UCI_Elo 1550 | −35 ± 48 (engine ≈ 1,515, range 1,470–1,560) | |

## What is worth measuring

| experiment | command | question |
|---|---|---|
| Elo from threads | `threads 2/4/8/16` | what is each speedup in `results/` worth in playing strength? |
| Elo from MPI | `mpi 2/4/8` | MPI search scales worse (no shared alpha); does it show in games? |
| Absolute strength | `stockfish skill0..`, then `stockfish 1320..` | roughly where on a rating scale is the engine? |

Expect modest gains from parallelism. Without a transposition table, each extra ply
costs about 8× more time, so a 4× speedup buys only about log₈ 4 ≈ 0.7 ply. In a test
at 5+0.05, 8 threads averaged about half a ply deeper than serial. Precision: 200 games
give roughly ±35 Elo, and 1000 games give roughly ±15.
