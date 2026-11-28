# Parallel chess engine: start here

A C++ chess engine whose two core workloads, **perft** (counting every reachable
position) and **alpha-beta search**, are parallelised with **MPI** (between processes)
and **OpenMP** (between threads). Every parallel answer matches the serial engine's.

## Headline results

| | result |
|---|---|
| perft, 85 billion positions | 23.2 min → 3 min 19 s on 16 workers (6.98×), about 95% of what the hardware allows |
| alpha-beta search | best speedup about 3.9×, limited by the serial first move, search overhead and MPI load imbalance |
| playing strength | parallel engine beats the serial one by up to 104 ± 35 Elo (4 threads); the engine plays at roughly 1,515 Elo against Stockfish |

## What to look at, in order

1. **`report_draft_v2.docx`**: the full report (methods, results, discussion).
2. **`parallel/README.md`**: how the parallelisation works, with the benchmark graphs.
3. **`match/README.md`**: how the engine was tested against itself and against Stockfish.

## Folder map

| folder / file | contents |
|---|---|
| `main.cpp`, `README.md` | the original serial engine (~540 lines) and how to run it |
| `parallel/main.cpp` | the MPI + OpenMP engine; `diff main.cpp parallel/main.cpp` shows exactly what parallelisation added |
| `parallel/bench/` | benchmark scripts (`run.py`, `large_n.py`) and the plotting script |
| `parallel/results/` | first benchmark: 15 rank × thread setups, 3 runs each, with graphs and summary tables |
| `parallel/large_n/` | the large-N study (problem sizes in the billions): strong and weak scaling, tables and graphs |
| `match/` | UCI front end (`uci.h`) so the engine can play other engines, match scripts, and results |
| `match/results/` | the match results table and the Elo graph (Fig. 5 in the report) |

## Building

```bash
make                    # serial engine            (g++)
make -C parallel        # parallel engine          (needs mpicxx and OpenMP)
make -C match           # UCI versions for matches
```

Machine used for every measurement: AMD Ryzen 7 9700X (8 cores / 16 threads), Ubuntu 24.04 on
WSL2, g++ 13.3 `-O2`, Open MPI 4.1.6.

Not included here, to keep it small: compiled binaries, the raw game files (PGNs) from the
matches, and the downloaded match tools (fastchess, Stockfish, opening book), which
`match/get_tools.sh` fetches again.
