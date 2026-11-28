# Parallel Chess Engine (OpenMP + MPI)

The serial engine from `../main.cpp`, with **perft** and the **alpha-beta search**
parallelised using MPI (between processes) and OpenMP (between threads inside a
process). One program does both: run it with one rank for pure OpenMP, with one
thread per rank for pure MPI, or mix them.

Everything in `main.cpp` above the `perft` section (board, move generation,
evaluation, the recursive `perft()` and `search()`) is unchanged from the serial
engine; `diff ../main.cpp main.cpp` shows exactly what parallelisation added.

## Build

```bash
make            # needs mpicxx (Open MPI or MPICH) and a compiler with OpenMP
```

## Run

Same modes and arguments as the serial engine (`perft`, `search`, `play`). Set the
thread count with `OMP_NUM_THREADS` and the process count with `mpirun -np`:

```bash
OMP_NUM_THREADS=8  ./chess_parallel perft 6                             # OpenMP only
OMP_NUM_THREADS=1  mpirun -np 8 ./chess_parallel search 8               # MPI only
OMP_NUM_THREADS=4  mpirun -np 2 --bind-to none ./chess_parallel search 8   # both
OMP_NUM_THREADS=4  mpirun -np 2 --bind-to none ./chess_parallel play 6
```

- `--bind-to none` matters when ranks have more than one thread: by default Open MPI
  pins each rank to a single core, so all of its threads would share that one core.
- Add `--oversubscribe` to run more ranks than there are physical cores.
- Always set `OMP_NUM_THREADS` with several ranks, or every rank starts one thread per
  hardware thread and the machine is oversubscribed.

The summary line adds what the parallel run did:

```
bestmove a2a4   score -93   depth 8   nodes 79783986   2.354 s   33.89 Mnps   ranks 2   threads 4   first 0.691 s   imbalance 1.16
```

`first` is the time spent on the first root move, which is searched alone (the serial
part; see below). `imbalance` is the busiest rank's time divided by the average
rank's time (1.00 = perfectly even).

## How it is parallelised

The serial engine already has the property that makes this easy: **no global mutable
state**. Boards are copied instead of made/unmade, and the attack tables are
read-only after start-up, so any subtree can be searched by any worker with no locks.
The parallel code only has to decide *who searches which subtree* and *combine the
results*.

Both levels use the partitioning schemes from the MPI lectures:

- **MPI, cyclic partitioning.** Work item `i` goes to rank `i % nranks`. Every rank
  builds the same work list from the same board itself, so nothing has to be sent
  out; the only communication is combining the results at the end with
  collectives (`MPI_Reduce`, `MPI_Allreduce`, `MPI_Bcast`).
- **OpenMP, dynamic scheduling.** Inside a rank, `#pragma omp parallel for
  schedule(dynamic)` hands that rank's items to threads one at a time as they
  become free, which evens out subtrees of different sizes.

### perft

perft counts every position reachable in exactly *d* moves. Every subtree is
independent, so this is an embarrassingly parallel sum, the same shape as the
trapezoidal rule or vector sum in the lectures.

1. Every rank expands the tree **two plies** below the root: 400 tasks from the start
   position. With only the ~20–40 root moves there would be too few tasks to share
   evenly among 16 workers, because the subtrees differ a lot in size.
2. Each rank takes its tasks cyclically; its threads take them dynamically and add
   each count to the root move it came from (`omp atomic`).
3. `MPI_Reduce(MPI_SUM)` adds the per-move counts up on rank 0, which prints them.

### Alpha-beta search

Search is harder, because alpha-beta is *sequential by design*: each root move's
score tightens the window (alpha) for the moves after it, which is what lets the
search prune. Searching all root moves at once from scratch would throw that away.
The engine uses the standard simple compromise, a **root split with the first move
searched alone**, often called "young brothers wait":

1. **Rank 0 searches the first root move alone** with the full window. After move
   ordering this is the most promising move, so its score is a good alpha bound. The
   score is sent to every rank with `MPI_Bcast`.
2. **The remaining root moves are searched in parallel** with that bound. Moves are
   dealt to ranks cyclically. Within a rank, threads share the rank's best score so
   far as alpha (read and updated in an `omp critical` section), so a thread that
   starts later gets a tighter window. Ranks do **not** share alpha with each other
   (that would need a message every time it improved), so each rank uses its own.
3. **`MPI_Allreduce` with `MPI_MAXLOC`** on a `(score, move index)` pair finds the best
   move over all ranks, and every rank gets it, which `play` mode needs.

**The result is the same as the serial engine's.** The window is opened by one
point (`-(alpha - 1)` instead of `-alpha`), so a move that *ties* the best score
gets its exact score instead of a bound. Ties go to the lowest move index (that is
what `MPI_MAXLOC` does too), which is the move the serial search picks. So the best
move and score do not depend on how many ranks or threads are used, or on the order
they finish in. The benchmark checks this on every run.

The price of parallel alpha-beta is **search overhead**: a move searched in
parallel may start with a looser alpha than it would have had serially, so it
prunes less and visits more nodes. The benchmark measures this.

### Play mode

Most MPI implementations only give rank 0 the keyboard, so rank 0 reads your move and
broadcasts it (`MPI_Bcast`). Every rank then plays it on its own copy of the board,
and all of them join the engine's search.

## Measurements

`bench/run.py` runs every workload on the original serial engine and on the parallel
engine under 15 rank × thread configurations, three times each. It checks that
every parallel answer matches the serial one. `bench/plot.py` turns the runs into graphs
and tables. Serial and parallel results are kept apart:

| folder | contents |
|---|---|
| `results/serial/` | `runs.csv` (the serial engine's runs) and `summary.md` (its times: the baseline for every speedup) |
| `results/parallel/` | `runs.csv` (the parallel engine's runs), every graph, and `summary.md` (every median as a table) |
| `results/bench_log.txt` | the progress log of the run |

```bash
make && make -C ..                # build both engines
python3 bench/run.py              # ~20 minutes; --quick for a 1-minute smoke test
python3 bench/plot.py             # needs matplotlib
```

**Machine:** AMD Ryzen 7 9700X, 8 cores / 16 hardware threads (SMT), Ubuntu 24.04 on
WSL2, g++ 13.3 `-O2`, Open MPI 4.1.6. "Workers" means ranks × threads. Past 8 workers
the extra workers are hyperthreads sharing a core, so they are shaded in every graph.

**Correctness:** all 126 configurations (each workload under every rank × thread
split) gave exactly the serial engine's answer in every repetition: the same perft
count, and the same best move and score.

All numbers are in [`results/parallel/summary.md`](results/parallel/summary.md).

### perft: close to the hardware limit

![perft strong scaling](results/parallel/perft_scaling.png)

| workers | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| speedup, perft depth 7 (OpenMP) | 0.98 | 1.92 | 3.69 | 5.87 | 6.72 |
| speedup, perft depth 7 (MPI) | 0.98 | 1.87 | 3.55 | 5.41 | 6.51 |
| **hardware ceiling** (k independent serial copies) | 1.00 | 1.89 | 3.64 | 5.75 | 7.09 |

perft is embarrassingly parallel, so the drop in efficiency at 8 workers (about 0.73)
looked suspicious. To check it, k separate copies of the *serial* engine were run at
the same time. They share nothing, so k copies doing k times the work in the same time
would be perfect. They don't: with all 8 cores busy each copy takes about 40% longer,
because the CPU lowers its clock when every core is loaded. Hyperthreads add only
about 25% more on top of 8 cores. That "hardware ceiling" (bottom row) is the best
*any* parallel program can do on this machine, and parallel perft reaches about
92–102% of it (OpenMP 95–102%, MPI 92–94%). The lost efficiency belongs to the CPU, not to the parallel code.

- One worker costs the same as the serial engine (0.98–1.01×): splitting the work adds almost nothing.
- OpenMP is a little ahead of MPI at 8–16 workers. MPI deals tasks out statically
  (cyclically), so ranks finish up to 12% apart (`imbalance` 1.07–1.12), while OpenMP
  threads take tasks dynamically and finish together.
- Problem size matters only at the small end. Depth 5 (5 million leaves, 0.08 s) reaches
  only 0.30 efficiency on 16 workers, because thread start-up and MPI collectives cost
  milliseconds. Depth 6 and 7 behave the same.

![perft efficiency by problem size](results/parallel/perft_problem_size.png)

### Alpha-beta search: limited by its serial part and by search overhead

![search strong scaling](results/parallel/search_scaling.png)

| best speedup (16 workers) | start d8 | middlegame d8 | endgame d11 | kiwipete d9 |
|---|---|---|---|---|
| OpenMP | 3.91× | 3.77× (3.93× at 8) | 3.56× | 2.18× |
| MPI | 1.89× | 2.12× | 2.10× | 1.17× |

Search speeds up far less than perft. Three measured reasons:

1. **The serial part (Amdahl's law).** The first root move is searched alone, and it is
   the most expensive one because it runs with a full window. It takes 2–33% of the
   1-worker time, which caps the speedup. On Kiwipete it is 33%, so no number of
   workers can beat 1 / 0.33 ≈ 3×; the measured 2.2× is close to that limit.

   ![Amdahl](results/parallel/search_amdahl.png)

2. **Search overhead.** A move searched in parallel starts before the moves ahead of it
   have tightened alpha, so it prunes less. In the middlegame, 16 threads visit 1.75×
   as many nodes as the serial search, so over 40% of their work is extra. That is why
   middlegame stops improving after 8 threads even though its serial part is only 2%.

   ![search overhead](results/parallel/search_overhead.png)

3. **MPI ranks cannot share alpha, and their work is dealt out statically.** Threads in
   one process share the best score so far through memory; ranks each have their own.
   And each rank's share of root moves is fixed in advance, but alpha-beta subtrees
   differ hugely in size. At 16 ranks the busiest rank works 2–2.7× longer than the
   average, so MPI search tops out around 2×.

   ![MPI imbalance](results/parallel/search_mpi_imbalance.png)

**Mixing MPI and OpenMP.** For the same number of workers, fewer ranks with more
threads is always best for search, because more of the workers share one alpha.
For perft the split barely matters: all mixes are within about 6% of each other, and only
pure MPI at 16 ranks falls further behind (up to 13%).

![splits](results/parallel/splits.png)

**The cost of identical answers.** Opening the window by one point, so the parallel
engine picks exactly the serial engine's move, makes even the 1-worker search visit
0–7% more nodes (`nodes / serial` at 1 × 1 in the summary). That is why 1-worker
search runs at 0.91–0.97× serial speed instead of 1.00×. Dropping that one point
would recover the speed but could return a different move with the same score.

## Large-N study (`large_n/`)

A second, much longer benchmark (about 4 h 40 min) with problem sizes in the billions.
It has strong and weak scaling, speedup and efficiency for the serial and parallel
engines, plus the hardware ceiling measured again at the larger size.

```bash
python3 bench/large_n.py run     # resumable: stop it any time and re-run to continue
python3 bench/large_n.py plot
```

| folder | contents |
|---|---|
| `large_n/serial/runs.csv` | the serial engine's runs (12), including the hardware-ceiling runs |
| `large_n/serial/tables/` | `serial_baseline` (time and N for each workload) and `hardware_ceiling`, as `.md` and `.csv` |
| `large_n/parallel/runs.csv` | the parallel engine's runs (169), with time, nodes, answer, imbalance |
| `large_n/parallel/tables/` | `strong_scaling` and `weak_scaling`, as `.md` and `.csv` |
| `large_n/parallel/plots/` | `strong_time`, `strong_speedup`, `strong_efficiency`, `strong_karp_flatt`, `strong_search_overhead`, `weak_time`, `weak_efficiency`, `weak_scaled_speedup` |
| `large_n/run_log.txt` | the progress log; every answer was checked against the serial engine (all correct) |

**Strong scaling** keeps N fixed and adds workers. Speedup and efficiency are measured
against the serial engine, `../main.cpp`:

| workload | N | serial time |
|---|---|---|
| perft depth 8 | 85.0 billion leaves | 23.2 min |
| perft depth 7 | 3.2 billion leaves | 53 s |
| search start position depth 10 | 2.5 billion nodes | 4.4 min |
| search middlegame depth 10 | 3.2 billion nodes | 6.2 min |
| search Kiwipete depth 11 | 1.2 billion nodes | 3.0 min |

perft depth 7 is the median of 3 runs. The searches and perft depth 8 are 1 run each,
because each takes up to 23 minutes. The 3-run measurements in `results/` varied by about 3%.

**Weak scaling** grows N with the workers: each worker gets a fixed number of positions,
and the program runs perft(4) on each one. That is 500 or 4,000 positions per worker, so
16 workers handle 8,000 or 64,000 positions (up to 27.6 billion leaves). Positions differ
in size, so the weak efficiency is work-normalised: E_w = (W(p)/T(p)) / (p·W(1)/T(1)),
where W is the number of leaves. The serial engine has no batch mode, so the 1-worker
run of the parallel engine is the baseline. In `results/` that costs only 1–2% against serial.

### perft at N = 85 billion: about 95% of what the hardware allows

![strong speedup](large_n/parallel/plots/strong_speedup.png)

| workers | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| speedup, perft depth 8 (OpenMP) | 0.98 | 1.89 | 3.58 | 5.74 | 6.98 |
| speedup, perft depth 8 (MPI) | — | 1.80 | 3.36 | 5.48 | 6.39 |
| speedup, perft depth 8 (hybrid, 2 ranks) | — | — | 3.43 | 5.65 | 6.88 |
| **hardware ceiling** (k serial copies, perft 7) | 1.00 | 1.94 | 3.68 | 6.06 | 7.28 |
| efficiency, perft depth 8 (OpenMP) | 0.98 | 0.94 | 0.90 | 0.72 | 0.44 |

The 85-billion-leaf perft drops from 23 minutes to 3 min 19 s on 16 workers. That is 95–98%
of the hardware ceiling for OpenMP and 88–92% for MPI. Larger N helps a little: depth 8
reaches 6.98× where depth 7 reaches 6.60×, because the fixed start-up costs matter less.

![strong efficiency](large_n/parallel/plots/strong_efficiency.png)
![strong run time](large_n/parallel/plots/strong_time.png)

### Search at large N: deeper is *worse*, not better

For most programs a larger N scales better. For alpha-beta it is the other way round:

| best speedup | start | middlegame | Kiwipete |
|---|---|---|---|
| at depth 8 / 8 / 9 (`results/`) | 3.91× | 3.93× | 2.18× |
| at depth 10 / 10 / 11 (`large_n/`) | 2.86× (8 threads) | 2.56× (8 threads) | 1.89× (4 threads) |

- **Search overhead grows with depth.** A deeper tree has more to prune, so a looser
  alpha wastes more. At 16 workers the start position visits 1.80× the serial node
  count, and the middlegame visits 2.22× (it was 1.75× at depth 8). More than half of
  the middlegame work is wasted, so 16 workers are *slower* than 8 for every search.
- **Kiwipete has almost no overhead (1.005×) but very uneven root moves.** The first
  move, searched alone, takes 50 s of the 183 s. One of the other moves takes about 45 s
  by itself, and a single subtree cannot be split. So the time can never drop below about
  50 + 45 s: 4 workers already reach that limit (1.9×), and more workers change nothing.
  The Karp–Flatt metric shows the same thing: an apparent serial fraction of 0.35–0.5,
  against 0.04–0.10 for perft.
- **Pure MPI at 16 ranks is a slowdown on Kiwipete (0.91×).** The busiest rank works
  5.5× longer than the average, because one rank gets the expensive moves.

![search overhead](large_n/parallel/plots/strong_search_overhead.png)
![Karp-Flatt](large_n/parallel/plots/strong_karp_flatt.png)

### Weak scaling: the hardware is the only limit

![weak efficiency](large_n/parallel/plots/weak_efficiency.png)

| workers | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| weak efficiency, 4,000 positions/worker (OpenMP) | 1.00 | 0.96 | 0.91 | 0.73 | 0.44 |
| weak efficiency, 4,000 positions/worker (MPI) | 1.00 | 0.96 | 0.88 | 0.71 | 0.40 |
| weak efficiency, 500 positions/worker (OpenMP) | 1.00 | 0.97 | 0.90 | 0.70 | 0.43 |
| **hardware ceiling efficiency** | 1.00 | 0.97 | 0.92 | 0.76 | 0.45 |
| scaled speedup, 4,000/worker (OpenMP) | 1.00 | 1.91 | 3.63 | 5.81 | 7.03 |

Weak efficiency follows the hardware ceiling almost exactly, and it is the same for 500
and for 4,000 positions per worker, an 8× difference in work. So the parallel code adds
no overhead that grows with p; all the loss is the CPU clocking down under full load and
hyperthreads sharing a core. Run time rises only 11% up to 4 workers, 38% at 8 with the
clock drop, and is 2.3× the 1-worker time at 16, where two workers share each core.
The scaled speedup (Gustafson) at 16 workers is 6.5–7.2×.

![weak run time](large_n/parallel/plots/weak_time.png)
![weak scaled speedup](large_n/parallel/plots/weak_scaled_speedup.png)

**Caveats.**
- The machine is a desktop running WSL2, with boost clocks.
- The searches and perft depth 8 are single runs.
- The hardware ceiling was measured with perft 7 and is applied to perft 8 as well.
