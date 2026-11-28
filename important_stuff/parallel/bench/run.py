#!/usr/bin/env python3
"""Benchmarks the parallel engine against the serial one.

Runs every workload with the serial engine (../../chess) and with the
parallel engine (../chess_parallel) under a range of MPI rank / OpenMP thread
counts, checks that every parallel answer matches the serial answer, and
writes one CSV row per run: serial engine runs to ../results/serial/runs.csv,
parallel engine runs to ../results/parallel/runs.csv.

    python3 bench/run.py            # full run, about 20 minutes on 8 cores
    python3 bench/run.py --quick    # depths cut by 2, 1 repetition: a smoke test
                                    # (writes runs_quick.csv instead of runs.csv)

Timings are the engine's own wall-clock time (MPI_Wtime / steady_clock around
the search), so mpirun's start-up time is not counted.
"""
import argparse
import csv
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SERIAL = os.path.join(HERE, "..", "..", "chess")
PARALLEL = os.path.join(HERE, "..", "chess_parallel")
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results"))

POSITIONS = {
    "start":      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "middlegame": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "kiwipete":   "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "endgame":    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
}

# (mode, position, depth). Depths are chosen so the serial engine takes a few
# seconds: long enough to time reliably even when split 16 ways.
MAIN_WORKLOADS = [
    ("perft",  "start",      6),
    ("perft",  "kiwipete",   5),
    ("search", "start",      8),
    ("search", "middlegame", 8),
    ("search", "kiwipete",   9),
    ("search", "endgame",    11),
]

# The same perft at growing depths, to see how efficiency changes with
# problem size. Depth 6 is already in MAIN_WORKLOADS.
SCALING_WORKLOADS = [("perft", "start", 4), ("perft", "start", 5), ("perft", "start", 7)]

# (ranks, threads). Pure OpenMP, pure MPI, and mixed splits of 4, 8 and 16 workers.
OPENMP = [(1, 1), (1, 2), (1, 4), (1, 8), (1, 16)]
MPI = [(2, 1), (4, 1), (8, 1), (16, 1)]
HYBRID = [(2, 2), (2, 4), (2, 8), (4, 2), (4, 4), (8, 2)]

PERFT_RE = re.compile(r"perft\(\d+\) = (\d+)\s+([\d.]+) s")
SEARCH_RE = re.compile(r"bestmove (\S+)\s+score (-?\d+).*?nodes (\d+)\s+([\d.]+) s")
FIRST_RE = re.compile(r"first ([\d.]+) s")
IMBALANCE_RE = re.compile(r"imbalance ([\d.]+)")

FIELDS = ["mode", "position", "depth", "kind", "ranks", "threads", "workers", "rep",
          "time", "nodes", "answer", "correct", "first", "imbalance"]


def run(mode, position, depth, ranks=None, threads=None):
    """Runs one engine (serial if ranks is None) and returns its parsed summary line."""
    args = [mode, str(depth), POSITIONS[position]]
    env = dict(os.environ)
    if ranks is None:
        cmd = [SERIAL] + args
    else:
        env["OMP_NUM_THREADS"] = str(threads)
        # --bind-to none: by default Open MPI pins each rank to one core, which would
        # squeeze all of a rank's threads onto that core. --oversubscribe: allow more
        # ranks than the 8 physical cores (the CPU has 16 hardware threads).
        cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(ranks), PARALLEL] + args
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout
    last = out.strip().splitlines()[-1]

    row = {"first": "", "imbalance": ""}
    if mode == "perft":
        m = PERFT_RE.search(last)
        row.update(nodes=int(m.group(1)), time=float(m.group(2)), answer=m.group(1))
    else:
        m = SEARCH_RE.search(last)
        row.update(answer=f"{m.group(1)} {m.group(2)}", nodes=int(m.group(3)), time=float(m.group(4)))
    if m := FIRST_RE.search(last):
        row["first"] = float(m.group(1))
    if m := IMBALANCE_RE.search(last):
        row["imbalance"] = float(m.group(1))
    return row


def kind(ranks, threads):
    if ranks == 1:
        return "openmp"
    return "mpi" if threads == 1 else "hybrid"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=3, help="repetitions of every run (default 3)")
    parser.add_argument("--quick", action="store_true", help="depths cut by 2 and 1 repetition")
    opts = parser.parse_args()
    reps = 1 if opts.quick else opts.reps
    cut = 2 if opts.quick else 0

    # Every workload paired with the configurations to run it under.
    plan = [(w, OPENMP + MPI + HYBRID) for w in MAIN_WORKLOADS]
    plan += [(w, OPENMP + MPI) for w in SCALING_WORKLOADS]
    plan = [((mode, pos, depth - cut), configs) for (mode, pos, depth), configs in plan]
    # The perft depth-7 run takes about a minute serially, so it is only repeated once.
    once = lambda depth, rep: depth == 7 and rep > 0
    total = sum(1 + len(configs) for rep in range(reps) for (_, _, depth), configs in plan
                if not once(depth, rep))
    name = "runs_quick.csv" if opts.quick else "runs.csv"
    out = {side: os.path.join(RESULTS, side, name) for side in ("serial", "parallel")}

    for path in out.values():
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(out["serial"], "w", newline="") as fs, open(out["parallel"], "w", newline="") as fp:
        writers = {"serial": csv.DictWriter(fs, fieldnames=FIELDS), "parallel": csv.DictWriter(fp, fieldnames=FIELDS)}
        for writer in writers.values():
            writer.writeheader()
        done = 0
        # Repetitions are the outer loop, so if the machine gets busier for a while
        # it slows down one run of everything rather than every run of one thing.
        for rep in range(reps):
            for (mode, pos, depth), configs in plan:
                if once(depth, rep):
                    continue
                base = run(mode, pos, depth)
                rows = [dict(base, kind="serial", ranks=1, threads=1, correct=True)]
                for ranks, threads in configs:
                    row = run(mode, pos, depth, ranks, threads)
                    row.update(kind=kind(ranks, threads), ranks=ranks, threads=threads,
                               correct=row["answer"] == base["answer"])
                    rows.append(row)
                for row in rows:
                    row.update(mode=mode, position=pos, depth=depth, rep=rep,
                               workers=row["ranks"] * row["threads"])
                    writers["serial" if row["kind"] == "serial" else "parallel"].writerow(row)
                    done += 1
                    flag = "" if row["correct"] else "   <-- WRONG ANSWER"
                    print(f"[{done:3}/{total}] {mode} {pos} d{depth} {row['kind']:6} "
                          f"{row['ranks']:2}x{row['threads']:<2} {row['time']:7.3f} s  {row['answer']}{flag}",
                          flush=True)
                fs.flush()
                fp.flush()

    print(f"wrote {out['serial']} and {out['parallel']}")


if __name__ == "__main__":
    sys.exit(main())
