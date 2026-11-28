#!/usr/bin/env python3
"""Summarises the match ladder (games/ladder/) into results/:

  results/matches.md        one row per match: games, W/L/D, Elo, depth, time per move, how games ended
  results/matches.csv       the same, for other tools
  results/elo_by_workers.png  Elo gain over serial and depth gain, against workers

Elo and its 95% interval are taken from fastchess's own log. Depth and time per
move are read from the PGN move comments ("{+0.18/7 0.154s}"), book moves excluded.
"""
import csv
import os
import re
import statistics as st
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LADDER = os.path.join(HERE, "games", "ladder")
OUT = os.path.join(HERE, "results")

# name in games/ladder, label, kind, workers
MATCHES = [
    ("threads2", "2 threads vs serial", "openmp", 2),
    ("threads4", "4 threads vs serial", "openmp", 4),
    ("threads8", "8 threads vs serial", "openmp", 8),
    ("threads16", "16 threads vs serial", "openmp", 16),
    ("mpi4", "4 MPI ranks vs serial", "mpi", 4),
    ("sf_skill0", "serial vs Stockfish Skill Level 0", "stockfish", 1),
    ("sf_elo1320", "serial vs Stockfish UCI_Elo 1320", "stockfish", 1),
    ("sf_elo1550", "serial vs Stockfish UCI_Elo 1550", "stockfish", 1),
]

# Same look as ../parallel/bench/plot.py, so the figure matches the report's others.
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOURS = {"openmp": ("OpenMP (1 rank × N threads)", "#257de0", "o"),
           "mpi": ("MPI (N ranks × 1 thread)", "#f47230", "s")}
PHYSICAL_CORES = 8
WORKERS = [1, 2, 4, 8, 16]
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
    "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 150, "figure.dpi": 150,
})


def read_log(name):
    log = open(os.path.join(LADDER, name + ".log")).read()
    elo, err = map(float, re.findall(r"^Elo: ([-\d.]+) \+/- ([\d.]+)", log, re.M)[-1])
    w, l, d = map(int, re.findall(r"Wins: (\d+), Losses: (\d+), Draws: (\d+)", log)[-1])
    engines = re.findall(r"^Results of (\S+) vs (\S+)", log, re.M)[-1]
    return engines, elo, err, w, l, d


def read_pgn(name):
    """Per engine: list of depths and of seconds per move. Also how each game ended."""
    text = open(os.path.join(LADDER, name + ".pgn")).read()
    depth, secs, endings = {}, {}, Counter()
    for game in text.split("[Event ")[1:]:
        white = re.search(r'\[White "([^"]+)"', game).group(1)
        black = re.search(r'\[Black "([^"]+)"', game).group(1)
        term = re.search(r'\[Termination "([^"]+)"', game)
        reason = re.search(r"\{([^}]*)\}\s*(?:1-0|0-1|1/2-1/2)\s*$", game.strip())
        endings[reason.group(1) if reason else (term.group(1) if term else "?")] += 1
        moves = game.split("\n\n", 1)[1]
        side, after_number = 0, 0
        for number, comment in re.findall(r"(\d+\.(?:\.\.)?)|\{([^}]*)\}", moves):
            if number:
                side, after_number = (0 if number.count(".") == 1 else 1), 0
                continue
            mover = side if after_number == 0 else 1 - side
            after_number += 1
            m = re.search(r"/(\d+) ([\d.]+)s", comment)
            if m:
                engine = white if mover == 0 else black
                depth.setdefault(engine, []).append(int(m.group(1)))
                secs.setdefault(engine, []).append(float(m.group(2)))
    return depth, secs, endings


def ending_kind(reason):
    for key, label in [("repetition", "repetition"), ("mates", "mate"), ("adjudication", "adjudication"),
                       ("on time", "time"), ("insufficient", "other draw"), ("fifty", "other draw")]:
        if key in reason:
            return label
    return "other"


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, label, kind, workers in MATCHES:
        if not os.path.exists(os.path.join(LADDER, name + ".log")):
            continue
        (first, second), elo, err, w, l, d = read_log(name)
        depth, secs, endings = read_pgn(name)
        kinds = Counter()
        for reason, n in endings.items():
            kinds[ending_kind(reason)] += n
        rows.append({
            "match": label, "kind": kind, "workers": workers, "games": w + l + d,
            "wins": w, "losses": l, "draws": d, "score": (w + d / 2) / (w + l + d),
            "elo": elo, "elo_95": err,
            "depth_first": st.mean(depth[first]), "depth_second": st.mean(depth[second]),
            "secs_first": st.mean(secs[first]), "secs_second": st.mean(secs[second]),
            "repetition": kinds["repetition"], "mate": kinds["mate"],
            "adjudication": kinds["adjudication"], "time_loss": kinds["time"],
        })

    with open(os.path.join(OUT, "matches.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(OUT, "matches.md"), "w") as f:
        f.write("# Match results (10 s + 0.1 s per move)\n\n"
                "Elo is the first-named engine relative to the second, with fastchess's 95% interval. "
                "Depth and s/move are averages over all non-book moves (first engine / second engine). "
                "Endings: threefold repetition / mate / adjudicated (resign or draw rule) / lost on time.\n\n"
                "| match | games | W / L / D | score | Elo | depth | s / move | rep / mate / adj / time |\n"
                "|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['match']} | {r['games']} | {r['wins']} / {r['losses']} / {r['draws']} "
                    f"| {100 * r['score']:.1f}% | {r['elo']:+.0f} ± {r['elo_95']:.0f} "
                    f"| {r['depth_first']:.2f} / {r['depth_second']:.2f} "
                    f"| {r['secs_first']:.3f} / {r['secs_second']:.3f} "
                    f"| {r['repetition']} / {r['mate']} / {r['adjudication']} / {r['time_loss']} |\n")

    # Figure: Elo gain and depth gain against workers.
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks(WORKERS, [str(p) for p in WORKERS])
        ax.minorticks_off()
        ax.set_xlim(0.85, 19)
        ax.set_xlabel("workers (ranks × threads)")
        ax.axvspan(PHYSICAL_CORES, 19, color="#f4f4f4", zorder=0, lw=0)
        ax.axhline(0, color="#9c9c9c", ls="--", lw=1.2)
    for kind, (label, colour, marker) in COLOURS.items():
        pts = [r for r in rows if r["kind"] == kind]
        if kind == "openmp":   # the line starts at the serial engine itself: 1 worker, +0
            xs, elo, err, dep = [1], [0], [0], [0]
        else:                  # single points, nudged right so they don't hide OpenMP's error bars
            xs, elo, err, dep = [], [], [], []
        shift = 1.0 if kind == "openmp" else 1.12
        xs += [r["workers"] * shift for r in pts]
        elo += [r["elo"] for r in pts]
        err += [r["elo_95"] for r in pts]
        dep += [r["depth_first"] - r["depth_second"] for r in pts]
        ls = "-" if kind == "openmp" else "none"
        a.errorbar(xs, elo, yerr=err, color=colour, marker=marker, capsize=3, label=label, ls=ls)
        b.plot(xs, dep, color=colour, marker=marker, label=label, ls=ls)
    a.set_title("Elo gain over the serial engine")
    a.set_ylabel("Elo (95% interval)")
    b.set_title("Extra search depth per move")
    b.set_ylabel("plies (parallel − serial)")
    a.text(PHYSICAL_CORES * 1.06, a.get_ylim()[1], "hyperthreads", color=MUTED, fontsize=8, va="top")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "elo_by_workers.png"), bbox_inches="tight", facecolor="white")
    print(open(os.path.join(OUT, "matches.md")).read())


if __name__ == "__main__":
    main()
