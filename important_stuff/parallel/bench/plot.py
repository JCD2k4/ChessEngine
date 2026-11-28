#!/usr/bin/env python3
"""Turns the runs from run.py into graphs and summary tables.

    python3 bench/plot.py

Reads ../results/serial/runs.csv and ../results/parallel/runs.csv. Writes
../results/serial/summary.md (the serial engine's times) and, in
../results/parallel/, every graph and summary.md. Every number is the median
of the repetitions. Speedup is measured against the original serial engine
(../../chess), not against the parallel engine on one worker, so it includes
any overhead the parallel version adds.
"""
import csv
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results"))
SERIAL_DIR = os.path.join(RESULTS, "serial")       # the serial engine's runs and times
PARALLEL_DIR = os.path.join(RESULTS, "parallel")   # the parallel engine's runs, graphs and tables

PHYSICAL_CORES = 8  # Ryzen 7 9700X: 8 cores, 16 hardware threads
WORKERS = [1, 2, 4, 8, 16]

# Colours: the first slots of a colour-blind-checked categorical palette. Each
# series also has its own marker shape so colour is never the only cue.
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {  # kind: (label, colour, marker)
    "openmp": ("OpenMP (1 rank × N threads)", "#257de0", "o"),
    "mpi":    ("MPI (N ranks × 1 thread)",    "#f47230", "s"),
    "hybrid": ("Hybrid (2 ranks × N/2 threads)", "#00b894", "^"),
}
SHORT = {"openmp": "OpenMP", "mpi": "MPI", "hybrid": "Hybrid"}
POSITION_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
DEPTH_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # light -> dark = small -> large

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
    "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 150, "figure.dpi": 150,
})


# --------------------------------------------------------------------- data

def load():
    """Returns {(mode, position, depth, ranks, threads, kind): median row}."""
    groups = defaultdict(list)
    rows = []
    for folder in (SERIAL_DIR, PARALLEL_DIR):
        rows += list(csv.DictReader(open(os.path.join(folder, "runs.csv"))))
    for row in rows:
        key = (row["mode"], row["position"], int(row["depth"]), int(row["ranks"]),
               int(row["threads"]), row["kind"])
        groups[key].append(row)

    med = {}
    for key, rows in groups.items():
        num = lambda f: statistics.median(float(r[f]) for r in rows if r[f] != "")
        med[key] = {
            "time": num("time"), "nodes": num("nodes"),
            "first": num("first") if rows[0]["first"] != "" else None,
            "imbalance": num("imbalance") if rows[0]["imbalance"] != "" else None,
            "spread": max(float(r["time"]) for r in rows) - min(float(r["time"]) for r in rows),
            "reps": len(rows), "correct": all(r["correct"] == "True" for r in rows),
            "answer": rows[0]["answer"],
        }
    return med


class Workload:
    """One (mode, position, depth) and its results under every configuration."""

    def __init__(self, med, mode, position, depth):
        self.med, self.mode, self.position, self.depth = med, mode, position, depth
        self.serial = med[(mode, position, depth, 1, 1, "serial")]

    @property
    def title(self):
        return f"{self.mode} · {self.position} · depth {self.depth}"

    def get(self, ranks, threads):
        kind = "openmp" if ranks == 1 else "mpi" if threads == 1 else "hybrid"
        return self.med.get((self.mode, self.position, self.depth, ranks, threads, kind))

    def speedup(self, ranks, threads):
        r = self.get(ranks, threads)
        return self.serial["time"] / r["time"] if r else None

    def series(self, kind):
        """The (ranks, threads) of each point on a scaling line."""
        if kind == "openmp":
            return [(1, p) for p in WORKERS]
        if kind == "mpi":
            return [(1, 1)] + [(p, 1) for p in WORKERS[1:]]
        return [(1, 1), (2, 1)] + [(2, p // 2) for p in WORKERS[2:]]   # hybrid: 2 ranks


def workloads(med, mode):
    keys = sorted({(m, p, d) for (m, p, d, _, _, k) in med if m == mode and k == "serial"},
                  key=lambda k: (k[1] != "start", k[1], k[2]))
    return [Workload(med, *k) for k in keys]


# ------------------------------------------------------------------- charts

def style_workers_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(WORKERS, [str(p) for p in WORKERS])
    ax.minorticks_off()
    ax.set_xlim(0.85, 19)
    ax.set_xlabel("workers (ranks × threads)")
    # Past 8 workers the extra ones are SMT hyperthreads sharing a core, not new cores.
    ax.axvspan(PHYSICAL_CORES, 19, color="#f4f4f4", zorder=0, lw=0)


def label_smt(ax, y):
    ax.text(PHYSICAL_CORES * 1.06, y, "hyperthreads", color=MUTED, fontsize=8, va="top")


def end_labels(ax, ends):
    """Direct labels at the right-hand end of each line, nudged apart so they don't overlap."""
    ends = sorted(ends, key=lambda e: e[0])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.06
    placed = []
    for y, text in ends:
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(text, (16, y), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=TEXT, annotation_clip=False)


def legend_on_top(fig, handles, labels, ncol):
    fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=9)


def scaling_figure(wls, name, title):
    """Row 1: speedup vs workers. Row 2: efficiency (speedup / workers)."""
    n = len(wls)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n + 0.6, 6.4), squeeze=False)
    for col, w in enumerate(wls):
        sp_ax, ef_ax = axes[0][col], axes[1][col]
        sp_ax.plot(WORKERS, WORKERS, ls="--", lw=1.2, color="#9c9c9c", label="ideal (speedup = workers)")
        ef_ax.axhline(1.0, ls="--", lw=1.2, color="#9c9c9c")
        ends = []
        for kind, (label, colour, marker) in SERIES.items():
            pts = [(r * t, w.speedup(r, t)) for r, t in w.series(kind) if w.get(r, t)]
            xs, ys = zip(*pts)
            sp_ax.plot(xs, ys, color=colour, marker=marker, label=label)
            ef_ax.plot(xs, [y / x for x, y in pts], color=colour, marker=marker)
            ends.append((ys[-1], f"{SHORT[kind]} {ys[-1]:.1f}×"))
        sp_ax.set_title(w.title)
        sp_ax.set_ylim(0, 17)
        sp_ax.set_yticks([0, 4, 8, 12, 16])
        ef_ax.set_ylim(0, 1.15)
        for ax in (sp_ax, ef_ax):
            style_workers_axis(ax)
        end_labels(sp_ax, ends)
        label_smt(sp_ax, 16.5)
        label_smt(ef_ax, 1.12)
        if col == 0:
            sp_ax.set_ylabel("speedup over serial engine")
            ef_ax.set_ylabel("efficiency (speedup / workers)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    legend_on_top(fig, handles, labels, 4)
    fig.suptitle(title, y=1.06, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


def overhead_figure(wls):
    """Search overhead: nodes searched in parallel / nodes searched serially."""
    fig, axes = plt.subplots(1, len(wls), figsize=(3.6 * len(wls) + 0.6, 3.4), squeeze=False)
    for ax, w in zip(axes[0], wls):
        ax.axhline(1.0, ls="--", lw=1.2, color="#9c9c9c")
        ends = []
        for kind, (label, colour, marker) in SERIES.items():
            pts = [(r * t, w.get(r, t)["nodes"] / w.serial["nodes"]) for r, t in w.series(kind) if w.get(r, t)]
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=colour, marker=marker, label=label)
            ends.append((ys[-1], f"{SHORT[kind]} {ys[-1]:.2f}×"))
        ax.set_title(w.title)
        style_workers_axis(ax)
        ax.set_ylim(bottom=0.8)
        end_labels(ax, ends)
    axes[0][0].set_ylabel("nodes searched / serial nodes")
    handles, labels = axes[0][0].get_legend_handles_labels()
    legend_on_top(fig, handles, labels, 3)
    fig.suptitle("Search overhead: extra work the parallel search does because alpha is shared late or not at all",
                 y=1.1, fontweight="bold")
    fig.tight_layout()
    save(fig, "search_overhead.png")


def amdahl_figure(wls):
    """Measured OpenMP search speedup against Amdahl's law, using the measured
    serial fraction f = (time on the first root move) / (total time), 1 thread."""
    fig, axes = plt.subplots(1, len(wls), figsize=(3.6 * len(wls) + 0.6, 3.4), squeeze=False)
    for ax, w in zip(axes[0], wls):
        one = w.get(1, 1)
        f = one["first"] / one["time"]
        bound = [w.serial["time"] / (one["time"] * (f + (1 - f) / p)) for p in WORKERS]
        measured = [w.speedup(1, p) for p in WORKERS]
        ax.plot(WORKERS, WORKERS, ls="--", lw=1.2, color="#9c9c9c", label="ideal")
        ax.plot(WORKERS, bound, color="#6a4ce2", marker="D", label="Amdahl limit from measured f")
        ax.plot(WORKERS, measured, color=SERIES["openmp"][1], marker="o", label="measured (OpenMP)")
        ax.set_title(f"{w.title}\nserial fraction f = {f:.0%}", fontsize=10)
        ax.set_ylim(0, 17)
        ax.set_yticks([0, 4, 8, 12, 16])
        style_workers_axis(ax)
        end_labels(ax, [(bound[-1], f"limit {bound[-1]:.1f}×"), (measured[-1], f"measured {measured[-1]:.1f}×")])
    axes[0][0].set_ylabel("speedup over serial engine")
    handles, labels = axes[0][0].get_legend_handles_labels()
    legend_on_top(fig, handles, labels, 3)
    fig.suptitle("Why search stops scaling: the first root move is searched alone (Amdahl's law)",
                 y=1.1, fontweight="bold")
    fig.tight_layout()
    save(fig, "search_amdahl.png")


def imbalance_figure(wls):
    """MPI load imbalance: busiest rank's time / average rank's time."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.axhline(1.0, ls="--", lw=1.2, color="#9c9c9c")
    ends = []
    for w, colour in zip(wls, POSITION_COLOURS):
        pts = [(p, w.get(p, 1)["imbalance"]) for p in WORKERS[1:]]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=colour, marker="o", label=w.title)
        ends.append((ys[-1], w.position))
    style_workers_axis(ax)
    ax.set_xlim(1.7, 24)
    ax.set_xlabel("MPI ranks (1 thread each)")
    ax.set_ylabel("busiest rank / average rank")
    ax.set_ylim(bottom=0.9)
    end_labels(ax, ends)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("MPI search load imbalance (1.0 = perfectly even)")
    fig.tight_layout()
    save(fig, "search_mpi_imbalance.png")


def problem_size_figure(med):
    """perft efficiency at several depths: bigger problems use workers better."""
    # Depth 4 is left out: it takes about 1 ms, which rounds to 0.000 s on 16 workers.
    depths = sorted({d for (m, p, d, _, _, k) in med if m == "perft" and p == "start" and k == "serial"
                     and med[(m, p, d, 1, 1, k)]["time"] >= 0.05})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, kind in zip(axes, ["openmp", "mpi"]):
        ax.axhline(1.0, ls="--", lw=1.2, color="#9c9c9c")
        ends = []
        for d, colour in zip(depths, DEPTH_RAMP[-len(depths):]):
            w = Workload(med, "perft", "start", d)
            pts = [(r * t, w.speedup(r, t) / (r * t)) for r, t in w.series(kind) if w.get(r, t)]
            xs, ys = zip(*pts)
            nodes = w.serial["nodes"]
            ax.plot(xs, ys, color=colour, marker=SERIES[kind][2],
                    label=f"depth {d}  ({nodes / 1e6:,.1f} M leaves, {w.serial['time']:.2f} s serial)")
            ends.append((ys[-1], f"d{d}"))
        ax.set_title(SERIES[kind][0])
        style_workers_axis(ax)
        ax.set_ylim(0, 1.15)
        end_labels(ax, ends)
        label_smt(ax, 1.12)
    axes[0].set_ylabel("efficiency (speedup / workers)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.suptitle("Scalability: perft from the start position at growing depth", y=1.09, fontweight="bold")
    fig.tight_layout()
    save(fig, "perft_problem_size.png")


def split_figure(med):
    """Heatmap: speedup for every way of splitting 8 and 16 workers into ranks × threads."""
    wls = [w for w in workloads(med, "perft") + workloads(med, "search")
           if w.get(2, 2)]  # only the main workloads ran the hybrid splits
    splits = [[(1, 8), (2, 4), (4, 2), (8, 1)], [(1, 16), (2, 8), (4, 4), (8, 2), (16, 1)]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.5 * len(wls) + 1.6),
                             gridspec_kw={"width_ratios": [4, 5]})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    for ax, cols in zip(axes, splits):
        grid = [[w.speedup(*c) for c in cols] for w in wls]
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=8, aspect="auto")
        for i, row in enumerate(grid):
            best = max(row)
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:.2f}×", ha="center", va="center", fontsize=9,
                        fontweight="bold" if v == best else "normal",
                        color="white" if v > 4 else TEXT)
        ax.set_xticks(range(len(cols)), [f"{r}×{t}" for r, t in cols])
        ax.set_yticks(range(len(wls)), [w.title for w in wls] if ax is axes[0] else [])
        ax.set_xlabel("MPI ranks × OpenMP threads")
        ax.set_title(f"{cols[0][1]} workers")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Speedup for each way of splitting the same workers (bold = best in row)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "splits.png")


def save(fig, name):
    path = os.path.join(PARALLEL_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


# -------------------------------------------------------------------- table

def summary(med):
    """A markdown table of every median, so the graphs' numbers can be read exactly."""
    out = ["# Benchmark results", "",
           "Median of the repetitions (`reps` column). Speedup = serial engine time / parallel time.",
           "Efficiency = speedup / workers. Nodes = positions visited (search) or leaves (perft).", ""]
    wrong = sum(not r["correct"] for r in med.values())
    out += [f"**Correctness:** {len(med) - wrong} of {len(med)} configurations gave exactly the serial "
            f"engine's answer (perft count, or best move and score) in every repetition.", ""]
    for mode in ["perft", "search"]:
        for w in workloads(med, mode):
            if w.serial["time"] < 0.05:
                out += [f"## {w.title}", "", f"Serial engine: {w.serial['time'] * 1000:.0f} ms. Too short to "
                        "time in parallel (16-worker runs round to 0.000 s), so it is left out.", ""]
                continue
            out += [f"## {w.title}", "",
                    f"Serial engine: {w.serial['time']:.3f} s, {int(w.serial['nodes']):,} nodes, "
                    f"answer `{w.serial['answer']}`", "",
                    "| ranks × threads | workers | time (s) | spread (s) | speedup | efficiency "
                    "| nodes / serial | first move (s) | MPI imbalance | reps |",
                    "|---|---|---|---|---|---|---|---|---|---|"]
            configs = sorted({(r, t) for (m, p, d, r, t, k) in med
                              if (m, p, d) == (w.mode, w.position, w.depth) and k != "serial"},
                             key=lambda c: (c[0] * c[1], c[0]))
            for r, t in configs:
                x = w.get(r, t)
                s = w.serial["time"] / x["time"]
                first = f"{x['first']:.3f}" if x["first"] is not None else "–"
                imb = f"{x['imbalance']:.2f}" if x["imbalance"] is not None else "–"
                flag = "" if x["correct"] else " **WRONG**"
                out.append(f"| {r} × {t}{flag} | {r * t} | {x['time']:.3f} | {x['spread']:.3f} | {s:.2f} "
                           f"| {s / (r * t):.2f} | {x['nodes'] / w.serial['nodes']:.3f} | {first} | {imb} "
                           f"| {x['reps']} |")
            out.append("")
    path = os.path.join(PARALLEL_DIR, "summary.md")
    open(path, "w").write("\n".join(out))
    print("wrote", path)


def serial_summary(med):
    """The serial engine's own results: the baseline every speedup is measured against."""
    out = ["# Serial engine results (../main.cpp)", "",
           "Median of the repetitions. These are the baseline times for every speedup in ../parallel/.", "",
           "| workload | time (s) | spread (s) | nodes | M nodes/s | answer | reps |",
           "|---|---|---|---|---|---|---|"]
    for mode in ["perft", "search"]:
        for w in workloads(med, mode):
            s = w.serial
            out.append(f"| {w.title} | {s['time']:.3f} | {s['spread']:.3f} | {int(s['nodes']):,} "
                       f"| {s['nodes'] / s['time'] / 1e6:.1f} | `{s['answer']}` | {s['reps']} |")
    path = os.path.join(SERIAL_DIR, "summary.md")
    open(path, "w").write("\n".join(out) + "\n")
    print("wrote", path)


def main():
    med = load()
    perft = [w for w in workloads(med, "perft") if w.get(2, 2)]     # the main perft workloads
    search = workloads(med, "search")
    scaling_figure(perft, "perft_scaling.png", "perft: strong scaling (fixed problem, more workers)")
    scaling_figure(search, "search_scaling.png", "Alpha-beta search: strong scaling (fixed problem, more workers)")
    overhead_figure(search)
    amdahl_figure(search)
    imbalance_figure(search)
    problem_size_figure(med)
    split_figure(med)
    summary(med)
    serial_summary(med)


if __name__ == "__main__":
    main()
