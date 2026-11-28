#!/usr/bin/env python3
"""Large-N benchmark: strong and weak scaling, serial vs parallel.

    python3 bench/large_n.py run     # about 4 h 40 min on 8 cores; safe to stop and re-run, it resumes
    python3 bench/large_n.py plot    # writes the plots and tables

Output is split by engine:
    large_n/serial/    runs.csv (serial engine + hardware-ceiling runs), tables/
    large_n/parallel/  runs.csv (parallel engine runs), tables/, plots/

Strong scaling: the problem size N is fixed and the number of workers p grows.
    speedup     S(p) = T_serial / T(p)      (T_serial = the original serial engine)
    efficiency  E(p) = S(p) / p
    Karp-Flatt  e(p) = (1/S - 1/p) / (1 - 1/p), the serial fraction implied by the measurement

Weak scaling: the problem size grows with p (N = n * p, n fixed per worker).
    Ideal is a flat run time. Work per position is not exactly equal, so work is
    measured in perft leaves (W) and run time is normalised by it:
    weak efficiency  E_w(p) = (W(p) / T(p)) / (p * W(1) / T(1))
    scaled speedup   p * E_w(p)              (Gustafson's law)
    The serial engine has no batch mode, so the 1-worker parallel run is the
    baseline here; the strong-scaling tables show 1 worker costs the same as serial.
"""
import csv
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict

import plot as base          # bench/plot.py: shared chart style and helpers
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "large_n"))
SIDES = ("serial", "parallel")   # sub-folders of ROOT, one per engine
SERIAL = os.path.join(HERE, "..", "..", "chess")
PARALLEL = os.path.join(HERE, "..", "chess_parallel")
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MIDDLEGAME = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"

WORKERS = [1, 2, 4, 8, 16]
OPENMP = [(1, p) for p in WORKERS]
MPI = [(p, 1) for p in WORKERS[1:]]
HYBRID = [(2, 2), (2, 4), (2, 8), (4, 4)]
ALL = OPENMP + MPI + HYBRID

# Strong scaling: (name, mode, depth, fen, reps). Serial times on this machine are
# in the comments. N is the number of perft leaves / search nodes.
STRONG = [
    ("perft d7",            "perft",  7,  START,      3),   # N = 3.2 billion leaves,  ~51 s serial
    ("search start d10",      "search", 10, START,      1),   # N = 2.5 billion nodes,   ~4.5 min serial
    ("search middlegame d10", "search", 10, MIDDLEGAME, 1),   # N = 3.2 billion nodes,   ~6 min serial
    ("search kiwipete d11",   "search", 11, KIWIPETE,   1),   # N = 1.2 billion nodes,   ~3 min serial
    ("perft d8",            "perft",  8,  START,      1),   # N = 85 billion leaves,  ~22 min serial
]

# Hardware ceiling: k independent copies of the serial engine running at once,
# with no communication at all. When all cores are busy the CPU runs at a lower
# clock and hyperthreads share a core, so even this cannot reach k times the
# throughput. Speedup k * T(1 copy) / T(k copies) is the best any parallel
# version could do on this machine.
CEILING = ("ceiling perft d7", "perft", 7, START)

# Weak scaling: (name, depth, positions per worker, reps). Each position is a
# perft(depth) of about 430,000 leaves at depth 4.
WEAK = [
    ("weak 500/worker",  4, 500,  3),
    ("weak 4000/worker", 4, 4000, 3),
]

FIELDS = ["study", "name", "mode", "depth", "count", "kind", "ranks", "threads", "workers", "rep",
          "time", "nodes", "answer", "first", "imbalance"]
LINE_RE = {
    "time": re.compile(r"([\d.]+) s\s+[\d.]+ Mnps"),
    "first": re.compile(r"first ([\d.]+) s"),
    "imbalance": re.compile(r"imbalance ([\d.]+)"),
}


# ---------------------------------------------------------------------- run

def kind(ranks, threads):
    return "openmp" if ranks == 1 else "mpi" if threads == 1 else "hybrid"


def execute(args, ranks=None, threads=None):
    """Runs the serial engine (ranks None) or the parallel one; returns its parsed summary line."""
    if ranks is None:
        cmd, env = [SERIAL] + args, None
    else:
        env = dict(os.environ, OMP_NUM_THREADS=str(threads))
        cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(ranks), PARALLEL] + args
    last = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    row = {f: (float(m.group(1)) if (m := r.search(last)) else "") for f, r in LINE_RE.items()}
    if m := re.search(r"perft\(\d+\) = (\d+)", last):            # perft
        row.update(nodes=int(m.group(1)), answer=m.group(1))
    elif m := re.search(r"bestmove (\S+)\s+score (-?\d+).*?nodes (\d+)", last):   # search
        row.update(nodes=int(m.group(3)), answer=f"{m.group(1)} {m.group(2)}")
    else:                                                          # batch
        row.update(nodes=int(re.search(r"nodes (\d+)", last).group(1)), answer="")
    return row


def copies(args, k):
    """Runs k serial engines at once; returns the mean of their times, like execute()."""
    procs = [subprocess.Popen([SERIAL] + args, stdout=subprocess.PIPE, text=True) for _ in range(k)]
    lasts = [p.communicate()[0].strip().splitlines()[-1] for p in procs]
    times = [float(LINE_RE["time"].search(last).group(1)) for last in lasts]
    nodes = int(re.search(r"perft\(\d+\) = (\d+)", lasts[0]).group(1))
    return dict(time=statistics.mean(times), nodes=nodes, answer=str(nodes), first="", imbalance="")


def plan():
    """Every run to do, as (fields, args, ranks, threads), most useful first. ranks None = serial
    engine; fields["study"] == "ceiling" = `ranks` independent serial copies."""
    jobs = []
    name, mode, depth, fen = CEILING
    for k in WORKERS:
        jobs.append((dict(study="ceiling", name=name, mode=mode, depth=depth, count="", rep=0),
                     [mode, str(depth), fen], k, 1))
    for name, depth, per_worker, reps in WEAK:
        for rep in range(reps):
            for r, t in ALL:
                count = per_worker * r * t
                fields = dict(study="weak", name=name, mode="batch", depth=depth, count=count, rep=rep)
                jobs.append((fields, ["batch", str(depth), str(count)], r, t))
    for name, mode, depth, fen, reps in STRONG:
        for rep in range(reps):
            fields = dict(study="strong", name=name, mode=mode, depth=depth, count="", rep=rep)
            jobs.append((fields, [mode, str(depth), fen], None, None))      # serial engine
            for r, t in ALL:
                jobs.append((fields, [mode, str(depth), fen], r, t))
    return jobs


def side(kind):
    """Which folder a run belongs in: the serial engine's runs (incl. the ceiling) or the parallel engine's."""
    return "serial" if kind in ("serial", "ceiling") else "parallel"


def read_runs():
    rows = []
    for s in SIDES:
        path = os.path.join(ROOT, s, "runs.csv")
        if os.path.exists(path):
            rows += list(csv.DictReader(open(path)))
    return rows


def open_runs(s):
    """Opens large_n/<s>/runs.csv for appending (writing the header if it is new)."""
    path = os.path.join(ROOT, s, "runs.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    f = open(path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        writer.writeheader()
    return f, writer


def run():
    done, serial_answer = set(), {}
    for r in read_runs():
        done.add((r["name"], r["rep"], r["kind"], r["ranks"], r["threads"]))
        if r["kind"] == "serial":
            serial_answer[r["name"]] = r["answer"]
    jobs = plan()
    out = {s: open_runs(s) for s in SIDES}
    for i, (fields, args, r, t) in enumerate(jobs, 1):
        k = "serial" if r is None else "ceiling" if fields["study"] == "ceiling" else kind(r, t)
        ranks, threads = (1, 1) if r is None else (r, t)
        key = (fields["name"], str(fields["rep"]), k, str(ranks), str(threads))
        if key in done:
            continue
        result = copies(args, r) if k == "ceiling" else execute(args, r, t)
        row = dict(fields, **result, kind=k, ranks=ranks, threads=threads, workers=ranks * threads)
        # Every parallel answer must match the serial engine's (perft count / best move + score).
        if k == "serial":
            serial_answer[fields["name"]] = row["answer"]
        elif fields["name"] in serial_answer and row["answer"] != serial_answer[fields["name"]]:
            sys.exit(f"WRONG ANSWER: {row}")
        f, writer = out[side(k)]
        writer.writerow(row)
        f.flush()
        print(f"[{i:3}/{len(jobs)}] {fields['name']:22} rep {fields['rep']} {k:6} {ranks:2}x{threads:<2} "
              f"{row['time']:9.3f} s  {row['answer']}", flush=True)
    print("done:", ", ".join(os.path.join(ROOT, s, "runs.csv") for s in SIDES))


# --------------------------------------------------------------------- plot

def load():
    """{(name, ranks, threads, kind): {time, nodes, ...medians}} plus each study's names in order."""
    groups = defaultdict(list)
    for r in read_runs():
        groups[(r["name"], int(r["ranks"]), int(r["threads"]), r["kind"])].append(r)
    med = {}
    for key, rows in groups.items():
        m = lambda f: statistics.median(float(r[f]) for r in rows) if rows[0][f] != "" else None
        med[key] = dict(time=m("time"), nodes=m("nodes"), first=m("first"), imbalance=m("imbalance"),
                        count=rows[0]["count"], answer=rows[0]["answer"], reps=len(rows),
                        spread=max(float(r["time"]) for r in rows) - min(float(r["time"]) for r in rows),
                        depth=rows[0]["depth"], mode=rows[0]["mode"])
    names = lambda study: [n for n, *_ in (STRONG if study == "strong" else WEAK)
                           if any(k[0] == n for k in med)]
    return med, names("strong"), names("weak")


def points(med, name, kind_):
    """[(workers, ranks, threads, median row)] along one scaling line, 1 worker first."""
    line = {"openmp": OPENMP, "mpi": [(1, 1)] + MPI, "hybrid": [(1, 1), (2, 1)] + [c for c in HYBRID if c[0] == 2]}
    out = []
    for r, t in line[kind_]:
        row = med.get((name, r, t, kind(r, t)))
        if row:
            out.append((r * t, r, t, row))
    return out


def ceiling_speedup(med):
    """{k: best possible speedup on k workers}, from the independent-copies runs."""
    name = CEILING[0]
    one = med.get((name, 1, 1, "ceiling"))
    if not one:
        return {}
    return {k: k * one["time"] / med[(name, k, 1, "ceiling")]["time"]
            for k in WORKERS if (name, k, 1, "ceiling") in med}


def draw_ceiling(ax, med, name, per_worker):
    """Draws the hardware ceiling on perft panels (search does different work, so it gets none)."""
    ceil = ceiling_speedup(med)
    if ceil and med[(name, 1, 1, "serial")]["mode"] == "perft":
        ks = sorted(ceil)
        ax.plot(ks, [ceil[k] / (k if per_worker else 1) for k in ks], color="#6a4ce2", ls="-.", lw=1.5,
                marker="D", markersize=5, label="hardware ceiling (k independent serial copies)")


def strong_metrics(med, name):
    serial = med[(name, 1, 1, "serial")]
    lines = {}
    for k in base.SERIES:
        pts = []
        for p, r, t, row in points(med, name, k):
            s = serial["time"] / row["time"]
            kf = (1 / s - 1 / p) / (1 - 1 / p) if p > 1 else None
            pts.append(dict(p=p, ranks=r, threads=t, time=row["time"], speedup=s, efficiency=s / p,
                            karp_flatt=kf, nodes_ratio=row["nodes"] / serial["nodes"], row=row))
        lines[k] = pts
    return serial, lines


def weak_metrics(med, name):
    one = med[(name, 1, 1, "openmp")]
    rate1 = one["nodes"] / one["time"]
    lines = {}
    for k in base.SERIES:
        pts = []
        for p, r, t, row in points(med, name, k):
            e = (row["nodes"] / row["time"]) / (p * rate1)
            pts.append(dict(p=p, ranks=r, threads=t, time=row["time"], efficiency=e, scaled_speedup=p * e,
                            raw_efficiency=one["time"] / row["time"], row=row))
        lines[k] = pts
    return one, lines


def panel_grid(n, height=3.4):
    fig, axes = plt.subplots(1, n, figsize=(3.7 * n + 0.6, height), squeeze=False)
    return fig, axes[0]


def draw_lines(ax, lines, field, fmt):
    ends = []
    for k, (label, colour, marker) in base.SERIES.items():
        pts = [q for q in lines[k] if q[field] is not None]
        if not pts:
            continue
        ax.plot([q["p"] for q in pts], [q[field] for q in pts], color=colour, marker=marker, label=label)
        ends.append((pts[-1][field], f"{base.SHORT[k]} {fmt(pts[-1][field])}"))
    return ends


def finish(fig, axes, title, ylabel, name, smt_label_at_bottom=False):
    for ax in axes:   # label the shaded region past 8 workers, at the top (or bottom) of each panel
        y, va = (0.02, "bottom") if smt_label_at_bottom else (0.98, "top")
        ax.text(base.PHYSICAL_CORES * 1.06, y, "hyperthreads", color=base.MUTED, fontsize=8, va=va,
                transform=transforms.blended_transform_factory(ax.transData, ax.transAxes))
    axes[0].set_ylabel(ylabel)
    # The legend comes from the panel with the most entries (perft panels also show the ceiling).
    handles, labels = max((ax.get_legend_handles_labels() for ax in axes), key=lambda hl: len(hl[1]))
    base.legend_on_top(fig, handles, labels, len(labels))   # one row
    fig.suptitle(title, y=1.1, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(ROOT, "parallel", "plots", name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def describe(med, name):
    serial = med.get((name, 1, 1, "serial"))
    if serial:
        n = serial["nodes"]
        what = "leaves" if serial["mode"] == "perft" else "nodes"
        return f"{name}\nN = {n / 1e9:.2f} billion {what}" if n >= 1e9 else f"{name}\nN = {n / 1e6:.0f} million {what}"
    return name


def plot_strong(med, names):
    # Run time, log-log: serial time as a flat reference, ideal = T_serial / p.
    fig, axes = panel_grid(len(names))
    for ax, name in zip(axes, names):
        serial, lines = strong_metrics(med, name)
        ax.plot(base.WORKERS, [serial["time"] / p for p in base.WORKERS], ls="--", lw=1.2, color="#9c9c9c",
                label="ideal (serial time / workers)")
        ax.axhline(serial["time"], lw=1.2, color=base.TEXT, ls=":", label="serial engine")
        draw_lines(ax, lines, "time", lambda v: f"{v:.3g} s")   # exact values are in tables/
        ax.set_yscale("log")
        ax.set_ylim(top=ax.get_ylim()[1] * 2)   # room for the "hyperthreads" label above the serial line
        base.style_workers_axis(ax)
        ax.set_title(describe(med, name), fontsize=10)
    finish(fig, axes, "Strong scaling: run time for a fixed problem (log scale; lower is better)",
           "run time (s)", "strong_time.png")

    for field, title, ylabel, ylim, fmt, file in [
        ("speedup", "Strong scaling: speedup over the serial engine", "speedup  T_serial / T(p)",
         (0, 17), lambda v: f"{v:.1f}×", "strong_speedup.png"),
        ("efficiency", "Strong scaling: efficiency (1.0 = every worker fully used)", "efficiency  S(p) / p",
         (0, 1.15), lambda v: f"{v:.2f}", "strong_efficiency.png"),
        ("karp_flatt", "Karp–Flatt metric: serial fraction implied by the measured speedup (lower is better)",
         "experimental serial fraction e", None, lambda v: f"{v:.2f}", "strong_karp_flatt.png"),
    ]:
        fig, axes = panel_grid(len(names))
        for ax, name in zip(axes, names):
            _, lines = strong_metrics(med, name)
            if field == "speedup":
                ax.plot(base.WORKERS, base.WORKERS, ls="--", lw=1.2, color="#9c9c9c", label="ideal")
                draw_ceiling(ax, med, name, per_worker=False)
            if field == "efficiency":
                ax.axhline(1, ls="--", lw=1.2, color="#9c9c9c", label="ideal")
                draw_ceiling(ax, med, name, per_worker=True)
            ends = draw_lines(ax, lines, field, fmt)
            base.style_workers_axis(ax)
            if ylim:
                ax.set_ylim(*ylim)
            else:   # Karp-Flatt: headroom so the top end-label stays inside the panel
                ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
            if field == "karp_flatt":
                ax.set_xlim(1.7, 19)
            base.end_labels(ax, ends)
            ax.set_title(describe(med, name), fontsize=10)
        finish(fig, axes, title, ylabel, file, smt_label_at_bottom=(field == "karp_flatt"))

    search = [n for n in names if med[(n, 1, 1, "serial")]["mode"] == "search"]
    if search:
        fig, axes = panel_grid(len(search))
        for ax, name in zip(axes, search):
            _, lines = strong_metrics(med, name)
            ax.axhline(1, ls="--", lw=1.2, color="#9c9c9c", label="serial node count")
            ends = draw_lines(ax, lines, "nodes_ratio", lambda v: f"{v:.2f}×")
            base.style_workers_axis(ax)
            ax.set_ylim(0.8, max(1.3, max(e[0] for e in ends) * 1.1))   # set before labelling: end_labels spaces by the y range
            base.end_labels(ax, ends)
            ax.set_title(describe(med, name), fontsize=10)
        finish(fig, axes, "Search overhead at large N: nodes searched / serial nodes", "node ratio",
               "strong_search_overhead.png", smt_label_at_bottom=True)


def plot_weak(med, names):
    for field, title, ylabel, file, fmt in [
        ("time", "Weak scaling: run time when the problem grows with the workers (ideal = flat)",
         "run time (s)", "weak_time.png", lambda v: f"{v:.3g} s"),
        ("efficiency", "Weak scaling: efficiency (work-normalised; 1.0 = ideal)", "weak efficiency",
         "weak_efficiency.png", lambda v: f"{v:.2f}"),
        ("scaled_speedup", "Weak scaling: scaled speedup (Gustafson's law)", "scaled speedup  p × E_w(p)",
         "weak_scaled_speedup.png", lambda v: f"{v:.1f}×"),
    ]:
        fig, axes = panel_grid(len(names))
        for ax, name in zip(axes, names):
            one, lines = weak_metrics(med, name)
            if field == "time":
                ax.axhline(one["time"], ls="--", lw=1.2, color="#9c9c9c", label="ideal (1-worker time)")
                ax.set_ylim(0, max(q["time"] for l in lines.values() for q in l) * 1.3)   # headroom for the "hyperthreads" label
            elif field == "efficiency":
                ax.axhline(1, ls="--", lw=1.2, color="#9c9c9c", label="ideal")
                ax.set_ylim(0, 1.15)
            else:
                ax.plot(base.WORKERS, base.WORKERS, ls="--", lw=1.2, color="#9c9c9c", label="ideal")
                ax.set_ylim(0, 17)
            base.end_labels(ax, draw_lines(ax, lines, field, fmt))
            base.style_workers_axis(ax)
            per = int(one["count"])
            ax.set_title(f"{per:,} positions per worker, perft({one['depth']}) each\n"
                         f"N = {per:,} × workers (up to {16 * per:,})", fontsize=10)
        finish(fig, axes, title, ylabel, file)


# ------------------------------------------------------------------- tables

def write_table(s, file, header, rows, intro):
    """Writes the same table as markdown (to read) and CSV (to load into a spreadsheet) to large_n/<s>/tables/."""
    path = os.path.join(ROOT, s, "tables", file)
    with open(path + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = [intro, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    open(path + ".md", "w").write("\n".join(md) + "\n")
    print("wrote", path + ".md/.csv")


def tables(med, strong, weak):
    rows = []
    for name in strong:
        s = med[(name, 1, 1, "serial")]
        rows.append([name, s["mode"], s["depth"], f"{int(s['nodes']):,}", f"{s['time']:.3f}",
                     f"{s['nodes'] / s['time'] / 1e6:.1f}", s["answer"], s["reps"]])
    write_table("serial", "serial_baseline", ["workload", "mode", "depth", "N (leaves / nodes)", "serial time (s)",
                                    "M nodes/s", "answer", "reps"], rows,
                "# Serial engine (../main.cpp) on each strong-scaling workload")

    ceil = ceiling_speedup(med)
    if ceil:
        one = med[(CEILING[0], 1, 1, "ceiling")]["time"]
        rows = [[k, f"{med[(CEILING[0], k, 1, 'ceiling')]['time']:.3f}", f"{ceil[k]:.2f}", f"{ceil[k] / k:.2f}"]
                for k in sorted(ceil)]
        write_table("serial", "hardware_ceiling", ["independent copies k", "mean time per copy (s)",
                                         "ceiling speedup k·T(1)/T(k)", "ceiling efficiency"], rows,
                    f"# Hardware ceiling: k copies of the serial engine running {CEILING[1]} {CEILING[2]} at once "
                    f"(1 copy alone: {one:.3f} s). No communication, so this is the best speedup any parallel "
                    "version can get on this machine.")

    rows = []
    for name in strong:
        serial, lines = strong_metrics(med, name)
        rows.append([name, "serial", 1, 1, 1, f"{serial['time']:.3f}", "1.00", "1.00", "", "1.000", "", "",
                     serial["reps"]])
        seen = set()
        for k in base.SERIES:
            for q in lines[k]:
                if (q["ranks"], q["threads"]) in seen:
                    continue
                seen.add((q["ranks"], q["threads"]))
                rows.append([name, kind(q["ranks"], q["threads"]), q["ranks"], q["threads"], q["p"],
                             f"{q['time']:.3f}", f"{q['speedup']:.2f}", f"{q['efficiency']:.2f}",
                             f"{q['karp_flatt']:.3f}" if q["karp_flatt"] is not None else "",
                             f"{q['nodes_ratio']:.3f}",
                             f"{q['row']['imbalance']:.2f}" if q["row"]["imbalance"] is not None else "",
                             f"{q['speedup'] / ceil[q['p']]:.0%}" if serial["mode"] == "perft" and q["p"] in ceil else "",
                             q["row"]["reps"]])
        for r, t in HYBRID:   # splits not on a plotted line (e.g. 4 × 4)
            row = med.get((name, r, t, "hybrid"))
            if row and (r, t) not in seen:
                sp = serial["time"] / row["time"]
                rows.append([name, "hybrid", r, t, r * t, f"{row['time']:.3f}", f"{sp:.2f}", f"{sp / (r * t):.2f}",
                             f"{(1 / sp - 1 / (r * t)) / (1 - 1 / (r * t)):.3f}",
                             f"{row['nodes'] / serial['nodes']:.3f}", f"{row['imbalance']:.2f}",
                             f"{sp / ceil[r * t]:.0%}" if serial["mode"] == "perft" and r * t in ceil else "",
                             row["reps"]])
    write_table("parallel", "strong_scaling", ["workload", "kind", "ranks", "threads", "workers", "time (s)", "speedup",
                                   "efficiency", "Karp-Flatt e", "nodes / serial", "MPI imbalance",
                                   "% of hardware ceiling", "reps"], rows,
                "# Strong scaling (fixed N). Speedup is against the serial engine; median of `reps` runs.")

    rows = []
    for name in weak:
        one, lines = weak_metrics(med, name)
        seen = set()
        for k in base.SERIES:
            for q in lines[k]:
                if (q["ranks"], q["threads"]) in seen:
                    continue
                seen.add((q["ranks"], q["threads"]))
                row = q["row"]
                rows.append([name, kind(q["ranks"], q["threads"]), q["ranks"], q["threads"], q["p"], row["count"],
                             f"{int(row['nodes']):,}", f"{q['time']:.3f}", f"{q['raw_efficiency']:.2f}",
                             f"{q['efficiency']:.2f}", f"{q['scaled_speedup']:.2f}",
                             f"{row['imbalance']:.2f}", row["reps"]])
    write_table("parallel", "weak_scaling", ["study", "kind", "ranks", "threads", "workers", "positions N", "leaves W",
                                 "time (s)", "T(1)/T(p)", "weak efficiency", "scaled speedup", "MPI imbalance",
                                 "reps"], rows,
                "# Weak scaling (N grows with workers). Weak efficiency = (W(p)/T(p)) / (p · W(1)/T(1)); "
                "T(1)/T(p) is the same without normalising for work.")


def plot_all():
    for d in ("serial/tables", "parallel/tables", "parallel/plots"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    med, strong, weak = load()
    strong = [n for n in strong if (n, 1, 1, "serial") in med]
    weak = [n for n in weak if (n, 1, 1, "openmp") in med]
    if strong:
        plot_strong(med, strong)
    if weak:
        plot_weak(med, weak)
    tables(med, strong, weak)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("run", "plot"):
        sys.exit("usage: large_n.py run|plot")
    run() if sys.argv[1] == "run" else plot_all()
