#!/usr/bin/env python3
"""Plot how hash-table throughput scales with GPU SMs and CPU threads (sm_sweep.csv, cpu_sweep.csv).
    make sweep cpu_sweep             # writes sm_sweep.csv and cpu_sweep.csv (see Makefile)
    python3 plot_sm_sweep.py         # -> sm_sweep_throughput.png, sm_sweep_efficiency.png
    python3 plot_sm_sweep.py --cpu-csv none          # GPU only
    python3 plot_sm_sweep.py --prefix fig/sweep --ext pdf
    python3 plot_sm_sweep.py --paper --prefix fig/sweep --ext pdf   # for the report (full page width)
    python3 plot_sm_sweep.py --tests insert,find_hit,insert_hot --only throughput   # a subset

"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from plot_results import (TABLES, EXTRA_COLOURS, TEST_ORDER, INK, INK_2, GRID, PAGE_W, human,
                          use_paper_style)

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]   # second cue besides colour


def load(path, column):
    """{table: {test: {count: mops}}} and the device name; {} if the file is missing."""
    data = defaultdict(lambda: defaultdict(dict))
    device = ""
    if not path or not os.path.exists(path):
        return data, device
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            data[row["table"]][row["test"]][int(row[column])] = float(row["mops"])
            device = row["gpu"]
    return data, device


def style(table, i):
    label, colour = TABLES.get(table, (table, EXTRA_COLOURS[i % len(EXTRA_COLOURS)]))
    return label, colour, MARKERS[i % len(MARKERS)]


def panel_axes(ax, paper):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=7 if paper else 8, length=2 if paper else 3)
    ax.grid(color=GRID, linewidth=0.6 if paper else 0.8)
    ax.set_axisbelow(True)


def pct(v, _pos=None):
    return f"{v:g}%"


def figure(data, total, kind, tables, tests, efficiency, subtitle, out, paper=False):
    """data: {table: {test: {count: mops}}}; total[table]: units in the whole device;
    kind[table]: 'SMs' or 'threads'."""
    cols = min(len(tests), 3)
    rows = (len(tests) + cols - 1) // cols
    if paper and len(tests) <= 3:   # one row, legend underneath
        cols, rows = len(tests), 1
    # paper, one row of panels: the legend goes underneath in one row, or two for > 5 tables
    legend_h = 0.25 if len(tables) <= 5 else 0.41
    size = (PAGE_W, 1.85 * rows + (legend_h if paper and len(tests) <= 3 else 0)) if paper \
        else (4.4 * cols, 3.9 * rows + 0.7)
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fs_title, fs_label, lw, ms = (8, 8, 1.2, 3.2) if paper else (10, 9, 2, 5)
    xmin = min(100 * s / total[t] for t in tables for test in tests for s in data[t][test])

    for k, test in enumerate(tests):
        ax = axes[k // cols][k % cols]
        panel_axes(ax, paper)
        ax.set_xscale("log")
        top, bottom = 0, float("inf")
        for i, table in enumerate(tables):
            pts = sorted(data[table][test].items())
            if not pts:
                continue
            xs = [100 * s / total[table] for s, _ in pts]
            ys = [m for _, m in pts]
            if efficiency:
                s0, y0 = pts[0]
                ys = [100 * (y / y0) / (s / s0) for (s, _), y in zip(pts, ys)]
            label, colour, marker = style(table, i)
            ax.plot(xs, ys, color=colour, marker=marker, markersize=ms, linewidth=lw,
                    linestyle="--" if kind[table] == "threads" else "-",
                    label=label, zorder=3)
            top, bottom = max(top, max(ys)), min(bottom, min(ys))
        if efficiency:
            ax.axhline(100, color=INK_2, linestyle=":", linewidth=0.9 if paper else 1.2, zorder=2,
                       label="linear scaling (100%)")
            ax.set_ylim(0, max(top, 100) * 1.1)
            ax.yaxis.set_major_formatter(FuncFormatter(pct))
        else:
            ax.set_yscale("log")
            ax.set_ylim(bottom / 1.6, top * 1.6)
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(human))
        ax.set_xlim(xmin / 1.3, 100 * 1.3)
        ax.set_xticks([1, 3, 10, 30, 100])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(pct))
        ax.set_title(test, loc="left", fontsize=fs_title, color=INK, fontweight="bold",
                     pad=2 if paper else None)
        if k // cols == rows - 1 or k + cols >= len(tests):
            ax.set_xlabel("Share of SMs / threads used (log)" if paper
                          else "Share of processor used (log)", fontsize=fs_label, color=INK_2,
                          labelpad=1 if paper else None)
        if k % cols == 0:
            ax.set_ylabel("Scaling efficiency" if efficiency else "Throughput (Mops/s, log)",
                          fontsize=fs_label, color=INK_2)

    # legend in the spare panel if there is one, else below the figure
    handles, labels = axes[0][0].get_legend_handles_labels()
    spare = rows * cols - len(tests)
    for k in range(len(tests), rows * cols):
        axes[k // cols][k % cols].axis("off")
    fs_legend = 7 if paper else 9
    if spare:
        axes[-1][-1].legend(handles, labels, loc="center", frameon=False, fontsize=fs_legend)
    else:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=fs_legend)
    if paper:   # no title: the caption has it
        if not spare and rows == 1:
            for leg in fig.legends:
                leg.remove()
            ncol = len(labels) if len(labels) <= 5 else (len(labels) + 1) // 2
            fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False,
                       fontsize=fs_legend, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2)
            legend_rows = (len(labels) + ncol - 1) // ncol
            fig.tight_layout(pad=0.3, w_pad=0.8,
                             rect=(0, (0.05 + 0.16 * legend_rows) / fig.get_figheight(), 1, 1))
        else:
            fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.8)
        fig.savefig(out, dpi=200)
        print(f"wrote {out}")
        return

    title = ("Scaling efficiency as the processor is filled" if efficiency
             else "Throughput as the processor is filled")
    # title block at fixed distances in inches from the top (fig.text, not suptitle, which
    # tight_layout would make room for a second time)
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / h, title, ha="left", va="top", fontsize=13, fontweight="bold",
             color=INK)
    fig.text(0.01, 1 - 0.42 / h, subtitle + ("  100% = speedup over the fewest units equals the ratio of units."
                                             if efficiency else "  Higher is better; 45\u00b0 slope = linear scaling."),
             va="top", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.65 / h), h_pad=1.5)
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default="sm_sweep.csv", help="GPU sweep (sms column)")
    ap.add_argument("--cpu-csv", default="cpu_sweep.csv", help="CPU sweep (threads column), or none")
    ap.add_argument("--gpu-sms", type=int, help="SMs in the whole GPU (default: most in the file)")
    ap.add_argument("--cpu-threads", type=int, help="threads in the whole CPU (default: most in the file)")
    ap.add_argument("--prefix", default="sm_sweep")
    ap.add_argument("--ext", default="png")
    ap.add_argument("--paper", action="store_true",
                    help="style for the report: full IEEE page width, serif, no title")
    ap.add_argument("--tests", help="comma-separated tests to plot (default: all)")
    ap.add_argument("--only", choices=["throughput", "efficiency"],
                    help="draw only this figure (default: both)")
    args = ap.parse_args()
    if args.paper:
        use_paper_style()

    gpu, gpu_dev = load(args.csv, "sms")
    cpu, cpu_dev = load(None if args.cpu_csv == "none" else args.cpu_csv, "threads")
    if set(gpu) & set(cpu):
        raise SystemExit(f"table in both CSVs: {set(gpu) & set(cpu)}")

    def most(d):
        return max((c for t in d.values() for r in t.values() for c in r), default=1)
    gpu_total, cpu_total = args.gpu_sms or most(gpu), args.cpu_threads or most(cpu)
    data, total, kind = {**gpu, **cpu}, {}, {}
    for t in gpu:
        total[t], kind[t] = gpu_total, "SMs"
    for t in cpu:
        total[t], kind[t] = cpu_total, "threads"

    present = set(data)
    tables = [t for t in TABLES if t in present] + sorted(present - set(TABLES))
    all_tests = {test for t in data.values() for test in t}
    tests = [s for s in TEST_ORDER if s in all_tests] + sorted(all_tests - set(TEST_ORDER))
    if args.tests:
        tests = [s for s in args.tests.split(",") if s in all_tests]

    parts = []
    if gpu:
        parts.append(f"GPU: {gpu_dev}, 100% = {gpu_total} SMs (green contexts)")
    if cpu:
        parts.append(f"CPU: {cpu_dev}, 100% = {cpu_total} threads (dashed)")
    subtitle = ";  ".join(parts) + "."

    if args.only != "efficiency":
        figure(data, total, kind, tables, tests, False, subtitle,
               f"{args.prefix}_throughput.{args.ext}", args.paper)
    if args.only != "throughput":
        figure(data, total, kind, tables, tests, True, subtitle,
               f"{args.prefix}_efficiency.{args.ext}", args.paper)

    # exact numbers
    for test in tests:
        for d, unit in ((gpu, "SMs"), (cpu, "threads")):
            if not d:
                continue
            counts = sorted({s for t in d for s in d[t][test]})
            print(f"\n{test} (Mops/s by {unit})")
            print(f"{'table':<18}" + "".join(f"{s:>9}" for s in counts))
            for t in [t for t in tables if t in d]:
                row = d[t][test]
                print(f"{t:<18}" + "".join(f"{row[s]:>9.0f}" if s in row else f"{'-':>9}" for s in counts))


if __name__ == "__main__":
    main()
