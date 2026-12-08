#!/usr/bin/env python3
"""Plot throughput (Mops/s) from results.csv as a grouped bar chart.
    python3 plot_results.py                      # results.csv -> throughput.png
    python3 plot_results.py --csv r.csv --out fig.pdf
    python3 plot_results.py --linear             # linear y axis instead of log

"""
import argparse
import csv
import math
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

# Fixed order of tests on the x axis (any other test name is appended after these).
TEST_ORDER = ["insert", "find_hit", "find_miss", "erase", "insert_hot"]

# Fixed table order and colour, so a table keeps its colour in every figure.
# Colours are the first slots of a colourblind-checked categorical palette.
TABLES = OrderedDict([
    ("lock_chain",       ("Lock-based chained (GPU)",   "#257de0")),
    ("warp_coop_lf",     ("Warp-coop lock-free (GPU)",  "#f47230")),
    ("cuco_static_map",  ("cuCollections static_map (GPU)",  "#00b894")),
    ("cuco_dynamic_map", ("cuCollections dynamic_map (GPU)", "#f2a600")),
    ("splitorder_cpu",   ("Split-ordered lock-free (CPU)", "#ee7fac")),
])
EXTRA_COLOURS = ["#008a17", "#6a4ce2", "#ec4647"]   # for tables not listed above
HATCHES = ["", "//", "..", "\\\\", "xx", "--", "oo", "++"]  # second cue besides colour

INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load(path):
    """{(table, test): mops} keeping the last row of each pair, plus device per table."""
    data, device, ns = {}, {}, set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            data[(row["table"], row["test"])] = float(row["mops"])
            device[row["table"]] = row["gpu"]
            if row["test"] != "insert_hot":
                ns.add(int(row["n"]))
    return data, device, ns


def human(v, _pos=None):
    if v >= 1000:
        return f"{v / 1000:g}K"
    return f"{v:g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default="results.csv")
    ap.add_argument("--out", default="throughput.png")
    ap.add_argument("--linear", action="store_true", help="linear instead of log y axis")
    args = ap.parse_args()

    data, device, ns = load(args.csv)
    tables_present = {t for t, _ in data}
    tests_present = {s for _, s in data}
    tests = [s for s in TEST_ORDER if s in tests_present] + \
            sorted(tests_present - set(TEST_ORDER))
    tables = [t for t in TABLES if t in tables_present] + \
             sorted(tables_present - set(TABLES))

    fig, ax = plt.subplots(figsize=(11, 5.2))
    n = len(tables)
    group = 0.82                      # width of one test's group of bars
    width = group / n
    for i, table in enumerate(tables):
        label, colour = TABLES.get(table, (table, EXTRA_COLOURS[(i - len(TABLES)) % len(EXTRA_COLOURS)]))
        xs, ys = [], []
        for j, test in enumerate(tests):
            if (table, test) in data:
                xs.append(j - group / 2 + (i + 0.5) * width)
                ys.append(data[(table, test)])
        ax.bar(xs, ys, width=width * 0.92, color=colour, label=f"{label}",
               hatch=HATCHES[i % len(HATCHES)], edgecolor="white", linewidth=0.8, zorder=3)

    if not args.linear:
        ax.set_yscale("log")
        lo = min(data.values())
        ax.set_ylim(bottom=10 ** math.floor(math.log10(lo)))   # start at a whole decade
        ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(human))
    ax.set_xticks(range(len(tests)))
    ax.set_xticklabels(tests, color=INK)
    ax.set_ylabel("Throughput (Mops/s" + (", log scale)" if not args.linear else ")"), color=INK)

    # recessive axes and grid
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(axis="y", length=0, colors=INK_2)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.grid(axis="y", which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    devices = sorted(set(device[t] for t in tables))
    ax.set_title("Hash table throughput by operation", loc="left", color=INK,
                 fontsize=13, fontweight="bold", pad=26)
    ax.text(0, 1.02, "Higher is better.  " + (f"{', '.join(f'{n:,}' for n in sorted(ns))} operations per test.  " if ns else "")
            + "Devices: " + "; ".join(devices),
            transform=ax.transAxes, color=INK_2, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=min(n, 3),
              frameon=False, fontsize=9, handlelength=1.6)

    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")

    # the same numbers as a table, for reading exact values
    w = max(len(t) for t in tables)
    print(f"\n{'table':<{w}}  " + "  ".join(f"{s:>10}" for s in tests))
    for t in tables:
        cells = [f"{data[(t, s)]:>10.1f}" if (t, s) in data else f"{'-':>10}" for s in tests]
        print(f"{t:<{w}}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
