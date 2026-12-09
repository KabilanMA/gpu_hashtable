#!/usr/bin/env python3
"""Plot throughput (Mops/s) from results.csv as a grouped bar chart.

    python3 plot_results.py                      # results.csv -> throughput.png
    python3 plot_results.py --csv r.csv --out fig.pdf
    python3 plot_results.py --linear             # linear y axis instead of log
    python3 plot_results.py --paper --out fig.pdf --tex table.tex   # for the report

--paper draws for the report: one IEEE column wide, serif fonts, no title (the caption
has it), PDF-friendly fonts. --tex also writes the numbers as a LaTeX tabular.

One group of bars per test, one bar per table. If a (table, test) pair appears
more than once (make run appends), the last row is used. The y axis is log scale
by default because the CPU baseline is about 100x slower than the GPU tables.
Needs matplotlib.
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
    ("open_addr_lf",     ("Lock-free open addressing (GPU)", "#f47230")),
    ("open_addr_warp_lf", ("Lock-free open addressing, warp-coop (GPU)", "#008a17")),
    ("bcht_warp_lf",     ("Lock-free bucketed cuckoo, warp-coop (GPU)", "#ec4647")),
    ("cuco_dynamic_map", ("cuCollections dynamic_map (GPU)", "#f2a600")),
    ("slab_hash",        ("SlabHash, warp-coop lock-free (GPU)", "#00a3a3")),
    ("slab_hash_dup",    ("SlabHash, duplicate keys (GPU)", "#7f7f7f")),   # -DSLAB_INSERT_DUP
    ("splitorder_cpu",   ("Split-ordered lock-free (CPU)", "#ee7fac")),
    ("warp_coop_lf",     ("Warp-coop lock-free (GPU)",  "#6a4ce2")),   # not in the report set
])
EXTRA_COLOURS = ["#8a5a00", "#5a3a8a", "#3a5a00"]   # for tables not listed above
HATCHES = ["", "//", "..", "\\\\", "xx", "--", "oo", "++"]  # second cue besides colour

INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

# --paper: sizes in inches of an IEEE two-column page
COL_W, PAGE_W = 3.5, 7.16

# --paper: short legend labels (as the rows of the --tex table), so that a legend of every
# table fits the report's column or page width
PAPER_LABELS = {
    "lock_chain": "Lock-based",
    "open_addr_lf": "Lock-free OA",
    "open_addr_warp_lf": "Lock-free OA (warp)",
    "bcht_warp_lf": "Lock-free BCHT (warp)",
    "cuco_dynamic_map": "cuco dynamic_map",
    "slab_hash": "SlabHash",
    "slab_hash_dup": "SlabHash (dup. keys)",
    "splitorder_cpu": "Split-ordered (CPU)",
}


def use_paper_style():
    """Figures for the report: Times-like serif at the size of the caption text, fonts
    embedded as TrueType (pdf.fonttype 42) and a tight bounding box."""
    plt.rcParams.update({
        "font.family": "serif",
        # TrueType Times (or its metric clone): OpenType-CFF fonts such as TeX Gyre
        # Termes do not embed cleanly with pdf.fonttype 42
        "font.serif": ["Times New Roman", "Liberation Serif", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "hatch.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    # every plot script takes its labels from TABLES
    for t, label in PAPER_LABELS.items():
        if t in TABLES:
            TABLES[t] = (label, TABLES[t][1])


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
    ap.add_argument("--paper", action="store_true", help="style for the report (see above)")
    ap.add_argument("--tex", help="also write the numbers as a LaTeX tabular to this file")
    args = ap.parse_args()
    if args.paper:
        use_paper_style()

    data, device, ns = load(args.csv)
    tables_present = {t for t, _ in data}
    tests_present = {s for _, s in data}
    tests = [s for s in TEST_ORDER if s in tests_present] + \
            sorted(tests_present - set(TEST_ORDER))
    tables = [t for t in TABLES if t in tables_present] + \
             sorted(tables_present - set(TABLES))

    n = len(tables)
    # paper: one column wide, taller when the two-column legend has more than two rows
    paper_h = 2.3 + 0.14 * max(0, (n + 1) // 2 - 2)
    fig, ax = plt.subplots(figsize=(COL_W, paper_h) if args.paper else (11, 5.2))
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
               hatch=HATCHES[i % len(HATCHES)], edgecolor="white",
               linewidth=0.4 if args.paper else 0.8, zorder=3)

    if not args.linear:
        ax.set_yscale("log")
        lo = min(data.values())
        # from a whole decade below the lowest bar, with headroom above the highest
        ax.set_ylim(10 ** math.floor(math.log10(lo)), max(data.values()) * 1.6)
        ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(human))
    ax.set_xticks(range(len(tests)))
    ax.set_xticklabels(tests, color=INK)
    if args.paper:
        ax.set_ylabel("Mops/s" + (" (log)" if not args.linear else ""), color=INK)
    else:
        ax.set_ylabel("Throughput (Mops/s" + (", log scale)" if not args.linear else ")"), color=INK)

    # recessive axes and grid
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(axis="y", length=0, colors=INK_2)
    ax.tick_params(axis="x", length=0, pad=3 if args.paper else 6)
    ax.grid(axis="y", which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    devices = sorted(set(device[t] for t in tables))
    if args.paper:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False,
                  handlelength=1.4, columnspacing=1.0)
    else:
        title_and_legend(ax, devices, ns, n)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")
    if args.tex:
        write_tex(args.tex, data, tables, tests)

    # the same numbers as a table, for reading exact values
    w = max(len(t) for t in tables)
    print(f"\n{'table':<{w}}  " + "  ".join(f"{s:>10}" for s in tests))
    for t in tables:
        cells = [f"{data[(t, s)]:>10.1f}" if (t, s) in data else f"{'-':>10}" for s in tests]
        print(f"{t:<{w}}  " + "  ".join(cells))


def title_and_legend(ax, devices, ns, n):
    ax.set_title("Hash table throughput by operation", loc="left", color=INK,
                 fontsize=13, fontweight="bold", pad=26)
    ax.text(0, 1.02, "Higher is better.  " + (f"{', '.join(f'{n:,}' for n in sorted(ns))} operations per test.  " if ns else "")
            + "Devices: " + "; ".join(devices),
            transform=ax.transAxes, color=INK_2, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=n if n <= 4 else 3,
              frameon=False, fontsize=9, handlelength=1.6)



# short row labels for the LaTeX table
TEX_NAMES = {
    "lock_chain": "Lock-based",
    "open_addr_lf": "Lock-free OA",
    "open_addr_warp_lf": "Lock-free OA (warp)",
    "bcht_warp_lf": "Lock-free BCHT (warp)",
    "cuco_dynamic_map": "\\code{dynamic\\_map}",
    "slab_hash": "SlabHash",
    "splitorder_cpu": "Split-ord.\\ (CPU)",
}


def write_tex(path, data, tables, tests):
    """Mops/s as a booktabs tabular, one row per table; the best GPU value of each test in
    bold, and a last row with the best GPU table's speedup over the CPU table."""
    esc = lambda x: x.replace("_", "\\_")
    gpu = [t for t in tables if "cpu" not in t]
    cpu = [t for t in tables if "cpu" in t]
    lines = ["\\begin{tabular}{l" + "r" * len(tests) + "}", "\\toprule",
             "Table & " + " & ".join(f"\\code{{{esc(s)}}}" for s in tests) + " \\\\", "\\midrule"]
    for t in tables:
        best = {s: max((data[(g, s)] for g in gpu if (g, s) in data), default=None) for s in tests}
        cells = []
        for s in tests:
            if (t, s) not in data:
                cells.append("--")
                continue
            v = f"{data[(t, s)]:,.0f}".replace(",", "\\,")
            cells.append(f"\\textbf{{{v}}}" if t in gpu and data[(t, s)] == best[s] else v)
        lines.append(f"{TEX_NAMES.get(t, esc(t))} & " + " & ".join(cells) + " \\\\")
    if gpu and cpu:
        c = cpu[0]
        sp = []
        for s in tests:
            b = max((data[(g, s)] for g in gpu if (g, s) in data), default=None)
            sp.append(f"{b / data[(c, s)]:.0f}$\\times$" if b and (c, s) in data else "--")
        lines += ["\\midrule", "GPU/CPU & " + " & ".join(sp) + " \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w") as f:
        f.write("% generated by plot_results.py --tex; do not edit\n" + "\n".join(lines) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
