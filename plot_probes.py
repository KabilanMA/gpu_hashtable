#!/usr/bin/env python3
"""Plot the average probes (and retries) per operation from probes.csv (make probes).

    python3 plot_probes.py --csv results/probes.csv --results results/results.csv \\
                           --prefix results/probes             # -> probes_per_op.png,
                                                               #    probes_vs_throughput.png
    python3 plot_probes.py --paper --ext pdf --tex table.tex   # for the report

probes_per_op: per test, one bar per table: probes per operation (top) and retries per
operation (bottom, log scale; a retry is a failed CAS or a failed try_lock that is repeated).
probes_vs_throughput: one point per (table, test) with both a probe count and a throughput
in results.csv (make run): probes per operation against Mops/s. A probe is one read of the
table's probe unit (a slot, a window or bucket of slots, a chain node), named in the legend.
Units differ by table and the points mix operation types, so this figure shows where each
operation sits; it is not a test of probes as a predictor across tables (for that, vary the
load factor within one table).
--tex writes probes per operation (retries in parentheses) as a LaTeX tabular.

If a (table, test) pair appears more than once (the scripts append), the last row is used.
Needs matplotlib.
"""
import argparse
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

from plot_results import (TABLES, EXTRA_COLOURS, HATCHES, INK, INK_2, GRID, COL_W, PAGE_W,
                          TEST_ORDER, PAPER_LABELS, TEX_NAMES, use_paper_style,
                          human)

MARKERS = {"insert": "o", "find_hit": "s", "find_miss": "D", "erase": "^", "insert_hot": "v"}


def load_probes(path):
    """{(table, test): (probes/op, retries/op)}, unit and device per table, n per test."""
    data, unit, device, ns = {}, {}, {}, {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["table"], row["test"])
            data[key] = (float(row["probes_per_op"]), float(row["retries_per_op"]))
            unit[row["table"]] = row["unit"]
            device[row["table"]] = row["gpu"]
            ns[key] = int(row["n"])
    return data, unit, device, ns


def load_throughput(path):
    """{(table, test): (mops, n)}, last row of each pair; {} if the file is missing."""
    out = {}
    try:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                out[(row["table"], row["test"])] = (float(row["mops"]), int(row["n"]))
    except FileNotFoundError:
        pass
    return out


def style(table, i):
    label, colour = TABLES.get(table, (table, EXTRA_COLOURS[i % len(EXTRA_COLOURS)]))
    return label, colour


def axes_style(ax, paper):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=7 if paper else 8, length=2 if paper else 3)
    ax.grid(axis="y", color=GRID, linewidth=0.6 if paper else 0.8)
    ax.set_axisbelow(True)


def per_op_figure(data, unit, device, tables, tests, out, paper):
    fs = 8 if paper else 9
    size = (PAGE_W, 3.6) if paper else (max(10, 1.9 * len(tests) + 2), 7.5)
    fig, (top, bot) = plt.subplots(2, 1, figsize=size, sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    group = 0.8
    width = group / len(tables)
    lo_retry = None
    for i, t in enumerate(tables):
        label, colour = style(t, i)
        xs, ps, rx, rs = [], [], [], []
        for j, test in enumerate(tests):
            if (t, test) in data:
                x = j - group / 2 + (i + 0.5) * width
                p, r = data[(t, test)]
                xs.append(x)
                ps.append(p)
                if r > 0:           # log axis: zero retries draw no bar
                    rx.append(x)
                    rs.append(r)
                    lo_retry = r if lo_retry is None else min(lo_retry, r)
        kw = dict(width=width * 0.92, color=colour, hatch=HATCHES[i % len(HATCHES)],
                  edgecolor="white", linewidth=0.4 if paper else 0.8, zorder=3)
        top.bar(xs, ps, label=f"{label}: {unit[t]}", **kw)
        bot.bar(rx, rs, **kw)
        if not paper:
            for x, p in zip(xs, ps):
                top.text(x, p, f"{p:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK_2,
                         rotation=90)
    for ax in (top, bot):
        axes_style(ax, paper)
    top.set_ylabel("Probes per operation", color=INK_2, fontsize=fs)
    top.set_ylim(0, max(p for p, _ in data.values()) * 1.22)
    bot.set_yscale("log")
    if lo_retry:
        bot.set_ylim(bottom=10 ** math.floor(math.log10(lo_retry)))
    bot.yaxis.set_minor_locator(NullLocator())
    bot.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    bot.set_ylabel("Retries/op (log)" if paper else "Retries per operation (log)", color=INK_2, fontsize=fs)
    top.set_ylabel("Probes/op" if paper else "Probes per operation", color=INK_2, fontsize=fs)
    fig.align_ylabels((top, bot))
    bot.set_xticks(range(len(tests)))
    bot.set_xticklabels(tests, color=INK, fontsize=fs)
    bot.tick_params(axis="x", length=0)
    ncol = 2 if paper or len(tables) > 3 else len(tables)
    if paper:
        top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False,
                   handlelength=1.4, columnspacing=1.2)
    else:
        top.set_title("Average probes and retries per operation", loc="left", color=INK,
                      fontsize=13, fontweight="bold", pad=44)
        devs = "; ".join(sorted(set(device[t] for t in tables)))
        top.text(0, 1.03, "Lower is better. A probe is one read of the table's probe unit "
                 "(legend); a retry is a failed CAS or try_lock that is repeated.\n"
                 f"Same tests and keys as the throughput benchmark. {devs}.",
                 transform=top.transAxes, color=INK_2, fontsize=8.5, va="bottom")
        fig.legend(*top.get_legend_handles_labels(), loc="lower center", ncol=ncol,
                   frameon=False, fontsize=8.5)
        fig.subplots_adjust(bottom=0.08 + 0.035 * math.ceil(len(tables) / ncol))
    if paper:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=(0, 0.035 * math.ceil(len(tables) / ncol) + 0.02, 1, 1))
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


def vs_figure(data, ns, thr, unit, tables, tests, out, paper):
    pts = []   # (table, test, probes, mops)
    for t in tables:
        for test in tests:
            if (t, test) in data and (t, test) in thr:
                mops, n = thr[(t, test)]
                if n != ns[(t, test)]:
                    print(f"warning: {t} {test}: probes counted at n = {ns[(t, test)]}, "
                          f"throughput measured at n = {n}")
                pts.append((t, test, data[(t, test)][0], mops))
    if len(pts) < 2:
        print("no (table, test) pairs with both probes and throughput: skipping "
              f"{out} (make run, make probes)")
        return
    fs = 8 if paper else 9
    fig, ax = plt.subplots(figsize=(COL_W, 3.2) if paper else (9, 6.5))
    for i, t in enumerate(tables):
        label, colour = style(t, i)
        for (tt, test, p, m) in pts:
            if tt == t:
                ax.scatter(p, m, color=colour, marker=MARKERS.get(test, "o"),
                           s=18 if paper else 55, edgecolor="white", linewidth=0.5, zorder=3)
    axes_style(ax, paper)
    ax.grid(axis="x", color=GRID, linewidth=0.6 if paper else 0.8)
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(human))
    ax.set_xlabel("Probes per operation (unit per table)", color=INK_2, fontsize=fs)
    ax.set_ylabel("Throughput (Mops/s, log)", color=INK_2, fontsize=fs)
    # two legends: colour = table, marker = test
    from matplotlib.lines import Line2D
    present = [t for t in tables if any(x[0] == t for x in pts)]
    h_tab = [Line2D([], [], color=style(t, i)[1], marker="o", linestyle="", markersize=6)
             for i, t in enumerate(tables) if t in present]
    l_tab = [style(t, i)[0] for i, t in enumerate(tables) if t in present]
    used = [x for x in tests if any(p[1] == x for p in pts)]
    h_test = [Line2D([], [], color=INK_2, marker=MARKERS.get(x, "o"), linestyle="",
                     markersize=6) for x in used]
    # test legend in the empty lower right of the axes, table legend below the figure
    ax.legend(h_test, used, loc="lower right", frameon=False, fontsize=7 if paper else 8.5,
              title="test", title_fontsize=7 if paper else 9)
    fig.legend(h_tab, l_tab, loc="lower center", ncol=1 if paper else 2, frameon=False,
               fontsize=7 if paper else 8.5)
    rows = len(l_tab) if paper else math.ceil(len(l_tab) / 2)
    if not paper:
        ax.set_title("Throughput against probes per operation", loc="left", color=INK,
                     fontsize=13, fontweight="bold", pad=30)
        ax.text(0, 1.02, "Probe units differ by table (slot, window, bucket, chain node). "
                "Far below the others at few probes:\nlimited by contention (retries), not by "
                "probes, e.g. the lock-based table's insert_hot.",
                transform=ax.transAxes, color=INK_2, fontsize=8.5, va="bottom")
    fig.tight_layout(rect=(0, (0.3 + 0.17 * rows) / fig.get_figheight(), 1, 1))
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


TEX_UNITS = {   # short probe units for the LaTeX table
    "bucket head or chain node": "node",
    "slot": "slot",
}


def tex_unit(u):
    if u in TEX_UNITS:
        return TEX_UNITS[u]
    w = u.split()   # "window of 4 slots" -> "window (4)"
    return f"{w[0]} ({w[2]})" if len(w) == 4 and w[1] == "of" else u


def write_tex(path, data, unit, tables, tests):
    """Probes per operation, then retries per operation, as a booktabs tabular with one row
    per table in each block (the same table names as plot_results.py --tex)."""
    esc = lambda x: x.replace("_", "\\_")
    lines = ["\\begin{tabular}{ll" + "r" * len(tests) + "}", "\\toprule",
             "Table & Probe & " + " & ".join(f"\\code{{{esc(x)}}}" for x in tests) + " \\\\"]
    for block, idx, fmt in (("Probes per operation $\\downarrow$", 0, "{:.2f}"),
                            ("Retries per operation $\\downarrow$", 1, "{:.3f}")):
        lines += ["\\midrule", f"\\multicolumn{{{len(tests) + 2}}}{{l}}{{\\emph{{{block}}}}} \\\\"]
        for t in tables:
            cells = []
            for x in tests:
                if (t, x) not in data:
                    cells.append("--")
                    continue
                v = data[(t, x)][idx]
                # bold: retry counts of one or more per operation (contention)
                cells.append(f"\\textbf{{{v:.0f}}}" if idx == 1 and v >= 10 else
                             f"\\textbf{{{fmt.format(v)}}}" if idx == 1 and v >= 1 else
                             fmt.format(v))
            lines.append(f"{TEX_NAMES.get(t, esc(t))} & {tex_unit(unit[t]) if idx == 0 else ''} & "
                         + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w") as f:
        f.write("% generated by plot_probes.py --tex; do not edit\n" + "\n".join(lines) + "\n")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default="results/probes.csv")
    ap.add_argument("--results", default="results/results.csv",
                    help="throughput CSV (make run) for the probes-vs-throughput figure")
    ap.add_argument("--prefix", default="results/probes")
    ap.add_argument("--ext", default="png")
    ap.add_argument("--paper", action="store_true", help="style for the report")
    ap.add_argument("--tex", help="also write probes (retries) per operation as a LaTeX tabular")
    args = ap.parse_args()
    if args.paper:
        use_paper_style()

    data, unit, device, ns = load_probes(args.csv)
    present = {t for t, _ in data}
    tables = [t for t in TABLES if t in present] + sorted(present - set(TABLES))
    seen = {test for _, test in data}
    tests = [t for t in TEST_ORDER if t in seen] + sorted(seen - set(TEST_ORDER))

    print("probes per operation (retries per operation)")
    print(f"{'table':<20}" + "".join(f"{t:>20}" for t in tests) + "   unit")
    for t in tables:
        print(f"{t:<20}" + "".join(
            f"{data[(t, x)][0]:>9.3f} ({data[(t, x)][1]:>7.3f})" if (t, x) in data else f"{'-':>20}"
            for x in tests) + f"   {unit[t]}")

    per_op_figure(data, unit, device, tables, tests, f"{args.prefix}_per_op.{args.ext}", args.paper)
    vs_figure(data, ns, load_throughput(args.results), unit, tables, tests,
              f"{args.prefix}_vs_throughput.{args.ext}", args.paper)
    if args.tex:
        write_tex(args.tex, data, unit, tables, tests)


if __name__ == "__main__":
    main()
