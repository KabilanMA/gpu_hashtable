#!/usr/bin/env python3
"""Plot mixed find/insert/erase throughput from mixed.csv (make mixed, make mixed_batch).

    python3 plot_mixed.py                    # -> mixed_mix.png, mixed_batch.png
    python3 plot_mixed.py --prefix fig/mixed --ext pdf
    python3 plot_mixed.py --prefill 0 --n 4194304     # pick another run configuration

Two figures:
  *_mix    Mops/s for each operation mix (one batch of all N ops), one bar per table.
           Log y axis: the CPU table is about 10-100x slower than the GPU one.
  *_batch  Mops/s against batch size (ops per kernel launch / barrier phase), log-log,
           one panel per mix that was swept (make mixed_batch).
Only rows with the chosen pre-fill size and op count are used (default: those of the
last row). If a configuration appears more than once, the last row wins; rows whose
check failed are skipped with a warning. Needs matplotlib. Colours match plot_results.py.
"""
import argparse
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

from plot_results import TABLES, EXTRA_COLOURS, HATCHES, INK, INK_2, GRID, human

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def load(path, prefill, n):
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise SystemExit(f"{path} is empty")
    prefill = rows[-1]["prefill"] if prefill is None else str(prefill)
    n = rows[-1]["n"] if n is None else str(n)
    data, device, units = {}, {}, {}
    for r in rows:
        if r["prefill"] != prefill or r["n"] != n:
            continue
        mix = (int(r["find_pct"]), int(r["insert_pct"]), int(r["erase_pct"]))
        if r["check"] != "ok":
            print(f"warning: skipping failed run {r['table']} mix {mix} batch {r['batch']}")
            continue
        data[(r["table"], mix, int(r["hit_pct"]), int(r["batch"]))] = float(r["mops"])
        device[r["table"]] = r["device"]
        units[r["table"]] = r["units"]
    if not data:
        raise SystemExit(f"no usable rows with prefill={prefill}, n={n}")
    return data, device, units, int(prefill), int(n)


def binary(v, _pos=None):
    """Batch sizes as 1K, 64K, 4M (powers of 1024)."""
    for div, suffix in ((2**20, "M"), (2**10, "K")):
        if v >= div:
            return f"{v / div:g}{suffix}"
    return f"{v:g}"


def mix_label(m):
    return f"{m[0]}/{m[1]}/{m[2]}"


def mix_order(m):
    # insert/find-only mixes first (most finds first), then those with erases
    return (m[2] > 0, -m[0], -m[1])


def style(table, i):
    label, colour = TABLES.get(table, (table, EXTRA_COLOURS[i % len(EXTRA_COLOURS)]))
    return label, colour


def axes_style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def subtitle(tables, device, units, prefill, n, extra, sep="  "):
    devs = "; ".join(f"{device[t]} ({units[t]} {'threads' if 'cpu' in t else 'SMs'})"
                     for t in tables)
    return f"{prefill:,} keys pre-filled, {n:,} ops timed{extra}.{sep}{devs}."


def mix_figure(data, tables, device, units, prefill, n, out):
    # one batch of all n ops; hit rate: the most common one
    rows = {k: v for k, v in data.items() if k[3] == n}
    if not rows:
        print("no single-batch rows: skipping the mix figure")
        return
    hits = sorted({k[2] for k in rows}, key=lambda h: -sum(k[2] == h for k in rows))
    hit = hits[0]
    mixes = sorted({k[1] for k in rows if k[2] == hit}, key=mix_order)

    fig, ax = plt.subplots(figsize=(max(7, 1.05 * len(mixes) + 2), 5))
    group = 0.8
    width = group / len(tables)
    for i, t in enumerate(tables):
        label, colour = style(t, i)
        xs, ys = [], []
        for j, m in enumerate(mixes):
            if (t, m, hit, n) in rows:
                xs.append(j - group / 2 + (i + 0.5) * width)
                ys.append(rows[(t, m, hit, n)])
        ax.bar(xs, ys, width=width * 0.92, color=colour, label=label,
               hatch=HATCHES[i % len(HATCHES)], edgecolor="white", linewidth=0.8, zorder=3)
    axes_style(ax)
    ax.set_yscale("log")
    lo = min(rows.values())
    ax.set_ylim(bottom=10 ** math.floor(math.log10(lo)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(human))
    ax.set_xticks(range(len(mixes)))
    ax.set_xticklabels([mix_label(m) for m in mixes], color=INK, fontsize=9)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Operation mix: find / insert / erase (%)", color=INK_2, fontsize=9)
    ax.set_ylabel("Throughput (Mops/s, log scale)", color=INK_2, fontsize=9)
    ax.set_title("Throughput by operation mix (concurrent finds, inserts, erases)",
                 loc="left", color=INK, fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.02, "Higher is better.  " + subtitle(tables, device, units, prefill, n,
            f", one batch, {hit}% of finds hit"), transform=ax.transAxes, color=INK_2, fontsize=8.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(tables),
              frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")

    print(f"\nMops/s by mix (find/insert/erase), one batch, hit {hit}%")
    print(f"{'mix':<12}" + "".join(f"{t:>18}" for t in tables))
    for m in mixes:
        print(f"{mix_label(m):<12}" + "".join(
            f"{rows[(t, m, hit, n)]:>18.1f}" if (t, m, hit, n) in rows else f"{'-':>18}"
            for t in tables))


def batch_figure(data, tables, device, units, prefill, n, out):
    # mixes (with hit rate) that have more than one batch size for some table
    series = {}
    for (t, m, h, b), v in data.items():
        series.setdefault((m, h), {}).setdefault(t, {})[b] = v
    swept = [k for k, s in series.items() if any(len(p) > 1 for p in s.values())]
    if not swept:
        print("no batch-size sweep in the CSV (make mixed_batch): skipping the batch figure")
        return
    swept.sort(key=lambda k: mix_order(k[0]))

    cols = min(len(swept), 3)
    rows = (len(swept) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(max(8, 5.2 * cols), 4 * rows), squeeze=False)
    for k, (m, h) in enumerate(swept):
        ax = axes[k // cols][k % cols]
        axes_style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for i, t in enumerate(tables):
            pts = sorted(series[(m, h)].get(t, {}).items())
            if not pts:
                continue
            label, colour = style(t, i)
            ax.plot([b for b, _ in pts], [v for _, v in pts], color=colour, linewidth=2,
                    marker=MARKERS[i % len(MARKERS)], markersize=5, label=label, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sorted({b for p in series[(m, h)].values() for b in p}))
        ax.xaxis.set_major_formatter(FuncFormatter(binary))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(human))
        ax.set_title(f"mix {mix_label(m)} (hit {h}%)", loc="left", fontsize=10,
                     color=INK, fontweight="bold")
        ax.set_xlabel("Batch size (ops per launch / barrier phase, log)", fontsize=9, color=INK_2)
        if k % cols == 0:
            ax.set_ylabel("Throughput (Mops/s, log)", fontsize=9, color=INK_2)
    spare = rows * cols - len(swept)
    for k in range(len(swept), rows * cols):
        axes[k // cols][k % cols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if spare:   # legend in the empty panel, else below the figure
        axes[-1][-1].legend(handles, labels, loc="center", frameon=False, fontsize=9)
        bottom = 0
    else:
        fig.legend(handles, labels, loc="lower center", ncol=len(tables), frameon=False, fontsize=9)
        bottom = 0.45 / fig.get_figheight()

    # title block at fixed distances in inches, so it never collides with the panels
    h = fig.get_figheight()
    fig.suptitle("Throughput by batch size", x=0.01, y=1 - 0.12 / h, ha="left", va="top",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.5 / h, "Higher is better.  "
             + subtitle(tables, device, units, prefill, n, "", sep="\n"), fontsize=8.5,
             color=INK_2, va="top")
    fig.tight_layout(rect=(0, bottom, 1, 1 - 0.8 / h))
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")

    for (m, h) in swept:
        bs = sorted({b for t in series[(m, h)] for b in series[(m, h)][t]})
        print(f"\nMops/s by batch size, mix {mix_label(m)} (hit {h}%)")
        print(f"{'table':<18}" + "".join(f"{b:>10}" for b in bs))
        for t in tables:
            p = series[(m, h)].get(t, {})
            print(f"{t:<18}" + "".join(f"{p[b]:>10.1f}" if b in p else f"{'-':>10}" for b in bs))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default="mixed.csv")
    ap.add_argument("--prefix", default="mixed")
    ap.add_argument("--ext", default="png")
    ap.add_argument("--prefill", type=int, help="pre-fill size to plot (default: last row's)")
    ap.add_argument("--n", type=int, help="op count to plot (default: last row's)")
    args = ap.parse_args()

    data, device, units, prefill, n = load(args.csv, args.prefill, args.n)
    present = {k[0] for k in data}
    tables = [t for t in TABLES if t in present] + sorted(present - set(TABLES))
    mix_figure(data, tables, device, units, prefill, n, f"{args.prefix}_mix.{args.ext}")
    batch_figure(data, tables, device, units, prefill, n, f"{args.prefix}_batch.{args.ext}")


if __name__ == "__main__":
    main()
