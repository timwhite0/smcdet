#!/usr/bin/env python
"""Tests of how the histories are chosen and how many there are, on the same
synthetic images with the same sampler seed. The reference is the chosen
configuration with one history per group (S40H_t16_i4_l8, 25 histories x 100
particles); every other arm is compared with it.

    history_selection_test.py [--images 0 1 2 3] [--arms selection|split]

selection: K histories drawn at random (S40_t16_i4_l8) against the reference.
split: the same 2,500 catalogs as 50 x 50 and 100 x 25, with the random
selection alongside.

Prints, for both: distinct draws per tile by colour, coverage of the count
and total flux of 8 x 8 regions by colour (ranks as in the manuscript's
figures, and whether the truth lies inside the interval of the catalogs
themselves), the paired difference with a standard error over images, and
the accuracy measures. Writes results/figures/history_<arms>_test.png.
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import coverage_by_colour as cc  # noqa: E402
import evaluate as ev  # noqa: E402
import padding_study as ps  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OLD, REF = "S40_t16_i4_l8", "S40H_t16_i4_l8"
NAMES = {OLD: "25 x 100, random", REF: "25 x 100", REF + "_k50m50": "50 x 50", REF + "_k100m25": "100 x 25"}  # fmt: skip
ARMS = {"selection": [REF, OLD], "split": [REF, REF + "_k50m50", REF + "_k100m25", OLD]}  # fmt: skip


def one(config, k):
    o = ps.load(config, k)
    t = cc.tables(o)
    # the truth inside the central 90% interval of the catalogs themselves
    u8 = ev.unit_tables(o, 8)
    for q in ("count", "flux"):
        d, tr = u8[q]
        t[q + "_inside"] = ((tr >= d.quantile(0.05, dim=0)) & (tr <= d.quantile(0.95, dim=0))).double()  # fmt: skip
    m = ev.image_metrics(o, torch.Generator().manual_seed(1000 + k))
    s = ps.scalars(o, m)
    t["scalars"] = {k2: v for k2, v in s.items() if isinstance(v, tuple)}
    t["seconds"], t["memory"] = o["seconds"], o["peak_memory_gb"]
    t["iters"] = max(x["num_iters"] for x in o["diagnostics"])
    t["flux_error"] = flux_error(o)
    return t


def mean_se(x):
    x = torch.as_tensor(x, dtype=torch.float64)
    return x.mean().item(), (x.std().item() / len(x) ** 0.5 if len(x) > 1 else float("nan"))  # fmt: skip


def flux_error(o):
    """Median over 8 x 8 regions with true flux above 1 nmgy of the absolute
    relative error of the posterior mean total flux."""
    d, tr = ev.unit_tables(o, 8)["flux"]
    m = tr > 1
    return ((d.double().mean(0)[m] - tr[m]).abs() / tr[m]).median().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--arms", choices=list(ARMS), default="selection")
    args = ap.parse_args()
    ps.use("final")
    arms = ARMS[args.arms]
    R = {c: [one(c, k) for k in args.images] for c in arms}
    n = len(args.images)
    print(f"{n} synthetic images {args.images}; standard errors over images")
    print("each arm after the first: its mean, then its difference from the first, paired by image; * beyond 2 standard errors\n")  # fmt: skip
    print("distinct draws per 16 x 16 tile, by colour (mean; min-max over tiles)")
    for c in arms:
        nd = torch.cat([r["distinct"] for r in R[c]])
        col = torch.cat([r["col16"] for r in R[c]])
        print(f"  {NAMES[c]:18s} " + "; ".join(f"{cc.ORDER[k]}: {nd[col == k].double().mean():.1f} ({int(nd[col == k].min())}-{int(nd[col == k].max())})" for k in range(4)))  # fmt: skip

    def row(label, fn, digits=3):
        ref = [fn(r) for r in R[arms[0]]]
        m0, s0 = mean_se(ref)
        text = f"  {label:40s} {m0:7.{digits}f} ({s0:.{digits}f})"
        for c in arms[1:]:
            b = [fn(r) for r in R[c]]
            md, sd = mean_se([y - x for x, y in zip(ref, b)])
            flag = "*" if abs(md) > 2 * sd else " "
            text += f" | {mean_se(b)[0]:7.{digits}f} {md:+.{digits}f} ({sd:.{digits}f}){flag}"
        print(text)

    def cov(q, level, colours):
        def fn(r):
            u = r[q][torch.isin(r["col"], torch.tensor(colours))]
            return (
                ((u > (1 - level) / 2) & (u < (1 + level) / 2)).double().mean().item()
            )

        return fn

    def inside(q, colours):
        def fn(r):
            return r[q + "_inside"][torch.isin(r["col"], torch.tensor(colours))].mean().item()  # fmt: skip

        return fn

    sets = [(f"sampled {cc.ORDER[k]}", [k]) for k in range(4)] + [("first three colours", [0, 1, 2]), ("all colours", [0, 1, 2, 3])]  # fmt: skip
    head = f"  {'':40s} {NAMES[arms[0]]:>15s} | " + " | ".join(f"{NAMES[c]:>24s}" for c in arms[1:])  # fmt: skip
    for q, lab in (("flux", "total flux"), ("count", "source count")):
        print(f"\n{lab} per 8 x 8 region: coverage from the truth's rank (as in the figures)")  # fmt: skip
        print(head)
        for level in (0.5, 0.9):
            for name, cols in sets:
                row(f"nominal {level:.2f}, {name}", cov(q, level, cols))
        print(f"{lab} per 8 x 8 region: truth inside the central 90% interval of the 2,500 catalogs")  # fmt: skip
        for name, cols in sets:
            row(name, inside(q, cols))
    print("\naccuracy and cost")
    print(head)

    def ratio(key):
        return lambda r: r["scalars"][key][0] / r["scalars"][key][1]

    for key, lab in (("bias_edge", "count bias per 8 x 8 region, edge"), ("bias_interior", "count bias per 8 x 8 region, interior"), ("count_ratio", "posterior / true count, mag 19-23"), ("precision", "precision"), ("recall", "recall")):  # fmt: skip
        row(lab, ratio(key))
    row("flux error (median relative, > 1 nmgy)", lambda r: r["flux_error"], 4)
    row("seconds per image", lambda r: r["seconds"], 0)
    row("peak memory (GB)", lambda r: r["memory"], 2)
    row("tempering steps (largest)", lambda r: r["iters"], 1)

    fig, axes = plt.subplots(2, len(arms), figsize=(4.9 * len(arms), 9.8), sharex=True, sharey=True, squeeze=False)  # fmt: skip
    for j, c in enumerate(arms):
        S = cc.pool([{k: v for k, v in r.items() if k in ("count", "flux", "col", "distinct", "col16")} for r in R[c]])  # fmt: skip
        nd = [S["distinct"][S["col16"] == k].double().mean().item() for k in range(4)]
        for i, (q, qlab) in enumerate((("flux", "total flux"), ("count", "source count"))):  # fmt: skip
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color=cc.INK, lw=1, ls="--")
            for k in range(4):
                ax.plot(cc.LEVELS, cc.coverage(S[q][S["col"] == k]), color=cc.SHADES[k], lw=2, marker="o", ms=3.5, label=f"sampled {cc.ORDER[k]} ({nd[k]:.0f} distinct draws per tile)")  # fmt: skip
            ax.set_title(f"{NAMES[c]}: {qlab} per 8 x 8 region", fontsize=10, color=cc.INK)  # fmt: skip
            ax.set_aspect("equal")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=cc.GREY, labelsize=8.5)
            ax.grid(color="#e9e9e9", lw=0.6)
            ax.set_axisbelow(True)
            if i == 1:
                ax.set_xlabel("nominal coverage of central credible interval", fontsize=9.5, color=cc.INK)  # fmt: skip
            if j == 0:
                ax.set_ylabel("empirical coverage", fontsize=9.5, color=cc.INK)
            ax.legend(frameon=False, fontsize=7.5, loc="upper left", title="tile colour", title_fontsize=7.5)  # fmt: skip
    fig.suptitle(f"Histories x particles per history on {n} synthetic images (one history per group unless marked random)", fontsize=11, color=cc.INK)  # fmt: skip
    fig.tight_layout()
    path = os.path.join(HERE, "results", "figures", f"history_{args.arms}_test.png")
    fig.savefig(path, dpi=140)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
