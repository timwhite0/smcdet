#!/usr/bin/env python
"""Test of the history selection (smcdet.checkerboard._select_histories): the
chosen configuration with K histories drawn at random (S40_t16_i4_l8) against
one history per group (S40H_t16_i4_l8) on the same synthetic images, same
sampler seed.

    history_selection_test.py [--images 0 1 2 3]

Prints, for both: distinct draws per tile by colour, coverage of the count
and total flux of 8 x 8 regions by colour (ranks as in the manuscript's
figures, and whether the truth lies inside the interval of the catalogs
themselves), the paired difference with a standard error over images, and
the measures that should not move. Writes
results/figures/history_selection_test.png.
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
OLD, NEW = "S40_t16_i4_l8", "S40H_t16_i4_l8"
NAMES = {OLD: "random selection (current)", NEW: "one history per group"}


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
    return t


def mean_se(x):
    x = torch.as_tensor(x, dtype=torch.float64)
    return x.mean().item(), (x.std().item() / len(x) ** 0.5 if len(x) > 1 else float("nan"))  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, nargs="+", default=[0, 1, 2, 3])
    args = ap.parse_args()
    ps.use("final")
    R = {c: [one(c, k) for k in args.images] for c in (OLD, NEW)}
    n = len(args.images)
    print(f"{n} synthetic images {args.images}; standard errors over images; differences are paired by image\n")  # fmt: skip
    print("distinct draws per 16 x 16 tile, by colour (mean; min-max over tiles)")
    for c in (OLD, NEW):
        nd = torch.cat([r["distinct"] for r in R[c]])
        col = torch.cat([r["col16"] for r in R[c]])
        print(f"  {NAMES[c]:28s} " + "; ".join(f"{cc.ORDER[k]}: {nd[col == k].double().mean():.1f} ({int(nd[col == k].min())}-{int(nd[col == k].max())})" for k in range(4)))  # fmt: skip

    def per_image(c, fn):
        return [fn(r) for r in R[c]]

    def row(label, fn, digits=3):
        a, b = per_image(OLD, fn), per_image(NEW, fn)
        d = [y - x for x, y in zip(a, b)]
        (ma, sa), (mb, sb), (md, sd) = mean_se(a), mean_se(b), mean_se(d)
        flag = " *" if abs(md) > 2 * sd else ""
        print(f"  {label:46s} {ma:8.{digits}f} ({sa:.{digits}f})  {mb:8.{digits}f} ({sb:.{digits}f})  {md:+8.{digits}f} ({sd:.{digits}f}){flag}")  # fmt: skip

    def cov(q, level, colour=None):
        def fn(r):
            u = r[q] if colour is None else r[q][r["col"] == colour]
            return (
                ((u > (1 - level) / 2) & (u < (1 + level) / 2)).double().mean().item()
            )

        return fn

    def inside(q, colour=None):
        def fn(r):
            x = r[q + "_inside"]
            return (x if colour is None else x[r["col"] == colour]).mean().item()

        return fn

    head = f"  {'':46s} {'random':>16s}  {'per group':>16s}  {'difference':>17s}   (* beyond 2 standard errors)"  # fmt: skip
    for q, lab in (("flux", "total flux"), ("count", "source count")):
        print(f"\n{lab} per 8 x 8 region: coverage from the truth's rank (as in the figures)")  # fmt: skip
        print(head)
        for level in (0.5, 0.9):
            for k in range(4):
                row(f"nominal {level:.2f}, sampled {cc.ORDER[k]}", cov(q, level, k))
            row(f"nominal {level:.2f}, all colours", cov(q, level))
        print(f"{lab} per 8 x 8 region: truth inside the central 90% interval of the 2,500 catalogs")  # fmt: skip
        for k in range(4):
            row(f"sampled {cc.ORDER[k]}", inside(q, k))
        row("all colours", inside(q))
    print("\nmeasures that should not move")
    print(head)

    def ratio(key):
        return lambda r: r["scalars"][key][0] / r["scalars"][key][1]

    for key, lab in (("bias_edge", "count bias per 8 x 8 region, image edge"), ("bias_interior", "count bias per 8 x 8 region, interior"), ("count_ratio", "posterior / true count, magnitude 19-23"), ("precision", "precision"), ("recall", "recall")):  # fmt: skip
        if key in R[OLD][0]["scalars"]:
            row(lab, ratio(key))
    row("seconds per image", lambda r: r["seconds"], 0)
    row("peak memory (GB)", lambda r: r["memory"], 2)
    row("tempering steps (largest)", lambda r: r["iters"], 1)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.6), sharex=True, sharey=True)
    for i, c in enumerate((OLD, NEW)):
        S = cc.pool([{k: v for k, v in r.items() if k in ("count", "flux", "col", "distinct", "col16")} for r in R[c]])  # fmt: skip
        nd = [S["distinct"][S["col16"] == k].double().mean().item() for k in range(4)]
        for j, (q, qlab) in enumerate((("flux", "total flux"), ("count", "source count"))):  # fmt: skip
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color=cc.INK, lw=1, ls="--")
            for k in range(4):
                ax.plot(cc.LEVELS, cc.coverage(S[q][S["col"] == k]), color=cc.SHADES[k], lw=2, marker="o", ms=3.5, label=f"sampled {cc.ORDER[k]} (about {nd[k]:.0f} distinct draws per tile)")  # fmt: skip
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
            ax.legend(frameon=False, fontsize=8, loc="upper left", title="tile colour", title_fontsize=8)  # fmt: skip
    fig.suptitle(f"History selection on {n} synthetic images: K at random (top) against one per group (bottom)", fontsize=11, color=cc.INK)  # fmt: skip
    fig.tight_layout()
    path = os.path.join(HERE, "results", "figures", "history_selection_test.png")
    fig.savefig(path, dpi=140)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
