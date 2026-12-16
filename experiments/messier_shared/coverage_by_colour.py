#!/usr/bin/env python
"""Nominal against empirical coverage of central credible intervals, by the
checkerboard colour of the tile (the order in which tiles are sampled).

    coverage_by_colour.py

For the 32 held-out synthetic images and for the cluster's target: the source count
and the total flux of 8 x 8 regions, coverage computed from the truth's rank
among the posterior catalogs exactly as in the manuscript's coverage figures
(evaluate.pit with evaluate.multiplicity). Tiles of earlier colours keep only
the histories selected when later colours were sampled, so they have few
distinct draws; the legend gives the measured number per tile.

Writes results/figures/coverage_by_colour.png and prints the table.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import evaluate as ev  # noqa: E402
from messier_shared import score_runs as me  # noqa: E402
from messier_shared import padding_study as ps  # noqa: E402

from smcdet.checkerboard import checkerboard_color  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
from messier_shared.study import OFFICIAL as CONFIG  # noqa: E402
from messier_shared.study import TARGET_DATA  # noqa: E402

LEVELS = torch.linspace(0.05, 0.95, 19, dtype=torch.float64)
INK, GREY = "#33373d", "#666666"
# sampling order is ordered: one hue, light (sampled first) to dark (last)
SHADES = ["#9ecae1", "#5ba3d0", "#2f6fb0", "#0b3c6f"]
ORDER = ["first", "second", "third", "last"]


def tables(o):
    """Ranks of the truth for count and flux of 8 x 8 regions, each region's
    colour, which regions are used, and distinct draws per 16 x 16 tile."""
    H, W = o["shape"]
    nh, nw = H // 8, W // 8
    gen = torch.Generator().manual_seed(0)
    t = ev.unit_tables(o, 8)
    col = torch.tensor([checkerboard_color(i // 2, j // 2) for i in range(nh) for j in range(nw)])  # fmt: skip
    use = torch.ones(nh * nw, dtype=torch.bool)
    if "valid" in o:
        use = o["valid"][: nh * 8, : nw * 8].double().reshape(nh, 8, nw, 8).mean((1, 3)).reshape(-1) >= 0.5  # fmt: skip
    mult = ev.multiplicity(o["config"], (H, W), 8)
    out = {q: ev.pit(*t[q], gen, mult)[use] for q in ("count", "flux")}
    out["col"] = col[use]
    t16 = ev.unit_tables(o, 16)
    c16, f16 = t16["count"][0], t16["flux"][0]
    out["distinct"] = torch.tensor([len(torch.unique(torch.stack([c16[:, u], f16[:, u]], 1), dim=0)) for u in range(c16.shape[1])])  # fmt: skip
    out["col16"] = torch.tensor([checkerboard_color(i, j) for i in range(H // 16) for j in range(W // 16)])  # fmt: skip
    return out


def pool(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def coverage(u):
    return torch.stack([((u > (1 - c) / 2) & (u < (1 + c) / 2)).double().mean() for c in LEVELS])  # fmt: skip


def main():
    ps.use("final")
    syn = pool([tables(ps.load(CONFIG, k)) for k in range(32)])
    o, d = me.load(f"{TARGET_DATA}_{CONFIG}_s0")
    real = pool([tables(ev.drop_masked(me.with_truth(o, d, "law")))])
    sets = (("32 synthetic images", syn), (f"{cluster.field().NAME} target", real))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.6), sharex=True, sharey=True)
    for i, (name, S) in enumerate(sets):
        nd = [S["distinct"][S["col16"] == c].double().mean().item() for c in range(4)]
        print(f"== {name}: distinct draws per tile by colour: " + ", ".join(f"{x:.0f}" for x in nd))  # fmt: skip
        for j, (q, qlab) in enumerate((("flux", "total flux"), ("count", "source count"))):  # fmt: skip
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color=INK, lw=1, ls="--")
            for c in range(4):
                m = S["col"] == c
                cov = coverage(S[q][m])
                ax.plot(LEVELS, cov, color=SHADES[c], lw=2, marker="o", ms=3.5, label=f"sampled {ORDER[c]} (about {nd[c]:.0f} distinct draws per tile)")  # fmt: skip
                k50, k90 = 9, 17
                print(f"   {q:5s} colour {c} ({ORDER[c]:6s}) regions {int(m.sum()):4d}: coverage at 0.50 {cov[k50]:.3f}, at 0.90 {cov[k90]:.3f}")  # fmt: skip
            allc = coverage(S[q])
            print(f"   {q:5s} all colours: coverage at 0.50 {allc[9]:.3f}, at 0.90 {allc[17]:.3f}")  # fmt: skip
            ax.set_title(f"{name}: {qlab} per 8 x 8 region", fontsize=10.5, color=INK)
            ax.set_aspect("equal")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=GREY, labelsize=8.5)
            ax.grid(color="#e9e9e9", lw=0.6)
            ax.set_axisbelow(True)
            if i == 1:
                ax.set_xlabel("nominal coverage of central credible interval", fontsize=9.5, color=INK)  # fmt: skip
            if j == 0:
                ax.set_ylabel("empirical coverage", fontsize=9.5, color=INK)
            ax.legend(frameon=False, fontsize=8, loc="upper left", title="tile colour", title_fontsize=8)  # fmt: skip
    fig.tight_layout()
    path = os.path.join(HERE, "results", "figures", "coverage_by_colour.png")
    fig.savefig(path, dpi=140)
    print("wrote", path)


if __name__ == "__main__":
    main()
