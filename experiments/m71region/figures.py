#!/usr/bin/env python
"""Figures from benchmark runs (results/bench/NAME.pt).

Usage: figures.py NAME [NAME ...]

For each run: the true catalog and an ensemble of posterior catalogs over the
image (stars colored by flux, as in the manuscript's detection figures), and
the posterior of the number of sources and of the total flux inside the image
against the truth. Writes results/figures/detections_NAME.png.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
    }
)
INK = "#222222"
MUTED = "#8a8a8a"
BLUE = "#3b6ea5"


def detection_figure(name, max_catalogs=300):
    r = torch.load(os.path.join(HERE, "results", "bench", f"{name}.pt"))
    image, tile = r["image"], r["tile"]
    H, W = image.shape
    tl, tf = r["true_locs"], r["true_fluxes"]
    tin = ((tl >= 0) & (tl < torch.tensor([H, W]))).all(-1) & (tf > 0)
    locs, fl = r["locs"][:max_catalogs], r["fluxes"][:max_catalogs]
    inside = ((locs >= 0) & (locs < torch.tensor([H, W]))).all(-1) & (fl > 0)
    norm = LogNorm(vmin=0.25, vmax=max(300.0, tf[tin].max().item()))

    fig, axes = plt.subplots(
        1, 4, figsize=(11.5, 3.1), layout="constrained", width_ratios=[1, 1, 0.9, 0.9]
    )
    for ax in axes[:2]:
        ax.imshow(image.arcsinh(), cmap="gray", extent=(0, W, H, 0))
        for k in range(tile, H, tile):
            ax.axhline(k, color=MUTED, lw=0.5, ls="--")
        for k in range(tile, W, tile):
            ax.axvline(k, color=MUTED, lw=0.5, ls="--")
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_xticks([])
        ax.set_yticks([])
    sc = axes[0].scatter(
        tl[tin, 1],
        tl[tin, 0],
        c=tf[tin],
        cmap="Wistia",
        norm=norm,
        marker="*",
        s=90,
        edgecolors="black",
        linewidths=0.5,
    )
    axes[0].set_title(f"True catalog ({int(tin.sum())} stars)")
    axes[1].scatter(
        locs[inside][:, 1],
        locs[inside][:, 0],
        c=fl[inside],
        cmap="Wistia",
        norm=norm,
        marker="*",
        s=14,
        alpha=0.15,
        edgecolors="none",
    )
    axes[1].set_title(f"{locs.shape[0]} posterior catalogs")
    cb = fig.colorbar(sc, ax=axes[:2], fraction=0.035, pad=0.02)
    cb.set_label("flux (nmgy)")

    count = inside.sum(-1).numpy()
    lo, hi = min(count.min(), int(tin.sum())) - 1, max(count.max(), int(tin.sum())) + 1
    axes[2].hist(count, bins=np.arange(lo, hi + 2) - 0.5, color=BLUE, alpha=0.85)
    axes[2].axvline(int(tin.sum()), color=INK, ls=":", lw=1.5, label="truth")
    axes[2].set_xlabel("stars inside the image")
    axes[2].set_ylabel("posterior catalogs")
    axes[2].legend(frameon=False)

    flux = (fl * inside).sum(-1).numpy()
    axes[3].hist(flux, bins=30, color=BLUE, alpha=0.85)
    axes[3].axvline((tf * tin).sum().item(), color=INK, ls=":", lw=1.5, label="truth")
    axes[3].set_xlabel("total flux inside the image (nmgy)")
    axes[3].legend(frameon=False)

    s = r["settings"]
    fig.suptitle(
        f"{name}: {H}x{W} image, {tile}x{tile} tiles, K={s['groups']}, "
        f"M={s['per_group']}, {s['sweeps']} sweeps, {r['seconds']:.0f} s",
        fontsize=9,
    )
    out = os.path.join(HERE, "results", "figures", f"detections_{name}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(detection_figure(n))
