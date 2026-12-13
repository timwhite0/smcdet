#!/usr/bin/env python
"""Map of the data partition on the SDSS frame: the frozen target and its gap,
the two development regions, and the pixels used for model fitting ("fit"
blocks) and for checking the fits ("validate" blocks).

    region_map.py

The target and its gap are drawn blank: their pixels are not read into the
figure. Writes results/figures/region_map.png and prints areas and overlaps.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from messier_shared import cluster  # noqa: E402
from messier_shared import regions as rg
from messier_shared import sdss

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
INK, GREY = "#191919", "#666666"
C_TARGET, C_DENSE, C_SPARSE = "#191919", "#d1495b", "#2a7f62"
C_FIT, C_VAL = "#257de0", "#f2a33a"


def rect(ax, r, color, lw=2.0, ls="-"):
    r0, r1, c0, c1 = r
    ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec=color, lw=lw, ls=ls))  # fmt: skip


def main():
    out = rg.outside()
    forb = rg.forbidden()
    _, fit = rg.block_ids()
    foot = rg.footprint()
    f = sdss.load_frame()
    img = np.where(forb, np.nan, f["counts"] - f["sky"])
    del f
    R, C = img.shape
    r0, r1, c0, c1 = rg.TEST
    gap = (r0 - rg.GAP, r1 + rg.GAP, c0 - rg.GAP, c1 + rg.GAP)
    print(f"frame {R} x {C}; Hubble footprint {foot.sum()} px; usable outside target + gap {out.sum()} px (fit blocks {(out & fit).sum()}, validate blocks {(out & ~fit).sum()})")  # fmt: skip
    for name, r in (("target", rg.TEST), ("dense dev", rg.DEV_DENSE), ("sparse dev", rg.DEV_SPARSE)):  # fmt: skip
        m = np.zeros((R, C), bool)
        m[r[0] : r[1], r[2] : r[3]] = True
        print(f"{name}: rows {r[0]}-{r[1]}, cols {r[2]}-{r[3]} ({r[1] - r[0]} x {r[3] - r[2]}); in usable area {(m & out).mean() / m.mean():.3f}; in fit blocks {(m & out & fit).sum() / m.sum():.3f}; in validate blocks {(m & out & ~fit).sum() / m.sum():.3f}; overlaps target + gap: {bool((m & forb).any()) if name != 'target' else '-'}")  # fmt: skip

    rows = np.where(foot.any(1))[0]
    cols = np.where(foot.any(0))[0]
    zr = (max(rows[0] - 40, 0), min(rows[-1] + 40, R))
    zc = (max(cols[0] - 40, 0), min(cols[-1] + 40, C))
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.6), gridspec_kw=dict(width_ratios=[C / R, (zc[1] - zc[0]) / (zr[1] - zr[0])]))  # fmt: skip
    v = np.nanpercentile(img, [5, 99.5])
    for ax, zoom in zip(axes, (False, True)):
        ax.imshow(np.arcsinh((img - v[0]) / 20), cmap="Greys", vmin=0, vmax=np.arcsinh((v[1] - v[0]) / 20), interpolation="nearest")  # fmt: skip
        ov = np.zeros((R, C, 4))
        ov[out & fit] = matplotlib.colors.to_rgba(C_FIT, 0.28)
        ov[out & ~fit] = matplotlib.colors.to_rgba(C_VAL, 0.28)
        ax.imshow(ov, interpolation="nearest")
        ax.add_patch(Rectangle((gap[2], gap[0]), gap[3] - gap[2], gap[1] - gap[0], fc="white", ec=GREY, lw=1, ls=":", hatch="///"))  # fmt: skip
        ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fc="white", ec=C_TARGET, lw=2.2))  # fmt: skip
        rect(ax, rg.DEV_DENSE, C_DENSE)
        rect(ax, rg.DEV_SPARSE, C_SPARSE)
        ax.set_xlabel("frame column (px)", fontsize=9, color=GREY)
        ax.set_ylabel("frame row (px)", fontsize=9, color=GREY)
        ax.tick_params(colors=GREY, labelsize=8)
        if zoom:
            ax.set_xlim(zc)
            ax.set_ylim(zr[1], zr[0])
            ax.text((c0 + c1) / 2, (r0 + r1) / 2, f"target\n{r1 - r0} x {c1 - c0}\n(not shown)", ha="center", va="center", fontsize=9, color=INK)  # fmt: skip
            ax.text(rg.DEV_DENSE[3] + 6, (rg.DEV_DENSE[0] + rg.DEV_DENSE[1]) / 2, f"dense dev\n{rg.DEV_DENSE[1] - rg.DEV_DENSE[0]} x {rg.DEV_DENSE[3] - rg.DEV_DENSE[2]}", va="center", fontsize=9, color=C_DENSE, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))  # fmt: skip
            ax.text((rg.DEV_SPARSE[2] + rg.DEV_SPARSE[3]) / 2, rg.DEV_SPARSE[1] + 8, f"sparse dev, {rg.DEV_SPARSE[1] - rg.DEV_SPARSE[0]} x {rg.DEV_SPARSE[3] - rg.DEV_SPARSE[2]}", ha="center", va="top", fontsize=9, color=C_SPARSE, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))  # fmt: skip
            ax.set_title("Area covered by the Hubble catalog", fontsize=10.5, color=INK)
        else:
            rect(ax, (zr[0], zr[1], zc[0], zc[1]), GREY, lw=1, ls="--")
            ax.set_title("Whole SDSS frame (r band); dashed box is the panel on the right", fontsize=10.5, color=INK)  # fmt: skip
    axes[1].legend(
        handles=[
            Patch(fc="white", ec=C_TARGET, lw=2, label="target (held out)"),
            Patch(fc="white", ec=GREY, ls=":", hatch="///", label="20-px gap (unused)"),
            Patch(fc="none", ec=C_DENSE, lw=2, label="dense development region"),
            Patch(fc="none", ec=C_SPARSE, lw=2, label="sparse development region"),
            Patch(fc=C_FIT, alpha=0.45, label="model fitting (64 x 64 blocks)"),
            Patch(fc=C_VAL, alpha=0.45, label="checking the fits (alternate blocks)"),
        ],
        loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9,
    )  # fmt: skip
    fig.tight_layout()
    path = os.path.join(HERE, "results", "figures", "region_map.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
