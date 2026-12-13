#!/usr/bin/env python
"""How closely do images simulated from the model mimic the real M71 target?

Usage: realism.py [--num 20] [--seed 300]

Writes results/figures/realism.png and results/realism.json. CPU only.

1. Prior predictive check (as in the old simulator_checks notebook): simulate
   320x160 images from the model (spike-and-slab prior with the fitted
   density and flux law, PSF, background, noise) and compare the distributions
   over 16x16 tiles of the 0.1, 0.5 and 0.9 quantiles of pixel intensity with
   the real target. Tiles with masked pixels (near saturated stars) are left
   out of both.
2. Source statistics: number of detectable sources and their total flux per
   16x16 tile, Hubble catalog vs simulated catalogs.
3. Residual check: the real image minus the model's expected image for the
   Hubble catalog (as in prepare.py), standardized by the model's noise. If
   the PSF, calibration and noise model were exact, these would be standard
   normal; the same statistic for a simulated image shows what to expect.
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared.common import (  # noqa: E402
    DATA,
    HERE,
    load_params,
    make_pixel_model,
    render_catalog,
)
from messier_shared.simulate import make_layout, simulate  # noqa: E402
from messier_shared.study import SLOT_DENSITY  # noqa: E402

TILE = 16
QS = (0.1, 0.5, 0.9)


def tiles(x):
    """[H, W] -> [num_tiles, TILE * TILE]."""
    H, W = x.shape
    x = x.reshape(H // TILE, TILE, W // TILE, TILE).permute(0, 2, 1, 3)
    return x.reshape(-1, TILE * TILE)


def tile_sums(locs, values, shape):
    H, W = shape
    m = ((locs >= 0) & (locs < torch.tensor([H, W]))).all(-1)
    key = (locs[m, 0] // TILE).long() * (W // TILE) + (locs[m, 1] // TILE).long()
    n = (H // TILE) * (W // TILE)
    return torch.zeros(n, dtype=torch.float64).index_add_(0, key, values[m].double())


def ks(a, b):
    from scipy import stats

    return float(stats.ks_2samp(a.numpy(), b.numpy()).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--params", default="params_broken", help="params_broken or params")
    args = ap.parse_args()
    params = load_params(args.params)
    tag = "" if args.params == "params" else "_" + args.params.split("_", 1)[1]
    target = torch.load(os.path.join(DATA, "target.pt"))
    truth = torch.load(os.path.join(DATA, "truth.pt"))
    image, valid = target["image"], target["valid"]
    H, W = image.shape
    R = target["psf_radius"]
    pm = make_pixel_model({**params, "psf_radius": R})
    layout = make_layout(params, H, W, TILE, round(SLOT_DENSITY * TILE * TILE))
    sims, slocs, sfluxes = simulate(params, layout, args.num, args.seed, R)

    ok = tiles(valid).all(-1)  # tiles without masked pixels
    q = torch.tensor(QS)
    real_q = tiles(image)[ok].quantile(q, dim=-1)  # [3, tiles]
    sim_q = torch.cat([tiles(s)[ok].quantile(q, dim=-1) for s in sims], dim=1)
    out = dict(num_synthetic=args.num, tiles_per_image=int(ok.sum()), quantiles={})
    for k, qq in enumerate(QS):
        out["quantiles"][str(qq)] = dict(
            real_median=real_q[k].median().item(),
            synthetic_median=sim_q[k].median().item(),
            real_iqr=(real_q[k].quantile(0.75) - real_q[k].quantile(0.25)).item(),
            synthetic_iqr=(sim_q[k].quantile(0.75) - sim_q[k].quantile(0.25)).item(),
            ks=ks(real_q[k], sim_q[k]),
        )

    # sources per tile: Hubble (detectable, not saturated) vs simulated
    keep = truth["detectable"] & ~truth["saturated"]
    tl, tf = truth["locs"][keep].float(), truth["fluxes"][keep].float()
    real_n = tile_sums(tl, torch.ones(len(tl)), (H, W))[ok]
    real_f = tile_sums(tl, tf, (H, W))[ok]
    sim_n, sim_f = [], []
    for k in range(args.num):
        on = sfluxes[k] > 0
        sim_n.append(tile_sums(slocs[k][on], torch.ones(int(on.sum())), (H, W))[ok])
        sim_f.append(tile_sums(slocs[k][on], sfluxes[k][on], (H, W))[ok])
    sim_n, sim_f = torch.cat(sim_n), torch.cat(sim_f)
    out["sources_per_tile"] = dict(
        real_mean=real_n.mean().item(),
        synthetic_mean=sim_n.mean().item(),
        real_var_over_mean=(real_n.var() / real_n.mean()).item(),
        synthetic_var_over_mean=(sim_n.var() / sim_n.mean()).item(),
        ks=ks(real_n, sim_n),
    )
    out["flux_per_tile"] = dict(
        real_median=real_f.median().item(),
        synthetic_median=sim_f.median().item(),
        real_mean=real_f.mean().item(),
        synthetic_mean=sim_f.mean().item(),
        ks=ks(real_f, sim_f),
    )

    # residuals of the real image given the Hubble catalog
    rate = render_catalog(pm, tl, tf, (H, W)) + target["fixed_light"]
    z_real = (
        (image - rate) / (pm.noise_additive + pm.noise_multiplicative * rate).sqrt()
    )[valid]
    on = sfluxes[0] > 0
    rate_s = render_catalog(pm, slocs[0][on], sfluxes[0][on], (H, W))
    z_sim = (
        (sims[0] - rate_s)
        / (pm.noise_additive + pm.noise_multiplicative * rate_s).sqrt()
    )[valid]
    for name, z in (("real", z_real), ("synthetic", z_sim)):
        out["residual_" + name] = dict(
            mean=z.mean().item(),
            rms=(z**2).mean().sqrt().item(),
            frac_gt3=(z.abs() > 3).float().mean().item(),
            frac_gt5=(z.abs() > 5).float().mean().item(),
        )
    os.makedirs(os.path.join(HERE, "results", "figures"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"realism{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, c_real, c_sim = "#33373d", "#c8642a", "#2f6fb0"
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax in axes.ravel():
        ax.tick_params(colors=ink, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    def two(ax, a, b, title, xlabel, log=False, bins=30):
        if log:
            a, b = a.log10(), b.log10()
        lo, hi = min(a.min(), b.min()).item(), max(a.max(), b.max()).item()
        ax.hist(b.numpy(), bins=bins, range=(lo, hi), density=True, color=c_sim, alpha=0.55, label="synthetic")  # fmt: skip
        ax.hist(a.numpy(), bins=bins, range=(lo, hi), density=True, histtype="step", color=c_real, lw=1.8, label="M71")  # fmt: skip
        ax.set_title(title, fontsize=10, color=ink)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.legend(fontsize=8, frameon=False)

    for k, qq in enumerate(QS):
        two(axes[0][k], real_q[k], sim_q[k], f"{qq} quantile of pixel intensity per 16x16 tile", "log10 ADU", log=True)  # fmt: skip
    two(
        axes[1][0],
        real_n,
        sim_n,
        "detectable sources per 16x16 tile",
        "sources",
        bins=25,
    )
    two(axes[1][1], real_f.clamp(min=0.1), sim_f.clamp(min=0.1), "total source flux per 16x16 tile", "log10 nmgy", log=True)  # fmt: skip
    ax = axes[1][2]
    grid = torch.linspace(-6, 6, 61)
    ax.hist(z_sim.clamp(-6, 6).numpy(), bins=grid.numpy(), density=True, color=c_sim, alpha=0.55, label="synthetic image, its own catalog")  # fmt: skip
    ax.hist(z_real.clamp(-6, 6).numpy(), bins=grid.numpy(), density=True, histtype="step", color=c_real, lw=1.8, label="M71, Hubble catalog")  # fmt: skip
    ax.plot(grid.numpy(), (torch.exp(-(grid**2) / 2) / (2 * torch.pi) ** 0.5).numpy(), color=ink, lw=1, ls="--", label="standard normal")  # fmt: skip
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1)
    ax.set_title(
        "standardized pixel residuals given the true catalog", fontsize=10, color=ink
    )
    ax.set_xlabel("z (clipped at 6)", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    law = "two-segment power-law" if "flux_break" in params else "single power-law"
    fig.suptitle(f"M71 target (320x160) vs {args.num} images simulated from the model ({law} flux prior); tiles with masked pixels excluded", fontsize=11, color=ink)  # fmt: skip
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "figures", f"realism{tag}.png"), dpi=130)


if __name__ == "__main__":
    main()
