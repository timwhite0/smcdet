#!/usr/bin/env python
"""Step 1.4: synthetic images from the model (no misspecification).

Catalogs are drawn from the spike-and-slab slot prior of a tile layout (so the
data come from exactly the prior that inference with that layout uses), and
rendered with the fitted pixel model (PSF radius from the target data) plus
Gaussian noise with variance noise_additive + noise_multiplicative * rate.
No saturation, no masks.

Usage:
    simulate.py --height 64 --width 64 --tile 16 --slots 22 --num 20 --seed 0
writes data/synthetic_<H>x<W>_t<tile>_s<slots>_seed<seed>.pt with images
[num, H, W], true catalogs (locs [num, d, 2], fluxes [num, d], flux 0 = off)
and the layout settings.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared.common import (  # noqa: E402
    LATENT_PAD,
    load_params,
    make_pixel_model,
    render_catalog,
)

from smcdet.cells import TileLayout  # noqa: E402
from smcdet.prior import CellPrior  # noqa: E402


def make_layout(params, height, width, tile, slots, pad=LATENT_PAD, count_prior="binomial"):  # fmt: skip
    """pad: latent padding beyond the image edge (sources modelled out there).
    count_prior: "binomial" (independent slots) or "poisson" (smcdet/cells.py)."""
    return TileLayout(
        tile_dim=tile,
        pad=pad,
        slots_per_core=slots,
        region_shape=(height, width),
        on_rate=params["counts_rate"],
        count_prior=count_prior,
    )


def flux_kwargs(params):
    out = dict(
        flux_alpha=params["flux_alpha"],
        flux_lower=params["flux_lower"],
        flux_upper=params["flux_upper"],
    )
    if "flux_break" in params:  # two-segment power law
        out.update(flux_alpha2=params["flux_alpha2"], flux_break=params["flux_break"])
    return out


def simulate(params, layout, num, seed, psf_radius):
    pm = make_pixel_model({**params, "psf_radius": psf_radius})
    g = layout.global_slots()
    low, high = g.low_high()
    count = {k: v[None] for k, v in g.prior_kwargs().items()}
    prior = CellPrior(low[None], high[None], **flux_kwargs(params), **count)
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    locs, fluxes = prior.sample(num)  # [1, num, d, ...]
    H, W = layout.region_shape
    images = []
    for k in range(num):
        on = fluxes[0, k] > 0  # off slots emit no light
        rate = render_catalog(pm, locs[0, k][on], fluxes[0, k][on], (H, W))
        images.append(pm.sample_image(rate))
    torch.random.set_rng_state(gen_state)
    return torch.stack(images), locs[0], fluxes[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--tile", type=int, default=16)
    ap.add_argument("--slots", type=int, default=22, help="slots per tile core")
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--params", default="params_broken", help="params_broken or params")
    args = ap.parse_args()

    params = load_params(args.params)
    target = torch.load(cluster.data("target.pt"))
    psf_radius = target["psf_radius"]
    layout = make_layout(params, args.height, args.width, args.tile, args.slots)
    images, locs, fluxes = simulate(params, layout, args.num, args.seed, psf_radius)
    tag = "" if args.params == "params" else "_" + args.params.split("_", 1)[1]
    name = f"synthetic_{args.height}x{args.width}_t{args.tile}_s{args.slots}{tag}_seed{args.seed}.pt"
    torch.save(
        dict(
            images=images,
            locs=locs,
            fluxes=fluxes,
            height=args.height,
            width=args.width,
            tile=args.tile,
            slots=args.slots,
            pad=LATENT_PAD,
            psf_radius=psf_radius,
            params=args.params,
            seed=args.seed,
        ),
        cluster.data(name),
    )
    on = fluxes > 0
    inside = ((locs >= 0) & (locs < torch.tensor([args.height, args.width]))).all(-1)
    print(f"wrote {cluster.data(name)}")
    print(
        f"sources per image (latent region): {on.sum(-1).float().mean():.1f}; "
        f"inside the image: {(on & inside).sum(-1).float().mean():.1f} "
        f"(expected {params['counts_rate'] * args.height * args.width:.1f})"
    )


if __name__ == "__main__":
    main()
