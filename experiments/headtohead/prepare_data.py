#!/usr/bin/env python
"""Select real M71 regions and simulate synthetic images.

Real regions: non-overlapping 16x16 regions of experiments/m71/data/legacy/full_image.pt
with at least `margin` pixels of image on every side, no pixel above
`max_pixel`, chosen at evenly spaced quantiles of the total background-subtracted
intensity (sparse to crowded).

Synthetic images: catalogs drawn from the global cell prior and images drawn
from the M71 pixel model, i.e., exactly the model all samplers target.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from common import (  # noqa: E402
    flux_kwargs,
    load_config,
    load_params,
    make_layout,
    make_pixel_model,
)

from smcdet.prior import CellPrior  # noqa: E402


def select_regions(cfg, params):
    full = torch.load(cfg.paths.full_image)
    H, W = full.shape
    rd, m = cfg.layout.region_dim, cfg.regions.margin
    bright = None
    if "bright_star_margin" in cfg.regions:
        from truth import full_catalog

        locs, _, fluxes = full_catalog()
        bright = locs[fluxes > params["flux_upper"]]  # beyond the flux prior
        bm = cfg.regions.bright_star_margin
    cands = []
    for r in range(m, H - rd - m + 1, rd):
        for c in range(m, W - rd - m + 1, rd):
            reg = full[r : r + rd, c : c + rd]
            if reg.max() > cfg.regions.max_pixel:
                continue
            ctx = full[r - m : r + rd + m, c - m : c + rd + m]
            if ctx.max() > cfg.regions.max_pixel:
                continue
            if bright is not None:
                near = (
                    (bright[:, 0] > r - bm)
                    & (bright[:, 0] < r + rd + bm)
                    & (bright[:, 1] > c - bm)
                    & (bright[:, 1] < c + rd + bm)
                )
                if near.any():
                    continue
            cands.append((r, c, (reg - params["background"]).sum().item()))
    cands.sort(key=lambda x: x[2])
    n = cfg.regions.num_real
    picks = [cands[round(i * (len(cands) - 1) / (n - 1))] for i in range(n)]
    print(f"{len(cands)} candidate regions; selected:")
    for r, c, s in picks:
        print(f"  origin ({r:3d}, {c:3d}), background-subtracted sum {s:9.0f}")
    return dict(
        origins=torch.tensor([[r, c] for r, c, _ in picks]),
        images=torch.stack([full[r : r + rd, c : c + rd] for r, c, _ in picks]),
        # with `margin` pixels of surrounding context (not used by the samplers)
        images_with_margin=torch.stack(
            [full[r - m : r + rd + m, c - m : c + rd + m] for r, c, _ in picks]
        ),
        margin=m,
    )


def simulate(cfg, params):
    torch.manual_seed(cfg.synthetic.seed)
    layout = make_layout(cfg)
    pm = make_pixel_model(params)
    low, high = layout.global_slots().low_high()
    prior = CellPrior(low[None], high[None], **flux_kwargs(cfg, params))
    n = cfg.synthetic.num_images
    locs, fluxes = prior.sample(n)  # [1, n, d, 2], [1, n, d]
    rd = cfg.layout.region_dim
    rate = pm.render(locs, fluxes, torch.zeros(1, 2), rd, rd)  # [1, n, rd, rd]
    images = pm.sample_image(rate)[0]
    return dict(images=images, true_locs=locs[0], true_fluxes=fluxes[0])


if __name__ == "__main__":
    cfg = load_config()
    params = load_params(cfg)
    os.makedirs(cfg.paths.data, exist_ok=True)
    torch.save(select_regions(cfg, params), os.path.join(cfg.paths.data, "real.pt"))
    syn = simulate(cfg, params)
    torch.save(syn, os.path.join(cfg.paths.data, "synthetic.pt"))
    thr = params["flux_detection_threshold"]
    inside = ((syn["true_locs"] > 0) & (syn["true_locs"] < cfg.layout.region_dim)).all(
        -1
    )
    counts = (inside & (syn["true_fluxes"] > thr)).sum(-1)
    print(
        f"synthetic: {len(counts)} images, detectable count mean {counts.float().mean():.2f}"
        f" (range {counts.min()}-{counts.max()})"
    )
