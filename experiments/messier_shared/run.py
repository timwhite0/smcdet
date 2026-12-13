#!/usr/bin/env python
"""Run the checkerboard on a synthetic image or (a crop of) the target.

Usage:
    run.py synth FILE INDEX [options]     image INDEX of data/FILE
    run.py target [--crop H0 W0 H W]      the target (or a crop)

Options: --tile, --slots (per tile core), --groups K, --per-group M,
--sweeps, --w, --r, --seed, --gpu, --out, --tiles-per-batch.

Writes a .pt with the detections of every particle (on slots inside the
image), the run's settings, wall time, peak memory and per-run diagnostics.
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared.common import LATENT_PAD, load_params, make_pixel_model  # noqa: E402
from messier_shared.simulate import flux_kwargs, make_layout  # noqa: E402

from smcdet.checkerboard import run_checkerboard  # noqa: E402

SMC_DEFAULTS = dict(
    locs_stdev=0.1,
    fluxes_stdev=0.3,
    flux_proposal="log",
    prior_proposal_prob=0.25,
    ess_threshold_prop=0.5,
    max_iters=400,
)


def load_image(args):
    """(image [H, W], valid [H, W] or None, fixed_light [H, W] or None, psf_radius)."""
    if args.source == "synth":
        d = torch.load(cluster.data(args.file))
        return d["images"][args.index], None, None, d["psf_radius"]
    t = torch.load(cluster.data("target.pt"))
    image, valid, fixed = t["image"], t["valid"], t["fixed_light"]
    if args.crop:
        h0, w0, h, w = args.crop
        sl = (slice(h0, h0 + h), slice(w0, w0 + w))
        image, valid, fixed = image[sl], valid[sl], fixed[sl]
    return image, valid, fixed, t["psf_radius"]


def detections(locs, fluxes, shape):
    """On slots inside the image, flattened: particle index, locs, fluxes."""
    H, W = shape
    inside = (locs[..., 0] >= 0) & (locs[..., 0] < H)
    inside &= (locs[..., 1] >= 0) & (locs[..., 1] < W)
    particle, slot = torch.nonzero(inside & (fluxes > 0), as_tuple=True)
    return dict(
        particle=particle.int().cpu(),
        locs=locs[particle, slot].cpu(),
        fluxes=fluxes[particle, slot].cpu(),
        num_particles=locs.shape[0],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["synth", "target"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("index", nargs="?", type=int)
    ap.add_argument("--crop", type=int, nargs=4)
    ap.add_argument("--tile", type=int, default=16)
    ap.add_argument("--slots", type=int, default=22)
    ap.add_argument("--groups", type=int, default=100)
    ap.add_argument("--per-group", type=int, default=100)
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--w", type=int, default=2)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--tiles-per-batch", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.gpu is not None:
        torch.set_default_device(f"cuda:{args.gpu}")
    params = load_params()
    image, valid, fixed, psf_radius = load_image(args)
    H, W = image.shape
    layout = make_layout(params, H, W, args.tile, args.slots)
    pm = make_pixel_model({**params, "psf_radius": psf_radius})
    dev = torch.get_default_device()
    image = image.to(dev)
    valid = None if valid is None else valid.to(dev)
    fixed = None if fixed is None else fixed.to(dev)
    torch.manual_seed(args.seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    locs, fluxes, diag = run_checkerboard(
        image,
        layout,
        pm,
        flux_kwargs(params),
        args.groups,
        args.per_group,
        w=args.w,
        r=args.r,
        tiles_per_batch=args.tiles_per_batch,
        valid=valid,
        fixed_light=fixed,
        num_sweeps=args.sweeps,
        **SMC_DEFAULTS,
        history_selection="random",  # as when these runs were made
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    seconds = time.perf_counter() - start
    out = dict(
        settings=vars(args),
        smc=dict(SMC_DEFAULTS, num_sweeps=args.sweeps),
        psf_radius=psf_radius,
        latent_pad=LATENT_PAD,
        seconds=seconds,
        peak_memory_gb=torch.cuda.max_memory_allocated() / 1e9
        if dev.type == "cuda"
        else None,
        diagnostics=diag,
        **detections(locs, fluxes, (H, W)),
    )
    path = args.out or cluster.results(f"{args.source}_seed{args.seed}.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(out, path)
    cost = sum(d["cost"].get("mh_proposals", 0) for d in diag)
    cap = max(max(d["cap_hit"]) for d in diag if d["cap_hit"])
    print(
        f"{seconds:.1f} s; {len(diag)} runs; max iters {max(d['num_iters'] for d in diag)}; "
        f"MH proposals {cost:.3g}; max cap-hit probability {cap:.3f}; "
        f"mean detections per particle {len(out['particle']) / out['num_particles']:.1f}"
    )


if __name__ == "__main__":
    main()
