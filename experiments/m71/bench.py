#!/usr/bin/env python
"""Benchmark and profile the checkerboard on one synthetic image.

Usage:
    bench.py NAME [--file F --index I --tile T --slots S --groups K
                   --per-group M --sweeps N --gpu G --profile --max-iters X]

Runs run_checkerboard alone on a GPU and writes results/bench/NAME.pt with:
wall time, per-run diagnostics (timers and proposal statistics if --profile),
the full catalogs of a random subset of particles (all slots, including the
latent ring), and posterior summaries against the truth: number of sources
inside the image, bright sources, total flux, and the full-image
log-likelihood of posterior particles vs the true catalog.
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared.common import DATA, HERE, load_params, make_pixel_model  # noqa: E402
from messier_shared.run import SMC_DEFAULTS  # noqa: E402
from messier_shared.simulate import flux_kwargs, make_layout  # noqa: E402

from smcdet.checkerboard import run_checkerboard  # noqa: E402

DEFAULT_FILE = "synthetic_32x32_t8_s10_seed1.pt"


def summarize(pm, image, locs, fluxes, true_locs, true_fluxes, num_ll=500):
    H, W = image.shape
    inside = ((locs >= 0) & (locs < torch.tensor([H, W]))).all(-1) & (fluxes > 0)
    tin = ((true_locs >= 0) & (true_locs < torch.tensor([H, W]))).all(-1)
    tin &= true_fluxes > 0
    count = inside.sum(-1)
    sel = torch.randperm(locs.shape[0])[:num_ll]
    rate = pm.render(locs[sel][None], fluxes[sel][None], torch.zeros(1, 2), H, W)
    ll = pm.loglik(image[None], rate)[0]
    rt = pm.render(
        true_locs[None, None], true_fluxes[None, None], torch.zeros(1, 2), H, W
    )
    return dict(
        count_mean=count.float().mean().item(),
        count_sd=count.float().std().item(),
        count_hist=torch.bincount(count).cpu(),
        count_true=int(tin.sum()),
        bright_mean=(inside & (fluxes > 2)).sum(-1).float().mean().item(),
        bright_true=int((tin & (true_fluxes > 2)).sum()),
        flux_mean=(fluxes * inside).sum(-1).mean().item(),
        flux_sd=(fluxes * inside).sum(-1).std().item(),
        flux_true=(true_fluxes * tin).sum().item(),
        loglik_mean=ll.mean().item(),
        loglik_sd=ll.std().item(),
        loglik_true=pm.loglik(image[None], rt)[0, 0].item(),
        subset=sel.cpu(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--tile", type=int)
    ap.add_argument("--slots", type=int)
    ap.add_argument("--groups", type=int, default=50)
    ap.add_argument("--per-group", type=int, default=100)
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--w", type=int, default=2)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--max-iters", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()

    torch.set_default_device(f"cuda:{args.gpu}")
    dev = torch.get_default_device()
    params = load_params()
    d = torch.load(os.path.join(DATA, args.file))
    tile = args.tile or d["tile"]
    slots = args.slots or d["slots"]
    image = d["images"][args.index].to(dev)
    H, W = image.shape
    layout = make_layout(params, H, W, tile, slots)
    pm = make_pixel_model({**params, "psf_radius": d["psf_radius"]})
    smc = dict(SMC_DEFAULTS, num_sweeps=args.sweeps, max_iters=args.max_iters)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(dev)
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
        profile=args.profile,
        **smc,
        history_selection="random",  # as when these runs were made
    )
    torch.cuda.synchronize(dev)
    seconds = time.perf_counter() - start
    tl, tf = d["locs"][args.index].to(dev), d["fluxes"][args.index].to(dev)
    summ = summarize(pm, image, locs, fluxes, tl, tf)
    sub = summ["subset"].to(dev)
    out = dict(
        settings=vars(args),
        tile=tile,
        slots=slots,
        seconds=seconds,
        peak_memory_gb=torch.cuda.max_memory_allocated() / 1e9,
        diagnostics=diag,
        summary=summ,
        locs=locs[sub].cpu(),
        fluxes=fluxes[sub].cpu(),
        true_locs=tl.cpu(),
        true_fluxes=tf.cpu(),
        image=image.cpu(),
    )
    path = os.path.join(HERE, "results", "bench", f"{args.name}.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(out, path)
    props = sum(x["cost"]["mh_proposals"] for x in diag)
    print(
        f"{args.name}: {seconds:.1f} s, {props:.3g} MH proposals, {props / seconds / 1e6:.2f} M/s, peak {out['peak_memory_gb']:.2f} GB, max iters {max(x['num_iters'] for x in diag)}"
    )
    print(
        f"  count {summ['count_mean']:.1f} +/- {summ['count_sd']:.1f} (truth {summ['count_true']}); "
        f"bright {summ['bright_mean']:.1f} ({summ['bright_true']}); "
        f"flux {summ['flux_mean']:.0f} +/- {summ['flux_sd']:.0f} ({summ['flux_true']:.0f}); "
        f"loglik {summ['loglik_mean']:.1f} +/- {summ['loglik_sd']:.1f} ({summ['loglik_true']:.1f})"
    )
    if args.profile:
        tot = {}
        for x in diag:
            for k, v in x["timers"].items():
                tot[k] = tot.get(k, 0) + v
            tot["setup"] = tot.get("setup", 0) + x["setup_seconds"]
        print(
            "  time by section (s): "
            + ", ".join(
                f"{k} {v:.1f}" for k, v in sorted(tot.items(), key=lambda kv: -kv[1])
            )
        )


if __name__ == "__main__":
    main()
