#!/usr/bin/env python
"""Run one (method, image, seed) job of the head-to-head experiment.

Methods:
    R    reference: one tempered SMC on the whole 16x16 region, N particles
    R20  reference with 2N particles
    D    DC-SMC with tempered merges
    D0   DC-SMC with naive (one-step importance-weighted) merges
    Cw*  grouped conditional checkerboard with the window/padding rule; the
         variants (w, r, w_processed) are listed in config.yaml under
         checkerboard.variants

Images: "real:<i>" or "synth:<i>".

Saves results/<method>/<image>_seed<seed>.pt with the detected sources of all
particles, runtime, and per-stage diagnostics.

Usage: run.py METHOD IMAGE SEED [--gpu G] [--set key=value ...] [--tag TAG]

--set overrides config entries (e.g. smc.num_sweeps=30); --tag writes results to
results/<tag>/<method>/ instead of results/<method>/.
"""

import argparse
import os
import sys
import time

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from common import (  # noqa: E402
    detections,
    flux_kwargs,
    load_config,
    load_params,
    make_layout,
    make_pixel_model,
    smc_kwargs,
)

from smcdet.cells import TileLayout  # noqa: E402
from smcdet.checkerboard import run_checkerboard  # noqa: E402
from smcdet.dcsmc import run_dcsmc  # noqa: E402
from smcdet.tempered import run_reference  # noqa: E402

METHODS = ["R", "R20", "D", "D0", "Cw0", "Cw2", "Cw4", "Cw2r6"]


def load_image(cfg, spec):
    kind, i = spec.split(":")
    i = int(i)
    if kind == "real":
        d = torch.load(os.path.join(cfg.paths.data, "real.pt"))
        return d["images"][i]
    if kind == "synth":
        d = torch.load(os.path.join(cfg.paths.data, "synthetic.pt"))
        return d["images"][i]
    raise ValueError(spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")  # R, R20, D, D0, or a checkerboard variant
    ap.add_argument("image")
    ap.add_argument("seed", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    cfg = load_config(args.overrides)
    results = cfg.paths.results
    if args.tag:
        results = os.path.join(results, args.tag)
    out_dir = os.path.join(results, args.method)
    out = os.path.join(out_dir, f"{args.image.replace(':', '')}_seed{args.seed}.pt")
    if os.path.exists(out) and not args.overwrite:
        print(f"exists: {out}")
        return

    torch.cuda.set_device(args.gpu)
    torch.set_default_device(f"cuda:{args.gpu}")
    torch.manual_seed(args.seed)

    params = load_params(cfg)
    lay = make_layout(cfg)
    pm = make_pixel_model(params)
    fk = flux_kwargs(cfg, params)
    sk = smc_kwargs(cfg)
    N = cfg.smc.num_particles
    image = load_image(cfg, args.image)
    image = image.cuda()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if args.method in ("R", "R20"):
        n = N if args.method == "R" else 2 * N
        locs, fluxes, smc = run_reference(image, lay, pm, fk, n, **sk)
        diag = [
            dict(
                stage="reference",
                num_iters=smc.num_iters,
                log_normalizing_constant=smc.log_normalizing_constant.tolist(),
                acceptance=[a.item() for a in smc.acceptance_history],
                num_slots=smc.d,
                cost=dict(smc.cost),
            )
        ]
    elif args.method in ("D", "D0"):
        locs, fluxes, diag = run_dcsmc(
            image, lay, pm, fk, N, naive=args.method == "D0", **sk
        )
    elif args.method in cfg.checkerboard.variants:
        v = cfg.checkerboard.variants[args.method]
        # optional per-variant tile size (density kept via slots_per_core)
        # and MH sweeps
        if "tile_dim" in v:
            lay = TileLayout(
                region_dim=cfg.layout.region_dim,
                tile_dim=v.tile_dim,
                pad=cfg.layout.pad,
                slots_per_core=v.slots_per_core,
            )
            if lay.density != make_layout(cfg).density:
                raise ValueError("variant changes the prior's slot density")
        if "num_sweeps" in v:
            sk = {**sk, "num_sweeps": v.num_sweeps}
        locs, fluxes, diag = run_checkerboard(
            image,
            lay,
            pm,
            fk,
            cfg.checkerboard.num_groups,
            cfg.checkerboard.particles_per_group,
            w=v.w,
            r=v.r,
            w_processed=v.w_processed,
            tiles_per_batch=v.get("tiles_per_batch"),  # default: whole color
            **sk,
            history_selection="random",  # as when these runs were made
        )
    else:
        raise ValueError(args.method)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    det = detections(locs, fluxes, params["flux_detection_threshold"], lay.region_dim)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(
        dict(
            method=args.method,
            image=args.image,
            seed=args.seed,
            seconds=seconds,
            peak_memory_gb=torch.cuda.max_memory_allocated() / 1e9,
            diagnostics=diag,
            config=OmegaConf.to_container(cfg),
            **det,
        ),
        out,
    )
    counts = torch.bincount(det["particle"].long(), minlength=det["num_particles"])
    print(
        f"{args.method} {args.image} seed {args.seed}: {seconds:.0f}s, "
        f"mean count {counts.float().mean():.2f}"
    )


if __name__ == "__main__":
    main()
