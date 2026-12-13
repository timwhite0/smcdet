#!/usr/bin/env python
"""Whole-image tempered SMC (no tiling) on a misspecification-study dataset,
for comparison with the checkerboard.

    whole_image.py NAME --gpu G [--config NAME] [--particles 2500]

One particle system over all slots of the layout the checkerboard
configuration uses (same cells, slot prior, latent padding at the image edge,
pixel model, masks, fixed light and MH kernel), started from the prior and
tempered to the posterior. Every iteration prints a progress line (iteration,
inverse temperature, effective sample size, acceptance, sources per particle,
elapsed seconds), so the speed can be followed while it runs. Writes
results/misspec_runs/NAME_whole_<config>_s<seed>.pt in the format of
misspec_run.py (scored by the same code; catalogs are all distinct).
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

from messier_shared import regions_data as rd  # noqa: E402
from messier_shared import study  # noqa: E402
from messier_shared.common import load_params, make_pixel_model  # noqa: E402
from messier_shared.run import SMC_DEFAULTS  # noqa: E402
from messier_shared.simulate import flux_kwargs, make_layout  # noqa: E402

from smcdet.checkerboard import _cap_hit  # noqa: E402
from smcdet.prior import CellPrior  # noqa: E402
from smcdet.tempered import PixelTerm, TemperedSMC  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "misspec_runs")


class LoggedSMC(TemperedSMC):
    """TemperedSMC that prints one line per iteration (no effect on the draws)."""

    def _reweight(self):
        super()._reweight()
        if not hasattr(self, "_t0"):
            self._t0, self.trace = time.perf_counter(), []
        torch.cuda.synchronize()
        el = time.perf_counter() - self._t0
        acc = self.acceptance_history[-1].mean().item() if self.acceptance_history else float("nan")  # fmt: skip
        on = (self.fluxes > 0).sum(-1).float().mean().item()
        it = getattr(self, "num_iters", 0)
        self.trace.append((it, self.tau.item(), el))
        print(f"iter {it:4d}  tau {self.tau.item():.6f}  ess {self.ess.item():7.0f}  accept {acc:.3f}  sources/particle {on:6.1f}  elapsed {el:8.0f} s", flush=True)  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--config", default=study.OFFICIAL)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--particles", type=int, default=2500)
    ap.add_argument("--max-iters", type=int, default=5000)
    args = ap.parse_args()
    cfg = study.CONFIGS[args.config]
    torch.set_default_device(f"cuda:{args.gpu}")
    dev = torch.get_default_device()
    d = torch.load(os.path.join(rd.OUT, f"{args.name}.pt"), map_location="cpu", weights_only=False)  # fmt: skip
    params = dict(load_params(d["params"]), **d.get("params_override", {}))
    r = rd.for_runner(d)
    image = r["images"][0].to(dev)
    H, W = image.shape
    density = cfg.get("slot_density", study.SLOT_DENSITY)
    layout = make_layout(params, H, W, cfg["tile"], round(density * cfg["tile"] ** 2), pad=cfg["latent_pad"])  # fmt: skip
    pm = make_pixel_model({**params, "psf_radius": r["psf_radius"]})
    slots = layout.global_slots()
    low, high = slots.low_high()
    prior = CellPrior(low[None], high[None], **flux_kwargs(params), on_prob=slots.on_prob()[None])  # fmt: skip
    base = torch.full((1, 1, H, W), float(pm.background)) + r["fixed_light"].to(dev)
    term = PixelTerm(
        image=image[None],
        origin=torch.zeros(1, 2),
        slot_mask=torch.ones(slots.num_slots, dtype=torch.bool),
        a=0.0,
        b=1.0,
        base_rate=base,
        pixel_mask=r["valid"].to(dev)[None, None],
    )
    smc_kwargs = dict(SMC_DEFAULTS, **cfg["smc"], max_iters=args.max_iters)
    print(f"{args.name}: {H}x{W}, {slots.num_slots} slots, {args.particles} particles, {smc_kwargs}", flush=True)  # fmt: skip
    torch.manual_seed(args.seed * 100003)
    torch.cuda.reset_peak_memory_stats(dev)
    start = time.perf_counter()
    smc = LoggedSMC(prior, pm, [term], args.particles, **smc_kwargs)
    locs, fluxes = smc.run()
    torch.cuda.synchronize(dev)
    seconds = time.perf_counter() - start
    locs, fluxes = locs[0], fluxes[0]
    tl, tf = r["locs"][0], r["fluxes"][0]
    cat, fl, ff = study.flatten(locs, fluxes)
    out = dict(
        cat=cat, locs=fl, fluxes=ff, num_catalogs=locs.shape[0],
        true_locs=tl[tf > 0].cpu(), true_fluxes=tf[tf > 0].cpu(), shape=(H, W),
        seconds=seconds, peak_memory_gb=torch.cuda.max_memory_allocated(dev) / 1e9,
        # all catalogs are distinct draws: one "group" per catalog for the ranks
        config=dict(cfg, groups=locs.shape[0], per_group=1, whole_image=True),
        index=0, seed=args.seed, dataset=args.name, valid=d["valid"].cpu(),
        diagnostics=[dict(stage="whole", color=0, seconds=seconds, num_iters=smc.num_iters, cap_hit=[_cap_hit(slots, fluxes[None])], cost=dict(smc.cost), batch_size=1)],
        trace=smc.trace, final_tau=smc.tau.item(),
    )  # fmt: skip
    path = os.path.join(OUT, f"{args.name}_whole_{args.config}_s{args.seed}.pt")
    torch.save(out, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"done: {seconds:.0f} s, {smc.num_iters} iterations, final tau {smc.tau.item():.4f}, peak {out['peak_memory_gb']:.1f} GB, mean count {len(fl) / locs.shape[0]:.1f}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
