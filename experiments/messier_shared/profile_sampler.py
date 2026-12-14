#!/usr/bin/env python
"""Profile the checkerboard on a misspecification-study dataset.

    profile_sampler.py NAME --gpu G [--config NAME] [--tag T]
                       [--no-profile] [--max-iters X] [--torch-profiler]

Runs exactly what run_sampler.py runs (same seed, so the catalogs are the
same draws) with the sampler's profile mode on, and writes
results/profile/NAME_<config><tag>.pt: wall time; per run of a color the
timers (proposal, psf, loglik, accept, recompute, resample, reweight), setup
time, proposal statistics, cost counters and each tile's number of tempering
iterations; the time outside the runs; GPU utilization sampled once a second;
and the catalogs (to check that profiling changes nothing).
--no-profile gives the clean wall time. --torch-profiler adds PyTorch's
operator-level profile (use with a small --max-iters).
"""

import argparse
import os
import subprocess
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared import study  # noqa: E402
from messier_shared.common import load_params, make_pixel_model  # noqa: E402
from messier_shared.run import SMC_DEFAULTS  # noqa: E402
from messier_shared.simulate import flux_kwargs, make_layout  # noqa: E402

from smcdet import tempered  # noqa: E402
from smcdet.checkerboard import run_checkerboard  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
OUT = os.path.join(HERE, "results", "profile")
TAUS = []  # per TemperedSMC run: tau after every reweight, [iters + 1, B]


def _keep_tau(run):
    def wrapped(self):
        out = run(self)
        TAUS.append(torch.stack(self.tau_history).cpu())
        return out

    return wrapped


def gpu_sampler(gpu, stop, out):
    while not stop.is_set():
        try:
            r = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)  # fmt: skip
            u, m = r.stdout.strip().split(",")
            out.append((time.perf_counter(), float(u), float(m)))
        except Exception:
            pass
        stop.wait(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--config", help="default: the cluster's official configuration")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--max-iters", type=int)
    ap.add_argument("--torch-profiler", action="store_true")
    args = ap.parse_args()
    tempered.TemperedSMC.run = _keep_tau(tempered.TemperedSMC.run)
    if args.config is None:
        args.config = study.OFFICIAL
    cfg = study.CONFIGS[args.config]
    torch.set_default_device(f"cuda:{args.gpu}")
    dev = torch.get_default_device()
    d = torch.load(os.path.join(rd.OUT, f"{args.name}.pt"), map_location="cpu", weights_only=False)  # fmt: skip
    params = dict(load_params(d["params"]), **d.get("params_override", {}))
    r = rd.for_runner(d)
    # ---- as study.run_one
    image = r["images"][0].to(dev)
    H, W = image.shape
    tile = cfg["tile"]
    density = cfg.get("slot_density", study.SLOT_DENSITY)
    layout = make_layout(params, H, W, tile, round(density * tile * tile), pad=cfg["latent_pad"])  # fmt: skip
    pm = make_pixel_model({**params, "psf_radius": r["psf_radius"]})
    smc = dict(SMC_DEFAULTS, **cfg["smc"])
    if args.max_iters:
        smc["max_iters"] = args.max_iters
    extra = dict(valid=r["valid"].to(dev), fixed_light=r["fixed_light"].to(dev))
    torch.manual_seed(args.seed * 100003 + 0)
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    util, stop = [], threading.Event()
    th = threading.Thread(target=gpu_sampler, args=(args.gpu, stop, util), daemon=True)
    th.start()

    def go():
        return run_checkerboard(
            image, layout, pm, flux_kwargs(params), cfg["groups"], cfg["per_group"],
            w=cfg["w"], r=cfg["r"], w_processed=cfg.get("w_processed"),
            tiles_per_batch=cfg.get("tiles_per_batch"), profile=not args.no_profile,
            history_selection=cfg.get("history_selection", "random"),
            **smc, **extra,
        )  # fmt: skip

    start = time.perf_counter()
    table = None
    if args.torch_profiler:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            locs, fluxes, diag = go()
            torch.cuda.synchronize(dev)
        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=45)  # fmt: skip
        table += "\n\n" + prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25, max_name_column_width=45)  # fmt: skip
    else:
        locs, fluxes, diag = go()
    torch.cuda.synchronize(dev)
    seconds = time.perf_counter() - start
    stop.set()
    th.join()
    cat, fl, ff = study.flatten(locs, fluxes)
    out = dict(
        name=args.name, config=cfg, profile=not args.no_profile, seconds=seconds,
        peak_memory_gb=torch.cuda.max_memory_allocated(dev) / 1e9, shape=(H, W),
        runs=[{k: v for k, v in x.items()} for x in diag], taus=TAUS,
        util=[(t - start, u, m) for t, u, m in util], cat=cat, locs=fl, fluxes=ff,
        torch_profiler=table,
    )  # fmt: skip
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{args.name}_{args.config}{args.tag}.pt")
    torch.save(out, path)
    inrun = sum(x["seconds"] + x["setup_seconds"] for x in diag)
    print(f"{args.name} {args.config}{args.tag}: {seconds:.0f} s wall ({inrun:.0f} s in runs), peak {out['peak_memory_gb']:.2f} GB, profile={not args.no_profile}", flush=True)  # fmt: skip
    if table:
        print(table)


if __name__ == "__main__":
    main()
