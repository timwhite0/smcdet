#!/usr/bin/env python
"""Job lists for the 32x32 scaling study (config32.yaml), run with the
GPU-aware scheduler (gpus.py).

Usage: jobs32.py STAGE [--dry-run] [--max-gpus N]

Stages:
    refpilot   R (seeds 0, 1) and R20 (seed 0) on regions 4 and 9
    refgate    R on 30 synthetic images (seed 0), R20 seed 1 on regions 4, 9
    refmix     R with 30 sweeps, and with 40k particles, on region 9 (seeds 0, 1)
    refall     R seeds 0-3 and R20 seeds 0-1 on all regions
    methodpilot  each method on region 4, seed 0
    full       each method on all regions (seeds 0-2) and synthetic images
"""

import argparse
import os
import sys

os.environ["H2H_CONFIG"] = "config32.yaml"

from common import HERE, load_config  # noqa: E402
from gpus import run_jobs  # noqa: E402

METHODS = ["D", "Cw2", "Cw2t16"]


def job(cfg, method, image, seed, tag=None, sets=()):
    base = os.path.join(cfg.paths.results, tag) if tag else cfg.paths.results
    out = os.path.join(base, method, f"{image.replace(':', '')}_seed{seed}.pt")
    if os.path.exists(out):
        return None
    argv = [sys.executable, os.path.join(HERE, "run.py"), method, image, str(seed)]
    if tag:
        argv += ["--tag", tag]
    if sets:
        argv += ["--set", *sets]
    name = f"{tag + '_' if tag else ''}{method}_{image.replace(':', '')}_{seed}"
    return (name, argv)


def stage_jobs(cfg, stage):
    real = [f"real:{i}" for i in range(cfg.regions.num_real)]
    synth = [f"synth:{i}" for i in range(cfg.synthetic.num_images)]
    out = []
    if stage == "refpilot":
        for im in ("real:9", "real:4"):  # crowded first
            out += [job(cfg, "R", im, 0), job(cfg, "R", im, 1), job(cfg, "R20", im, 0)]
    elif stage == "refgate":
        out += [job(cfg, "R20", im, 1) for im in ("real:9", "real:4")]
        out += [job(cfg, "R", im, 0) for im in synth[:30]]
    elif stage == "refall":
        out += [job(cfg, "R", im, s) for im in real for s in cfg.seeds]
        out += [job(cfg, "R20", im, s) for im in real for s in cfg.seeds[:2]]
    elif stage == "refmix":
        # is R reproducible on the crowded region with more mixing or particles?
        for sd in (0, 1):
            out.append(job(cfg, "R", "real:9", sd, "rsw30", ["smc.num_sweeps=30"]))
            out.append(job(cfg, "R", "real:9", sd, "r40k", ["smc.num_particles=40000"]))
    elif stage == "methodpilot":
        out += [job(cfg, m, "real:4", 0) for m in METHODS]
    elif stage == "full":
        for m in METHODS:
            out += [job(cfg, m, im, s) for im in real for s in cfg.seeds[:3]]
        for m in METHODS + ["R"]:
            out += [job(cfg, m, im, 0) for im in synth]
    else:
        raise ValueError(stage)
    return [j for j in out if j is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-gpus", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config()
    jobs = stage_jobs(cfg, args.stage)
    if args.dry_run:
        for name, argv in jobs:
            print(name, " ".join(argv[2:]))
        return
    run_jobs(
        jobs,
        os.path.join(HERE, "logs", "scale32", args.stage),
        cwd=HERE,
        max_gpus=args.max_gpus,
    )


if __name__ == "__main__":
    main()
