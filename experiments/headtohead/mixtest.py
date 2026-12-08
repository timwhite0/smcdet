#!/usr/bin/env python
"""Step 1 of the scaling plan: can more mixing remove the small-group bias?

Cw2 with K = 1000 groups of M = 100 particles had a flux bias on regions 3, 5
and 8 (results/ktest_K1000_M100). Rerun it with
    sweeps30: 30 MH sweeps per SMC iteration instead of 10
    ess08:    adaptive tempering at ESS 0.8 instead of 0.5 (smaller steps)
Results: results/mix_<arm>/Cw2/. Analysis: mixtest.py --analyze.
"""

import os
import sys

from common import HERE, load_config
from gpus import run_jobs

K, M = 1000, 100
REGIONS = [3, 5, 8]
SEEDS = [0, 1, 2]
ARMS = {
    "sweeps30": ["smc.num_sweeps=30"],
    "ess08": ["smc.ess_threshold_prop=0.8", "smc.max_iters=400"],
}


def jobs(cfg):
    out = []
    for arm, sets in ARMS.items():
        for i in REGIONS:
            for s in SEEDS:
                f = os.path.join(
                    cfg.paths.results, f"mix_{arm}", "Cw2", f"real{i}_seed{s}.pt"
                )
                if os.path.exists(f):
                    continue
                argv = [
                    sys.executable,
                    os.path.join(HERE, "run.py"),
                    "Cw2",
                    f"real:{i}",
                    str(s),
                ]
                argv += ["--tag", f"mix_{arm}", "--set"]
                argv += [
                    f"checkerboard.num_groups={K}",
                    f"checkerboard.particles_per_group={M}",
                ]
                argv += sets
                out.append((f"mix_{arm}_real{i}_{s}", argv))
    return out


def analyze(cfg):
    import numpy as np
    import torch

    from analyze import Posterior, distances, load, seam_mask
    from ktest_analyze import DIST, load_tagged, thin

    rd, seam = cfg.layout.region_dim, cfg.layout.region_dim / 2
    smask = seam_mask(rd, seam)
    g = torch.Generator().manual_seed(0)
    seeds_all = list(cfg.seeds)
    rows = [("R", lambda i, s: load(cfg, "R", f"real{i}", s))]
    rows.append(
        (
            "Cw2 K1000 M100 (10 sweeps, ESS .5)",
            lambda i, s: load_tagged(cfg, "ktest_K1000_M100", "Cw2", f"real{i}", s),
        )
    )
    for arm in ARMS:
        rows.append(
            (
                f"Cw2 K1000 M100 {arm}",
                (
                    lambda a: lambda i, s: load_tagged(
                        cfg, f"mix_{a}", "Cw2", f"real{i}", s
                    )
                )(arm),
            )
        )
    print(
        "| run | "
        + " | ".join(DIST)
        + " | flux bias r3 / r5 / r8 | seconds | max iters |"
    )
    print("|" + "---|" * (len(DIST) + 4))
    ref_scores = None
    for label, loader in rows:
        per = {k: [] for k in DIST}
        bias, secs, iters = [], [], []
        for i in REGIONS:
            vals = {k: [] for k in DIST}
            b = []
            for s in SEEDS:
                run = loader(i, s)
                ref = Posterior(
                    [load(cfg, "R", f"real{i}", t) for t in seeds_all if t != s],
                    rd,
                    seam,
                )
                x = Posterior([thin(run, 10000, g)], rd, seam)
                d = distances(x, ref, smask)
                for k in DIST:
                    vals[k].append(d[k])
                b.append((x.total_flux.mean() - ref.total_flux.mean()).item())
                secs.append(run["seconds"])
                if "diagnostics" in run and isinstance(run["diagnostics"], list):
                    iters.append(
                        max(dd.get("num_iters", 0) for dd in run["diagnostics"])
                    )
            for k in DIST:
                per[k].append(np.mean(vals[k]))
            bias.append(np.mean(b))
        scores = {k: float(np.mean(v)) for k, v in per.items()}  # mean over 3 regions
        if ref_scores is None:
            ref_scores = scores
        ratio = max(scores[k] / ref_scores[k] for k in DIST)
        print(
            f"| {label} | "
            + " | ".join(f"{scores[k]:.3f}" for k in DIST)
            + f" | {bias[0]:+.1f} / {bias[1]:+.1f} / {bias[2]:+.1f} | {np.mean(secs):.0f} | {max(iters) if iters else '-'} |"
            + f" ratio {ratio:.2f}"
        )


def main():
    cfg = load_config()
    if "--analyze" in sys.argv:
        analyze(cfg)
        return
    run_jobs(jobs(cfg), os.path.join(HERE, "logs", "mixtest"), cwd=HERE)


if __name__ == "__main__":
    main()
