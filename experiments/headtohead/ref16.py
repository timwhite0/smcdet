#!/usr/bin/env python
"""Is the 16x16 reference (R, 10 MH sweeps) well mixed? (config.yaml)

The manuscript used 100 single-star MH steps per SMC iteration, about 33
proposals per star for a 3-star cutout; R uses 10 per slot. Here R is rerun
with 30 and 100 sweeps:
    real regions 3, 5, 8, seeds 0-2     -> does the posterior shift?
    synthetic images 0-19, seed 0      -> which setting is closest to truth?
Results: results/rsw30/R, results/rsw100/R (10 sweeps: results/R).

Usage: ref16.py [--analyze]
"""

import os
import sys

os.environ["H2H_CONFIG"] = "config.yaml"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import HERE, load_config, load_params  # noqa: E402

REGIONS = (3, 5, 8)
SEEDS = (0, 1, 2)
SYNTH = range(20)
SETTINGS = {10: None, 30: "rsw30", 100: "rsw100"}  # sweeps -> tag
NUM_SLOTS = 72  # global slots of the 16x16 layout (tile 8, pad 4)


def path(cfg, sweeps, image, seed):
    tag = SETTINGS[sweeps]
    base = os.path.join(cfg.paths.results, tag) if tag else cfg.paths.results
    return os.path.join(base, "R", f"{image}_seed{seed}.pt")


def jobs(cfg):
    out = []
    images = [(f"real{i}", f"real:{i}", s) for i in REGIONS for s in SEEDS]
    images += [(f"synth{i}", f"synth:{i}", 0) for i in SYNTH]
    for sweeps in (30, 100):
        for name, image, seed in images:
            if os.path.exists(path(cfg, sweeps, name, seed)):
                continue
            argv = [sys.executable, os.path.join(HERE, "run.py"), "R", image, str(seed)]
            argv += ["--tag", SETTINGS[sweeps], "--set", f"smc.num_sweeps={sweeps}"]
            out.append((f"R{sweeps}_{name}_{seed}", argv))
    # the slow 100-sweep runs first, so the 30-sweep runs fill in at the end
    return sorted(out, key=lambda j: not j[0].startswith("R100"))


def load(cfg, sweeps, image, seed):
    return torch.load(path(cfg, sweeps, image, seed), weights_only=False)


def analyze(cfg):
    from analyze import Posterior, distances, seam_mask

    rd = cfg.layout.region_dim
    seam = rd / 2
    smask = seam_mask(rd, seam)
    keys = ["count_tv", "flux_w1", "map_l1_seam", "map_l1_inner", "mag_l1"]

    print("## Cost (mean over real runs)\n")
    print("| sweeps | seconds | SMC iterations | MH proposals |")
    print("|---|---|---|---|")
    for sw in SETTINGS:
        runs = [load(cfg, sw, f"real{i}", s) for i in REGIONS for s in SEEDS]
        its = [r["diagnostics"][0]["num_iters"] for r in runs]
        # MH proposals = particles x slots x sweeps x iterations (the old
        # 10-sweep runs predate the cost counters)
        mh = np.mean(its) * cfg.smc.num_particles * sw * NUM_SLOTS
        print(
            f"| {sw} | {np.mean([r['seconds'] for r in runs]):.0f} | "
            f"{np.mean(its):.1f} | {mh:.3g} |"
        )

    print("\n## Real regions: does the posterior shift with more sweeps?\n")
    print(
        "Each seed's run vs the pooled other seeds of a setting. 'within' is a"
        " setting's own seed-to-seed noise floor; a cross distance well above"
        " both floors means the settings target different posteriors.\n"
    )
    print("| region | comparison | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for i in REGIONS:
        runs = {sw: [load(cfg, sw, f"real{i}", s) for s in SEEDS] for sw in SETTINGS}

        def dist(a, b, same):
            vals = []
            for k, s in enumerate(SEEDS):
                ref = [runs[b][j] for j in range(len(SEEDS)) if not (same and j == k)]
                d = distances(
                    Posterior([runs[a][k]], rd, seam), Posterior(ref, rd, seam), smask
                )
                vals.append([d[q] for q in keys])
            return np.mean(vals, 0)

        for label, a, b, same in (
            ("within 10", 10, 10, True),
            ("within 100", 100, 100, True),
            ("10 vs 100", 10, 100, False),
            ("30 vs 100", 30, 100, False),
        ):
            row = dist(a, b, same)
            print(f"| {i} | {label} | " + " | ".join(f"{v:.3f}" for v in row) + " |")

    print("\n## Real regions: posterior means (mean +/- sd over seeds)\n")
    print("| region | sweeps | detected count | total flux (nmgy) |")
    print("|---|---|---|---|")
    for i in REGIONS:
        for sw in SETTINGS:
            ps = [Posterior([load(cfg, sw, f"real{i}", s)], rd, seam) for s in SEEDS]
            c = [p.count.float().mean().item() for p in ps]
            f = [p.total_flux.mean().item() for p in ps]
            print(
                f"| {i} | {sw} | {np.mean(c):.2f} +/- {np.std(c):.2f} | "
                f"{np.mean(f):.1f} +/- {np.std(f):.1f} |"
            )

    print("\n## Synthetic images 0-19: error against the truth\n")
    params = load_params(cfg)
    syn = torch.load(os.path.join(cfg.paths.data, "synthetic.pt"))
    thr = params["flux_detection_threshold"]
    inside = ((syn["true_locs"] > 0) & (syn["true_locs"] < rd)).all(-1)
    det = inside & (syn["true_fluxes"] > thr)
    true_count = det.sum(-1).float()
    true_flux = (syn["true_fluxes"] * det).sum(-1)
    print(
        "| sweeps | count bias | count abs err | flux bias | flux abs err |"
        " 90% cover count | 90% cover flux |"
    )
    print("|---|---|---|---|---|---|---|")
    errs = {}
    for sw in SETTINGS:
        cb, fb, cc, fc = [], [], [], []
        for i in SYNTH:
            p = Posterior([load(cfg, sw, f"synth{i}", 0)], rd, seam)
            cnt = p.count.float()
            cb.append(cnt.mean().item() - true_count[i].item())
            fb.append(p.total_flux.mean().item() - true_flux[i].item())
            for draws, truth, acc in (
                (cnt, true_count[i], cc),
                (p.total_flux, true_flux[i], fc),
            ):
                lo, hi = torch.quantile(draws, torch.tensor([0.05, 0.95]))
                acc.append(float(lo <= truth <= hi))
        errs[sw] = (np.abs(cb), np.abs(fb))
        print(
            f"| {sw} | {np.mean(cb):+.2f} | {np.mean(np.abs(cb)):.2f} | "
            f"{np.mean(fb):+.1f} | {np.mean(np.abs(fb)):.1f} | "
            f"{np.mean(cc):.2f} | {np.mean(fc):.2f} |"
        )
    print("\nPaired differences in absolute error, 100 minus 10 sweeps (mean, se):")
    for k, name in ((0, "count"), (1, "flux")):
        d = errs[100][k] - errs[10][k]
        print(f"  {name}: {d.mean():+.3f} ({d.std(ddof=1) / np.sqrt(len(d)):.3f})")


def main():
    cfg = load_config()
    if "--analyze" in sys.argv:
        analyze(cfg)
        return
    from gpus import run_jobs

    run_jobs(
        jobs(cfg),
        os.path.join(HERE, "logs", "ref16"),
        cwd=HERE,
        allowed=range(4, 8),
        max_gpus=4,
    )


if __name__ == "__main__":
    main()
