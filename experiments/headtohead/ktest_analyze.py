#!/usr/bin/env python
"""Analyze the number-of-histories test (ktest.py).

For each (K, M) configuration and method, each run (region i, seed s) is
compared with the pooled reference R over seeds != s of region i, exactly as in
analyze.py, on the regions and seeds of the test. R's own (seed-held-out) score
is the noise floor. Runs with more than 10,000 particles are thinned at random
to 10,000 before scoring, so that all posteriors are compared at the same sample
size.

Also reports the per-quadrant map L1 distance (quadrants in processing order),
and writes results/ktest_summary.md.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from analyze import Posterior, distances, load, seam_mask  # noqa: E402
from common import load_config  # noqa: E402
from ktest import CONFIGS, METHODS, REGIONS, SEEDS, tag  # noqa: E402

N_SCORE = 10000
DIST = [
    "count_tv",
    "quadrant_tv",
    "seam_tv",
    "flux_w1",
    "map_l1_seam",
    "map_l1_inner",
    "mag_l1",
]
QUADS = {
    "TL (1st)": (slice(0, 8), slice(0, 8)),
    "BL (2nd)": (slice(8, 16), slice(0, 8)),
    "BR (3rd)": (slice(8, 16), slice(8, 16)),
    "TR (4th)": (slice(0, 8), slice(8, 16)),
}


def thin(run, n, gen):
    if run["num_particles"] <= n:
        return run
    keep = torch.randperm(run["num_particles"], generator=gen)[:n]
    pos = torch.full((run["num_particles"],), -1, dtype=torch.long)
    pos[keep] = torch.arange(n)
    new = pos[run["particle"].long()]
    m = new >= 0
    return dict(
        particle=new[m], locs=run["locs"][m], fluxes=run["fluxes"][m], num_particles=n
    )


def load_tagged(cfg, t, method, image, seed):
    f = os.path.join(cfg.paths.results, t, method, f"{image}_seed{seed}.pt")
    return torch.load(f) if os.path.exists(f) else None


def main():
    cfg = load_config()
    rd, seam = cfg.layout.region_dim, cfg.layout.region_dim / 2
    smask = seam_mask(rd, seam)
    all_seeds = list(cfg.seeds)
    gen = torch.Generator().manual_seed(0)

    # (label, loader) for every row; R first
    rows = [("R", lambda m, im, s: load(cfg, "R", im, s), "R")]
    for m in METHODS:
        rows.append((f"{m} K=100 M=100", lambda mm, im, s: load(cfg, mm, im, s), m))
        for K, M in CONFIGS:
            rows.append(
                (
                    f"{m} K={K} M={M}",
                    (lambda t: lambda mm, im, s: load_tagged(cfg, t, mm, im, s))(
                        tag(K, M)
                    ),
                    m,
                )
            )

    results = {}
    for label, loader, method in rows:
        per_region = {k: [] for k in DIST + list(QUADS) + ["seconds"]}
        complete = True
        for i in REGIONS:
            image = f"real{i}"
            ref_runs = {s: load(cfg, "R", image, s) for s in all_seeds}
            vals = {k: [] for k in per_region}
            for s in SEEDS:
                run = loader(method, image, s)
                if run is None:
                    complete = False
                    continue
                x = Posterior([thin(run, N_SCORE, gen)], rd, seam)
                ref = Posterior([ref_runs[t] for t in all_seeds if t != s], rd, seam)
                d = distances(x, ref, smask)
                for k in DIST:
                    vals[k].append(d[k])
                for q, sl in QUADS.items():
                    vals[q].append((x.map - ref.map)[sl].abs().sum().item())
                vals["seconds"].append(run["seconds"])
            for k in per_region:
                if vals[k]:
                    per_region[k].append(np.mean(vals[k]))
        if not per_region["count_tv"]:
            continue
        results[label] = dict(
            complete=complete, **{k: float(np.median(v)) for k, v in per_region.items()}
        )

    r = results["R"]
    out = [
        "# Number-of-histories test",
        "",
        f"Regions {REGIONS}, seeds {SEEDS}; each run scored against pooled R over the",
        "other seeds (of 0-4). Runs thinned to 10,000 particles. Entries: median over",
        "regions of the seed mean. `max_ratio` = max over the seven distances of the",
        "ratio to R's own score (pass: <= 2).",
        "",
        "| run | " + " | ".join(DIST) + " | max_ratio | seconds |",
        "|" + "---|" * (len(DIST) + 3),
    ]
    for label, v in results.items():
        ratio = max(v[k] / max(r[k], 1e-12) for k in DIST)
        flag = "" if v["complete"] else " (incomplete)"
        out.append(
            f"| {label}{flag} | "
            + " | ".join(f"{v[k]:.3f}" for k in DIST)
            + f" | {ratio:.2f} | {v['seconds']:.0f} |"
        )
    out += [
        "",
        "### Map L1 per quadrant (processing order)",
        "",
        "| run | " + " | ".join(QUADS) + " |",
        "|" + "---|" * (len(QUADS) + 1),
    ]
    for label, v in results.items():
        out.append(f"| {label} | " + " | ".join(f"{v[q]:.3f}" for q in QUADS) + " |")
    text = "\n".join(out) + "\n"
    with open(os.path.join(cfg.paths.results, "ktest_summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
