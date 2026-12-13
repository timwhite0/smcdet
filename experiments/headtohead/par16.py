#!/usr/bin/env python
"""Checkerboard parallelization test at 16x16 (config.yaml).

On regions 3, 5 and 8 (seed 0), each run alone on a GPU:
    R             reference SMC (10k particles, 10 sweeps)
    Cw2           8x8-px tiles (one per color), K=1000, M=100, 30 sweeps
    Cw2t4         4x4-px tiles (four per color), batched
    Cw2t4serial   4x4-px tiles, one tile at a time
Results: results/par16/<method>/. Usage: par16.py [--analyze]
"""

import os
import sys

os.environ["H2H_CONFIG"] = "config.yaml"

from common import HERE, load_config  # noqa: E402

REGIONS = (3, 5, 8)
TAG = "par16"
K1000 = ["checkerboard.num_groups=1000"]
METHODS = {
    "R": [],
    "Cw2": K1000 + ["smc.num_sweeps=30"],
    "Cw2t4": K1000,
    "Cw2t4serial": K1000,
}


def jobs(cfg):
    out = []
    for i in REGIONS:
        for m, sets in METHODS.items():
            path = os.path.join(cfg.paths.results, TAG, m, f"real{i}_seed0.pt")
            if os.path.exists(path):
                continue
            argv = [sys.executable, os.path.join(HERE, "run.py"), m, f"real:{i}", "0"]
            argv += ["--tag", TAG] + (["--set", *sets] if sets else [])
            out.append((f"{m}_real{i}", argv))
    return out


def main():
    cfg = load_config()
    if "--analyze" in sys.argv:
        import torch

        print("| method | region | seconds | colors x tiles per run | max iters |")
        print("|---|---|---|---|---|")
        for m in METHODS:
            for i in REGIONS:
                p = os.path.join(cfg.paths.results, TAG, m, f"real{i}_seed0.pt")
                if not os.path.exists(p):
                    continue
                x = torch.load(p, weights_only=False, map_location="cpu")
                diag = x["diagnostics"]
                runs = [len(d.get("tiles", [1])) for d in diag]
                it = max(d.get("num_iters", 0) for d in diag)
                print(
                    f"| {m} | {i} | {x['seconds']:.0f} | {len(runs)} runs of {sorted(set(runs))} | {it} |"
                )
        return
    from gpus import run_jobs

    run_jobs(
        jobs(cfg),
        os.path.join(HERE, "logs", TAG),
        cwd=HERE,
        allowed=range(4, 8),
        max_gpus=4,
    )


if __name__ == "__main__":
    main()
