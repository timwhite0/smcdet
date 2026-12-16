#!/usr/bin/env python
"""Run the sampler on misspecification-study datasets (regions_data.py).

    run_sampler.py NAME [NAME ...] --gpu G [--config NAME] [--seed 0]
                   [--tiles-per-batch T]

writes results/runs/NAME_CONFIG_sSEED.pt for each dataset.

--tiles-per-batch: sample the tiles of a colour in batches of T, one after
the other, for an image whose colours do not fit in memory at once. The tiles
of a colour are independent given the earlier colours; the batches differ only
in having a tempering schedule each.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared import study  # noqa: E402
from messier_shared.common import load_params  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
OUT = os.path.join(HERE, "results", "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--config", help="default: the cluster's official configuration")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiles-per-batch", type=int)
    args = ap.parse_args()
    if args.config is None:
        args.config = study.OFFICIAL
    torch.set_default_device(f"cuda:{args.gpu}")
    dev = torch.get_default_device()
    os.makedirs(OUT, exist_ok=True)
    for name in args.names:
        path = os.path.join(OUT, f"{name}_{args.config}_s{args.seed}.pt")
        if os.path.exists(path):
            continue
        d = torch.load(os.path.join(rd.OUT, f"{name}.pt"), map_location="cpu", weights_only=False)  # fmt: skip
        params = dict(load_params(d["params"]), **d.get("params_override", {}))
        out = study.run_one(study.CONFIGS[args.config], params, rd.for_runner(d), 0, args.seed, dev, tiles_per_batch=args.tiles_per_batch)  # fmt: skip
        out["dataset"] = name
        out["tiles_per_batch"] = args.tiles_per_batch
        torch.save(out, path + ".tmp")
        os.replace(path + ".tmp", path)
        print(f"{name}: {out['seconds']:.0f} s, peak {out['peak_memory_gb']:.1f} GB, mean count {len(out['locs']) / out['num_catalogs']:.1f}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
