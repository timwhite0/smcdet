#!/usr/bin/env python
"""Final evaluation of the chosen configuration (study.CONFIGS[CONFIG]):
32 held-out synthetic images and the two real development regions.

    final_eval.py generate                 the images <study.SYNTHETIC>_<k> (seeds 8000 + k),
                                           from the 40-slot prior out to 12 pixels
    final_eval.py build-dev                the development windows' datasets
                                           new_real_<window>
    final_eval.py launch --gpus A B C D [--dev-gpus E F]
                                           run_sampler.py on the images, image k on
                                           GPU k mod 4 so they finish in order, and
                                           on the development regions

Scoring: `padding_study.py watch --study final` (figures and status.md, redone
as the runs finish) and `real_eval.py` for the development regions.
"""

import argparse
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from messier_shared import cluster  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared.common import load_params  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
SHARED = os.path.dirname(os.path.abspath(__file__))
from messier_shared import study  # noqa: E402
from messier_shared.study import OFFICIAL as CONFIG  # noqa: E402
from messier_shared.study import PARAMS, SYNTHETIC  # noqa: E402

NUM, SEED0, SHAPE = 32, 8000, (64, 64)  # final_syn_<k>: seeds 3000 + k
# the images are drawn from the slot prior of the official configuration
# (10 / 64 slots per square pixel for M71), reaching 12 pixels beyond the image
SLOT_DENSITY = study.CONFIGS[CONFIG].get("slot_density", study.SLOT_DENSITY)
LATENT_PAD = 12
DEV = tuple(cluster.named("DEV_PREFIX") + w for w in ("dense", "sparse"))


def frame_rows():
    """The frame row each image's first row stands for, when the PSF depends
    on it: the images are spread evenly over the target's rows (a list of
    None otherwise)."""
    if rd.pixel_model().get("psf_row") is None:
        return [None] * NUM
    r0, r1, _, _ = cluster.target()
    return [int(round(r0 + k * (r1 - r0 - SHAPE[0]) / (NUM - 1))) for k in range(NUM)]


def generate():
    params = load_params(PARAMS)
    count_prior = study.CONFIGS[CONFIG].get("count_prior", "binomial")
    H, W = SHAPE
    inside = []
    rows = frame_rows()
    for k in range(NUM):
        name = f"{SYNTHETIC}_{k}"
        if os.path.exists(os.path.join(rd.OUT, f"{name}.pt")):
            raise SystemExit(f"{name} exists; not overwriting")
        d = rd.build_synthetic(name, SEED0 + k, shape=SHAPE, params_name=PARAMS, slot_density=SLOT_DENSITY, latent_pad=LATENT_PAD, count_prior=count_prior, frame_row=rows[k])  # fmt: skip
        t = torch.as_tensor(d["truths"]["law"]["locs"])
        inside.append(int(((t >= 0) & (t < torch.tensor([H, W]))).all(1).sum()))
    n = torch.tensor(inside, dtype=torch.float64)
    expect = params["counts_rate"] * H * W
    print(f"{NUM} images; sources inside: mean {n.mean():.1f} (expected {expect:.1f}), sd {n.std():.1f}, range {int(n.min())}-{int(n.max())}")  # fmt: skip


def build_dev(prefix=None):
    """The development windows' real images, prepared for the model: datasets
    <prefix><window>. A window uses its own prior (data/params_r_<window>.pkl,
    fit_prior.py for a cluster with PRIOR_CENTRE) when there is one."""
    prefix = cluster.named("DEV_PREFIX") if prefix is None else prefix
    prior = cluster.named("PRIOR_PARAMS")
    for reg, rect in rd.REGIONS.items():
        name = f"{prefix}{reg}"
        if os.path.exists(os.path.join(rd.OUT, f"{name}.pt")):
            raise SystemExit(f"{name} exists; not overwriting")
        own = f"{prior}_{reg}"
        params_name = own if os.path.exists(os.path.join(HERE, "data", f"{own}.pkl")) else prior  # fmt: skip
        d = rd.build_new(name, rect, params_name=params_name)
        print(f"{name}: {tuple(d['image'].shape)}, prior {params_name}, valid pixels {float(d['valid'].float().mean()):.3f}")  # fmt: skip


def launch(gpus, dev_gpus):
    logs = os.path.join(HERE, "logs")
    os.makedirs(logs, exist_ok=True)
    jobs = [(g, [f"{SYNTHETIC}_{k}" for k in range(j, NUM, len(gpus))], f"{SYNTHETIC}_gpu{g}", CONFIG) for j, g in enumerate(gpus)]  # fmt: skip
    # a development region runs with its own configuration if it has one
    jobs += [(g, [name], f"final_{name}", study.region_config(name[len(cluster.named("DEV_PREFIX")):])) for g, name in zip(dev_gpus, DEV)]  # fmt: skip
    for g, names, tag, config in jobs:
        cmd = [sys.executable, os.path.join(SHARED, "run_sampler.py"), *names, "--gpu", str(g), "--config", config]  # fmt: skip
        log = open(os.path.join(logs, f"{tag}.log"), "a")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, start_new_session=True)  # fmt: skip
        print(f"pid {p.pid}: GPU {g}: {' '.join(names)} ({config})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["generate", "build-dev", "launch"])
    ap.add_argument("--gpus", type=int, nargs="+")
    ap.add_argument("--dev-gpus", type=int, nargs="*", default=[])
    args = ap.parse_args()
    if args.what == "generate":
        generate()
    elif args.what == "build-dev":
        build_dev()
    else:
        launch(args.gpus, args.dev_gpus)


if __name__ == "__main__":
    main()
