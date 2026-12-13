#!/usr/bin/env python
"""Source Extractor (sep) baseline for the head-to-head figures.

Same procedure as experiments/deprecated/m71/run_sep.py, used for the
manuscript's figures: grid search over (thresh, minarea, deblend_cont,
clean_param), choosing the setting with the highest F1 score for stars brighter
than r = 22 on held-out tuning images, then one run per test image with the
chosen setting. sep.extract arguments are identical to that script.

Tuning images (disjoint from the test images):
    real:  all 8x8 tiles of experiments/m71/data/legacy/full_image.pt that do not
           overlap any selected region +/- its margin, whose pixels are below
           regions.max_pixel, and that contain no star brighter than r = 14
           (saturated in SDSS); truth from data/real_truth.pt's full catalog
    synth: 100 images simulated from the same prior and pixel model as
           data/synthetic.pt, with a different seed

Writes results/SEP/{real,synth}<i>_seed0.pt in the same format as run.py
(one "particle"), plus results/SEP/tuning.pt.
"""

import itertools
import os
import sys
import time

import numpy as np
import sep
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from common import (  # noqa: E402
    flux_kwargs,
    load_config,
    load_params,
    make_layout,
    make_pixel_model,
)
from truth import full_catalog  # noqa: E402

from smcdet.metrics import compute_precision_recall_f1, match_catalogs  # noqa: E402
from smcdet.prior import CellPrior  # noqa: E402

GRID = dict(
    thresh=torch.arange(start=1.0, end=8.5, step=0.5).tolist(),
    minarea=torch.linspace(start=1, end=7, steps=7).tolist(),
    deblend_cont=torch.logspace(start=-10, end=-2, steps=5).tolist(),
    clean_param=torch.logspace(start=-1, end=2, steps=4).tolist(),
)
TUNE_BINS = torch.arange(14.0, 22.5, 8)  # F1 for the bin (14, 22]
MAX_DET = 60


def extract(image, background, adu_per_nmgy, setting):
    res = sep.extract(
        (image - background).cpu().numpy().astype(np.float64),
        thresh=setting["thresh"],
        minarea=setting["minarea"],
        deblend_cont=setting["deblend_cont"],
        deblend_nthresh=64,
        filter_kernel=None,
        clean=True,
        var=np.sqrt(background),
        clean_param=setting["clean_param"],
    )
    locs = (
        torch.stack(
            [torch.from_numpy(res["y"].copy()), torch.from_numpy(res["x"].copy())], -1
        ).float()
        + 0.5
    )  # same pixel convention as the samplers
    fluxes = torch.from_numpy(res["flux"].copy()).float() / adu_per_nmgy
    return locs, fluxes


def pad_catalogs(cats):
    """List of (locs [k, 2], fluxes [k]) -> counts [n], locs [n, K, 2], fluxes."""
    K = max([len(f) for _, f in cats] + [1])
    counts = torch.tensor([len(f) for _, f in cats]).float()
    locs = torch.zeros(len(cats), K, 2)
    fluxes = torch.zeros(len(cats), K)
    for i, (lc, f) in enumerate(cats):
        locs[i, : len(f)] = lc
        fluxes[i, : len(f)] = f
    return counts, locs, fluxes


def tune(images, truths, background, adu_per_nmgy):
    true_counts, true_locs, true_fluxes = pad_catalogs(truths)
    best, best_f1 = None, -1.0
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        s = dict(zip(keys, values))
        cats = []
        for im in images:
            try:
                cats.append(extract(im, background, adu_per_nmgy, s))
            except Exception:  # sep can fail on pathological settings
                cats.append((torch.zeros(0, 2), torch.zeros(0)))
        counts, locs, fluxes = pad_catalogs(cats)
        tt, tm, et, em = match_catalogs(
            true_counts,
            true_locs,
            true_fluxes,
            counts.unsqueeze(-1),
            locs.unsqueeze(-3),
            fluxes.unsqueeze(-2),
            1,
            0.5,
            0.5,
            TUNE_BINS,
        )
        f1 = compute_precision_recall_f1(tt, tm, et, em)[2][0][-1].item()
        if f1 > best_f1:  # first maximum in grid order, as in run_sep.py
            best, best_f1 = s, f1
    return best, best_f1


def real_tuning_set(cfg, params, real):
    full = torch.load(cfg.paths.full_image)
    H, W = full.shape
    td, rd, m = 8, cfg.layout.region_dim, cfg.regions.margin
    thr = params["flux_detection_threshold"]
    locs, mags, fluxes = full_catalog()
    images, truths = [], []
    for h in range(H // td):
        for w in range(W // td):
            r0, c0 = h * td, w * td
            overlaps = any(
                r0 < r + rd + m
                and r - m < r0 + td
                and c0 < c + rd + m
                and c - m < c0 + td
                for r, c in real["origins"].tolist()
            )
            if overlaps:
                continue
            tile = full[r0 : r0 + td, c0 : c0 + td]
            if tile.max() > cfg.regions.max_pixel:
                continue
            near = (
                (locs[:, 0] > r0 - td)
                & (locs[:, 0] < r0 + 2 * td)
                & (locs[:, 1] > c0 - td)
                & (locs[:, 1] < c0 + 2 * td)
            )
            if (mags[near] < 14.0).any():  # saturated star in or next to the tile
                continue
            inside = (
                (locs[:, 0] > r0)
                & (locs[:, 0] < r0 + td)
                & (locs[:, 1] > c0)
                & (locs[:, 1] < c0 + td)
                & (fluxes > thr)
            )
            images.append(tile)
            truths.append(
                (
                    (locs[inside] - torch.tensor([r0, c0])).float(),
                    fluxes[inside].float(),
                )
            )
    return images, truths


def synth_tuning_set(cfg, params, n=100, seed=2099):
    torch.manual_seed(seed)
    layout = make_layout(cfg)
    pm = make_pixel_model(params)
    low, high = layout.global_slots().low_high()
    prior = CellPrior(low[None], high[None], **flux_kwargs(cfg, params))
    locs, fluxes = prior.sample(n)
    rd = cfg.layout.region_dim
    images = pm.sample_image(pm.render(locs, fluxes, torch.zeros(1, 2), rd, rd))[0]
    thr = params["flux_detection_threshold"]
    truths = []
    for i in range(n):
        m = ((locs[0, i] > 0) & (locs[0, i] < rd)).all(-1) & (fluxes[0, i] > thr)
        truths.append((locs[0, i][m], fluxes[0, i][m]))
    return list(images), truths


def save_run(cfg, image_name, locs, fluxes, seconds, setting):
    out_dir = os.path.join(cfg.paths.results, "SEP")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(
        dict(
            method="SEP",
            image=image_name,
            seed=0,
            seconds=seconds,
            particle=torch.zeros(len(fluxes), dtype=torch.long),
            locs=locs,
            fluxes=fluxes,
            num_particles=1,
            setting=setting,
        ),
        os.path.join(out_dir, f"{image_name.replace(':', '')}_seed0.pt"),
    )


def main():
    cfg = load_config()
    params = load_params(cfg)
    bg, apn = params["background"], params["adu_per_nmgy"]
    real = torch.load(os.path.join(cfg.paths.data, "real.pt"))
    syn = torch.load(os.path.join(cfg.paths.data, "synthetic.pt"))
    tuning = {}
    for kind, images, (t_images, t_truths) in (
        ("real", real["images"], real_tuning_set(cfg, params, real)),
        ("synth", syn["images"], synth_tuning_set(cfg, params)),
    ):
        setting, f1 = tune(t_images, t_truths, bg, apn)
        tuning[kind] = dict(setting=setting, f1=f1, num_tuning_images=len(t_images))
        print(f"{kind}: {len(t_images)} tuning images; best F1 {f1:.3f} at {setting}")
        for i, im in enumerate(images):
            start = time.perf_counter()
            locs, fluxes = extract(im, bg, apn, setting)
            seconds = time.perf_counter() - start
            save_run(cfg, f"{kind}:{i}", locs, fluxes, seconds, setting)
    torch.save(tuning, os.path.join(cfg.paths.results, "SEP", "tuning.pt"))


if __name__ == "__main__":
    main()
