#!/usr/bin/env python
"""Run one sampler configuration over many synthetic images.

Usage:
    study.py CONFIG --file F --indices A:B --gpu G [--seed S] [--tag T]
    study.py CONFIG --target [--crop H0 W0 H W] [--params P] --gpu G
        the real target (or a crop of it), with its saturated-star masks
        and fixed light, against the Hubble catalog; writes
        results/study/CONFIG[-T]/target[_H0_W0_H_W]_P.pt

CONFIG names an entry of CONFIGS below. One process loops over the images
A..B-1 of data/F on one GPU and writes results/study/CONFIG[-T]/<F>_<i>.pt
(existing files are skipped), each with:
  cat [n] int16, locs [n, 2], fluxes [n]: every "on" source of every posterior
      catalog (latent ring included), flattened; cat is the catalog index
  num_catalogs, true_locs, true_fluxes (on sources), seconds, the settings,
  light per-run diagnostics, and (full runs only) the full-image
  log-likelihood of a subset of catalogs and of the truth.

Configurations are either a full checkerboard run or an "oracle" run (every
tile sampled given the true sources of all other tiles; see
smcdet.checkerboard.run_oracle_tiles), which tests the within-tile sampler
without tiling error. In an oracle run the rows are not joint catalogs: only
functions of a single tile's sources are posterior draws.

Slots: every configuration uses SLOT_DENSITY slots per square pixel, so the
on-probability (0.1) and hence the prior are the same for every tile size
(up to the per-cell cap), and one set of images serves all configurations.
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared.common import load_params, make_pixel_model  # noqa: E402
from messier_shared.run import SMC_DEFAULTS  # noqa: E402
from messier_shared.simulate import flux_kwargs, make_layout  # noqa: E402

from smcdet.checkerboard import run_checkerboard, run_oracle_tiles  # noqa: E402
from smcdet.tempered_local import LocalTemperedSMC  # noqa: E402

SLOT_DENSITY = 20 / 64  # slots per square pixel (20 per 8x8 tile)

BASE = dict(groups=50, per_group=100, w=2, oracle=False, smc=dict(num_sweeps=10))


def _cfg(**kw):
    out = dict(BASE, **kw)
    out["smc"] = dict(BASE["smc"], **kw.get("smc", {}))
    return out


CONFIGS = dict(
    # full checkerboard: tile size and padding reach r (w_processed = r)
    A_t8r4=_cfg(tile=8, r=4),
    B_t16r4=_cfg(tile=16, r=4),
    C_t16r8=_cfg(tile=16, r=8),
    D_t32r8=_cfg(tile=32, r=8),
    E_t32r16=_cfg(tile=32, r=16),
    # oracle: each tile given the truth elsewhere; window core + r into others.
    # 10 groups of 100 particles per tile: the same sampler as a tile of a
    # later color (100 particles per run), with 1,000 draws for the ranks.
    O_t8=_cfg(tile=8, r=4, oracle=True, groups=10),
    O_t16=_cfg(tile=16, r=8, oracle=True, groups=10),
    O_t32=_cfg(tile=32, r=8, oracle=True, groups=10),
)

# Mixing variants (step 2): random-walk scales that depend on flux and
# temperature (smcdet.tempered rw_scale="fisher"), capped at the baseline
# scales (f) or at wider ones (fw).
FISHER = dict(rw_scale="fisher")


def __getattr__(name):
    """What the cluster's reported results use, from its field.py. OFFICIAL:
    the configuration. For M71: tile 16, image padding 4, latent padding 8, 40
    slots per tile, 25 histories x 200 particles, 10 sweeps, one history per
    group, Poisson count prior (defined below). FIRST_OFFICIAL: the one before
    it. PARAMS: the parameter file. SYNTHETIC: the synthetic images' datasets,
    <SYNTHETIC>_<k>. TARGET_DATA: the target's dataset."""
    if name in ("OFFICIAL", "FIRST_OFFICIAL", "PARAMS", "SYNTHETIC", "TARGET_DATA"):
        return getattr(cluster.field(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


FISHER_WIDE = dict(rw_scale="fisher", locs_stdev=1.0, fluxes_stdev=1.0)
CONFIGS.update(
    O_t8_f=_cfg(tile=8, r=4, oracle=True, groups=10, smc=FISHER),
    O_t8_fw=_cfg(tile=8, r=4, oracle=True, groups=10, smc=FISHER_WIDE),
    O_t16_f=_cfg(tile=16, r=8, oracle=True, groups=10, smc=FISHER),
    O_t16_fw=_cfg(tile=16, r=8, oracle=True, groups=10, smc=FISHER_WIDE),
    O_t32_f=_cfg(tile=32, r=8, oracle=True, groups=10, smc=FISHER),
    O_t32_fw=_cfg(tile=32, r=8, oracle=True, groups=10, smc=FISHER_WIDE),
    # convergence check (twice the sweeps) and the split between groups and
    # particles per group at equal cost
    O_t8_fw_s20=_cfg(
        tile=8, r=4, oracle=True, groups=10, smc=dict(FISHER_WIDE, num_sweeps=20)
    ),
    O_t8_fw_m400=_cfg(
        tile=8, r=4, oracle=True, groups=3, per_group=400, smc=FISHER_WIDE
    ),
    O_t16_fw_s20=_cfg(
        tile=16, r=8, oracle=True, groups=10, smc=dict(FISHER_WIDE, num_sweeps=20)
    ),
)

# Tiling study (step 1): the full checkerboard with the step-2 kernel, 25
# groups of 100 (half the default number of catalogs, to screen cheaply).
CONFIGS.update(
    A_fw=_cfg(tile=8, r=4, groups=25, smc=FISHER_WIDE),
    B_fw=_cfg(tile=16, r=4, groups=25, smc=FISHER_WIDE),
    C_fw=_cfg(tile=16, r=8, groups=25, smc=FISHER_WIDE),
    D_fw=_cfg(tile=32, r=8, groups=25, smc=FISHER_WIDE),
    E_fw=_cfg(tile=32, r=16, groups=25, smc=FISHER_WIDE),
    A_base=_cfg(tile=8, r=4, groups=25),  # baseline kernel, for comparison
    # window width w into unprocessed tiles (default 2), for 16-px tiles, r = 8
    C4_fw=_cfg(tile=16, r=8, w=4, groups=25, smc=FISHER_WIDE),
    C8_fw=_cfg(tile=16, r=8, w=8, groups=25, smc=FISHER_WIDE),
)


def _padding(tile, image, latent, **kw):
    """One image padding in every direction (toward sampled and unsampled
    tiles) and one latent padding beyond the pixels used, at tile boundaries
    and at the image edge alike. Tiles of a color are sampled independently,
    which needs image + latent <= tile."""
    assert image + latent <= tile
    return _cfg(tile=tile, w=image, w_processed=image, r=latent, latent_pad=latent, groups=25, smc=FISHER_WIDE, **kw)  # fmt: skip


# Padding study: P_t<tile>_i<image padding>_l<latent padding>
CONFIGS.update(
    {
        f"P_t{t}_i{i}_l{latent}": _padding(t, i, latent)
        for t, i, latent in (
            (8, 0, 4),
            (8, 0, 8),
            (8, 4, 4),
            (16, 0, 4),
            (16, 0, 8),
            (16, 0, 12),
            (16, 4, 4),
            (16, 4, 8),
            (16, 4, 12),
            (16, 8, 8),
        )
    }
)
# (8, 4, 8) is not possible: image + latent padding would exceed the tile.

# Slot study: S40_t16_i<image padding>_l<latent padding>, the padding-study
# configurations with half the slots (40 per 16x16 core, on-probability 0.22)
CONFIGS.update(
    {
        f"S40_t16_i{i}_l{latent}": _padding(16, i, latent, slot_density=10 / 64)
        for i, latent in ((0, 8), (4, 4), (4, 8), (4, 12))
    }
)

# The chosen configuration with one history taken from each group when a new
# color starts (smcdet.checkerboard._select_histories), instead of K at random.
CONFIGS["S40H_t16_i4_l8"] = _padding(16, 4, 8, slot_density=10 / 64, history_selection="per_group")  # fmt: skip
# The same with the 2,500 catalogs split differently between histories and
# particles per history (the reference is 25 x 100)
for _k, _m in ((50, 50), (100, 25)):
    CONFIGS[f"S40H_t16_i4_l8_k{_k}m{_m}"] = dict(CONFIGS["S40H_t16_i4_l8"], groups=_k, per_group=_m)  # fmt: skip
# The official configuration with more slots per 16 x 16 tile, for denser
# fields (M2): the sampler's settings are the same
for _s in (64, 80, 96, 112, 128, 144, 160, 176, 192):
    CONFIGS[f"S{_s}H_t16_i4_l8_k50m50"] = dict(CONFIGS["S40H_t16_i4_l8_k50m50"], slot_density=_s / 256)  # fmt: skip
# Tile-size comparison at M2's density (80 or 128 slots per 16 x 16, so 20
# or 32 per 8 x 8): 8-pixel tiles with image and latent padding 4, and
# 16-pixel tiles with the same paddings, to tell tile size from latent padding
for _s in (80, 128):
    for _t in (8, 16):
        CONFIGS[f"S{_s}H_t{_t}_i4_l4_k50m50"] = dict(_padding(_t, 4, 4, slot_density=_s / 256, history_selection="per_group"), groups=50, per_group=50)  # fmt: skip
CONFIGS["S208H_t16_i4_l8_k50m50"] = dict(CONFIGS["S40H_t16_i4_l8_k50m50"], slot_density=208 / 256)  # fmt: skip


def region_config(region):
    """The configuration of a development region: the official one, unless
    the cluster's definition names another for it (REGION_CONFIG; a region
    much denser than the target needs more slots)."""
    field = cluster.field()
    return getattr(field, "REGION_CONFIG", {}).get(region, field.OFFICIAL)


# The same sampler with each move scored on the pixels it changes
# (smcdet/tempered_local.py: the same kernel, less arithmetic when the PSF
# patch is smaller than the window).
for _s in (80, 128):
    CONFIGS[f"S{_s}H_t16_i4_l8_k50m50_box"] = dict(CONFIGS[f"S{_s}H_t16_i4_l8_k50m50"], local_box=True)  # fmt: skip
# Twice the cost: twice the MH sweeps per SMC iteration (25 x 100 and 50 x 50)
# or twice the catalogs (50 x 100)
for _n in ("S40H_t16_i4_l8", "S40H_t16_i4_l8_k50m50"):
    CONFIGS[_n + "_s20"] = dict(CONFIGS[_n], smc=dict(CONFIGS[_n]["smc"], num_sweeps=20))  # fmt: skip
CONFIGS["S40H_t16_i4_l8_k50m100"] = dict(CONFIGS["S40H_t16_i4_l8"], groups=50, per_group=100)  # fmt: skip
# four times the catalogs: 50 histories of 200 particles
CONFIGS["S40H_t16_i4_l8_k50m200"] = dict(CONFIGS["S40H_t16_i4_l8"], groups=50, per_group=200)  # fmt: skip
# 250 particles per history: the same total as the official split, and 2.5 times it
CONFIGS["S40H_t16_i4_l8_k10m250"] = dict(CONFIGS["S40H_t16_i4_l8"], groups=10, per_group=250)  # fmt: skip
CONFIGS["S40H_t16_i4_l8_k25m250"] = dict(CONFIGS["S40H_t16_i4_l8"], groups=25, per_group=250)  # fmt: skip
# the same splits at M2's slot density
for _k in (10, 25):
    CONFIGS[f"S128H_t16_i4_l8_k{_k}m250"] = dict(CONFIGS["S128H_t16_i4_l8_k50m50"], groups=_k, per_group=250)  # fmt: skip
# 25 histories of 200 particles: twice the official total
for _s in (40, 128):
    CONFIGS[f"S{_s}H_t16_i4_l8_k25m200"] = dict(CONFIGS[f"S{_s}H_t16_i4_l8_k50m50"], groups=25, per_group=200)  # fmt: skip
# A Poisson count prior in place of independent slots (smcdet/cells.py):
# the same slots, the number of sources in a cell Poisson
for _s in (40, 128):
    for _split in ("k50m50", "k10m250", "k25m250", "k25m200"):
        CONFIGS[f"S{_s}H_t16_i4_l8_{_split}_pois"] = dict(CONFIGS[f"S{_s}H_t16_i4_l8_{_split}"], count_prior="poisson")  # fmt: skip
# 25 histories of 100 particles under the Poisson prior: half the official total
CONFIGS["S40H_t16_i4_l8_k25m100_pois"] = dict(CONFIGS["S40H_t16_i4_l8_k25m200_pois"], per_group=100)  # fmt: skip
CONFIGS["S128H_t16_i4_l8_k25m100_pois"] = dict(CONFIGS["S128H_t16_i4_l8_k25m200_pois"], per_group=100)  # fmt: skip
# 50 x 50 with 20 sweeps and no image padding (half the cost of image padding 4)
CONFIGS["S40H_t16_i0_l8_k50m50_s20"] = dict(
    _padding(16, 0, 8, slot_density=10 / 64, history_selection="per_group"),
    groups=50,
    per_group=50,
    smc=dict(FISHER_WIDE, num_sweeps=20),
)
# the same with 10 sweeps
CONFIGS["S40H_t16_i0_l8_k50m50"] = dict(
    _padding(16, 0, 8, slot_density=10 / 64, history_selection="per_group"),
    groups=50,
    per_group=50,
)
# the official configuration with image padding 8
CONFIGS["S40H_t16_i8_l8_k50m50"] = dict(
    _padding(16, 8, 8, slot_density=10 / 64, history_selection="per_group"),
    groups=50,
    per_group=50,
)


def flatten(locs, fluxes):
    """On sources of every catalog: cat [n] int16, locs [n, 2], fluxes [n]."""
    assert locs.shape[0] < 2**15
    cat, slot = torch.nonzero(fluxes > 0, as_tuple=True)
    return cat.to(torch.int16).cpu(), locs[cat, slot].cpu(), fluxes[cat, slot].cpu()


def logliks(pm, image, locs, fluxes, true_locs, true_fluxes, num=500):
    """Full-image log-likelihood of a random subset of catalogs and the truth."""
    H, W = image.shape
    sel = torch.randperm(locs.shape[0])[:num]
    zero = torch.zeros(1, 2)
    ll = pm.loglik(
        image[None], pm.render(locs[sel][None], fluxes[sel][None], zero, H, W)
    )
    rt = pm.render(true_locs[None, None], true_fluxes[None, None], zero, H, W)
    return ll[0].cpu(), pm.loglik(image[None], rt)[0, 0].item()


def load_target(crop):
    """The real target (or a crop): image, valid mask, fixed light, PSF
    radius, and the Hubble sources that are objects of inference (detectable,
    not saturated) within 16 pixels of it, in the crop's coordinates."""
    t = torch.load(cluster.data("target.pt"))
    truth = torch.load(cluster.data("truth.pt"))
    image, valid, fixed = t["image"], t["valid"], t["fixed_light"]
    keep = truth["detectable"] & ~truth["saturated"]
    tl, tf = truth["locs"][keep].float(), truth["fluxes"][keep].float()
    if crop:
        h0, w0, h, w = crop
        sl = (slice(h0, h0 + h), slice(w0, w0 + w))
        image, valid, fixed = image[sl], valid[sl], fixed[sl]
        tl = tl - torch.tensor([h0, w0], device=tl.device).float()
    H, W = image.shape
    near = ((tl > -16) & (tl < torch.tensor([H, W], device=tl.device) + 16)).all(-1)
    return dict(
        images=image[None],
        valid=valid,
        fixed_light=fixed,
        locs=tl[near][None],
        fluxes=tf[near][None],
        psf_radius=t["psf_radius"],
    )


def run_one(cfg, params, d, index, seed, dev, tiles_per_batch=None):
    image = d["images"][index].to(dev)
    H, W = image.shape
    tile = cfg["tile"]
    # latent padding at the image edge: the layout's default unless the
    # configuration sets it (the padding study sets it equal to r)
    edge = {"pad": cfg["latent_pad"]} if "latent_pad" in cfg else {}
    density = cfg.get("slot_density", SLOT_DENSITY)  # slots per square pixel
    # the count prior of the slots: independent (binomial) unless the
    # configuration says "poisson" (smcdet/cells.py)
    edge["count_prior"] = cfg.get("count_prior", "binomial")
    layout = make_layout(params, H, W, tile, round(density * tile * tile), **edge)
    pm = make_pixel_model({**params, "psf_radius": d["psf_radius"]})
    smc = dict(SMC_DEFAULTS, **cfg["smc"])
    tl, tf = d["locs"][index].to(dev), d["fluxes"][index].to(dev)
    tl, tf = tl[tf > 0], tf[tf > 0]
    real = "valid" in d  # the real target: masks, fixed light, no log-likelihoods
    extra = {}
    if real:
        if cfg["oracle"]:
            raise ValueError("oracle runs need synthetic images")
        extra = dict(valid=d["valid"].to(dev), fixed_light=d["fixed_light"].to(dev))
    torch.manual_seed(seed * 100003 + index)
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    start = time.perf_counter()
    common = dict(
        tiles_per_batch=tiles_per_batch or cfg.get("tiles_per_batch"), **smc, **extra
    )
    if cfg["oracle"]:
        locs, fluxes, diag = run_oracle_tiles(
            image, layout, pm, flux_kwargs(params), tl, tf,
            cfg["groups"], cfg["per_group"], w=cfg["w"], w_processed=cfg["r"], **common,
        )  # fmt: skip
    else:
        locs, fluxes, diag = run_checkerboard(
            image, layout, pm, flux_kwargs(params),
            cfg["groups"], cfg["per_group"], w=cfg["w"], r=cfg["r"],
            w_processed=cfg.get("w_processed"), **common,
            # configurations from before the option existed drew at random
            history_selection=cfg.get("history_selection", "random"),
            smc_class=LocalTemperedSMC if cfg.get("local_box") else None,
        )  # fmt: skip
    torch.cuda.synchronize(dev)
    seconds = time.perf_counter() - start
    cat, fl, ff = flatten(locs, fluxes)
    out = dict(
        cat=cat,
        locs=fl,
        fluxes=ff,
        num_catalogs=locs.shape[0],
        true_locs=tl.cpu(),
        true_fluxes=tf.cpu(),
        shape=(H, W),
        seconds=seconds,
        peak_memory_gb=torch.cuda.max_memory_allocated(dev) / 1e9,
        config=cfg,
        index=index,
        seed=seed,
        diagnostics=[
            {
                k: x[k]
                for k in ("stage", "color", "seconds", "num_iters", "cap_hit", "cost", "batch_size", "tiles", "taus", "acceptance")
            }
            for x in diag
        ],
    )  # fmt: skip
    if real:
        out["valid"] = d["valid"].cpu()
    elif not cfg["oracle"]:
        out["loglik"], out["loglik_true"] = logliks(pm, image, locs, fluxes, tl, tf)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", choices=sorted(CONFIGS))
    ap.add_argument("--file")
    ap.add_argument("--indices", help="A:B (images A..B-1)")
    ap.add_argument("--target", action="store_true", help="the real target")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("H0", "W0", "H", "W"))
    ap.add_argument("--params", default="params_broken", help="for --target")
    ap.add_argument("--tiles-per-batch", type=int)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.set_default_device(f"cuda:{args.gpu}")
    dev = torch.get_default_device()
    cfg = CONFIGS[args.config]
    name = args.config + (f"-{args.tag}" if args.tag else "")
    outdir = cluster.results("study", name)
    os.makedirs(outdir, exist_ok=True)
    if args.target:
        d = load_target(args.crop)
        params = load_params(args.params)
        a, b = 0, 1
        crop = "_" + "_".join(str(v) for v in args.crop) if args.crop else ""
        stem = f"target{crop}_{args.params}"
    else:
        d = torch.load(cluster.data(args.file))
        params = load_params(d.get("params", "params"))  # the prior that made them
        a, b = (int(x) for x in args.indices.split(":"))
        stem = os.path.splitext(args.file)[0]
    for i in range(a, b):
        path = os.path.join(outdir, f"{stem}_{i}.pt")
        if os.path.exists(path):
            continue
        out = run_one(cfg, params, d, i, args.seed, dev, args.tiles_per_batch)
        torch.save(out, path + ".tmp")
        os.replace(path + ".tmp", path)
        shape = torch.tensor(out["shape"], device="cpu")
        inside = ((out["locs"] >= 0) & (out["locs"] < shape)).all(-1)
        tin = ((out["true_locs"] >= 0) & (out["true_locs"] < shape)).all(-1)
        print(
            f"{name} image {i}: {out['seconds']:.0f} s, peak {out['peak_memory_gb']:.1f} GB, "
            f"iters {max(x['num_iters'] for x in out['diagnostics'])}, "
            f"mean count {inside.sum().item() / out['num_catalogs']:.1f} (truth {int(tin.sum())})",
            flush=True,
        )


if __name__ == "__main__":
    main()
