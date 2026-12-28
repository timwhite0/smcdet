#!/usr/bin/env python
"""Calibration and accuracy of a sampler configuration over many images.

Usage:
    evaluate.py CONFIG [CONFIG ...] [--file F] [--indices A:B] [--maps N]

Reads results/study/CONFIG/*.pt (see study.py), prints a table for each
configuration, and writes results/study/CONFIG/metrics.pt and
results/figures/study_CONFIG.png (plus detection maps of the first N images).

The images are simulated from the model the sampler assumes, so given an
image the true catalog and an exact posterior draw are exchangeable: every
summary of the truth is distributed like the same summary of a draw. All
checks below are instances of that, pooled over images and over regions
("units": the 8x8 and 16x16 squares of the image grid).

  rank (PIT)   u = P(draw < truth) + U * P(draw = truth), uniform on (0, 1)
               if calibrated. Reported as the coverage of central 50% and
               90% intervals and the mean (below 0.5: draws too large).
               Only for units inside one tile, where the number of distinct
               draws is known (see multiplicity); whole-image ranks treat
               all catalogs as distinct, although they share K histories, so
               for whole images the bias is the reliable summary.
  bias         posterior mean minus truth, per unit.
  matching     precision, recall and F1 by magnitude, matching a posterior
               source to a true source within 0.5 pixels and 0.5 mag (as in
               the manuscript). If calibrated, precision = recall in
               expectation.
  profiles     number of posterior sources (mean over catalogs) relative to
               true sources, by distance to the nearest tile boundary and,
               for faint sources, by distance to the nearest bright true
               source. 1 if calibrated.
  loglik       rank of the truth's full-image log-likelihood (full runs).

Standard errors resample whole images (units of one image are dependent).

Oracle runs (study.py) sample each tile given the truth elsewhere, so their
rows are not joint catalogs: only units inside one tile get ranks, and
whole-image ranks are skipped. Means of sums (bias, profiles, matching) are
still valid, since they are sums of per-tile expectations.
"""

import argparse
import glob
import math
import os
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

# Magnitude bins, as in the manuscript: everything brighter than 18 in one
# bin, then unit bins to 24 for the source counts and half-magnitude bins for
# the matching metrics. MAG_LOWER is brighter than any modelled source.
MAG_LOWER = 13.0
MAG_EDGES = [MAG_LOWER] + [18.0 + k for k in range(7)]
MATCH_EDGES = [MAG_LOWER] + [18.0 + 0.5 * k for k in range(13)]


def bin_labels(edges):
    return [f"<{edges[1]:.1f}"] + [f"[{a:.1f}, {b:.1f})" for a, b in zip(edges[1:-1], edges[2:])]  # fmt: skip


def bin_axis(ax, edges, fontsize=8):
    """Bins at 0, 1, 2, ... with interval labels; returns the positions."""
    xs = list(range(len(edges) - 1))
    ax.set_xticks(xs, bin_labels(edges), fontsize=fontsize, rotation=45, ha="right", rotation_mode="anchor")  # fmt: skip
    return xs


BOUNDARY_EDGES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
NEAR_EDGES = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 100.0]
FAINT = 2.5  # nmgy (mag 21.5): "faint" sources for the profiles
BRIGHT = 500.0  # nmgy (mag 15.75): "bright" true sources
LEVELS = [0.5, 0.9]
CONF_MAX = 8  # counts per region are clipped here in the confusion matrix
# region sizes of the confusion matrices ("conf8", "conf4"): 8x8 as reported
# for M71, 4x4 for denser fields, where an 8x8 region holds too many sources
CONF_SIZES = (8, 4)


ONE_DRAW_SEED = 2026


def one_draw(o, size, draws, seed=None):
    """The count of each unit in one posterior catalog, picked uniformly and
    independently for every unit: draws [P, U] -> [U]. With the truth this is
    one (truth, posterior draw) pair per region, the construction of Duan &
    Regier (2026), whose pairs are exchangeable under a calibrated posterior;
    picking per region keeps neighbouring regions from sharing a catalog. The
    picks have their own random stream (seed, the image's index and the region
    size), so nothing else that is scored depends on them."""
    seed = ONE_DRAW_SEED if seed is None else seed
    g = torch.Generator().manual_seed(seed * 1_000_003 + o.get("index", 0) * 101 + size)
    P, U = draws.shape
    return draws[torch.randint(P, (U,), generator=g), torch.arange(U)]


def mags(fluxes):
    return 22.5 - 2.5 * torch.log10(fluxes)


def inside(locs, shape):
    return ((locs >= 0) & (locs < torch.tensor(shape))).all(-1)


def pit(draws, truth, gen, mult=1):
    """Randomized rank of truth [U] among draws [P, U], in (0, 1).

    mult (a number or [U]): the draws of a unit are P / mult distinct draws,
    each repeated mult times (see multiplicity). With n distinct exchangeable
    draws, (#less + U * (#equal + 1)) / (n + 1) is exactly uniform; counting
    repeats as separate draws would make the rank a multiple of 1 / n and
    understate the coverage of central intervals.
    """
    less = (draws < truth).sum(0) / mult
    eq = (draws == truth).sum(0) / mult
    u = torch.rand(truth.shape, generator=gen, dtype=torch.float64)
    return (less + u * (eq + 1)) / (draws.shape[0] / mult + 1)


def multiplicity(cfg, shape, size):
    """How many times each distinct draw of a unit is repeated, [U].

    In a full checkerboard run, a tile of the last color has K * M distinct
    draws; a tile of an earlier color has K (the histories kept when later
    colors were sampled), each repeated M times. Oracle runs have no repeats.
    Units must lie inside one tile.
    """
    from smcdet.checkerboard import checkerboard_color

    H, W = shape
    nh, nw = H // size, W // size
    out = torch.ones(nh * nw)
    if cfg["oracle"]:
        return out
    tile = cfg["tile"]
    assert size <= tile and tile % size == 0
    colors = [
        checkerboard_color(i * size // tile, j * size // tile)
        for i in range(nh)
        for j in range(nw)
    ]
    last = max(
        checkerboard_color(i, j) for i in range(H // tile) for j in range(W // tile)
    )
    out[torch.tensor(colors) != last] = cfg["per_group"]
    return out


def unit_tables(o, size):
    """Count and total flux per unit: draws [P, U] and truth [U], and which
    units touch the image border."""
    H, W = o["shape"]
    P = o["num_catalogs"]
    sh, sw = (size, size) if isinstance(size, int) else size
    nh, nw = H // sh, W // sw
    U = nh * nw

    def index(locs):
        return (locs[:, 0] // sh).long() * nw + (locs[:, 1] // sw).long()

    m = inside(o["locs"], o["shape"])
    key = o["cat"][m].long() * U + index(o["locs"][m])
    count = torch.bincount(key, minlength=P * U).view(P, U).double()
    flux = torch.zeros(P * U, dtype=torch.float64)
    flux = flux.index_add_(0, key, o["fluxes"][m].double()).view(P, U)
    tm = inside(o["true_locs"], o["shape"])
    tkey = index(o["true_locs"][tm])
    tcount = torch.bincount(tkey, minlength=U).double()
    tflux = torch.zeros(U, dtype=torch.float64)
    tflux = tflux.index_add_(0, tkey, o["true_fluxes"][tm].double())
    i, j = torch.arange(U) // nw, torch.arange(U) % nw
    edge = (i == 0) | (i == nh - 1) | (j == 0) | (j == nw - 1)
    return dict(count=(count, tcount), flux=(flux, tflux), edge=edge)


def boundary_distance(locs, tile):
    d = torch.minimum(locs % tile, tile - locs % tile)
    return d.min(-1).values


def hist(x, edges):
    idx = torch.bucketize(x, torch.tensor(edges), right=True) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    return torch.bincount(idx[ok], minlength=len(edges) - 1).double()


def match(true_locs, true_mags, est_locs, est_mags, locs_tol=0.5, mags_tol=0.5):
    """Optimal one-to-one matching within the tolerances.

    Returns bool masks over the true and the estimated sources.
    """
    tm = torch.zeros(len(true_locs), dtype=torch.bool)
    em = torch.zeros(len(est_locs), dtype=torch.bool)
    if len(true_locs) == 0 or len(est_locs) == 0:
        return tm, em
    dist = (true_locs[:, None] - est_locs[None]).norm(dim=-1)
    bad = (dist > locs_tol) | ((true_mags[:, None] - est_mags[None]).abs() > mags_tol)
    rows, cols = linear_sum_assignment((dist + bad * 1e6).numpy())
    ok = ~bad[rows, cols]
    tm[torch.as_tensor(rows)[ok]] = True
    em[torch.as_tensor(cols)[ok]] = True
    return tm, em


def drop_masked(o):
    """For the real target: remove posterior and true sources that lie on
    masked pixels (near saturated stars), where the data say nothing. Sources
    outside the image are kept."""
    valid = o["valid"]
    H, W = valid.shape

    def keep(locs):
        i, j = locs[:, 0].floor().long(), locs[:, 1].floor().long()
        ins = (i >= 0) & (i < H) & (j >= 0) & (j < W)
        ok = torch.ones(len(locs), dtype=torch.bool)
        ok[ins] = valid[i[ins], j[ins]]
        return ok

    k, tk = keep(o["locs"]), keep(o["true_locs"])
    return dict(
        o,
        cat=o["cat"][k],
        locs=o["locs"][k],
        fluxes=o["fluxes"][k],
        true_locs=o["true_locs"][tk],
        true_fluxes=o["true_fluxes"][tk],
    )


def image_metrics(o, gen, num_match=50):
    """All per-image quantities, as sums that pool over images."""
    if "valid" in o:
        o = drop_masked(o)
    cfg = o["config"]
    oracle, tile = cfg["oracle"], cfg["tile"]
    P = o["num_catalogs"]
    shape = o["shape"]
    out = dict(
        seconds=o["seconds"], iters=max(x["num_iters"] for x in o["diagnostics"])
    )
    caps = [c for x in o["diagnostics"] for c in (x["cap_hit"] or [])]
    out["cap_hit"] = max(caps) if caps else 0.0

    # --- ranks and bias per unit
    sizes = [s for s in (8, 16) if s <= tile]  # units inside one tile
    for size in sizes:
        t = unit_tables(o, size)
        mult = multiplicity(cfg, shape, size)
        for q in ("count", "flux"):
            draws, truth = t[q]
            u = pit(draws, truth, gen, mult)
            for part, sel in (("all", slice(None)), ("interior", ~t["edge"])):
                k = f"{q}{size}_{part}"
                out[k + "_pit"] = u[sel]
                out[k + "_bias"] = (draws.mean(0) - truth)[sel]
    # --- confusion matrix of true vs posterior source counts per 8x8 cell
    # (rows: truth, columns: draw, both clipped at CONF_MAX; each cell adds
    # its distribution over draws, so every row sums to the number of cells)
    for size in CONF_SIZES:
        if shape[0] % size or shape[1] % size:
            continue
        draws, truth = unit_tables(o, size)["count"]
        conf = torch.zeros(CONF_MAX + 1, CONF_MAX + 1, dtype=torch.float64)
        row = truth.clamp(max=CONF_MAX).long().expand_as(draws).reshape(-1)
        col = draws.clamp(max=CONF_MAX).long().reshape(-1)
        conf.view(-1).index_add_(
            0,
            row * (CONF_MAX + 1) + col,
            torch.full((len(row),), 1.0 / P, dtype=torch.float64),
        )
        out[f"conf{size}"] = conf
        # the same from one posterior catalog per region: counts of regions
        n = CONF_MAX + 1
        key = truth.clamp(max=CONF_MAX).long() * n + one_draw(o, size, draws).clamp(max=CONF_MAX).long()  # fmt: skip
        out[f"one{size}"] = torch.bincount(key, minlength=n * n).view(n, n).double()
    if not oracle:
        t = unit_tables(o, tuple(shape))  # the whole image as one unit
        assert t["count"][1].numel() == 1
        for q in ("count", "flux"):
            draws, truth = t[q]
            out[f"{q}_image_pit"] = pit(draws, truth, gen)
            out[f"{q}_image_bias"] = draws.mean(0) - truth
            out[f"{q}_image_sd"] = draws.std(0)
    if "loglik" in o and not oracle:
        ll = o["loglik"].double()
        out["loglik_image_pit"] = pit(
            ll[:, None], torch.tensor([o["loglik_true"]]), gen
        )
        out["loglik_image_bias"] = ll.mean(0, keepdim=True) - o["loglik_true"]

    # --- counts by magnitude: posterior mean vs truth (sums over the image)
    m, tm = inside(o["locs"], shape), inside(o["true_locs"], shape)
    em, tmag = mags(o["fluxes"]), mags(o["true_fluxes"])
    out["mag_est"] = hist(em[m], MAG_EDGES) / P
    out["mag_true"] = hist(tmag[tm], MAG_EDGES)

    # --- profiles: distance to the tile boundary, all and faint sources
    for name, lim in (("all", math.inf), ("faint", FAINT)):
        e = m & (o["fluxes"] < lim)
        t_ = tm & (o["true_fluxes"] < lim)
        out[f"boundary_{name}_est"] = (
            hist(boundary_distance(o["locs"][e], tile), BOUNDARY_EDGES) / P
        )
        out[f"boundary_{name}_true"] = hist(
            boundary_distance(o["true_locs"][t_], tile), BOUNDARY_EDGES
        )
    # --- faint sources by distance to the nearest bright true source
    bright = o["true_locs"][o["true_fluxes"] > BRIGHT]
    if len(bright):
        e = m & (o["fluxes"] < FAINT)
        t_ = tm & (o["true_fluxes"] < FAINT)

        def nearest(x):
            return torch.cat(
                [torch.cdist(c, bright).min(-1).values for c in x.split(100000)]
            )

        out["near_est"] = hist(nearest(o["locs"][e]), NEAR_EDGES) / P
        out["near_true"] = hist(nearest(o["true_locs"][t_]), NEAR_EDGES)
    else:
        out["near_est"] = out["near_true"] = torch.zeros(len(NEAR_EDGES) - 1).double()

    # --- matching on a subset of catalogs
    nb = len(MATCH_EDGES) - 1
    tot = {k: torch.zeros(nb, dtype=torch.float64) for k in ("et", "em", "tt", "tm")}
    order = torch.argsort(o["cat"].long(), stable=True)
    cats, counts = torch.unique_consecutive(o["cat"][order].long(), return_counts=True)
    starts = dict(zip(cats.tolist(), (counts.cumsum(0) - counts).tolist()))
    sizes_ = dict(zip(cats.tolist(), counts.tolist()))
    pick = torch.randperm(P, generator=gen)[:num_match].tolist()
    per_cat = {k: [] for k in ("et", "em", "tm")}  # per catalog, for intervals
    for c in pick:
        rows = order[starts[c] : starts[c] + sizes_[c]] if c in starts else order[:0]
        el, emg = o["locs"][rows], em[rows]
        a, b = match(o["true_locs"], tmag, el, emg)
        ein = inside(el, shape)
        tot["et"] += hist(emg[ein], MATCH_EDGES)
        tot["em"] += hist(emg[ein & b], MATCH_EDGES)
        tot["tt"] += hist(tmag[tm], MATCH_EDGES)
        tot["tm"] += hist(tmag[tm & a], MATCH_EDGES)
        per_cat["et"].append(hist(emg[ein], MAG_EDGES))
        per_cat["em"].append(hist(emg[ein & b], MAG_EDGES))
        per_cat["tm"].append(hist(tmag[tm & a], MAG_EDGES))
    for k, v in per_cat.items():
        out["clf_" + k] = torch.stack(v)  # [catalogs, bins]
    for k, v in tot.items():
        out["match_" + k] = v / len(pick)
    return out


def block_metrics(o, gen, block=32, num_match=50, min_valid=0.5):
    """image_metrics of one image, split over its block x block pieces: a
    list of dicts (one per block, row-major) with the keys summarize needs.

    For a single real image, where images cannot be resampled: summarize on
    this list resamples blocks instead (a block bootstrap), and its pooled
    quantities (ranks, confusion matrix, counts by magnitude, matching) are
    those of the whole image. A unit (8x8 or 16x16 region) belongs to the
    block that holds it, a source to the block it lies in; "interior" units
    are those away from the image edge, as in image_metrics. With masks
    (o["valid"]), units with less than min_valid of their pixels valid are
    left out of the ranks, biases and the confusion matrix. Whole-image ranks
    are not returned. The random stream is consumed exactly as in
    image_metrics, so one block covering the image with min_valid=0
    reproduces it exactly."""
    if "valid" in o:
        o = drop_masked(o)
    cfg = o["config"]
    assert not cfg["oracle"]
    tile = cfg["tile"]
    P = o["num_catalogs"]
    shape = o["shape"]
    H, W = shape
    nbh, nbw = -(-H // block), -(-W // block)
    nb = nbh * nbw

    def bid(locs):
        return (locs[:, 0] // block).long() * nbw + (locs[:, 1] // block).long()

    def hist_b(x, b, edges):  # [nb, bins]
        n = len(edges) - 1
        idx = torch.bucketize(x, torch.tensor(edges), right=True) - 1
        ok = (idx >= 0) & (idx < n)
        return torch.bincount(b[ok] * n + idx[ok], minlength=nb * n).view(nb, n).double()  # fmt: skip

    caps = [c for x in o["diagnostics"] for c in (x["cap_hit"] or [])]
    out = [
        dict(
            seconds=o["seconds"],
            iters=max(x["num_iters"] for x in o["diagnostics"]),
            cap_hit=max(caps) if caps else 0.0,
        )
        for _ in range(nb)
    ]

    # --- ranks and bias per unit
    def units(size):
        nh, nw = H // size, W // size
        i, j = torch.arange(nh * nw) // nw, torch.arange(nh * nw) % nw
        ub = (i * size // block) * nbw + j * size // block
        use = torch.ones(nh * nw, dtype=torch.bool)
        if "valid" in o and min_valid > 0:
            v = o["valid"][: nh * size, : nw * size].double()
            use = v.reshape(nh, size, nw, size).mean((1, 3)).reshape(-1) >= min_valid
        return ub, use

    for size in [s for s in (8, 16) if s <= tile]:
        t = unit_tables(o, size)
        mult = multiplicity(cfg, shape, size)
        ub, use = units(size)
        for q in ("count", "flux"):
            draws, truth = t[q]
            u = pit(draws, truth, gen, mult)
            bias = draws.mean(0) - truth
            for part, sel in (("all", use), ("interior", use & ~t["edge"])):
                for b in range(nb):
                    m = sel & (ub == b)
                    out[b][f"{q}{size}_{part}_pit"] = u[m]
                    out[b][f"{q}{size}_{part}_bias"] = bias[m]
    # --- confusion matrix of true vs posterior counts per 8x8 cell
    for size in CONF_SIZES:
        if H % size or W % size:
            continue
        draws, truth = unit_tables(o, size)["count"]
        ub, use = units(size)
        n = CONF_MAX + 1
        row = truth.clamp(max=CONF_MAX).long().expand_as(draws)
        col = draws.clamp(max=CONF_MAX).long()
        key = (ub * n * n + row * n + col)[:, use].reshape(-1)
        conf = torch.zeros(nb * n * n, dtype=torch.float64)
        conf.index_add_(0, key, torch.full((len(key),), 1.0 / P, dtype=torch.float64))  # fmt: skip
        key = (ub * n * n + truth.clamp(max=CONF_MAX).long() * n + one_draw(o, size, draws).clamp(max=CONF_MAX).long())[use]  # fmt: skip
        one = torch.bincount(key, minlength=nb * n * n).view(nb, n, n).double()
        for b in range(nb):
            out[b][f"conf{size}"] = conf.view(nb, n, n)[b]
            out[b][f"one{size}"] = one[b]
    # whole-image ranks: only to keep the random stream as in image_metrics
    t = unit_tables(o, tuple(shape))
    for q in ("count", "flux"):
        pit(*t[q], gen)
    if "loglik" in o:
        pit(o["loglik"].double()[:, None], torch.tensor([o["loglik_true"]]), gen)

    # --- counts by magnitude
    m, tm = inside(o["locs"], shape), inside(o["true_locs"], shape)
    em, tmag = mags(o["fluxes"]), mags(o["true_fluxes"])
    eb, tb = bid(o["locs"]), bid(o["true_locs"])  # valid where inside
    res = dict(
        mag_est=hist_b(em[m], eb[m], MAG_EDGES) / P,
        mag_true=hist_b(tmag[tm], tb[tm], MAG_EDGES),
    )
    # --- profiles
    for name, lim in (("all", math.inf), ("faint", FAINT)):
        e = m & (o["fluxes"] < lim)
        t_ = tm & (o["true_fluxes"] < lim)
        res[f"boundary_{name}_est"] = hist_b(boundary_distance(o["locs"][e], tile), eb[e], BOUNDARY_EDGES) / P  # fmt: skip
        res[f"boundary_{name}_true"] = hist_b(boundary_distance(o["true_locs"][t_], tile), tb[t_], BOUNDARY_EDGES)  # fmt: skip
    bright = o["true_locs"][o["true_fluxes"] > BRIGHT]
    if len(bright):
        e = m & (o["fluxes"] < FAINT)
        t_ = tm & (o["true_fluxes"] < FAINT)

        def nearest(x):
            return torch.cat(
                [torch.cdist(c, bright).min(-1).values for c in x.split(100000)]
            )

        res["near_est"] = hist_b(nearest(o["locs"][e]), eb[e], NEAR_EDGES) / P
        res["near_true"] = hist_b(nearest(o["true_locs"][t_]), tb[t_], NEAR_EDGES)
    else:
        res["near_est"] = res["near_true"] = torch.zeros(nb, len(NEAR_EDGES) - 1).double()  # fmt: skip

    # --- matching on a subset of catalogs
    nbin = len(MATCH_EDGES) - 1
    tot = {k: torch.zeros(nb, nbin, dtype=torch.float64) for k in ("et", "em", "tt", "tm")}  # fmt: skip
    order = torch.argsort(o["cat"].long(), stable=True)
    cats, counts = torch.unique_consecutive(o["cat"][order].long(), return_counts=True)
    starts = dict(zip(cats.tolist(), (counts.cumsum(0) - counts).tolist()))
    sizes_ = dict(zip(cats.tolist(), counts.tolist()))
    pick = torch.randperm(P, generator=gen)[:num_match].tolist()
    per_cat = {k: [] for k in ("et", "em", "tm")}
    for c in pick:
        rows = order[starts[c] : starts[c] + sizes_[c]] if c in starts else order[:0]
        el, emg, elb = o["locs"][rows], em[rows], eb[rows]
        a, b_ = match(o["true_locs"], tmag, el, emg)
        ein = inside(el, shape)
        tot["et"] += hist_b(emg[ein], elb[ein], MATCH_EDGES)
        tot["em"] += hist_b(emg[ein & b_], elb[ein & b_], MATCH_EDGES)
        tot["tt"] += hist_b(tmag[tm], tb[tm], MATCH_EDGES)
        tot["tm"] += hist_b(tmag[tm & a], tb[tm & a], MATCH_EDGES)
        per_cat["et"].append(hist_b(emg[ein], elb[ein], MAG_EDGES))
        per_cat["em"].append(hist_b(emg[ein & b_], elb[ein & b_], MAG_EDGES))
        per_cat["tm"].append(hist_b(tmag[tm & a], tb[tm & a], MAG_EDGES))
    for k, v in per_cat.items():
        res["clf_" + k] = torch.stack(v, 1)  # [nb, catalogs, bins]
    for k, v in tot.items():
        res["match_" + k] = v / len(pick)
    for b in range(nb):
        for k, v in res.items():
            out[b][k] = v[b]
    return out


def ratio(num, den, gen, reps=1000):
    """Ratio of sums over images with a bootstrap (over images) standard error.

    num, den: [I, ...] tensors. Returns (estimate, se) with the trailing shape.
    """
    num, den = num.double(), den.double()
    est = num.sum(0) / den.sum(0)
    idx = torch.randint(len(num), (reps, len(num)), generator=gen)
    boot = num[idx].sum(1) / den[idx].sum(1)
    return est, boot.std(0)


def f1_se(em, et, tm, tt, reps=1000, seed=0):
    """Bootstrap (over images, or blocks) standard error of the F1 score of
    pooled precision em / et and recall tm / tt, each [I, bins]. Precision,
    recall and F1 are recomputed from the same resampled images, so their
    dependence is kept. Its own random stream: the draws of summarize, and
    with them every other entry of a summary, stay as they were."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(em), (reps, len(em)), generator=g)
    p = em.double()[idx].sum(1) / et.double()[idx].sum(1)
    r = tm.double()[idx].sum(1) / tt.double()[idx].sum(1)
    # a resample with no sources in a bin is left out of that bin's spread
    return torch.from_numpy(np.nanstd((2 * p * r / (p + r)).numpy(), axis=0))


def summarize(per_image, gen):
    """Pool per-image metrics into estimates with standard errors."""
    S = {"num_images": len(per_image)}
    for k in ("seconds", "iters", "cap_hit"):
        S[k] = torch.tensor([float(x[k]) for x in per_image])
    keys = [k for k in per_image[0] if k.endswith("_pit")]
    for k in keys:
        base = k[: -len("_pit")]
        us = [x[k] for x in per_image]
        n = torch.tensor([float(len(u)) for u in us])
        for lv in LEVELS:
            lo, hi = (1 - lv) / 2, (1 + lv) / 2
            cov = torch.tensor([float(((u >= lo) & (u <= hi)).sum()) for u in us])
            S[f"{base}_cov{int(lv * 100)}"] = ratio(cov, n, gen)
        S[f"{base}_pitmean"] = ratio(torch.tensor([float(u.sum()) for u in us]), n, gen)
        S[f"{base}_pit"] = torch.cat(us)
        b = [x[base + "_bias"] for x in per_image]
        S[f"{base}_bias"] = ratio(torch.tensor([float(v.sum()) for v in b]), n, gen)
    for k in ("count_image_sd", "flux_image_sd"):
        if k in per_image[0]:
            S[k] = torch.cat([x[k] for x in per_image]).mean().item()

    def stack(k):
        return torch.stack([x[k] for x in per_image])

    S["mag"] = ratio(stack("mag_est"), stack("mag_true"), gen)
    S["mag_true"] = stack("mag_true").sum(0)
    for name in ("all", "faint"):
        S[f"boundary_{name}"] = ratio(
            stack(f"boundary_{name}_est"), stack(f"boundary_{name}_true"), gen
        )
    S["near"] = ratio(stack("near_est"), stack("near_true"), gen)
    S["precision"] = ratio(stack("match_em"), stack("match_et"), gen)
    S["recall"] = ratio(stack("match_tm"), stack("match_tt"), gen)
    p, r = S["precision"][0], S["recall"][0]
    S["f1"] = 2 * p * r / (p + r)
    S["f1_se"] = f1_se(*(stack("match_" + k) for k in ("em", "et", "tm", "tt")))
    for size in CONF_SIZES:
        # metrics cached before a size was added do not have it
        if all(f"conf{size}" in m for m in per_image):
            S[f"conf{size}"] = stack(f"conf{size}").sum(0)
        if all(f"one{size}" in m for m in per_image):
            S[f"one{size}"] = stack(f"one{size}").sum(0)
    S["match_sums"] = {k: stack("match_" + k).sum(0) for k in ("et", "em", "tt", "tm")}
    # draws of the totals over images: catalogs are independent across images,
    # so adding the k-th picked catalog of every image gives one joint draw
    n = min(len(x["clf_et"]) for x in per_image)
    S["clf"] = {
        k: sum(x["clf_" + k][:n] for x in per_image) for k in ("et", "em", "tm")
    }
    S["precision_all"] = ratio(stack("match_em").sum(1), stack("match_et").sum(1), gen)
    S["recall_all"] = ratio(stack("match_tm").sum(1), stack("match_tt").sum(1), gen)
    return S


def load_runs(config, file=None, indices=None):
    # synthetic images by default; --file target_<params>.pt (or with a crop,
    # target_H0_W0_H_W_<params>.pt) selects a run on the real target
    pattern = "target*.pt" if file and file.startswith("target") else "synthetic_*.pt"
    paths = glob.glob(cluster.results("study", config, pattern))

    def idx(p):
        return int(os.path.splitext(p)[0].rsplit("_", 1)[1])

    if file is not None:
        stem = os.path.splitext(file)[0]
        paths = [p for p in paths if os.path.basename(p).rsplit("_", 1)[0] == stem]
    if indices is not None:
        a, b = (int(x) for x in indices.split(":"))
        paths = [p for p in paths if a <= idx(p) < b]
    return [
        torch.load(p)
        for p in sorted(
            paths, key=lambda p: (os.path.basename(p).rsplit("_", 1)[0], idx(p))
        )
    ]


def fmt(est_se, digits=3):
    e, s = est_se
    return f"{e.item():.{digits}f} ({s.item():.{digits}f})"


def report(config, S):
    print(
        f"\n=== {config}: {S['num_images']} images, "
        f"{S['seconds'].mean():.0f} s per image, max iters {int(S['iters'].max())}, "
        f"max cap-hit rate {S['cap_hit'].max():.4f}"
    )
    print("  calibration (nominal 0.50 / 0.90 / 0.5 / 0); standard errors in brackets")
    print(
        f"  {'quantity':<22}{'cover 50%':>16}{'cover 90%':>16}{'mean rank':>16}{'bias':>20}"
    )
    for k in sorted(k[: -len("_pitmean")] for k in S if k.endswith("_pitmean")):
        d = 1 if k.startswith(("flux", "loglik")) else 3
        print(
            f"  {k:<22}{fmt(S[k + '_cov50']):>16}{fmt(S[k + '_cov90']):>16}"
            f"{fmt(S[k + '_pitmean']):>16}{fmt(S[k + '_bias'], d):>20}"
        )
    if "count_image_sd" in S:
        print(
            f"  mean posterior sd: image count {S['count_image_sd']:.1f}, image flux {S['flux_image_sd']:.0f}"
        )

    def row(label, es):
        e, s = es
        print(
            f"  {label:<26}"
            + " ".join(f"{a:5.2f}({b:4.2f})" for a, b in zip(e.tolist(), s.tolist()))
        )

    print(
        "  by magnitude bin "
        + " ".join(bin_labels(MAG_EDGES))
        + f"   (true sources: {[int(v) for v in S['mag_true'].tolist()]})"
    )
    row("posterior / true count", S["mag"])
    print("  by magnitude bin " + " ".join(bin_labels(MATCH_EDGES)))
    row("precision", S["precision"])
    row("recall", S["recall"])
    print(
        f"  overall precision {fmt(S['precision_all'])}, recall {fmt(S['recall_all'])}"
    )
    print(
        "  posterior / true sources by distance to tile boundary, bins "
        + str(BOUNDARY_EDGES)
    )
    row("all sources", S["boundary_all"])
    row(f"faint (< {FAINT} nmgy)", S["boundary_faint"])
    print(
        f"  faint posterior / true by distance to nearest bright (> {BRIGHT:g} nmgy) true source, bins {NEAR_EDGES}"
    )
    row("faint sources", S["near"])


def figure(config, S, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, accent = "#33373d", "#2f6fb0"
    keys = [
        k[: -len("_pitmean")]
        for k in S
        if k.endswith("_pitmean") and "interior" not in k
    ]
    n = len(keys)
    fig, axes = plt.subplots(2, max(n, 4), figsize=(3.1 * max(n, 4), 6.2))
    for ax in axes.ravel():
        ax.tick_params(colors=ink, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax, k in zip(axes[0], keys):
        u = S[k + "_pit"]
        ax.hist(u.numpy(), bins=10, range=(0, 1), color=accent, edgecolor="white")
        ax.axhline(len(u) / 10, color=ink, lw=1, ls="--")
        ax.set_title(
            f"{k.replace('_all', '')}: rank of truth (n={len(u)})",
            fontsize=9,
            color=ink,
        )
        ax.set_xlabel("rank (flat if calibrated)", fontsize=8)
    for ax in axes[0][n:]:
        ax.axis("off")
    mid = list(range(len(MAG_EDGES) - 1))
    ax = axes[1][0]
    mmid = bin_axis(ax, MATCH_EDGES, 6)
    for name, c in (("precision", accent), ("recall", "#c8642a")):
        e, s = S[name]
        ax.errorbar(
            mmid,
            e.numpy(),
            yerr=2 * s.numpy(),
            color=c,
            marker="o",
            ms=4,
            lw=1.5,
            label=name,
        )
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("matching by magnitude", fontsize=9, color=ink)
    ax.set_xlabel("magnitude", fontsize=8)
    panels = [
        (axes[1][1], "mag", mid, "posterior / true count by magnitude", "magnitude"),
        (
            axes[1][2],
            "boundary_all",
            None,
            "posterior / true by distance to tile boundary",
            "distance (px)",
        ),
        (
            axes[1][3],
            "near",
            None,
            "faint posterior / true by distance to bright star",
            "distance (px)",
        ),
    ]
    for ax, k, x, title, xl in panels:
        e, s = S[k]
        edges = BOUNDARY_EDGES if k.startswith("boundary") else NEAR_EDGES
        xs = x or list(range(len(e)))
        ok = torch.isfinite(e)
        ax.errorbar(
            [v for v, o_ in zip(xs, ok) if o_],
            e[ok].numpy(),
            yerr=2 * s[ok].numpy(),
            color=accent,
            marker="o",
            ms=4,
            lw=1.5,
        )
        if k == "boundary_all":
            e2, s2 = S["boundary_faint"]
            ok2 = torch.isfinite(e2)
            ax.errorbar(
                [v for v, o_ in zip(xs, ok2) if o_],
                e2[ok2].numpy(),
                yerr=2 * s2[ok2].numpy(),
                color="#c8642a",
                marker="s",
                ms=4,
                lw=1.5,
                label="faint",
            )
            ax.plot([], [], color=accent, marker="o", ms=4, label="all")
            ax.legend(fontsize=8, frameon=False)
        if x is None:
            ax.set_xticks(xs)
            ax.set_xticklabels(
                [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])], fontsize=7
            )
        if k == "mag":
            bin_axis(ax, MAG_EDGES, 7)
        ax.axhline(1, color=ink, lw=1, ls="--")
        ax.set_title(title, fontsize=9, color=ink)
        ax.set_xlabel(xl, fontsize=8)
    for ax in axes[1][4:]:
        ax.axis("off")
    fig.suptitle(
        f"{config}: {S['num_images']} images (error bars: 2 standard errors over images)",
        fontsize=11,
        color=ink,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


INK, ACCENT, WARM, THIRD = "#33373d", "#2f6fb0", "#c8642a", "#4b9b6e"


def _style(ax):
    ax.tick_params(colors=INK, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


MIRROR_MIN = 5.0  # both cells of a mirror pair need this much to be shaded


def mirror_difference(c):
    """For each pair of mirror (transpose) cells of a confusion matrix, the
    absolute difference of its two entries as a proportion of the smaller,
    the same value in both cells (the shading of Regier 2025, figures 7 and
    11: "the difference between each transpose pair's entries as a proportion
    of the smaller of the two entries in the pair"); nan on the diagonal and
    where either cell is below MIRROR_MIN. Zero everywhere means the
    posterior counts and the true counts are exchangeable, as they are under
    a calibrated posterior."""
    small = torch.minimum(c, c.T)
    d = (c - c.T).abs() / small.clamp(min=1e-12)
    d[small < MIRROR_MIN] = float("nan")
    d.fill_diagonal_(float("nan"))
    return d


MIRROR_P_MIN = 1e-3  # the shading by mirror_p is darkest at this p-value and below


def mirror_p(c):
    """Two-sided p-value of the exact conditional test that the two cells of
    each mirror (transpose) pair of a matrix of counts are Poisson counts with
    equal means (Duan & Regier 2026, figure 7): given the pair's total n, a
    cell is Binomial(n, 1/2). One where both cells are empty."""
    from scipy import stats

    c = c.round()
    lo = stats.binom.cdf(torch.minimum(c, c.T).numpy(), (c + c.T).numpy(), 0.5)
    return torch.from_numpy(lo).mul(2).clamp(max=1.0)


def counts_panel(fig, ax, S, title=True, size=8):
    """True against posterior source count per size x size region, from one
    posterior catalog per region (one_draw): an entry is a number of regions.
    A calibrated posterior gives a symmetric matrix. The two cells of each
    mirror pair are shaded alike by mirror_p, the p-value of the exact test
    that they are equal: darker for smaller p, linearly in log p from p = 1
    (palest) to MIRROR_P_MIN and below (darkest). The diagonal and pairs with
    both cells empty are white. No colour bar: the caption gives the scale.

    A summary without the one-catalog matrix (cached before it was added) is
    drawn as before: the matrix averaged over the posterior catalogs, shaded
    by mirror_difference, with a colour bar."""
    import math

    from matplotlib.colors import LinearSegmentedColormap

    one = f"one{size}" in S
    c = S[f"one{size}"] if one else S[f"conf{size}"]
    cmap = LinearSegmentedColormap.from_list("mirror", ["#eef3f9", ACCENT])
    cmap.set_bad("#ffffff")
    if one:
        shade = mirror_p(c).clamp(min=MIRROR_P_MIN).log10() / math.log10(MIRROR_P_MIN)
        shade[(c + c.T) == 0] = float("nan")
        shade.fill_diagonal_(float("nan"))
    else:
        shade = mirror_difference(c)
    im = ax.imshow(shade.numpy(), cmap=cmap, vmin=0, vmax=1, origin="lower")
    n = c.shape[0]
    for i in range(n):
        for j in range(n):
            v = c[i, j].item()
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if shade[i, j].item() > 0.6 else INK)  # fmt: skip
    ticks = [str(k) for k in range(n - 1)] + [f"{n - 1}+"]
    ax.set_xticks(range(n), ticks, fontsize=8)
    ax.set_yticks(range(n), ticks, fontsize=8)
    ax.set_xlabel("posterior source count", fontsize=9)
    ax.set_ylabel("true source count", fontsize=9)
    if title:
        ax.set_title(f"source counts per {size}x{size} region\n(symmetric if calibrated)", fontsize=9, color=INK)  # fmt: skip
    if not one:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, extend="max")
        cb.set_label("difference within mirror pair, relative to the smaller", fontsize=8)  # fmt: skip
        cb.ax.tick_params(labelsize=8)


def coverage_panel(ax, S, size=16, title=True):
    """Empirical against nominal coverage of central credible intervals for
    the total flux and the source count of size x size regions."""
    levels = torch.linspace(0.05, 0.95, 19)
    for key, col, lab in ((f"flux{size}_all", ACCENT, f"total flux per {size}x{size} region"), (f"count{size}_all", WARM, f"source count per {size}x{size} region")):  # fmt: skip
        if key + "_pit" not in S:
            continue
        u = S[key + "_pit"]
        cov = [(((u >= (1 - lv) / 2) & (u <= (1 + lv) / 2)).double().mean().item()) for lv in levels.tolist()]  # fmt: skip
        ax.plot(levels.numpy(), cov, color=col, marker="o", ms=3.5, lw=1.5, label=lab)
    ax.plot([0, 1], [0, 1], color=INK, lw=1, ls="--")
    ax.set_xlabel("nominal coverage of central credible interval", fontsize=9)
    ax.set_ylabel("empirical coverage", fontsize=9)
    if title:
        ax.set_title("interval coverage", fontsize=9, color=INK)
    ax.legend(fontsize=8, frameon=False)


def matching_panel(ax, S, title=True):
    """Precision, recall and F1 by magnitude bin (2 standard errors)."""
    mid = bin_axis(ax, MATCH_EDGES, 6)
    for name, col, mk in (("precision", ACCENT, "o"), ("recall", WARM, "s")):
        e, se = S[name]
        ax.errorbar(mid, e.numpy(), yerr=2 * se.numpy(), color=col, marker=mk, ms=4, lw=1.5, label=name)  # fmt: skip
    ax.plot(mid, S["f1"].numpy(), color=THIRD, marker="^", ms=4, lw=1.5, label="F1")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("magnitude", fontsize=9)
    if title:
        ax.set_title("matching (0.5 px, 0.5 mag) by magnitude", fontsize=9, color=INK)
    ax.legend(fontsize=8, frameon=False)


def paper_figure(config, S, path):
    """The manuscript's summaries in one row: count confusion matrix, interval
    coverage, matching metrics and counts by magnitude."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, accent = INK, ACCENT
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    for ax in axes[1:]:
        _style(ax)
    counts_panel(fig, axes[0], S)
    coverage_panel(axes[1], S)
    matching_panel(axes[2], S)

    ax = axes[3]
    m = S["match_sums"]
    width = 0.2
    xs = torch.arange(len(MATCH_EDGES) - 1).double()
    for k, (key, col, lab) in enumerate((("tt", ink, "true sources"), ("et", accent, "posterior sources"), ("tm", "#9aa0a8", "true, matched"), ("em", "#8db3d9", "posterior, matched"))):  # fmt: skip
        ax.bar((xs + (k - 1.5) * width).numpy(), m[key].numpy(), width * 0.92, color=col, label=lab)  # fmt: skip
    bin_axis(ax, MATCH_EDGES, 6)
    ax.set_xlabel("magnitude", fontsize=9)
    ax.set_title("sources by magnitude (mean over posterior catalogs)", fontsize=9, color=ink)  # fmt: skip
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{config}: {S['num_images']} images", fontsize=11, color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def manuscript_figures(S, prefix, size=8, count_size=None):
    """The manuscript's figures, one file each and without titles (the
    captions carry them): PREFIX_counts.png (true against posterior source
    count per 8x8 region), PREFIX_coverage.png (interval coverage of the count
    and total flux of size x size regions), PREFIX_matching.png (precision,
    recall, F1 by half-magnitude bin, three panels) and PREFIX_magbins.png (all and matched sources by
    magnitude with posterior intervals)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if count_size is None:  # the cluster's choice (field.COUNT_REGION), else 8x8
        count_size = getattr(cluster.field(), "COUNT_REGION", 8)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    counts_panel(fig, ax, S, title=False, size=count_size)
    fig.tight_layout()
    fig.savefig(prefix + "_counts.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    _style(ax)
    coverage_panel(ax, S, size, title=False)
    fig.tight_layout()
    fig.savefig(prefix + "_coverage.png", dpi=200)
    plt.close(fig)
    # precision, recall and F1 in three panels, half-magnitude bins
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    p, r = S["precision"], S["recall"]
    for ax, (name, e, se) in zip(axes, (("Precision", *p), ("Recall", *r), ("F1 score", S["f1"], S.get("f1_se")))):  # fmt: skip
        _style(ax)
        xs = bin_axis(ax, MATCH_EDGES, 8)
        ok = torch.isfinite(e)
        x = [v for v, o_ in zip(xs, ok) if o_]
        if se is None:
            ax.plot(x, e[ok].numpy(), color=ACCENT, marker="o", ms=4, lw=1.8)
        else:
            ax.errorbar(x, e[ok].numpy(), yerr=2 * se[ok].numpy(), color=ACCENT, marker="o", ms=4, lw=1.8, capsize=2)  # fmt: skip
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(name, fontsize=11)
        ax.set_xlabel("r-band magnitude (dimmer to the right)", fontsize=9)
    fig.tight_layout()
    fig.savefig(prefix + "_matching.png", dpi=200)
    plt.close(fig)
    clf_figure(None, S, prefix + "_magbins.png")


def clf_figure(config, S, path):
    """Sources by magnitude bin as in the manuscript: all sources (left) and
    matched sources (right), truth against the posterior median with a 90%
    credible interval over posterior catalogs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, accent = "#33373d", "#2f6fb0"
    xs = torch.arange(len(MAG_EDGES) - 1).double()
    q = torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    panels = (
        ("number of sources", S["mag_true"], S["clf"]["et"], "true catalog"),
        ("number of matched sources", None, S["clf"]["em"], "true sources matched (median)"),
    )  # fmt: skip
    for ax, (ylabel, truth, draws, tlabel) in zip(axes, panels):
        if truth is None:
            truth = S["clf"]["tm"].quantile(0.5, dim=0)
        lo, med, hi = draws.quantile(q, dim=0)
        ax.plot(xs.numpy(), truth.numpy(), color=ink, marker="v", ms=6, lw=1.5, label=tlabel)  # fmt: skip
        ax.errorbar(xs.numpy(), med.numpy(), yerr=torch.stack([med - lo, hi - med]).numpy(), color=accent, marker="o", ms=5, lw=1.5, capsize=3, label="posterior: median and 90% interval")  # fmt: skip
        bin_axis(ax, MAG_EDGES, 8)
        ax.set_xlabel("r-band magnitude (dimmer to the right)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.tick_params(colors=ink, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    if config is not None:
        fig.suptitle(f"{config}: {S['num_images']} images, {len(S['clf']['et'])} posterior catalogs", fontsize=11, color=ink)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=130 if config is not None else 200)
    plt.close(fig)


def detection_map(o, path, num_catalogs=300, title=True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = o["shape"]
    tile = o["config"]["tile"]
    # a random subset of catalogs (consecutive catalogs share a history)
    pick = torch.zeros(o["num_catalogs"], dtype=torch.bool)
    gen = torch.Generator().manual_seed(0)
    pick[torch.randperm(o["num_catalogs"], generator=gen)[:num_catalogs]] = True
    keep = pick[o["cat"].long()]
    fig, ax = plt.subplots(figsize=(9, 9))
    size = lambda f: 4 + 14 * (torch.log10(f) + 0.6).clamp(min=0)  # noqa: E731
    ax.scatter(
        o["locs"][keep, 1],
        o["locs"][keep, 0],
        s=size(o["fluxes"][keep]) * 0.4,
        color="#2f6fb0",
        alpha=0.03,
        linewidths=0,
    )
    ax.scatter(
        o["true_locs"][:, 1],
        o["true_locs"][:, 0],
        s=size(o["true_fluxes"]) * 4,
        facecolors="none",
        edgecolors="#c8642a",
        linewidths=1.0,
    )
    if "valid" in o:  # pixels excluded from the likelihood (near saturated stars)
        ax.imshow(
            (~o["valid"]).float().numpy(),
            cmap="Greys",
            alpha=0.25,
            vmin=0,
            vmax=1,
            extent=(0, W, H, 0),
            interpolation="nearest",
            zorder=0,
        )
    for v in range(0, H + 1, tile):
        ax.axhline(v, color="#9aa0a8", lw=0.5)
    for v in range(0, W + 1, tile):
        ax.axvline(v, color="#9aa0a8", lw=0.5)
    ax.set_xlim(-4, W + 4)
    ax.set_ylim(H + 4, -4)
    ax.set_aspect("equal")
    kind = (
        "oracle (each tile given the truth elsewhere)"
        if o["config"]["oracle"]
        else "checkerboard"
    )
    if title:
        ax.set_title(
            f"{kind}, {tile}-px tiles, image {o['index']}: true sources (orange rings) and\nsources of {num_catalogs} posterior catalogs (blue); marker size grows with flux",
            fontsize=10,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def compare(configs, labels, path, title):
    """Dot plot of the headline metrics of several configurations (from their
    metrics.pt), one row per configuration."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, accent = "#33373d", "#2f6fb0"
    S = [
        torch.load(cluster.results("study", *c.split(":")))
        for c in [c if ":" in c else c + ":metrics.pt" for c in configs]
    ]
    full = all("loglik_image_bias" in s for s in S)

    def pooled(s, key, bins):
        e, se = s[key]
        return e[bins].mean().item(), (se[bins] ** 2).sum().sqrt().item() / len(bins)

    def get(s, k):
        return s[k][0].item(), s[k][1].item()

    panels = [
        ("sources per 8x8 cell:\nposterior mean - truth", lambda s: get(s, "count8_all_bias"), 0.0),
        ("posterior / true sources\nwithin 2 px of a tile boundary", lambda s: pooled(s, "boundary_all", [0, 1, 2]), 1.0),
        ("precision - recall\n(0 if calibrated)", lambda s: (s["precision_all"][0].item() - s["recall_all"][0].item(), (s["precision_all"][1] ** 2 + s["recall_all"][1] ** 2).sqrt().item()), 0.0),
    ]  # fmt: skip
    if full:
        panels += [
            ("sources per image:\nposterior mean - truth", lambda s: get(s, "count_image_bias"), 0.0),
            ("log-likelihood:\nposterior mean - truth", lambda s: get(s, "loglik_image_bias"), 0.0),
        ]  # fmt: skip
    panels.append(
        ("seconds per image", lambda s: (s["seconds"].mean().item(), 0.0), None)
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 0.5 * len(S) + 1.8), sharey=True)  # fmt: skip
    ys = list(range(len(S)))[::-1]
    for ax, (name, fn, ref) in zip(axes, panels):
        vals = [fn(s) for s in S]
        ax.errorbar([v[0] for v in vals], ys, xerr=[2 * v[1] for v in vals], fmt="o", color=accent, ms=5, lw=1.5)  # fmt: skip
        if ref is not None:
            ax.axvline(ref, color=ink, lw=1, ls="--")
        ax.set_title(name, fontsize=9, color=ink)
        ax.tick_params(colors=ink, labelsize=8)
        ax.set_ylim(-0.6, len(S) - 0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"{lab} (n={s['num_images']})" for lab, s in zip(labels, S)], fontsize=9)  # fmt: skip
    fig.suptitle(title + " (bars: 2 standard errors over images; dashed: calibrated value)", fontsize=10, color=ink)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--compare", help="name of a comparison figure of the configs")
    ap.add_argument("--labels", nargs="*", help="row labels for --compare")
    ap.add_argument("--title", default="")
    ap.add_argument("--file")
    ap.add_argument("--indices")
    ap.add_argument("--maps", type=int, default=0)
    ap.add_argument("--name", default="", help="suffix for output files")
    args = ap.parse_args()
    figs = cluster.results("figures")
    os.makedirs(figs, exist_ok=True)
    for config in args.configs:
        if ":" in config:  # CONFIG:METRICS_FILE, for --compare only
            continue
        runs = load_runs(config, args.file, args.indices)
        if not runs:
            print(f"{config}: no results")
            continue
        gen = torch.Generator().manual_seed(0)
        S = summarize([image_metrics(o, gen) for o in runs], gen)
        report(config, S)
        mname = f"metrics_{args.name}.pt" if args.name else "metrics.pt"
        torch.save(S, cluster.results("study", config, mname))
        name = config + (f"_{args.name}" if args.name else "")
        figure(config, S, os.path.join(figs, f"study_{name}.png"))
        paper_figure(config, S, os.path.join(figs, f"paper_{name}.png"))
        clf_figure(config, S, os.path.join(figs, f"clf_{name}.png"))
        manuscript_figures(S, os.path.join(figs, f"ms_{name}"))
        for o in runs[: args.maps]:
            detection_map(o, os.path.join(figs, f"map_{name}_{o['index']}.png"))
    if args.compare:
        compare(
            args.configs,
            args.labels or args.configs,
            os.path.join(figs, f"compare_{args.compare}.png"),
            args.title,
        )


if __name__ == "__main__":
    main()
