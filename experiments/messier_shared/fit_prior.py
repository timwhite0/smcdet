#!/usr/bin/env python
"""The sampler's parameters for a cluster: the fitted pixel model and the
catalog prior in SDSS r.

    fit_prior.py        (from the cluster's folder, after fit_pixel_model.py)

Pixel model: data/pixel_model.pkl (fit_pixel_model.py): tabulated PSF, counts
per nanomaggy from the frame's calibration, instrument noise plus the
proportional term. The background level is set per region (pipeline sky +
the fitted offset), so the value stored here is only a default.

Prior (spike-and-slab per slot; see smcdet/prior.py): the source density per
square pixel and a two-segment power law for the fluxes, fitted by maximum
likelihood on the corrected catalog converted to r (truth.py, "law"
conversion) over

    fit region = Hubble footprint (convex hull of all Hubble stars, eroded by
                 FOOTPRINT_MARGIN px), clipped to the SDSS frame,
               minus the target dilated by the latent pad,
               minus squares of half-width SAT_HALF_WIDTH around saturated
                 stars.

Flux limits: the cluster's DETECTION_MAG to r = UPPER_MAG, above the brightest
unsaturated star.

Writes data/params_r.pkl and results/analysis/params_r.json (or the name the
cluster's field.py gives a refit, PRIOR_PARAMS).

A cluster whose density varies steeply across its field (M2) sets
PRIOR_CENTRE = (row, col) in its field.py. The prior is then fitted for one
region at a time (the target, and each development window), from stars at
the region's own distances from that centre: the region's pixels are binned
by distance (PRIOR_BINS bins holding equal numbers of its pixels), and each
star of the fit region counts with weight

    (the region's pixels in the star's bin) / (the fit region's pixels in it),

so the weighted stars have the region's distribution of distances. The fit
region then also leaves out the region itself with regions.GAP pixels around
it, and always the target and its gap. This uses the region's outline only,
never its stars or pixels. The development windows' fits go to
data/params_r_<name>.pkl.
"""

import json
import os
import pickle
import sys

import numpy as np
from matplotlib.path import Path
from scipy import ndimage, optimize
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import common  # noqa: E402
from messier_shared import pixfit as pf  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared import sdss  # noqa: E402
from messier_shared import truth  # noqa: E402
from messier_shared.common import LATENT_PAD, SATURATION_MAG, target_rect  # noqa: E402

UPPER_MAG = 13.5
FOOTPRINT_MARGIN = 5  # px; the catalog may be incomplete near its edges
SAT_HALF_WIDTH = 16  # px; generous, the fit only needs clean star counts
TILE_SIZES = (8, 16)


def fit_region_mask(locs, mags, shape):
    """Boolean [rows, cols] mask of the fit region in frame pixels."""
    rows, cols = shape
    hull = ConvexHull(locs)
    path = Path(locs[hull.vertices])
    rr, cc = np.mgrid[0:rows, 0:cols]
    centers = np.stack([rr.ravel() + 0.5, cc.ravel() + 0.5], -1)
    inside = path.contains_points(centers).reshape(rows, cols)
    # erode by FOOTPRINT_MARGIN (Chebyshev distance)
    mask = ndimage.binary_erosion(
        inside, structure=np.ones((3, 3), bool), iterations=FOOTPRINT_MARGIN
    )
    r0, r1, c0, c1 = target_rect(pad=LATENT_PAD)
    mask[max(r0, 0) : r1, max(c0, 0) : c1] = False
    for (r, c), m in zip(locs, mags):
        if m < SATURATION_MAG:
            a, b = int(np.floor(r)), int(np.floor(c))
            s = SAT_HALF_WIDTH
            mask[max(a - s, 0) : a + s + 1, max(b - s, 0) : b + s + 1] = False
    return mask


def pareto_mle(f, lower, upper):
    """MLE of alpha for f ~ TruncatedPareto(alpha, lower, upper), with SE."""
    n, slog = len(f), np.log(f).sum()

    def nll(a):
        return -(
            n * np.log(a)
            + n * a * np.log(lower)
            - (a + 1) * slog
            - n * np.log1p(-((lower / upper) ** a))
        )

    res = optimize.minimize_scalar(nll, bounds=(1e-4, 5.0), method="bounded")
    a = res.x
    h = 1e-4 * a
    info = (nll(a + h) - 2 * nll(a) + nll(a - h)) / h**2
    return a, 1 / np.sqrt(info)


def broken_pareto_mle(f, lower, upper, w=None):
    """MLE of a two-segment power law on [lower, upper], continuous at the
    break (smcdet.distributions.TruncatedBrokenPareto): slope alpha below the
    break, alpha2 above. Returns (alpha, alpha2, break, log-likelihood).
    w: optional weights of the stars (weighted likelihood).

    The slope below the break is bounded away from 0 (0.01); a value at the
    bound means the faint end is flat in log flux.
    """
    lf = np.log(f)

    def mass(a, x0, x1):
        return (x0**-a - x1**-a) / a

    def nll(p):
        a1, a2, lb = p
        br = np.exp(lb)
        c2 = (a2 - a1) * lb
        z = mass(a1, lower, br) + np.exp(c2) * mass(a2, br, upper)
        lp = np.where(lf < lb, -(a1 + 1) * lf, c2 - (a2 + 1) * lf) - np.log(z)
        return -lp.sum() if w is None else -(w * lp).sum()

    best = None
    bounds = [(0.01, 3.0), (0.01, 5.0), (np.log(lower * 2), np.log(upper / 2))]
    for b0 in (5.0, 15.0, 40.0, 100.0, 300.0):
        res = optimize.minimize(
            nll, [0.1, 1.0, np.log(b0)], bounds=bounds, method="L-BFGS-B"
        )
        if best is None or res.fun < best.fun:
            best = res
    a1, a2, lb = best.x
    return float(a1), float(a2), float(np.exp(lb)), float(-best.fun)


def tile_counts(locs, mask, T):
    """Counts of stars per T x T tile, over tiles lying entirely in the mask.
    Tiles are aligned with the target's tile grid."""
    rows, cols = mask.shape
    r0, _, c0, _ = target_rect()
    counts = []
    for a in range(r0 % T, rows - T + 1, T):
        for b in range(c0 % T, cols - T + 1, T):
            if mask[a : a + T, b : b + T].all():
                m = (
                    (locs[:, 0] >= a)
                    & (locs[:, 0] < a + T)
                    & (locs[:, 1] >= b)
                    & (locs[:, 1] < b + T)
                )
                counts.append(int(m.sum()))
    return np.array(counts)


PRIOR_BINS = 12  # distance bins of a region, for a cluster with PRIOR_CENTRE


def matched_weights(rect, mask, centre, bins=PRIOR_BINS):
    """For a cluster with PRIOR_CENTRE: (fit mask for the region, function
    giving each location's weight, report). See the module's docstring."""
    from messier_shared import regions as rg

    rows, cols = mask.shape
    r0, r1, c0, c1 = rect
    m = mask & ~rg.forbidden()
    g = rg.GAP
    m[max(r0 - g, 0) : r1 + g, max(c0 - g, 0) : c1 + g] = False
    rr, cc = np.mgrid[0:rows, 0:cols]
    rad = np.hypot(rr + 0.5 - centre[0], cc + 0.5 - centre[1])
    own = rad[r0:r1, c0:c1].ravel()
    edges = np.quantile(own, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = edges[0] - 1e-9, edges[-1] + 1e-9
    t = np.histogram(own, edges)[0].astype(float)
    f = np.histogram(rad[m], edges)[0].astype(float)
    if (f < 200).any():
        raise SystemExit(f"a distance bin of {rect} has only {f.min():.0f} px of fit region")  # fmt: skip
    ratio = t / f

    def weight(locs):
        d = np.hypot(locs[:, 0] - centre[0], locs[:, 1] - centre[1])
        b = np.searchsorted(edges, d, side="right") - 1
        ok = (b >= 0) & (b < bins)
        return np.where(ok, ratio[np.clip(b, 0, bins - 1)], 0.0)

    info = dict(bin_edges=edges.tolist(), region_px=t.tolist(), fit_px=f.tolist())
    return m, weight, info


def fit_matched(rect, base_mask, shape, lower, upper, centre):
    """The prior of one region of a cluster with PRIOR_CENTRE: dict by truth
    version, as main()'s `out`, with the weighted counts' effective size."""
    mask, weight, info = matched_weights(rect, base_mask, centre)
    area = (rect[1] - rect[0]) * (rect[3] - rect[2])
    out = {}
    for v in truth.VERSIONS:
        c = truth.catalog(v)
        a, b = np.floor(c["locs"]).astype(int).T
        ok = (a >= 0) & (a < shape[0]) & (b >= 0) & (b < shape[1])
        inreg = np.zeros(len(a), bool)
        inreg[ok] = mask[a[ok], b[ok]]
        sel = inreg & (c["flux"] >= lower)
        f, w = c["flux"][sel], weight(c["locs"][sel])
        f, w = f[w > 0], w[w > 0]
        over = f > upper
        n_over = float(w[over].sum())
        f, w = f[~over], w[~over]
        a1, a2, brk, _ = broken_pareto_mle(f, lower, upper, w=w)
        out[v] = dict(n=float(w.sum()), stars_used=int(len(f)), effective_n=float(w.sum() ** 2 / (w**2).sum()), over_upper=n_over, mu=float(w.sum() / area), flux_alpha=float(a1), flux_alpha2=float(a2), flux_break=float(brk))  # fmt: skip
        print(f"  {v}: {len(f)} stars, weighted count {w.sum():.1f} (effective {out[v]['effective_n']:.0f}) for {area} px^2: density {out[v]['mu']:.5f} per px^2; power law {a1:.4f} below {brk:.2f} nmgy (r = {22.5 - 2.5 * np.log10(brk):.2f}), {a2:.4f} above")  # fmt: skip
    return out, info


def prior_name():
    """The file of the field-wide fit (params_r for a cluster's first fit)."""
    return cluster.named("PRIOR_PARAMS")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mag", type=float, help="faint limit in r in place of the cluster's DETECTION_MAG (with --tag)")  # fmt: skip
    ap.add_argument("--tag", help="write params_r_<tag> files in place of params_r")
    args = ap.parse_args()
    if (args.mag is None) != (args.tag is None):
        raise SystemExit("--mag and --tag go together")
    stem = prior_name() if args.tag is None else f"{prior_name()}_{args.tag}"
    mag = common.DETECTION_MAG if args.mag is None else args.mag
    model = rd.pixel_model()
    locs_h, mags_h, _ = common.hubble_catalog()
    shape = common.frame_shape()
    mask = fit_region_mask(locs_h, mags_h, shape)
    area = int(mask.sum())
    lower, upper = float(common.mag_to_nmgy(mag)), float(common.mag_to_nmgy(UPPER_MAG))  # fmt: skip
    rep = dict(fit_region_area=area, flux_lower=lower, flux_upper=upper)
    out = {}
    centre = getattr(cluster.field(), "PRIOR_CENTRE", None)
    extra = {}
    if centre is not None:
        from messier_shared import regions as rg

        print(f"target {rg.TEST}:")
        out, rep["matching"] = fit_matched(rg.TEST, mask, shape, lower, upper, centre)
        for name, rect in rd.REGIONS.items():
            print(f"{name} {rect}:")
            extra[name], rep[f"matching_{name}"] = fit_matched(rect, mask, shape, lower, upper, centre)  # fmt: skip
            rep[f"prior_{name}"] = extra[name]
    for v in truth.VERSIONS if centre is None else ():
        c = truth.catalog(v)
        a, b = np.floor(c["locs"]).astype(int).T
        ok = (a >= 0) & (a < shape[0]) & (b >= 0) & (b < shape[1])
        inreg = np.zeros(len(a), bool)
        inreg[ok] = mask[a[ok], b[ok]]
        f = c["flux"][inreg & (c["flux"] >= lower)]
        n_over = int((f > upper).sum())
        f = f[f <= upper]
        a1, a2, brk, ll = broken_pareto_mle(f, lower, upper)
        out[v] = dict(n=int(len(f)), over_upper=n_over, mu=len(f) / area, flux_alpha=float(a1), flux_alpha2=float(a2), flux_break=float(brk))  # fmt: skip
        print(f"{v}: {len(f)} stars with {lower:.4f} <= flux <= {upper:.0f} in {area} px^2 ({n_over} brighter): density {len(f) / area:.5f} per px^2; power law {a1:.4f} below {brk:.2f} nmgy (r = {22.5 - 2.5 * np.log10(brk):.2f}), {a2:.4f} above")  # fmt: skip
    rep["prior"] = out
    F = sdss.load_frame()
    os.makedirs(cluster.data(), exist_ok=True)
    for name, o in extra.items():
        with open(cluster.data(f"{stem}_{name}.pkl"), "wb") as f:
            pickle.dump(_params(o["law"], lower, upper, F, model), f)
        print(f"wrote data/{stem}_{name}.pkl")
    params = _params(out["law"], lower, upper, F, model)
    with open(cluster.data(f"{stem}.pkl"), "wb") as f:
        pickle.dump(params, f)
    os.makedirs(cluster.results("analysis"), exist_ok=True)
    with open(cluster.results("analysis", f"{stem}.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(f"wrote data/{stem}.pkl")


def _params(p, lower, upper, F, model):
    return dict(
        flux_alpha=p["flux_alpha"], flux_alpha2=p["flux_alpha2"], flux_break=p["flux_break"],
        flux_lower=lower, flux_upper=upper, flux_detection_threshold=lower, counts_rate=p["mu"],
        background=float(np.median(F["sky"]) + model["background_offset"]),
        adu_per_nmgy=model["counts_per_nmgy"], psf_table=np.asarray(model["psf_table"], dtype=np.float32),
        psf_radius=model["psf_radius"], gain=float(model["gain"]), dark_variance=float(model["dark_variance"]),
        noise_c=float(model["noise_c"]),
        # a PSF that depends on the frame row (fit_pixel_model.py)
        **(pf.row_tables(model) or {}),
    )  # fmt: skip


if __name__ == "__main__":
    main()
