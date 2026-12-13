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

Writes data/params_r.pkl and results/analysis/params_r.json.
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


def broken_pareto_mle(f, lower, upper):
    """MLE of a two-segment power law on [lower, upper], continuous at the
    break (smcdet.distributions.TruncatedBrokenPareto): slope alpha below the
    break, alpha2 above. Returns (alpha, alpha2, break, log-likelihood).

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
        return -lp.sum()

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


def main():
    model = rd.pixel_model()
    locs_h, mags_h, _ = common.hubble_catalog()
    shape = common.frame_shape()
    mask = fit_region_mask(locs_h, mags_h, shape)
    area = int(mask.sum())
    lower, upper = float(common.mag_to_nmgy(common.DETECTION_MAG)), float(common.mag_to_nmgy(UPPER_MAG))  # fmt: skip
    rep = dict(fit_region_area=area, flux_lower=lower, flux_upper=upper)
    out = {}
    for v in truth.VERSIONS:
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
    p = out["law"]
    F = sdss.load_frame()
    params = dict(
        flux_alpha=p["flux_alpha"], flux_alpha2=p["flux_alpha2"], flux_break=p["flux_break"],
        flux_lower=lower, flux_upper=upper, flux_detection_threshold=lower, counts_rate=p["mu"],
        background=float(np.median(F["sky"]) + model["background_offset"]),
        adu_per_nmgy=model["counts_per_nmgy"], psf_table=np.asarray(model["psf_table"], dtype=np.float32),
        psf_radius=model["psf_radius"], gain=float(model["gain"]), dark_variance=float(model["dark_variance"]),
        noise_c=float(model["noise_c"]),
    )  # fmt: skip
    os.makedirs(cluster.data(), exist_ok=True)
    with open(cluster.data("params_r.pkl"), "wb") as f:
        pickle.dump(params, f)
    os.makedirs(cluster.results("analysis"), exist_ok=True)
    with open(cluster.results("analysis", "params_r.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print("wrote data/params_r.pkl")


if __name__ == "__main__":
    main()
