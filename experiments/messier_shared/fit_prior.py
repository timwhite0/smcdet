#!/usr/bin/env python
"""Step 1.1: fit the catalog prior on Hubble stars outside the target region.

The prior's count and flux parameters were previously fit on alternate 8x8
tiles of the target region itself (experiments/deprecated/m71_checkerboard_v1/m71.ipynb, cells 29-51).
Since we now catalog the whole target, they are refit on a disjoint region:

    fit region = Hubble footprint (convex hull of all Hubble stars, eroded by
                 FOOTPRINT_MARGIN px), clipped to the SDSS frame,
               minus the target dilated by the latent pad,
               minus squares of half-width SAT_HALF_WIDTH around saturated
                 stars (r < 14).

Model (spike-and-slab per slot; see smcdet/prior.py): stars with
14 <= r < 24 have density mu per px^2 and fluxes ~ TruncatedPareto(alpha,
lower, upper) with lower = flux at r = 24 (detection threshold) and upper =
flux at r = 14 (SDSS saturation), both fixed. Estimated: mu (stars per
unmasked px^2) and alpha (maximum likelihood, standard error from the
observed information).

Also reported: the distribution of counts per T x T tile (T = 8, 16) inside
the fit region, used to choose the number of slots per tile.

PSF, gain, noise and background are kept from experiments/m71/data/legacy/params.pkl:
they were fit on images (a 120x160 region below the target, and the SDSS
background), not on the target's Hubble catalog.

Writes data/params.pkl and data/fit_prior.json.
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

from messier_shared.common import (  # noqa: E402
    DATA,
    DETECTION_MAG,
    LATENT_PAD,
    SATURATION_MAG,
    frame_shape,
    hubble_catalog,
    load_old_params,
    mag_to_nmgy,
    target_rect,
)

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
    from scipy.stats import binom

    locs, mags, fluxes = hubble_catalog()
    shape = frame_shape()
    mask = fit_region_mask(locs, mags, shape)
    area = int(mask.sum())

    lower = float(mag_to_nmgy(DETECTION_MAG))
    upper = float(mag_to_nmgy(SATURATION_MAG))
    a, b = np.floor(locs).astype(int).T
    ok = (a >= 0) & (a < shape[0]) & (b >= 0) & (b < shape[1])
    in_region = np.zeros(len(locs), bool)
    in_region[ok] = mask[a[ok], b[ok]]
    sel = in_region & (mags < DETECTION_MAG) & (mags >= SATURATION_MAG)
    n = int(sel.sum())
    mu = n / area
    alpha, alpha_se = pareto_mle(fluxes[sel], lower, upper)

    old = load_old_params()
    print(
        f"fit region: {area} px^2, {n} stars with {SATURATION_MAG} <= r < {DETECTION_MAG}"
    )
    print(
        f"density mu = {mu:.5f} +/- {np.sqrt(n) / area:.5f} per px^2 (old {old['counts_rate']:.5f})"
    )
    print(f"flux alpha = {alpha:.4f} +/- {alpha_se:.4f} (old {old['flux_alpha']:.4f})")
    print(
        f"flux bounds = [{lower:.5f}, {upper:.2f}] nmgy (old [{old['flux_detection_threshold']:.5f}, {old['flux_upper']:.2f}])"
    )

    a1, a2, brk, ll_broken = broken_pareto_mle(fluxes[sel], lower, upper)
    lf = np.log(fluxes[sel])
    ll_single = float(
        (np.log(alpha) - np.log(lower**-alpha - upper**-alpha) - (alpha + 1) * lf).sum()
    )
    print(
        f"two-segment power law: alpha {a1:.4f} below {brk:.1f} nmgy, {a2:.4f} above; "
        f"log-likelihood {ll_broken:.1f} vs {ll_single:.1f} for the single power law"
    )
    print("P(flux > x): observed | single | two-segment")
    from smcdet.distributions import TruncatedBrokenPareto, TruncatedPareto
    import torch

    single = TruncatedPareto(alpha, lower, upper)
    broken = TruncatedBrokenPareto(a1, lower, upper, a2, brk)
    xs = torch.linspace(np.log(lower), np.log(upper), 200001, dtype=torch.float64).exp()
    cdf_s = torch.cumulative_trapezoid(single.log_prob(xs).exp(), xs)
    tail = {}
    for x in (1.0, 10.0, 100.0, 500.0, 1000.0):
        obs = float((fluxes[sel] > x).mean())
        s_ = 1 - float(cdf_s[torch.searchsorted(xs[1:], x)])
        b_ = 1 - float(broken.cdf(torch.tensor(x)))
        tail[x] = dict(observed=obs, single=s_, broken=b_)
        print(f"  {x:7.1f}: {obs:.3f} | {s_:.3f} | {b_:.3f}")
    print(
        f"mean flux: observed {fluxes[sel].mean():.1f}, single "
        f"{float(torch.trapezoid(xs * single.log_prob(xs).exp(), xs)):.1f}, two-segment "
        f"{float(torch.trapezoid(xs * broken.log_prob(xs).exp(), xs)):.1f} nmgy"
    )

    report = dict(
        broken=dict(
            flux_alpha=a1,
            flux_alpha2=a2,
            flux_break=brk,
            loglik=ll_broken,
            loglik_single=ll_single,
            tail=tail,
        ),
        fit_region_area=area,
        num_stars=n,
        mu=mu,
        mu_se=np.sqrt(n) / area,
        flux_alpha=alpha,
        flux_alpha_se=alpha_se,
        flux_lower=lower,
        flux_upper=upper,
        footprint_margin=FOOTPRINT_MARGIN,
        saturation_half_width=SAT_HALF_WIDTH,
        tile_counts={},
    )
    stars = locs[sel]
    print(
        "\n| tile | tiles | mean | var/mean | 99.9th pct | max | slots S needed, P(Binomial > S) < 1e-4 at any S >= |"
    )
    print("|---|---|---|---|---|---|---|")
    for T in TILE_SIZES:
        c = tile_counts(stars, mask, T)
        m = mu * T * T
        # smallest S >= max count such that the binomial's tail beyond S is tiny
        # is S itself (a cap); report the observed tail instead
        report["tile_counts"][T] = dict(
            num_tiles=len(c),
            mean=float(c.mean()),
            var_over_mean=float(c.var() / c.mean()),
            q999=float(np.percentile(c, 99.9)),
            max=int(c.max()),
            histogram=np.bincount(c).tolist(),
        )
        print(
            f"| {T}x{T} | {len(c)} | {c.mean():.2f} | {c.var() / c.mean():.2f} | "
            f"{np.percentile(c, 99.9):.0f} | {c.max()} | prior mean {m:.2f} |"
        )
        for S in sorted(
            {int(c.max()), int(c.max()) + 2, 2 * int(np.ceil(m)) + 4, T * T // 8}
        ):
            if S < m:
                continue
            q = m / S
            print(
                f"    S={S:3d}: q={q:.3f}, prior var/mean={1 - q:.2f}, "
                f"P(count > max observed)={binom.sf(c.max(), S, q):.1e}, "
                f"expected tiles with count > S under a Poisson: "
                f"{len(c) * (1 - __import__('scipy.stats').stats.poisson.cdf(S, m)):.3f}"
            )

    params = dict(old)
    params.update(
        flux_alpha=alpha,
        flux_lower=lower,
        flux_upper=upper,
        flux_detection_threshold=lower,
        counts_rate=mu,
    )
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "params.pkl"), "wb") as f:
        pickle.dump(params, f)
    # the same parameters with the two-segment flux law (an alternative
    # prior; params.pkl keeps the single power law)
    with open(os.path.join(DATA, "params_broken.pkl"), "wb") as f:
        pickle.dump(dict(params, flux_alpha=a1, flux_alpha2=a2, flux_break=brk), f)
    with open(os.path.join(DATA, "fit_prior.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {DATA}/params.pkl and fit_prior.json")


if __name__ == "__main__":
    main()
