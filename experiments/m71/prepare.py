#!/usr/bin/env python
"""Steps 1.2-1.3: saturated-star masks, target data and truth.

1. Render the Hubble catalog with the fitted pixel model and compute
   standardized residuals z = (x - rate) / sqrt(var) over the target. Stars
   with 14 <= r < 24 (the model's stars) use PSF_RADIUS; saturated stars
   (r < 14) are rendered with SAT_PSF_RADIUS, since their far wings are
   bright.
2. Around each saturated star, tabulate the median residual in square annuli
   at Chebyshev distance d from the star's pixel (each pixel attributed to
   its nearest saturated star). The star's mask half-width is the smallest
   d0 such that, for every annulus with d0 <= d <= D_MAX, the median z
   exceeds the baseline median (pixels farther than BASELINE_EXCLUSION from
   all saturated stars) by at most EXCESS_TOL. Pixels closer than their
   star's half-width are excluded from the likelihood.
3. Report global residual statistics (a first check of how realistic the
   model is) for PSF radius 8 and PSF_RADIUS.
4. Write data/target.pt (image, valid-pixel mask, the saturated stars and
   their rendered light, to be added as fixed light) and data/truth.pt
   (Hubble stars in the target plus the latent ring).
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared.common import (  # noqa: E402
    DATA,
    DETECTION_MAG,
    LATENT_PAD,
    SATURATION_MAG,
    TARGET_IMAGE,
    TARGET_ORIGIN,
    TARGET_SHAPE,
    hubble_catalog,
    load_params,
    make_pixel_model,
    render_catalog,
    to_target,
)

D_MAX = 24
EXCESS_TOL = 0.5  # sigma per pixel
BASELINE_EXCLUSION = 30  # px from any saturated star
PSF_RADIUS = 16  # the PSF was fit with this radius (experiments/deprecated/m71_checkerboard_v1/m71.ipynb)
SAT_PSF_RADIUS = 32
REACH = 40  # render stars within this many px of the target


def chebyshev_distance(shape, star):
    """[h, w] Chebyshev distance of each pixel from the star's pixel."""
    h, w = shape
    a, b = int(np.floor(star[0])), int(np.floor(star[1]))
    rr, cc = np.mgrid[0:h, 0:w]
    return np.maximum(np.abs(rr - a), np.abs(cc - b))


def zscore(pm, image, rate):
    var = pm.noise_additive + pm.noise_multiplicative * rate
    return ((image - rate) / var.sqrt()).numpy()


def main():
    params = load_params()
    pm = make_pixel_model({**params, "psf_radius": PSF_RADIUS})
    pm8 = make_pixel_model({**params, "psf_radius": 8})
    pm_sat = make_pixel_model({**params, "psf_radius": SAT_PSF_RADIUS})
    bg = params["background"]
    image = torch.load(TARGET_IMAGE).float()
    assert tuple(image.shape) == TARGET_SHAPE
    H, W = TARGET_SHAPE

    locs, mags, fluxes = hubble_catalog()
    tl = to_target(locs)
    near = (
        (tl[:, 0] > -REACH)
        & (tl[:, 0] < H + REACH)
        & (tl[:, 1] > -REACH)
        & (tl[:, 1] < W + REACH)
    )
    tl, mags, fluxes = tl[near], mags[near], fluxes[near]
    sat = mags < SATURATION_MAG
    reg = (mags < DETECTION_MAG) & ~sat
    sat_light = render_catalog(pm_sat, tl[sat], fluxes[sat], (H, W)) - bg
    rate = render_catalog(pm, tl[reg], fluxes[reg], (H, W)) + sat_light
    rate8 = render_catalog(pm8, tl[reg], fluxes[reg], (H, W)) + sat_light
    z = zscore(pm, image, rate)
    z8 = zscore(pm8, image, rate8)

    dists = [chebyshev_distance((H, W), s) for s in tl[sat]]
    dmin = np.min(dists, axis=0) if dists else np.full((H, W), 10**6)
    base = dmin > BASELINE_EXCLUSION
    base_med = float(np.median(z[base]))
    print(f"saturated stars (r < {SATURATION_MAG}) within {REACH} px: {int(sat.sum())}")
    print(
        f"baseline (> {BASELINE_EXCLUSION} px from them): median z {base_med:+.3f}, rms {np.sqrt((z[base] ** 2).mean()):.3f}\n"
    )

    report = dict(
        baseline_median=base_med,
        psf_radius=PSF_RADIUS,
        sat_psf_radius=SAT_PSF_RADIUS,
        stars=[],
    )
    valid = np.ones((H, W), bool)
    for s, m, f, d in zip(tl[sat], mags[sat], fluxes[sat], dists):
        rows = []
        for dd in range(0, D_MAX + 1):
            ring = (d == dd) & (dmin == d)
            if ring.sum() >= 5:
                rows.append((dd, int(ring.sum()), float(np.median(z[ring]))))
        if not rows:
            print(
                f"star at ({s[0]:.1f}, {s[1]:.1f}), r = {m:.2f}: no pixels within {D_MAX} px"
            )
            continue
        hw = D_MAX + 1
        for d0 in range(0, D_MAX + 1):
            if all(med - base_med <= EXCESS_TOL for dd, _, med in rows if dd >= d0):
                hw = d0
                break
        valid &= ~(d < hw)
        print(
            f"star at ({s[0]:.1f}, {s[1]:.1f}), r = {m:.2f}, flux {f:.0f}: half-width {hw}"
        )
        print(
            "   median z by d: " + " ".join(f"{dd}:{med:+.1f}" for dd, _, med in rows)
        )
        report["stars"].append(
            dict(
                loc=s.tolist(), mag=float(m), flux=float(f), half_width=hw, annuli=rows
            )
        )
    print(f"\nmasked pixels: {int((~valid).sum())} of {H * W} ({(~valid).mean():.1%})")
    report["masked_pixels"] = int((~valid).sum())

    print(
        "\nresiduals on valid pixels | mean z | rms z | P(|z|>3) | P(|z|>5) | mean (x - rate) ADU"
    )
    for label, zz, rr in (
        (f"PSF radius {PSF_RADIUS}", z, rate),
        ("PSF radius 8", z8, rate8),
    ):
        x = zz[valid]
        res = (image - rr).numpy()[valid]
        print(
            f"  {label:14s} | {x.mean():+.3f} | {np.sqrt((x**2).mean()):.3f} | "
            f"{(np.abs(x) > 3).mean():.4f} | {(np.abs(x) > 5).mean():.5f} | {res.mean():+.2f}"
        )
        report[label] = dict(
            mean_z=float(x.mean()),
            rms_z=float(np.sqrt((x**2).mean())),
            frac_gt3=float((np.abs(x) > 3).mean()),
            frac_gt5=float((np.abs(x) > 5).mean()),
            mean_resid_adu=float(res.mean()),
        )
    light = (rate - bg).numpy()[valid]
    print(
        f"\nPSF radius {PSF_RADIUS}, by expected source light per pixel (ADU above background):"
    )
    print("  bin | pixels | mean z | rms z")
    for lo, hi in zip([-1, 5, 20, 100, 500], [5, 20, 100, 500, 1e9]):
        sel = (light > lo) & (light <= hi)
        if sel.sum():
            x = z[valid][sel]
            print(
                f"  ({lo:g}, {hi:g}] | {sel.sum():6d} | {x.mean():+.2f} | {np.sqrt((x**2).mean()):.2f}"
            )
    valid = torch.from_numpy(valid)
    v = valid.numpy()

    # target data
    torch.save(
        dict(
            image=image,
            valid=valid,
            origin=TARGET_ORIGIN,
            saturated_locs=torch.as_tensor(tl[sat], dtype=torch.float32),
            saturated_fluxes=torch.as_tensor(fluxes[sat], dtype=torch.float32),
            fixed_light=sat_light,  # ADU above background, PSF radius SAT_PSF_RADIUS
            psf_radius=PSF_RADIUS,
        ),
        os.path.join(DATA, "target.pt"),
    )
    # truth: Hubble stars in the target plus the latent ring
    P = LATENT_PAD
    ring = (tl[:, 0] > -P) & (tl[:, 0] < H + P) & (tl[:, 1] > -P) & (tl[:, 1] < W + P)
    t_l = torch.as_tensor(tl[ring], dtype=torch.float32)
    a, b = np.floor(tl[ring]).astype(int).T
    inside = (a >= 0) & (a < H) & (b >= 0) & (b < W)
    masked = np.zeros(len(a), bool)
    masked[inside] = ~v[a[inside], b[inside]]
    torch.save(
        dict(
            locs=t_l,
            mags=torch.as_tensor(mags[ring], dtype=torch.float32),
            fluxes=torch.as_tensor(fluxes[ring], dtype=torch.float32),
            inside=torch.from_numpy(inside),
            detectable=torch.from_numpy(
                (mags[ring] < DETECTION_MAG) & (mags[ring] >= SATURATION_MAG)
            ),
            saturated=torch.from_numpy(mags[ring] < SATURATION_MAG),
            masked=torch.from_numpy(masked),
        ),
        os.path.join(DATA, "truth.pt"),
    )
    with open(os.path.join(DATA, "prepare.json"), "w") as f:
        json.dump(report, f, indent=2)
    det = (
        (mags[ring] < DETECTION_MAG) & (mags[ring] >= SATURATION_MAG) & inside & ~masked
    )
    print(
        f"\ntruth: {int(ring.sum())} stars in target + ring; {int(det.sum())} detectable, inside, unmasked"
    )
    print(f"wrote {DATA}/target.pt, truth.pt, prepare.json")


if __name__ == "__main__":
    main()
