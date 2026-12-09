"""Shared setup for the misspecification diagnostics: the analysis pixels, the
star list (Hubble catalog plus saturated stars the catalog lacks) and the
forced-photometry fit. Nothing here touches the target or its gap."""

import numpy as np
from scipy import ndimage

import photometry as ph
import regions as rg
import sdss

SAT_CORE = 10  # px around the pipeline's SATUR pixels dropped from every fit
BAD_GROW = 2  # px by which INTERP and CR pixels are grown
OLD_SCALE = (
    241.008056640625 / 204.54912
)  # counts per "Hubble nmgy" fitted in 2024, over SDSS's


def load():
    """dict with the frame, masks, catalog and derived star lists."""
    F = sdss.load_frame()
    sat = sdss.load_fpm("SATUR")
    bad = sdss.load_fpm("INTERP") | sdss.load_fpm("CR")
    out = rg.outside()
    sat_core = ndimage.binary_dilation(sat, iterations=SAT_CORE)
    pix = out & ~sat_core & ~ndimage.binary_dilation(bad, iterations=BAD_GROW)
    rg.check_allowed(pix)
    cat = ph.hubble_full()
    locs = cat["locs"]
    # saturated regions with no bright catalog star: add a star at the centroid
    lab, n = ndimage.label(sat)
    cen = np.array(ndimage.center_of_mass(sat, lab, range(1, n + 1))) + 0.5
    near_out = ndimage.binary_dilation(out, iterations=60)
    extra = []
    for r, c in cen:
        if not near_out[int(r), int(c)]:
            continue
        d = np.hypot(locs[:, 0] - r, locs[:, 1] - c)
        if not ((d < 4) & (cat["V"] < 15)).any():
            extra.append((r, c))
    extra = np.array(extra).reshape(-1, 2)
    ids, fit = rg.block_ids()
    return dict(F=F, sat=sat, bad=bad, outside=out, pix=pix, cat=cat, extra=extra,
                block=ids, fit_block=fit)  # fmt: skip


def star_table(S, flux_guess):
    """Positions and roles of all stars in the fit: catalog stars, then the
    extra saturated ones. flux_guess [ncat]: nanomaggies for the catalog stars
    (used for the ones whose flux is held fixed)."""
    cat = S["cat"]
    n, m = len(cat["V"]), len(S["extra"])
    locs = np.concatenate([cat["locs"], S["extra"]])
    V = np.concatenate([cat["V"], np.full(m, np.nan)])
    is_extra = np.arange(n + m) >= n
    i, j = np.floor(locs[:, 0]).astype(int), np.floor(locs[:, 1]).astype(int)
    R, C = S["sat"].shape
    ins = (i >= 0) & (i < R) & (j >= 0) & (j < C)
    near_sat = np.zeros(n + m, bool)
    grown = ndimage.binary_dilation(S["sat"], iterations=3)
    near_sat[ins] = grown[i[ins], j[ins]]
    saturated = is_extra | (near_sat & (np.nan_to_num(V, nan=0.0) < 15))
    guess = np.concatenate([flux_guess, np.zeros(m)])
    return dict(locs=locs, V=V, saturated=saturated, is_extra=is_extra, guess=guess)


def fit(S, T, psf, free, shift=None, bg="single", pix=None, tied=None):
    F = S["F"]
    pix = S["pix"] if pix is None else pix
    rg.check_allowed(pix)
    return ph.forced_photometry(
        F["counts"], F["sky"], F["calib"], F["gain"], F["dark_variance"], pix,
        T["locs"], psf, free=free, fixed_flux=T["guess"], shift=shift,
        bg_blocks=None if bg == "single" else S["block"], tied=tied,
    )  # fmt: skip


def flux_se(o):
    """Standard errors of the free fluxes from the weighted normal equations
    (instrument noise only; they ignore PSF and position error)."""
    Aw = o["A"][:, o["free"]].multiply(1 / np.sqrt(o["var"])[:, None]).tocsc()
    H = (Aw.T @ Aw).toarray()
    H[np.diag_indices_from(H)] += 1e-12 * np.trace(H) / len(H)
    se = np.full(o["A"].shape[1], np.nan)
    se[o["free"]] = np.sqrt(np.diag(np.linalg.inv(H)))
    return se
