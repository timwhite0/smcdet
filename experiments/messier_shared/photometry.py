"""Forced photometry at catalog positions: a linear least-squares fit of star
fluxes (and optionally small position shifts) to the SDSS pixels, under a
chosen PSF. Used to (1) check the Hubble-derived "truth" against SDSS itself
and (2) separate model error from truth error in the residuals.

Model for the selected pixels p (counts above the pipeline's sky):

    y[p] = sum_j f_j A[p, j] + sum_b beta_b B[p, b] + noise,
    A[p, j] = PSF_j(p) / calib[col(p)]            (counts per nanomaggy)
    Var(noise[p]) = rate[p] / gain + dark_variance (the instrument's model)

with f_j >= 0. Positions are the catalog's; with shift=True, the bright stars
also get columns d PSF / d row and d PSF / d col, whose coefficients divided by
the flux estimate the star's position error (a first-order expansion).
"""

import numpy as np
import torch
from scipy import sparse
from scipy import linalg

from messier_shared import common
from messier_shared import sdss

CAT_COLS = dict(V=9, I=10, Verr=4, Ierr=8, VIvega=5, ra=21, dec=22)


def hubble_full():
    """The Hubble (ACS) catalog in frame coordinates, with both bands.

    "V" and "I" are the catalog's ground-system magnitudes (Vground, Iground:
    Johnson V and Cousins I, Vega system, transformed from F606W and F814W).
    The project's "r-band" truth has so far been V taken at face value.
    """
    cols = sorted(CAT_COLS.values())
    raw = np.loadtxt(common.HUBBLE, skiprows=3, usecols=cols)
    cat = {k: raw[:, cols.index(v)] for k, v in CAT_COLS.items()}
    locs, mags, _ = common.hubble_catalog()
    assert np.array_equal(mags, cat["V"])
    cat["locs"] = locs
    cat["VI"] = cat["V"] - cat["I"]
    return cat


class AnalyticPsf:
    """The deployed model's PSF (circular, sampled at pixel centres, truncated
    to a square of half-width `radius`), as unit-flux patches."""

    def __init__(self, params, radius):
        self.pm = common.make_pixel_model({**params, "psf_radius": radius})
        self.RADIUS = radius
        self.SIZE = 2 * radius + 1

    def render_many(self, locs):
        lc = torch.as_tensor(locs, dtype=torch.float32)
        origin = lc.floor() - self.RADIUS
        ones = torch.full((len(lc), 1), 1.0 / float(self.pm.adu_per_nmgy))
        out = self.pm.contribution(lc[:, None], ones, origin, self.SIZE, self.SIZE)
        return out[:, 0].double().numpy(), origin.long().numpy()


class KLPsfRenderer:
    """The pipeline's PSF, shifted to each star's sub-pixel position."""

    def __init__(self):
        self.kl = sdss.KLPsf()
        self.RADIUS, self.SIZE = self.kl.RADIUS, self.kl.SIZE

    def render_many(self, locs):
        imgs = np.empty((len(locs), self.SIZE, self.SIZE))
        org = np.empty((len(locs), 2), dtype=np.int64)
        for k, (r, c) in enumerate(np.asarray(locs, dtype=np.float64)):
            imgs[k], org[k] = self.kl.render(r, c)
        return imgs, org


def design(psf, locs, pix_index, calib, chunk=2000):
    """Sparse [npix, nstar] matrix of counts per nanomaggy.

    pix_index: integer [R, C], the row of each selected pixel or -1.
    """
    R, C = pix_index.shape
    npix = int(pix_index.max()) + 1
    S = psf.SIZE
    rr, cc = np.mgrid[0:S, 0:S]
    rows, cols, vals = [], [], []
    locs = np.asarray(locs, dtype=np.float64)
    for s in range(0, len(locs), chunk):
        imgs, org = psf.render_many(locs[s : s + chunk])
        for k in range(len(imgs)):
            a, b = rr + org[k, 0], cc + org[k, 1]
            ok = (a >= 0) & (a < R) & (b >= 0) & (b < C)
            p = np.full(a.shape, -1)
            p[ok] = pix_index[a[ok], b[ok]]
            sel = p >= 0
            if sel.any():
                rows.append(p[sel])
                cols.append(np.full(int(sel.sum()), s + k))
                vals.append(imgs[k][sel] / calib[b[sel]])
    if not rows:
        return sparse.csr_matrix((npix, len(locs)))
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(npix, len(locs)),
    )


def shift_design(psf, locs, pix_index, calib, h=0.05):
    """Sparse d(design)/d(row) and d(design)/d(col), by central differences."""
    locs = np.asarray(locs, dtype=np.float64)
    out = []
    for axis in (0, 1):
        e = np.zeros(2)
        e[axis] = h
        hi = design(psf, locs + e, pix_index, calib)
        lo = design(psf, locs - e, pix_index, calib)
        out.append((hi - lo) / (2 * h))
    return out


def solve(blocks, y, var, nonneg, rounds=30, ridge=1e-8):
    """Weighted least squares over the column blocks, with the coefficients
    flagged in `nonneg` constrained to be >= 0 by an active-set loop: solve
    the normal equations without constraints, drop the columns that came out
    negative, and repeat until none do. A dropped column is not reinstated, so
    the result can differ slightly from the exact constrained optimum; the
    columns this affects are stars the data cannot distinguish from zero.

    The normal matrix is formed densely (a few thousand unknowns) scaled to unit
    diagonal, with a tiny ridge, for pairs of stars at nearly the same
    position.

    Returns the coefficient vector and the fitted values.
    """
    A = sparse.hstack(blocks, format="csc")
    w = 1.0 / np.sqrt(var)
    Aw = (sparse.diags(w) @ A).tocsc()
    H = (Aw.T @ Aw).toarray()
    g = Aw.T @ (y * w)
    d = np.sqrt(np.diag(H))
    active = d > 0
    d[~active] = 1.0
    H /= d[:, None] * d[None, :]  # unit diagonal, for conditioning
    H[np.diag_indices_from(H)] += ridge
    x = np.zeros(A.shape[1])
    for _ in range(rounds):
        idx = np.nonzero(active)[0]
        sol = linalg.solve(H[np.ix_(idx, idx)], g[idx] / d[idx], assume_a="pos")
        x[:] = 0.0
        x[idx] = sol / d[idx]
        neg = nonneg & (x < 0)
        if not neg.any():
            break
        active &= ~neg
        x[neg] = 0.0
    return x, A @ x


def forced_photometry(
    counts, sky, calib, gain, dark, pix_mask, locs, psf,
    free, fixed_flux, shift=None, bg_blocks=None, iters=2, tied=None,
):  # fmt: skip
    """Fit fluxes of the `free` stars at fixed positions.

    Args:
        counts, sky [R, C]; calib [C]; pix_mask [R, C] bool: pixels to fit
        locs [n, 2]; free [n] bool; fixed_flux [n]: nanomaggies of the stars
            that are not free (ignored where free)
        shift: optional [n] bool, stars that also get position-shift columns
        bg_blocks: optional integer [R, C]; one background offset per distinct
            value among the fitted pixels (default: a single offset)
        iters: reweighting passes (variance from the previous fit's rate)
        tied: optional integer [n], a group index (or -1). The stars of group
            g are fitted together as scale_g * fixed_flux: one coefficient per
            group, for stars too faint or crowded to measure one at a time.
            Tied stars are not free.

    Returns dict: flux [n], shift [n, 2] (nan where not fitted), background
    per pixel, rate [npix] (counts, sky included), y [npix] (counts), var
    [npix], pix (row, col arrays), A (design matrix of all stars).
    """
    pix_index = np.full(pix_mask.shape, -1)
    pr, pc = np.nonzero(pix_mask)
    pix_index[pr, pc] = np.arange(len(pr))
    y = (counts - sky)[pr, pc]
    A = design(psf, locs, pix_index, calib)
    hit = np.asarray((A != 0).sum(0)).ravel() > 0  # stars that light any pixel
    free = free & hit
    ngroup = 0
    if tied is not None:
        free = free & (tied < 0)
        ngroup = int(tied.max()) + 1
    is_tied = np.zeros(len(locs), bool) if tied is None else (tied >= 0)
    fixed = np.where(free | is_tied, 0.0, fixed_flux)
    y_fixed = A @ fixed
    cols = [A[:, free]]
    nonneg = [np.ones(int(free.sum()), bool)]
    if ngroup:
        G = sparse.csc_matrix(
            (fixed_flux[is_tied], (np.nonzero(is_tied)[0], tied[is_tied])),
            shape=(len(locs), ngroup),
        )
        cols.append(A @ G)
        nonneg.append(np.ones(ngroup, bool))
    if shift is not None:
        shift = shift & free
        dr, dc = shift_design(psf, locs[shift], pix_index, calib)
        cols += [dr, dc]
        nonneg += [np.zeros(2 * int(shift.sum()), bool)]
    if bg_blocks is None:
        B = sparse.csr_matrix(np.ones((len(pr), 1)))
    else:
        ids = bg_blocks[pr, pc]
        u, inv = np.unique(ids, return_inverse=True)
        B = sparse.csr_matrix((np.ones(len(pr)), (np.arange(len(pr)), inv)), shape=(len(pr), len(u)))  # fmt: skip
    cols.append(B)
    nonneg.append(np.zeros(B.shape[1], bool))
    nonneg = np.concatenate(nonneg)
    var = np.clip(counts[pr, pc], sky[pr, pc], None) / gain + dark
    for _ in range(iters):
        x, fit = solve(cols, y - y_fixed, var, nonneg)
        rate = fit + y_fixed + sky[pr, pc]
        var = np.clip(rate, 1.0, None) / gain + dark
    nf = int(free.sum())
    flux = fixed.copy()
    flux[free] = x[:nf]
    scale = x[nf : nf + ngroup]
    if ngroup:
        flux[is_tied] = scale[tied[is_tied]] * fixed_flux[is_tied]
    out_shift = np.full((len(locs), 2), np.nan)
    if shift is not None:
        ns = int(shift.sum())
        f = flux[shift]
        k = nf + ngroup
        with np.errstate(divide="ignore", invalid="ignore"):
            out_shift[shift, 0] = x[k : k + ns] / f
            out_shift[shift, 1] = x[k + ns : k + 2 * ns] / f
    return dict(
        flux=flux, shift=out_shift, background=B @ x[-B.shape[1] :], rate=rate,
        y=y + sky[pr, pc], var=var, pix=(pr, pc), A=A, free=free, scale=scale,
    )  # fmt: skip
