"""Shared setup for fitting a cluster's pixel model (fit_first_pass.py,
fit_pixel_model.py) and for the M71 misspecification diagnostics: the analysis
pixels, the star list (Hubble catalog plus saturated stars the catalog lacks),
the forced-photometry fit, robust fits and block-bootstrap standard errors.
Nothing here touches the target or its gap."""

import json
import os
import time

import numpy as np
from scipy import ndimage

from messier_shared import cluster
from messier_shared import photometry as ph
from messier_shared import regions as rg
from messier_shared import pixfit as pf
from messier_shared import sdss
from messier_shared import truth

FREE_V, SHIFT_V = 21.0, 19.0  # stars brighter than these get a free flux / position
GROUP_EDGES = [
    21,
    22,
    23,
    24,
    25,
    26,
    40,
]  # V bins of the fainter stars, tied in groups
T0 = time.time()


def free_limits():
    """(FREE_V, SHIFT_V) of the main fit, the first pass's limit for free
    fluxes, and the V bins of the tied groups: the defaults (M71's) unless the
    cluster's field.py sets FREE_V, SHIFT_V, FIRST_PASS_FREE_V or GROUP_EDGES
    (a crowded field needs brighter limits: the fits solve a dense system in
    the free stars)."""
    f = cluster.field()
    return (
        getattr(f, "FREE_V", FREE_V),
        getattr(f, "SHIFT_V", SHIFT_V),
        getattr(f, "FIRST_PASS_FREE_V", 23),
        getattr(f, "GROUP_EDGES", GROUP_EDGES),
    )


def flux_guess_scale():
    """First guess of a star's SDSS flux over 10^((22.5 - V) / 2.5), used in the
    first pass for the stars whose flux is held fixed (1 unless the cluster's
    field.py sets FLUX_GUESS_SCALE)."""
    return getattr(cluster.field(), "FLUX_GUESS_SCALE", 1.0)


def reference_point():
    """(row, col) about which the linear model of the position offsets is
    written: the target's centre."""
    r0, r1, c0, c1 = cluster.target()
    return (r0 + r1) / 2, (c0 + c1) / 2


def psf_start():
    """(row, col) at which the pipeline's PSF is taken as the starting value of
    the empirical PSF (the target's centre unless field.py sets PSF_START)."""
    return getattr(cluster.field(), "PSF_START", reference_point())


def psf_row():
    """The row dependence of the cluster's PSF, if its field.py asks for one
    (PSF_ROW = dict(degree=, rows=(lo, hi))): dict(degree, range = (lo, hi,
    centre, scale) for pixfit.row_powers). None otherwise."""
    row = getattr(cluster.field(), "PSF_ROW", None)
    if row is None:
        return None
    lo, hi = row["rows"]
    return dict(degree=int(row["degree"]), range=(float(lo), float(hi), (lo + hi) / 2, (hi - lo) / 2))  # fmt: skip


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def robust_poly(x, y, deg, iters=20):
    """Polynomial fit with iterated 3-sigma (robust sd) clipping."""
    keep = np.ones(len(x), bool)
    for _ in range(iters):
        c = np.polyfit(x[keep], y[keep], deg)
        r = y - np.polyval(c, x)
        new = np.abs(r) < 3 * mad(r[keep])
        if new.sum() <= deg + 1:  # too few left to fit (a resample of few stars)
            break
        keep = new
    return c, mad(r[keep]), keep


def block_of(S, locs):
    i = np.floor(locs[:, 0]).clip(0, S["block"].shape[0] - 1).astype(int)
    j = np.floor(locs[:, 1]).clip(0, S["block"].shape[1] - 1).astype(int)
    return S["block"][i, j], S["fit_block"][i, j]


def block_bootstrap(blk, stat, reps=500, seed=0):
    rng = np.random.default_rng(seed)
    ub = np.unique(blk)
    groups = {b: np.nonzero(blk == b)[0] for b in ub}
    out = []
    for _ in range(reps):
        idx = np.concatenate([groups[b] for b in rng.choice(ub, len(ub))])
        out.append(stat(idx))
    return np.array(out)


def load(uncatalogued=True):
    """dict with the frame, masks, catalog and derived star lists."""
    F = sdss.load_frame()
    sat = sdss.load_fpm("SATUR")
    bad = sdss.load_fpm("INTERP") | sdss.load_fpm("CR")
    out = rg.outside()
    pix = out & ~rg.masked(sat, bad)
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
    # unsaturated sources the catalog lacks (found by fit_first_pass.py)
    uncat = np.zeros((0, 3))
    path = cluster.data("uncatalogued.json")
    if uncatalogued and os.path.exists(path):
        with open(path) as f:
            uncat = np.array([[*e["loc"], e["flux"]] for e in json.load(f)]).reshape(
                -1, 3
            )
    return dict(F=F, sat=sat, bad=bad, outside=out, pix=pix, cat=cat, extra=extra,
                uncat=uncat, block=ids, fit_block=fit)  # fmt: skip


def star_table(S, flux_guess):
    """Positions and roles of all stars in the fit: catalog stars, then the
    saturated ones the catalog lacks, then the unsaturated ones it lacks. flux_guess [ncat]: nanomaggies for the catalog stars
    (used for the ones whose flux is held fixed)."""
    cat = S["cat"]
    u = S["uncat"]
    n, m, k = len(cat["V"]), len(S["extra"]), len(u)
    locs = np.concatenate([cat["locs"], S["extra"], u[:, :2]])
    # uncatalogued sources get their SDSS magnitude in place of V
    V = np.concatenate([cat["V"], np.full(m, np.nan), 22.5 - 2.5 * np.log10(u[:, 2])])
    idx = np.arange(n + m + k)
    is_extra = (idx >= n) & (idx < n + m)
    i, j = np.floor(locs[:, 0]).astype(int), np.floor(locs[:, 1]).astype(int)
    R, C = S["sat"].shape
    ins = (i >= 0) & (i < R) & (j >= 0) & (j < C)
    near_sat = np.zeros(n + m + k, bool)
    grown = ndimage.binary_dilation(S["sat"], iterations=3)
    near_sat[ins] = grown[i[ins], j[ins]]
    saturated = is_extra | (near_sat & (np.nan_to_num(V, nan=0.0) < 15))
    guess = np.concatenate([flux_guess, np.zeros(m), u[:, 2]])
    return dict(locs=locs, V=V, saturated=saturated, is_extra=is_extra, guess=guess,
                uncatalogued=idx >= n + m)  # fmt: skip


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


def setup(L=None):
    """The frame, the star table (positions moved by the first pass's mean
    offsets; fluxes guessed with the conversion L, by default truth.law()),
    the tied groups of faint stars, and which stars get a free flux / shift."""
    S = load()
    L = truth.law() if L is None else L
    cat = S["cat"]
    n = len(cat["V"])
    V, VI = cat["V"], cat["VI"]
    valid = (V < 99) & (cat["I"] < 99)
    fr = np.where(valid, 10 ** ((22.5 - truth.r_mag(np.minimum(V, 40), VI, "law", L)) / 2.5), 0.0)  # fmt: skip
    T = star_table(S, fr)
    # the measured mean offset of SDSS positions from the catalog's (step 1)
    with open(cluster.results("analysis", "step1.json")) as f:
        A = json.load(f)["astrometry"]
    rr, rc = reference_point()
    dr, dc = (T["locs"][:, 0] - rr) / 100, (T["locs"][:, 1] - rc) / 100
    T["locs"] = T["locs"] + np.stack([A[k]["offset"] + A[k]["per_100_rows"] * dr + A[k]["per_100_cols"] * dc for k in ("row", "col")], -1)  # fmt: skip
    N = len(T["V"])
    tied = np.full(N, -1)
    k = 0
    edges = free_limits()[3]
    for a, b in zip(edges[:-1], edges[1:]):
        s = valid & (V >= a) & (V < b) & ~T["saturated"][:n]
        med = np.median(VI[s])
        for side in (0, 1):
            tied[:n][s & ((VI < med) if side == 0 else (VI >= med))] = k
            k += 1
    Vn = np.nan_to_num(T["V"], nan=99)
    free_v, shift_v = free_limits()[:2]
    free = (Vn < free_v) & ~T["saturated"]
    shift = (Vn < shift_v) & ~T["saturated"]
    return S, T, tied, free, shift


def heldout(S, T, tied, free, shift, core, w, sat_core, blocks, fit_sat=True):
    """Residuals of pixels that had no weight in the flux fit: both parities
    of the block set in turn. Returns dict of per-pixel arrays."""
    R, C = S["pix"].shape
    rr, cc = np.mgrid[0:R, 0:C]
    par = (rr + cc) % 2 == 1
    out = dict(d=[], rate=[], star=[], row=[], col=[])
    for hold in (par, ~par):
        kw = dict(sat_core=sat_core, hold=hold, fit_sat=fit_sat)
        # positions: first-order shifts of the bright stars, applied as moves
        o = pf.fit_fluxes(
            S, T, core, w, S["pix"] & blocks, free, tied, shift=shift, **kw
        )
        sh = o["shift"]
        ok = np.isfinite(sh).all(1) & (np.abs(sh) < 0.3).all(1)
        locs = T["locs"].copy()
        locs[ok] += sh[ok]
        o = pf.fit_fluxes(S, T, core, w, S["pix"] & blocks, free, tied, locs=locs, flux0=o["flux"], **kw)  # fmt: skip
        h = o["held"]
        out["d"].append((o["y"] - o["rate"])[h])
        out["rate"].append(o["rate"][h])
        out["star"].append(o["star"][h])
        out["row"].append(o["pix"][0][h])
        out["col"].append(o["pix"][1][h])
    return {k: np.concatenate(v) for k, v in out.items()}
