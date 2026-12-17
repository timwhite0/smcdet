"""Pixel models for the SDSS image, fitted with the catalog's positions.

    rate[p] = sky[p] + b + sum_j f_j P(p - x_j) / calib,
    P(u)    = core(u) + wing(|u|)

core: a PSF image (the pipeline's, the deployed analytic one, or a cubic
B-spline surface with knots on the pixel grid, fitted here); wing: a radial
profile, piecewise linear between knots, for the light far from a star.

Noise candidates, with star = rate - sky - b:
    Var = rate / gain + dark                       instrument
    Var = rate / gain + dark + s0^2 + (c star)^2   + floor and proportional
and the same scale with Student-t errors.
"""

import numpy as np
from scipy import ndimage, optimize, signal, sparse, special

from messier_shared import photometry as ph

KNOTS = np.array([7, 9, 11, 13, 15, 18, 22, 27, 33, 40, 50, 65, 80, 100, 130.0])
EXACT_FLUX = 20.0  # nanomaggies: brighter stars use exact distances in the wing
MIN_COVER = 0.3  # fraction of a star's PSF on weighted pixels needed to fit its flux
MIN_SAT_COVER = 0.003  # the same for saturated stars (cores are masked)
SAT_DEFAULT = (
    1.0  # wing flux / catalog flux of saturated stars whose flux is not fitted: the
)
# wings are the same PSF, so the catalog flux (fit_pixel_model.py checks this)


# ------------------------------------------------------------------ PSF pieces
def bspline3(x):
    ax = np.abs(x)
    return np.where(ax < 1, 2 / 3 - ax**2 + ax**3 / 2, np.where(ax < 2, (2 - ax) ** 3 / 6, 0.0))  # fmt: skip


class SplineCore:
    """PSF core as a cubic B-spline surface: P(u) = sum_m coef[m] B(u_r - m_r)
    B(u_c - m_c), u = pixel centre - star position, |m| <= M."""

    def __init__(self, coef):
        self.coef = np.asarray(coef, float)
        self.M = (self.coef.shape[0] - 1) // 2
        self.RADIUS = self.M + 2
        self.SIZE = 2 * self.RADIUS + 1

    @classmethod
    def from_image(cls, img, M):
        """Spline through a PSF image sampled at integer offsets (centre in the
        middle pixel)."""
        c = ndimage.spline_filter(np.asarray(img, float), order=3, mode="mirror")
        h = (img.shape[0] - 1) // 2
        return cls(c[h - M : h + M + 1, h - M : h + M + 1])

    def value(self, ur, uc):
        M = self.M
        br, bc = np.floor(ur).astype(int), np.floor(uc).astype(int)
        out = np.zeros(np.broadcast(ur, uc).shape)
        for a in range(-1, 3):
            mr = br + a
            wr = np.where(np.abs(mr) <= M, bspline3(ur - mr), 0.0)
            for b in range(-1, 3):
                mc = bc + b
                wc = np.where(np.abs(mc) <= M, bspline3(uc - mc), 0.0)
                out = out + self.coef[np.clip(mr, -M, M) + M, np.clip(mc, -M, M) + M] * wr * wc  # fmt: skip
        return out

    def render_many(self, locs):
        locs = np.asarray(locs, float)
        org = np.floor(locs).astype(np.int64) - self.RADIUS
        g = np.arange(self.SIZE) + 0.5
        ur = (org[:, 0, None] + g[None] - locs[:, 0, None])[:, :, None]
        uc = (org[:, 1, None] + g[None] - locs[:, 1, None])[:, None, :]
        return self.value(ur, uc), org


def shape_terms(coef):
    """Three small changes of shape of a spline core [n, n]: the unit-step
    second differences of its coefficients along rows, along columns and
    across both. coef + a x (the first) is the core convolved with
    [a, 1 - 2a, a] along rows, whose variance there is 2a square pixels
    larger; the second does the same along columns and the third tilts the
    core. All three sum to zero, up to what leaves the coefficient array."""
    c = np.asarray(coef, float)
    z = np.pad(c, 1)
    rr = z[2:, 1:-1] + z[:-2, 1:-1] - 2 * c
    cc = z[1:-1, 2:] + z[1:-1, :-2] - 2 * c
    rc = (z[2:, 2:] + z[:-2, :-2] - z[2:, :-2] - z[:-2, 2:]) / 4
    return [rr, cc, rc]


def row_powers(rows, rng, degree):
    """[n, degree + 1]: powers of x = (row clipped to [lo, hi] - centre) /
    scale, rng = (lo, hi, centre, scale); the PSF is constant beyond [lo, hi]."""
    lo, hi, centre, scale = rng
    x = (np.clip(np.asarray(rows, float), lo, hi) - centre) / scale
    return np.stack([x**j for j in range(degree + 1)], -1)


class RowCore:
    """A spline core whose shape depends on the star's frame row:

        coefficients(row) = coef + sum_k a_k(row) shape_terms(coef)[k],
        a_k(row) = sum_j theta[k, j] x^j   (row_powers).

    theta [3, degree + 1]; rng = (lo, hi, centre, scale) in frame rows.
    row0: the frame row of row 0 of the coordinates the stars are given in."""

    def __init__(self, coef, theta, rng, row0=0.0):
        self.base = SplineCore(coef)
        self.terms = [SplineCore(d) for d in shape_terms(coef)]
        self.theta = np.asarray(theta, float).reshape(3, -1)
        self.rng = tuple(float(v) for v in rng)
        self.row0 = float(row0)
        self.coef = self.base.coef
        self.M, self.RADIUS, self.SIZE = self.base.M, self.base.RADIUS, self.base.SIZE

    def amplitudes(self, rows):
        """a_k at rows [n] (in the stars' coordinates): [n, 3]."""
        return row_powers(np.asarray(rows, float) + self.row0, self.rng, self.theta.shape[1] - 1) @ self.theta.T  # fmt: skip

    def render_many(self, locs):
        locs = np.asarray(locs, float)
        out, org = self.base.render_many(locs)
        a = self.amplitudes(locs[:, 0])
        for k, term in enumerate(self.terms):
            out = out + term.render_many(locs)[0] * a[:, k, None, None]
        return out, org

    def value(self, ur, uc, rows):
        """The core at offsets (ur, uc) for stars at rows [n] (broadcast on
        the first axis)."""
        a = self.amplitudes(rows)
        out = self.base.value(ur, uc)
        for k, term in enumerate(self.terms):
            out = out + term.value(ur, uc) * a[:, k].reshape(-1, *([1] * (out.ndim - 1)))  # fmt: skip
        return out

    def at(self, row):
        """The core of a star at one row, as a SplineCore."""
        a = self.amplitudes(np.array([row]))[0]
        return SplineCore(self.base.coef + sum(x * t.coef for x, t in zip(a, self.terms)))  # fmt: skip


def model_core(model, row0=0.0):
    """The core of a fitted pixel model (data/pixel_model.pkl): a RowCore if
    the model's PSF depends on the row, else a SplineCore."""
    if model.get("psf_row") is None:
        return SplineCore(model["core_coef"])
    return RowCore(model["core_coef"], model["psf_row"]["theta"], model["psf_row"]["range"], row0)  # fmt: skip


def row_tables(model):
    """For the sampler (smcdet.tempered.TabulatedPixelModel): the three shape
    terms as tables the size of the model's psf_table, the polynomial
    coefficients and the row range; None for a PSF that does not depend on
    the row. The core is a spline on the pixel grid, so its coefficients are
    its part of the table."""
    if model.get("psf_row") is None:
        return None
    n = np.asarray(model["psf_table"]).shape[0]
    c = (n - 1) // 2
    terms = shape_terms(model["core_coef"])
    m = (terms[0].shape[0] - 1) // 2
    tabs = np.zeros((3, n, n))
    tabs[:, c - m : c + m + 1, c - m : c + m + 1] = terms
    return dict(
        psf_row_tables=tabs.astype(np.float32),
        psf_row_coef=np.asarray(model["psf_row"]["theta"], dtype=np.float64),
        psf_row_range=tuple(float(v) for v in model["psf_row"]["range"]),
    )


def core_design(pix_index, locs, weight, M):
    """Dense [npix, (2M+1)^2]: derivative of the star light with respect to
    each spline coefficient; weight = counts per unit PSF of each star."""
    R, C = pix_index.shape
    npix = int(pix_index.max()) + 1
    n1 = 2 * M + 1
    D = np.zeros((npix, n1 * n1))
    H = M + 2
    off = np.arange(-H, H + 1)
    for (r, c), f in zip(np.asarray(locs, float), weight):
        i0, j0 = int(np.floor(r)), int(np.floor(c))
        rows, cols = i0 + off, j0 + off
        okr, okc = (rows >= 0) & (rows < R), (cols >= 0) & (cols < C)
        if not okr.any() or not okc.any():
            continue
        rows, cols = rows[okr], cols[okc]
        p = pix_index[np.ix_(rows, cols)]
        if (p < 0).all():
            continue
        ur, uc = rows + 0.5 - r, cols + 0.5 - c
        br, bc = np.floor(ur).astype(int), np.floor(uc).astype(int)
        for a in range(-1, 3):
            mr = br + a
            wr = np.where(np.abs(mr) <= M, bspline3(ur - mr), 0.0)
            for b in range(-1, 3):
                mc = bc + b
                wc = np.where(np.abs(mc) <= M, bspline3(uc - mc), 0.0)
                val = f * wr[:, None] * wc[None, :]
                idx = (np.clip(mr, -M, M) + M)[:, None] * n1 + (np.clip(mc, -M, M) + M)[None, :]  # fmt: skip
                sel = (p >= 0) & (val != 0)
                np.add.at(D, (p[sel], idx[sel]), val[sel])
    return D


def hat_weights(d, knots):
    """Segment index and weights of the two neighbouring knots for distances
    d (linear interpolation); the end knots are pinned to zero by the caller."""
    k = np.searchsorted(knots, d, side="right") - 1
    ok = (k >= 0) & (k < len(knots) - 1)
    kk = np.clip(k, 0, len(knots) - 2)
    t = (d - knots[kk]) / (knots[kk + 1] - knots[kk])
    return ok, kk, t


def radial_columns(pr, pc, locs, weight, knots=KNOTS, exact=None):
    """[npix, K-1]: sum over stars of weight_j * hat_k(|p - x_j|), for the
    free knots k = 1 .. K-1 (the first knot is pinned to zero; beyond the last
    knot the profile is zero, and the last knot itself is free)."""
    K = len(knots)
    W = np.zeros((len(pr), K + 1))  # last column: dump for the virtual end knot
    ext = np.append(knots, knots[-1] * 1.3)  # the profile ramps to 0 past the last knot
    exact = np.ones(len(locs), bool) if exact is None else exact
    y, x = pr + 0.5, pc + 0.5
    lim = ext[-1]
    for (r, c), f in zip(locs[exact], weight[exact]):
        near = np.nonzero((np.abs(y - r) < lim) & (np.abs(x - c) < lim))[0]
        ok, k, t = hat_weights(np.hypot(y[near] - r, x[near] - c), ext)
        np.add.at(W, (near[ok], k[ok]), f * (1 - t[ok]))
        np.add.at(W, (near[ok], k[ok] + 1), f * t[ok])
    rest = ~exact & (weight != 0)
    if rest.any():
        pad = int(lim) + 1
        R, C = int(pr.max()) + 1 + 2 * pad, int(pc.max()) + 1 + 2 * pad
        i = np.floor(locs[rest, 0]).astype(int) + pad
        j = np.floor(locs[rest, 1]).astype(int) + pad
        okg = (i >= 0) & (i < R) & (j >= 0) & (j < C)
        G = np.zeros((R, C))
        np.add.at(G, (i[okg], j[okg]), weight[rest][okg])
        yy, xx = np.mgrid[-pad : pad + 1, -pad : pad + 1]
        ok, k, t = hat_weights(np.hypot(yy, xx), ext)
        for q in range(1, K):
            ker = np.where(ok & (k == q), 1 - t, 0.0) + np.where(
                ok & (k + 1 == q), t, 0.0
            )
            W[:, q] += signal.fftconvolve(G, ker, mode="same")[pr + pad, pc + pad]
    return W[:, 1:K]


def wing_value(w, d, knots=KNOTS):
    """Profile at distances d; w are the values at knots[1:]."""
    ext = np.append(knots, knots[-1] * 1.3)
    return np.interp(d, ext, np.concatenate([[0.0], w, [0.0]]), left=0.0, right=0.0)


# ------------------------------------------------------------------ flux fits
def variance(rate, star, gain, dark, s0=0.0, c=0.0):
    return np.clip(rate, 1.0, None) / gain + dark + s0**2 + (c * np.clip(star, 0, None)) ** 2  # fmt: skip


def fit_fluxes(S, T, core, w, pix, free, tied, shift=None, noise=(0.0, 0.05), rounds=3,
               locs=None, flux0=None, sat_core=None, bg_blocks=None, hold=None, fit_sat=True):  # fmt: skip
    """Fluxes (free stars, tied groups, saturated stars), optional first-order
    position shifts and the background, on the pixels `pix`, for a given PSF.

    w: wing values at KNOTS[1:], or None for a PSF without wings. The wing
    light of unsaturated stars is computed from the previous round's fluxes.
    sat_core: PSF used for the saturated stars' cores (default: core).
    hold: optional bool [R, C]; pixels where it is True get no weight in the
        fit but are still predicted (for held-out scoring).
    """
    F = S["F"]
    g, dv = F["gain"], F["dark_variance"]
    pr, pc = np.nonzero(pix)
    pix_index = np.full(pix.shape, -1)
    pix_index[pr, pc] = np.arange(len(pr))
    sky = F["sky"][pr, pc]
    y = F["counts"][pr, pc] - sky
    locs = T["locs"] if locs is None else locs
    guess, sat = T["guess"], T["saturated"]
    n = len(locs)
    cal = 1.0 / np.median(F["calib"])
    A = ph.design(core, locs, pix_index, F["calib"]).tocsc()
    if sat_core is not None and sat.any():
        As = ph.design(sat_core, locs[sat], pix_index, F["calib"]).tocsc()
    else:
        As = A[:, np.nonzero(sat)[0]]
    # a star's flux is fitted only if enough of its light falls on pixels that
    # carry weight; otherwise it stays at its catalog value
    held = np.zeros(len(pr), bool) if hold is None else hold[pr, pc]
    used = sparse.diags((~held).astype(float) * F["calib"][pc])
    cover = np.asarray((used @ A).sum(0)).ravel()
    free = free & (cover > MIN_COVER) & ~sat & (tied < 0)
    is_tied = (tied >= 0) & ~sat
    ngroup = int(tied.max()) + 1
    Gm = sparse.csc_matrix((guess[is_tied], (np.nonzero(is_tied)[0], tied[is_tied])), shape=(n, ngroup))  # fmt: skip
    AG = (A @ Gm).tocsc()
    fixed = np.where(free | is_tied | sat, 0.0, guess)
    y_fixed = A @ fixed
    si = np.nonzero(sat)[0]
    Cs = As.toarray()
    if w is not None:
        for q, s in enumerate(si):
            Cs[:, q] += radial_columns(pr, pc, locs[[s]], np.array([cal])) @ w
    # saturated stars seen through too little light keep SAT_DEFAULT x catalog
    sat_ok = (Cs * (~held)[:, None]).sum(0) / cal > MIN_SAT_COVER
    if not fit_sat:  # held at SAT_DEFAULT x their catalog fluxes
        sat_ok[:] = False
    y_fixed = y_fixed + Cs[:, ~sat_ok] @ (SAT_DEFAULT * guess[si[~sat_ok]])
    Cs = sparse.csc_matrix(Cs[:, sat_ok])
    sj = si[sat_ok]
    cols = [A[:, free], AG, Cs]
    nonneg = [np.ones(int(free.sum()) + ngroup + len(sj), bool)]
    ns = 0
    if shift is not None:
        shift = shift & free
        ns = int(shift.sum())
        cols += ph.shift_design(core, locs[shift], pix_index, F["calib"])
        nonneg.append(np.zeros(2 * ns, bool))
    if bg_blocks is None:
        B = sparse.csr_matrix(np.ones((len(pr), 1)))
    else:
        u, inv = np.unique(bg_blocks[pr, pc], return_inverse=True)
        B = sparse.csr_matrix((np.ones(len(pr)), (np.arange(len(pr)), inv)), shape=(len(pr), len(u)))  # fmt: skip
    nb = B.shape[1]
    cols.append(B)
    nonneg = np.concatenate(nonneg + [np.zeros(nb, bool)])
    flux = guess.copy() if flux0 is None else flux0.copy()
    flux[sat] = 0.0
    nf = int(free.sum())
    var = variance(y + sky, y, g, dv, *noise)
    for _ in range(rounds):
        un = ~sat
        wl = 0.0
        if w is not None:
            wl = radial_columns(pr, pc, locs[un], flux[un] * cal, exact=flux[un] > EXACT_FLUX) @ w  # fmt: skip
        x, fitv = ph.solve(cols, y - y_fixed - wl, np.where(held, 1e30, var), nonneg)
        flux = fixed.copy()
        flux[free] = x[:nf]
        scale = x[nf : nf + ngroup]
        flux[is_tied] = scale[tied[is_tied]] * guess[is_tied]
        bgv = B @ x[-nb:]
        star = fitv - bgv + y_fixed + wl
        var = variance(star + bgv + sky, star, g, dv, *noise)
    k = nf + ngroup
    flux[si] = SAT_DEFAULT * guess[si]
    flux[sj] = x[k : k + len(sj)]
    out_shift = np.full((n, 2), np.nan)
    if ns:
        k += len(sj)
        with np.errstate(divide="ignore", invalid="ignore"):
            out_shift[shift, 0] = x[k : k + ns] / flux[shift]
            out_shift[shift, 1] = x[k + ns : k + 2 * ns] / flux[shift]
    return dict(flux=flux, scale=scale, shift=out_shift, background=bgv, block_bg=x[-nb:], star=star,
                rate=star + bgv + sky, y=y + sky, var=var, pix=(pr, pc), free=free, A=A, held=held, w=w)  # fmt: skip


def fit_shape(S, T, o, locs, pix, M=None, core=None, w_only=False, min_flux=2.0, noise=(0.0, 0.05)):  # fmt: skip
    """PSF shape given the fluxes of fit `o`: spline-core coefficients (unless
    w_only) and wing values, by weighted least squares on `pix`.

    Returns (coef or None, w, background)."""
    F = S["F"]
    pr, pc = o["pix"]
    pix_index = np.full(pix.shape, -1)
    pix_index[pr, pc] = np.arange(len(pr))
    sky = F["sky"][pr, pc]
    y = o["y"] - sky
    flux, sat = o["flux"], T["saturated"]
    cal = 1.0 / np.median(F["calib"])
    un = ~sat
    Dw = radial_columns(pr, pc, locs[un], flux[un] * cal, exact=flux[un] > EXACT_FLUX)
    core_light = o["A"] @ np.where(sat, 0.0, flux)  # unsaturated cores, current PSF
    w_cur = np.zeros(Dw.shape[1]) if o["w"] is None else o["w"]
    sat_all = o["star"] - core_light - Dw @ w_cur  # saturated stars: cores and wings
    Ds = np.zeros_like(Dw)
    for q in np.nonzero(sat)[0]:
        if flux[q] > 0:
            Ds += radial_columns(pr, pc, locs[[q]], np.array([flux[q] * cal]))
    sat_light = sat_all - Ds @ w_cur  # their cores only
    Dw = Dw + Ds
    var = variance(o["rate"], o["star"], F["gain"], F["dark_variance"], *noise)
    if w_only:
        X = np.column_stack([Dw, np.ones(len(pr))])
        yy = y - core_light - sat_light
    else:
        shape = un & (flux > min_flux)
        rest = o["A"] @ np.where(shape | sat, 0.0, flux)
        Dc = core_design(pix_index, locs[shape], flux[shape] / F["calib"][np.clip(np.floor(locs[shape, 1]).astype(int), 0, len(F["calib"]) - 1)], M)  # fmt: skip
        mm = np.mgrid[-M : M + 1, -M : M + 1]
        keep = (np.hypot(mm[0], mm[1]) <= M + 0.01).ravel()
        X = np.column_stack([Dc[:, keep], Dw, np.ones(len(pr))])
        yy = y - rest - sat_light
    sw = np.where(o["held"], 0.0, 1.0 / np.sqrt(var))
    Xw = X * sw[:, None]
    H = Xw.T @ Xw
    d = np.sqrt(np.diag(H))
    d[d == 0] = 1.0
    sol = np.linalg.solve(H / d[:, None] / d[None, :] + 1e-9 * np.eye(len(d)), (Xw.T @ (yy * sw)) / d) / d  # fmt: skip
    K = Dw.shape[1]
    w = sol[-K - 1 : -1]
    if w_only:
        return None, w, sol[-1]
    coef = np.zeros((2 * M + 1) ** 2)
    coef[keep] = sol[: keep.sum()]
    return coef.reshape(2 * M + 1, 2 * M + 1), w, sol[-1]


def psf_patch(core, w, radius=16, loc=(0.5, 0.5)):
    """The whole PSF (core + wing) on the (2 radius + 1)^2 pixels around a
    star at `loc` within its pixel."""
    g = np.arange(-radius, radius + 1) + 0.5
    ur, uc = (g - loc[0])[:, None], (g - loc[1])[None, :]
    out = np.zeros((len(g), len(g)))
    imgs, org = core.render_many(np.array([loc]))
    h = core.RADIUS
    lo = radius - h
    if lo >= 0:
        out[lo : lo + core.SIZE, lo : lo + core.SIZE] += imgs[0]
    else:
        out += imgs[0][-lo : -lo + len(g), -lo : -lo + len(g)]
    if w is not None:
        out += wing_value(w, np.hypot(ur, uc))
    return out


# ------------------------------------------------------------------ noise
def gauss_ll(d, v):
    return -0.5 * (np.log(2 * np.pi * v) + d * d / v)


def t_ll(d, v, nu):
    """Student-t with scale sqrt(v)."""
    return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * v)
            - (nu + 1) / 2 * np.log1p(d * d / (nu * v)))  # fmt: skip


def fit_noise(d, rate, star, gain, dark, kind):
    """Maximum likelihood for the noise parameters on residuals d.

    kind: "prop" (c), "floor+prop" (s0, c), "t" (s0, c, nu). Returns dict."""

    def unpack(th):
        if kind == "prop":
            return 0.0, np.exp(th[0]), None
        if kind == "floor+prop":
            return np.exp(th[0]), np.exp(th[1]), None
        return np.exp(th[0]), np.exp(th[1]), 1.0 + np.exp(th[2])

    def nll(th):
        s0, c, nu = unpack(th)
        v = variance(rate, star, gain, dark, s0, c)
        return -(gauss_ll(d, v) if nu is None else t_ll(d, v, nu)).sum()

    x0 = {"prop": [np.log(0.05)], "floor+prop": [np.log(2.0), np.log(0.05)], "t": [np.log(2.0), np.log(0.03), np.log(4.0)]}[kind]  # fmt: skip
    best = min((optimize.minimize(nll, np.array(x0) + s, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-3, maxiter=4000)) for s in (0.0, -0.7)), key=lambda r: r.fun)  # fmt: skip
    s0, c, nu = unpack(best.x)
    return dict(s0=float(s0), c=float(c), nu=None if nu is None else float(nu), nll=float(best.fun))  # fmt: skip


# ------------------------------------------------------------------ PSF fits
def fit_wing(
    S, T, core, pix, free, tied, shift=None, rounds=2, sat_core=None, log=print
):
    """Wing values for a fixed core, alternating with the fluxes."""
    w = np.zeros(len(KNOTS) - 1)
    for it in range(rounds):
        o = fit_fluxes(S, T, core, w, pix, free, tied, shift=shift, sat_core=sat_core)
        _, w, bg = fit_shape(S, T, o, T["locs"], pix, w_only=True)
        log(f"   wing round {it}: background {bg:+.2f}; w x 1e6 = " + " ".join(f"{1e6 * v:.2f}" for v in w))  # fmt: skip
    return w


def fit_empirical(
    S, T, core0, pix, free, tied, shift, M=9, rounds=3, max_shift=0.3, log=print, fit_sat=True
):  # fmt: skip
    """Spline core and wing by alternating least squares: fluxes and position
    shifts given the PSF, then the PSF given fluxes and positions.

    The common part of the shifts is left in the PSF (it is not identified
    separately from the PSF's centre); only star-to-star differences move the
    positions. With fit_sat the saturated stars' fluxes are fitted too; the
    fit is then bilinear in them and the wing profile, and converges slowly.
    Returns (SplineCore, w, locs)."""
    core = core0
    w = np.zeros(len(KNOTS) - 1)
    locs = T["locs"].copy()
    for it in range(rounds):
        o = fit_fluxes(S, T, core, w, pix, free, tied, shift=shift, locs=locs, fit_sat=fit_sat)  # fmt: skip
        sh = o["shift"]
        ok = np.isfinite(sh).all(1) & (np.abs(sh) < max_shift).all(1)
        if ok.any():
            locs = locs.copy()
            locs[ok] += sh[ok] - np.median(sh[ok], 0)
            o = fit_fluxes(S, T, core, w, pix, free, tied, locs=locs, flux0=o["flux"], fit_sat=fit_sat)  # fmt: skip
        coef, w, bg = fit_shape(S, T, o, locs, pix, M=M)
        tot = psf_patch(SplineCore(coef), w, 16).sum()
        core, w = SplineCore(coef / tot), w / tot
        d = (o["y"] - o["rate"]) / np.sqrt(o["var"])
        rr = np.arange(17.0, 170.0)
        far = float((2 * np.pi * rr * wing_value(w, rr)).sum())
        sat = T["saturated"] & (T["guess"] > 0) & (o["flux"] > 0)
        ratio = (
            float(np.median(o["flux"][sat] / T["guess"][sat]))
            if sat.any()
            else float("nan")
        )
        log(f"   empirical round {it}: stars moved {int(ok.sum())}, median |shift| {np.median(np.abs(sh[ok])) if ok.any() else 0:.3f}; background {bg:+.2f}; PSF sum before normalising {tot:.4f}; peak {psf_patch(core, w, 4).max():.4f}; light beyond 16 px {100 * far:.2f}%; saturated wing/catalog flux (median) {ratio:.2f}; chi2/n before this update {np.mean(d**2):.2f}")  # fmt: skip
    return core, w, locs


def fit_row_terms(S, T, core, w, pix, free, tied, shift, locs, rng, degree=2, rounds=4, max_shift=0.3, log=print):  # fmt: skip
    """The row dependence of a fitted spline core (RowCore): the polynomial
    coefficients theta [3, degree + 1] of the three shape terms' amplitudes,
    by alternating least squares with the fluxes, the bright stars' positions
    and the background. The core's coefficients and the wing stay as fitted.

    Each round fits fluxes, shifts and background given the PSF (fit_fluxes,
    as fit_empirical does), then a Gauss-Newton step for theta on the
    residuals: the model is linear in theta given the fluxes. Saturated stars
    are drawn with the same PSF but do not enter the step (their cores are
    masked, their fluxes held).

    Returns (RowCore, locs, formal standard errors of theta [3, degree + 1],
    which ignore that residuals near a star are correlated)."""
    F = S["F"]
    coef0 = core.coef
    nb = degree + 1
    rc = RowCore(coef0, np.zeros((3, nb)), rng)
    locs = locs.copy()
    sat = T["saturated"]
    pr, pc = np.nonzero(pix)
    pix_index = np.full(pix.shape, -1)
    pix_index[pr, pc] = np.arange(len(pr))
    for it in range(rounds):
        o = fit_fluxes(S, T, rc, w, pix, free, tied, shift=shift, locs=locs, fit_sat=False)  # fmt: skip
        sh = o["shift"]
        ok = np.isfinite(sh).all(1) & (np.abs(sh) < max_shift).all(1)
        if ok.any():
            locs = locs.copy()
            locs[ok] += sh[ok] - np.median(sh[ok], 0)
            o = fit_fluxes(S, T, rc, w, pix, free, tied, locs=locs, flux0=o["flux"], fit_sat=False)  # fmt: skip
        res = o["y"] - o["rate"]
        sw = 1 / np.sqrt(o["var"])
        fl = np.where(sat, 0.0, o["flux"])
        B = row_powers(locs[:, 0], rng, degree)
        X = np.column_stack(
            [ph.design(t, locs, pix_index, F["calib"]) @ (fl * B[:, j]) for t in rc.terms for j in range(nb)]
            + [np.ones(len(pr))]
        )  # fmt: skip
        X *= sw[:, None]
        H = X.T @ X
        sol = np.linalg.solve(H, X.T @ (res * sw))
        se = np.sqrt(np.diag(np.linalg.inv(H)))[:-1].reshape(3, nb)
        rc = RowCore(coef0, rc.theta + sol[:-1].reshape(3, nb), rng)
        log(f"   row terms round {it}: chi2/n before this update {np.mean((res * sw) ** 2):.4f}; largest step {np.abs(sol[:-1]).max():.5f}; theta " + " ".join(f"{v:+.4f}" for v in rc.theta.ravel()))  # fmt: skip
    return rc, locs, se


def analytic_form(r2, th):
    """The deployed model's circular profile (unnormalised): two Gaussians
    and a power law, th = (s1, s2, sp, beta, b, p0) with variance-like widths."""
    s1, s2, sp, beta, b, p0 = th
    return np.exp(-r2 / (2 * s1)) + b * np.exp(-r2 / (2 * s2)) + p0 * (1 + r2 / (beta * sp)) ** (-beta / 2)  # fmt: skip


def fit_analytic(core, w, radius=12):
    """Least-squares fit of the analytic form to an empirical PSF, sampled at
    pixel centres for nine sub-pixel positions of the star."""
    g = np.arange(-radius, radius + 1) + 0.5
    r2, val = [], []
    for a in (1 / 6, 0.5, 5 / 6):
        for b in (1 / 6, 0.5, 5 / 6):
            r2.append(((g - a)[:, None] ** 2 + (g - b)[None, :] ** 2).ravel())
            val.append(psf_patch(core, w, radius, (a, b)).ravel())
    r2, val = np.concatenate(r2), np.concatenate(val)

    def res(x):
        th = np.exp(x[:6])
        return (np.exp(x[6]) * analytic_form(r2, th) - val) / (0.002 + np.sqrt(np.abs(val)) * 0.05)  # fmt: skip

    x0 = np.log([1.36, 4.85, 8.33, 3.0, 0.144, 0.00688, val.max()])
    best = min((optimize.least_squares(res, x0 + s, method="lm", max_nfev=5000) for s in (0.0, np.array([-0.2, -0.5, -0.5, 0.3, 0.5, 1.0, 0.0]))), key=lambda r: r.cost)  # fmt: skip
    th = np.exp(best.x[:6])
    fit = np.exp(best.x[6]) * analytic_form(r2, th)
    return th, float(np.sqrt(np.mean((fit - val) ** 2)) / val.max())
