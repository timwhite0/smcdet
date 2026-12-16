"""Datasets for the misspecification study's sampler runs: real crops of the
frame and simulated images of the same regions.

A dataset is one image with what the sampler needs (valid-pixel mask, fixed
light, PSF radius), the truth in SDSS r nanomaggies, and the factor that
turns the sampler's flux unit into r nanomaggies.

Simulated "worlds" (step C) switch ingredients between the deployed model's
assumption and the best description of the image (fit_pixel_model.py):

  noise    variance 1.94 x rate          | rate / gain + dark + (c x star light)^2
  core     deployed analytic PSF         | empirical PSF on the 33 x 33 patch
  diffuse  background 104.15, saturated  | pipeline sky + offset, light of every
           stars as the deployed model   | star beyond its patch (wings), and
           renders them                  | saturated stars with their real wings
  faint    only stars the prior covers   | also stars below the prior's flux limit
           (flux >= limit, within the    | and stars outside the latent ring
           latent ring)

"off" has every switch at the deployed assumption (the sampler's model is
then exactly right); "on" has every switch at the best description.
"""

import os
import pickle

import numpy as np
import torch
from scipy.special import ndtri

from messier_shared import cluster, common
from messier_shared import photometry as ph
from messier_shared import pixfit as pf
from messier_shared import regions as rg
from messier_shared import sdss
from messier_shared import truth


def __getattr__(name):
    """OUT (the cluster's dataset folder) and REGIONS (its development
    windows), looked up when used (see cluster.py)."""
    if name == "OUT":
        return cluster.data("datasets")
    if name == "REGIONS":
        return {k: tuple(v) for k, v in cluster.field().DEV.items()}
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


WORLDS = dict(
    off=dict(noise=False, core=False, diffuse=False, faint=False),
    on=dict(noise=True, core=True, diffuse=True, faint=True),
    noise=dict(noise=True, core=False, diffuse=False, faint=False),
    core=dict(noise=False, core=True, diffuse=False, faint=False),
    diffuse=dict(noise=False, core=False, diffuse=True, faint=False),
    faint=dict(noise=False, core=False, diffuse=False, faint=True),
)
# the deployed preparation (prepare.py)
D_MAX, EXCESS_TOL, BASELINE_EXCLUSION, PSF_RADIUS, SAT_PSF_RADIUS, REACH = (
    24,
    0.5,
    30,
    16,
    32,
    40,
)
WING_REACH = 170


def pixel_model():
    with open(cluster.data("pixel_model.pkl"), "rb") as f:
        return pickle.load(f)


def world_model():
    """The pixel model the simulated worlds are drawn from: a frozen copy of
    the chosen model, so that the worlds do not change if the model is refitted."""
    path = cluster.data("pixel_model_world.pkl")
    if not os.path.exists(path):  # a cluster without a frozen copy: the fitted model
        return pixel_model()
    with open(path, "rb") as f:
        return pickle.load(f)


def check_rect(rect, allow_target=False):
    r0, r1, c0, c1 = rect
    if not allow_target and rg.forbidden()[r0:r1, c0:c1].any():
        raise ValueError("region overlaps the frozen target")


def frame_crop(rect):
    F = sdss.load_frame()
    r0, r1, c0, c1 = rect
    return F["counts"][r0:r1, c0:c1].copy(), F["sky"][r0:r1, c0:c1].copy()


def deployed_prep(image, rect, params, log=lambda *a: None):
    """The deployed preparation of a region, as prepare.py does for the
    target: light of the saturated stars (catalog V < 14, deployed PSF of
    radius 32) and the mask around each of them, from residual annuli.

    image: float32 tensor [H, W]. Returns (valid bool tensor, fixed light)."""
    r0, r1, c0, c1 = rect
    H, W = r1 - r0, c1 - c0
    pm = common.make_pixel_model({**params, "psf_radius": PSF_RADIUS})
    pm_sat = common.make_pixel_model({**params, "psf_radius": SAT_PSF_RADIUS})
    bg = params["background"]
    locs, mags, fluxes = common.hubble_catalog()
    tl = locs - np.array([r0, c0], dtype=np.float64)
    near = (tl[:, 0] > -REACH) & (tl[:, 0] < H + REACH) & (tl[:, 1] > -REACH) & (tl[:, 1] < W + REACH)  # fmt: skip
    tl, mags, fluxes = tl[near], mags[near], fluxes[near]
    sat = mags < common.SATURATION_MAG
    reg = (mags < common.DETECTION_MAG) & ~sat
    sat_light = common.render_catalog(pm_sat, tl[sat], fluxes[sat], (H, W)) - bg
    rate = common.render_catalog(pm, tl[reg], fluxes[reg], (H, W)) + sat_light
    z = ((image - rate) / (pm.noise_additive + pm.noise_multiplicative * rate).sqrt()).numpy()  # fmt: skip
    rr, cc = np.mgrid[0:H, 0:W]
    dists = [np.maximum(np.abs(rr - int(np.floor(s[0]))), np.abs(cc - int(np.floor(s[1])))) for s in tl[sat]]  # fmt: skip
    dmin = np.min(dists, axis=0) if dists else np.full((H, W), 10**6)
    base = dmin > BASELINE_EXCLUSION
    base_med = float(np.median(z[base]))
    valid = np.ones((H, W), bool)
    for s, d in zip(tl[sat], dists):
        rows = []
        for dd in range(0, D_MAX + 1):
            ring = (d == dd) & (dmin == d)
            if ring.sum() >= 5:
                rows.append((dd, float(np.median(z[ring]))))
        if not rows:
            continue
        hw = D_MAX + 1
        for d0 in range(0, D_MAX + 1):
            if all(med - base_med <= EXCESS_TOL for dd, med in rows if dd >= d0):
                hw = d0
                break
        valid &= ~(d < hw)
        log(f"   saturated star at ({s[0]:.1f}, {s[1]:.1f}): mask half-width {hw}")
    return torch.from_numpy(valid), sat_light


class FullPsf:
    """The chosen PSF (core + wing) on the (2 radius + 1)^2 patch."""

    def __init__(self, model, wing_only=False, core_only=False):
        self.core = pf.SplineCore(model["core_coef"])
        self.w = model["wing"]
        self.RADIUS = model["psf_radius"]
        self.SIZE = 2 * self.RADIUS + 1
        self.wing_only, self.core_only = wing_only, core_only

    def render_many(self, locs):
        locs = np.asarray(locs, float)
        R = self.RADIUS
        org = np.floor(locs).astype(np.int64) - R
        g = np.arange(self.SIZE) + 0.5
        ur = (org[:, 0, None] + g[None] - locs[:, 0, None])[:, :, None]
        uc = (org[:, 1, None] + g[None] - locs[:, 1, None])[:, None, :]
        out = np.zeros((len(locs), self.SIZE, self.SIZE))
        if not self.core_only:
            out += pf.wing_value(self.w, np.hypot(ur, uc))
        if not self.wing_only:
            out += self.core.value(ur, uc)
        return out, org


def stars_near(rect, reach, version="law"):
    """The corrected catalog within `reach` of the region, in its coordinates."""
    c = truth.catalog(version)
    r0, r1, c0, c1 = rect
    tl = c["locs"] - np.array([r0, c0], dtype=np.float64)
    near = (tl[:, 0] > -reach) & (tl[:, 0] < r1 - r0 + reach) & (tl[:, 1] > -reach) & (tl[:, 1] < c1 - c0 + reach)  # fmt: skip
    return dict(locs=tl[near], flux=c["flux"][near], V=c["V"][near], sd=c["sd"][near])


def simulate(
    rect,
    world,
    seed,
    params,
    model,
    noiseless=False,
    sky=None,
    sat_by_mask=False,
    min_flux=None,
):
    """An image of the region's catalog under a world's assumptions.

    noiseless: return the expected image. sky: the pipeline sky over the
    region (default: read from the frame; needed when the region leaves it).
    sat_by_mask: which stars are saturated follows the pipeline's flags (the
    new preparation's rule) instead of V < 14 (the deployed one's).
    min_flux: leave out every unsaturated star fainter than this (r
    nanomaggies), wherever it is, with all its light."""
    sw = WORLDS[world]
    r0, r1, c0, c1 = rect
    H, W = r1 - r0, c1 - c0
    cpn = model["counts_per_nmgy"]
    to_dep = cpn / float(params["adu_per_nmgy"])  # r nanomaggies -> the deployed unit
    st = stars_near(rect, WING_REACH)
    locs, f = st["locs"], st["flux"]
    sat = np.nan_to_num(st["V"], nan=99.0) < common.SATURATION_MAG
    if sat_by_mask:  # the stars the new preparation treats as saturated
        sl, _ = saturated_table(model)
        fr = locs + np.array([r0, c0])
        sat = (np.abs(fr[:, None, :] - sl[None]).max(-1) < 1e-6).any(1) if len(sl) else np.zeros(len(fr), bool)  # fmt: skip
    if min_flux is not None:
        bright = sat | (f >= min_flux)
        st = {k: v[bright] for k, v in st.items()}
        locs, f, sat = locs[bright], f[bright], sat[bright]
    P = common.LATENT_PAD
    ring = (locs[:, 0] > -P) & (locs[:, 0] < H + P) & (locs[:, 1] > -P) & (locs[:, 1] < W + P)  # fmt: skip
    modelled = ~sat & ring & (f * to_dep >= params["flux_lower"])
    drawn = ~sat if sw["faint"] else modelled
    pix_index = np.arange(H * W).reshape(H, W)
    pr, pc = np.nonzero(np.ones((H, W), bool))
    one = np.ones(W)
    # (the deployed model's analytic PSF only where a world asks for it: a
    # cluster without that model has no parameters for it)
    psf = FullPsf(model) if sw["core"] else ph.AnalyticPsf(params, PSF_RADIUS)
    star = (ph.design(psf, locs[drawn], pix_index, one) @ (f[drawn] * cpn)).reshape(
        H, W
    )
    if sw["diffuse"]:
        if sky is None:
            _, sky = frame_crop(rect)
        bg = sky + model["background_offset"]
        un = ~sat
        wing_all = pf.radial_columns(pr, pc, locs[un], f[un] * cpn, exact=f[un] > pf.EXACT_FLUX) @ model["wing"]  # fmt: skip
        wing_in = ph.design(FullPsf(model, wing_only=True), locs[un], pix_index, one) @ (f[un] * cpn)  # fmt: skip
        star += (wing_all - wing_in).reshape(H, W)
        # saturated stars: full core (masked anyway)
        if sat.any():
            star += (ph.design(FullPsf(model, core_only=True), locs[sat], pix_index, one) @ (f[sat] * cpn)).reshape(H, W)  # fmt: skip
            # wing flux = catalog flux x the measured ratio, with its star-to-star scatter
            fr = locs[sat] + np.array([r0, c0])
            u = np.modf(
                np.abs(np.sin(fr[:, 0] * 12.9898 + fr[:, 1] * 78.233)) * 43758.5453
            )[0]
            kappa = model["sat_default"] * np.exp(model.get("sat_log_sd", 0.0) * ndtri(u.clip(0.02, 0.98)))  # fmt: skip
            star += (pf.radial_columns(pr, pc, locs[sat], kappa * f[sat] * cpn) @ model["wing"]).reshape(H, W)  # fmt: skip
    else:
        bg = np.full((H, W), float(params["background"]))
        # saturated stars exactly as the deployed model renders them
        _, sat_light = deployed_prep(torch.zeros(H, W), rect, params)
        star += sat_light.numpy().astype(np.float64)
    rate = bg + star
    if sw["noise"]:
        var = (
            rate / model["gain"]
            + model["dark_variance"]
            + (model["noise_c"] * star) ** 2
        )
    else:
        var = params["noise_additive"] + params["noise_multiplicative"] * rate
    if noiseless:
        return rate
    rng = np.random.default_rng(seed)
    return (rate + rng.standard_normal((H, W)) * np.sqrt(var)).astype(np.float32)


def truths(rect, seed=0):
    """Catalog stars within 16 pixels of the region, in r nanomaggies, under
    both conversions, and with the conversion's error added to the first (the
    reference for what a correct model would score against this truth).
    "old" is the truth used so far: V taken as r."""
    out = {}
    for v in truth.VERSIONS:
        st = stars_near(rect, 16, v)
        out[v] = dict(locs=st["locs"], flux=st["flux"], V=st["V"])
    st = stars_near(rect, 16, "law")
    rng = np.random.default_rng(seed)
    out["perturbed"] = dict(locs=st["locs"], flux=truth.perturbed(st["flux"], st["sd"], rng), V=st["V"])  # fmt: skip
    return out


def build(
    name, rect, params_name="params_broken", world=None, seed=0, allow_target=False
):
    """Make and save a dataset prepared as the deployed pipeline prepares the
    target. world None: the real image."""
    check_rect(rect, allow_target)
    params = common.load_params(params_name)
    model = pixel_model()
    if world is None:
        image = torch.from_numpy(frame_crop(rect)[0].astype(np.float32))
    else:
        image = torch.from_numpy(simulate(rect, world, seed, params, world_model()))
    valid, fixed = deployed_prep(image, rect, params)
    to_r = float(params["adu_per_nmgy"]) / model["counts_per_nmgy"]
    T = truths(rect, seed)
    # the old truth: the uncorrected catalog's V as r, in the deployed unit
    locs, mags, fluxes = common.hubble_catalog()
    tl = locs - np.array([rect[0], rect[2]], dtype=np.float64)
    H, W = image.shape
    near = (tl > -16).all(1) & (tl[:, 0] < H + 16) & (tl[:, 1] < W + 16)
    T["old"] = dict(locs=tl[near], flux=fluxes[near] * to_r, V=mags[near])
    d = dict(name=name, rect=rect, world=world, seed=seed, params=params_name, model="deployed",
             image=image, valid=valid, fixed_light=fixed.float(), psf_radius=PSF_RADIUS,
             truths=T, flux_to_r=to_r, flux_lower_r=float(params["flux_lower"]) * to_r)  # fmt: skip
    _save(d, name)
    return d


def _save(d, name):
    out = cluster.data("datasets")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{name}.pt")
    torch.save(d, path + ".tmp")
    os.replace(path + ".tmp", path)


def truth_keep(d, t):
    """Objects of inference among truth stars t: at least the prior's flux
    limit and, for the deployed preparation, not saturated by its rule (V <
    14). Under the new preparation saturated stars are those the pipeline
    flags; they sit on masked pixels and drop out with them."""
    keep = t["flux"] >= d["flux_lower_r"]
    if d.get("sat_rule", "V") == "V":
        keep &= ~(np.nan_to_num(t["V"], nan=99.0) < common.SATURATION_MAG)
    return keep


def residuals(d, params, drop):
    """Standardised residuals of a real dataset about its model's expected
    image for the corrected catalog (stars `drop` are in the fixed light)."""
    pm = common.make_pixel_model({**params, **d.get("params_override", {}), "psf_radius": d["psf_radius"]})  # fmt: skip
    t = d["truths"]["law"]
    locs, flux = t["locs"][~drop], t["flux"][~drop] / d["flux_to_r"]
    rate = (
        common.render_catalog(pm, locs, flux, tuple(d["image"].shape))
        + d["fixed_light"]
    )
    return (d["image"] - rate) / pm.variance(rate).sqrt()


def for_runner(d):
    """The dict study.run_one expects, with the "law" truth in the sampler's unit."""
    t = d["truths"]["law"]
    keep = truth_keep(d, t)
    return dict(
        images=d["image"][None], valid=d["valid"], fixed_light=d["fixed_light"],
        locs=torch.as_tensor(t["locs"][keep], dtype=torch.float32)[None],
        fluxes=torch.as_tensor(t["flux"][keep] / d["flux_to_r"], dtype=torch.float32)[None],
        psf_radius=d["psf_radius"],
    )  # fmt: skip


# ---------------------------------------------------------------------------
# The new model's preparation (step D): masks from the pipeline's flags, and a
# fixed-light image for what the sampler's sources do not carry: the light of
# every star beyond its PSF patch and the light of the saturated stars. It is
# computed from the image itself, without the catalog.
PAD = 170  # surroundings needed for the wings, pixels
SAT_CORE, BAD_GROW = 10, 2  # as in the analysis the model was fitted on


def patch_radius():
    """The sampler's PSF patch radius for this cluster, if its definition sets
    one shorter than the fitted model's (PSF_RADIUS); otherwise None."""
    return getattr(cluster.field(), "PSF_RADIUS", None)


def wing_kernel(model, pad=PAD, radius=None):
    """PSF beyond the patch, at integer offsets: [2 pad - 1, 2 pad - 1].

    radius: the sampler's patch radius if it is shorter than the fitted
    model's (default: the model's). The kernel then also holds the model's
    PSF (core and wing) between the two radii."""
    R = model["psf_radius"]
    k = pad - 1
    yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
    out = pf.wing_value(model["wing"], np.hypot(yy, xx))
    out[(np.abs(yy) <= R) & (np.abs(xx) <= R)] = 0.0
    if radius is not None and radius != R:
        if not 0 < radius < R:
            raise ValueError("the patch radius must be shorter than the model's")
        patch = FullPsf(model).render_many(np.array([[0.5, 0.5]]))[0][0]
        py, px = np.mgrid[-R : R + 1, -R : R + 1]
        patch = np.where((np.abs(py) <= radius) & (np.abs(px) <= radius), 0.0, patch)
        out[k - R : k + R + 1, k - R : k + R + 1] = patch
    return out


def star_light(model, locs, shape):
    """Unit-flux light of stars over an image, patch and far wing: [n, H, W]."""
    H, W = shape
    pix_index = np.arange(H * W).reshape(H, W)
    pr, pc = np.nonzero(np.ones((H, W), bool))
    one = np.ones(W)
    out = []
    for loc in np.asarray(locs, float):
        a = np.asarray(ph.design(FullPsf(model), loc[None], pix_index, one).todense()).ravel()  # fmt: skip
        inn = np.asarray(ph.design(FullPsf(model, wing_only=True), loc[None], pix_index, one).todense()).ravel()  # fmt: skip
        far = pf.radial_columns(pr, pc, loc[None], np.ones(1)) @ model["wing"]
        out.append((a + far - inn).reshape(H, W))
    return np.array(out).reshape(-1, H, W)


def saturated_table(model, version="law"):
    """The saturated stars and the flux their wings carry (nanomaggies):
    catalog stars brighter than V = 15 within 3 pixels of a region of the
    pipeline's SATUR mask, at the measured ratio of wing flux to catalog flux
    (fit_pixel_model.py). As in the deployed preparation, the fluxes of these
    stars are taken as known; they are not objects of inference. Flagged
    regions without a catalog star carry no measurable wing light and are
    only masked. Returns (locs [m, 2] frame, flux [m])."""
    from scipy import ndimage

    sat = ndimage.binary_dilation(sdss.load_fpm("SATUR"), iterations=3)
    c = truth.catalog(version)
    i, j = np.floor(c["locs"]).astype(int).T
    ok = (i >= 0) & (i < sat.shape[0]) & (j >= 0) & (j < sat.shape[1]) & (np.nan_to_num(c["V"], nan=99.0) < 15)  # fmt: skip
    ok[ok] = sat[i[ok], j[ok]]
    return c["locs"][ok], model["sat_default"] * c["flux"][ok]


def new_prep(
    image,
    sky,
    sat,
    bad,
    model,
    sat_locs=None,
    sat_flux=None,
    pad=PAD,
    iters=3,
    radius=None,
):
    """Valid pixels, fixed light and background level for the new model.

    image, sky [H + 2 pad, W + 2 pad] (counts; the region with its
    surroundings), sat, bad: the pipeline's SATUR and INTERP | CR flags
    there; sat_locs (in the padded image's coordinates), sat_flux
    (nanomaggies): the saturated stars.

    The fixed light is what the sampler's sources do not carry: the pipeline
    sky's variation about the background level, the saturated stars, and the
    light of every other star beyond its PSF patch. The last is computed from
    the image itself: star light D = image - background - fixed light (zero on
    masked pixels) convolved with the PSF beyond the patch, iterated.

    radius: the sampler's patch radius, if shorter than the model's (see
    wing_kernel).

    Returns (valid [H, W] bool, fixed light [H, W] above the background level,
    background level, parts)."""
    from scipy import ndimage, signal

    Hp, Wp = image.shape
    inner = (slice(pad, Hp - pad), slice(pad, Wp - pad))
    level = float(np.median(sky[inner]) + model["background_offset"])
    B = level + (sky - np.median(sky[inner]))
    valid = ~ndimage.binary_dilation(sat, iterations=SAT_CORE) & ~ndimage.binary_dilation(bad, iterations=BAD_GROW)  # fmt: skip
    satl = np.zeros((Hp, Wp))
    if sat_locs is not None and len(sat_locs):
        near = (sat_locs[:, 0] > -pad) & (sat_locs[:, 0] < Hp + pad) & (sat_locs[:, 1] > -pad) & (sat_locs[:, 1] < Wp + pad)  # fmt: skip
        L = star_light(model, sat_locs[near], (Hp, Wp))
        satl = np.tensordot(sat_flux[near] * model["counts_per_nmgy"], L, 1)
    K = wing_kernel(model, pad, radius)
    Wl = np.zeros((Hp, Wp))
    for _ in range(iters):
        D = np.where(valid, image - B - Wl - satl, 0.0)
        Wl = signal.fftconvolve(D, K, mode="same")
    fixed = (B - level) + Wl + satl
    return valid[inner], fixed[inner], level, dict(wing=Wl[inner], sat=satl[inner])


def padded(rect, pad=PAD):
    return (rect[0] - pad, rect[1] + pad, rect[2] - pad, rect[3] + pad)


def frame_padded(rect, model, params, pad=PAD, allow_target=False):
    """The frame around a region with its flags. Pixels off the frame, and
    (unless allow_target) pixels of the frozen target and its gap, are
    replaced by the noise-free image the catalog predicts."""
    F = sdss.load_frame()
    R, C = F["counts"].shape
    r0, r1, c0, c1 = padded(rect, pad)
    rr, cc = np.mgrid[r0:r1, c0:c1]
    on = (rr >= 0) & (rr < R) & (cc >= 0) & (cc < C)
    ri, ci = rr.clip(0, R - 1), cc.clip(0, C - 1)
    image, sky = (
        F["counts"][ri, ci].astype(np.float64),
        F["sky"][ri, ci].astype(np.float64),
    )
    sat = sdss.load_fpm("SATUR")[ri, ci] & on
    bad = (sdss.load_fpm("INTERP") | sdss.load_fpm("CR"))[ri, ci] & on
    hide = ~on
    if not allow_target:
        hide |= rg.forbidden()[ri, ci] & on
    if hide.any():
        pred = simulate((r0, r1, c0, c1), "on", 0, params, model, noiseless=True, sky=sky, sat_by_mask=True)  # fmt: skip
        image = np.where(hide, pred, image)
        sat, bad = sat & ~hide, bad & ~hide
    return image, sky, sat, bad


def build_new(
    name,
    rect,
    world=None,
    seed=0,
    allow_target=False,
    params_name="params_r",
    min_flux=None,
    psf_radius=None,
):
    """A dataset prepared for the new model (real image, or a simulated world
    rendered with its surroundings; min_flux as in simulate). psf_radius: the
    sampler's patch radius, if shorter than the fitted model's (default: the
    cluster's PSF_RADIUS, if it sets one)."""
    if psf_radius is None:
        psf_radius = patch_radius()
    check_rect(rect, allow_target)
    model = pixel_model()
    params = common.load_params(params_name)
    # the deployed model's parameters, for the simulated worlds that use them;
    # a cluster without that model simulates under the fitted one alone
    old = common.load_params("params_broken" if os.path.exists(cluster.data("params_broken.pkl")) else params_name)  # fmt: skip
    image, sky, sat, bad = frame_padded(rect, model, old, allow_target=allow_target)
    if world is not None:
        image = simulate(padded(rect), world, seed, old, world_model(), sky=sky, sat_by_mask=True, min_flux=min_flux).astype(np.float64)  # fmt: skip
    sl, sf = saturated_table(model)
    origin = np.array([rect[0] - PAD, rect[2] - PAD], dtype=np.float64)
    valid, fixed, level, info = new_prep(image, sky, sat, bad, model, sl - origin, sf, radius=psf_radius)  # fmt: skip
    inner = (slice(PAD, -PAD), slice(PAD, -PAD))
    d = dict(name=name, rect=rect, world=world, seed=seed, params=params_name, model="new",
             image=torch.from_numpy(image[inner].astype(np.float32)), valid=torch.from_numpy(valid),
             fixed_light=torch.from_numpy(fixed.astype(np.float32)), psf_radius=psf_radius or model["psf_radius"],
             truths=truths(rect, seed), flux_to_r=1.0, flux_lower_r=float(params["flux_lower"]),
             params_override=dict(background=level), sat_rule="mask", prep=info)  # fmt: skip
    _save(d, name)
    return d


def render_new(locs, flux, shape, model, level, rng, known=None):
    """An image of stars under the new model: PSF patch, light beyond the
    patch, constant background, the model's noise. known: optional light
    [H, W] of further stars (the saturated ones), in counts."""
    H, W = shape
    cpn = model["counts_per_nmgy"]
    pix_index = np.arange(H * W).reshape(H, W)
    pr, pc = np.nonzero(np.ones((H, W), bool))
    one = np.ones(W)
    star = ph.design(FullPsf(model), locs, pix_index, one) @ (flux * cpn)
    star += (
        pf.radial_columns(pr, pc, locs, flux * cpn, exact=flux > pf.EXACT_FLUX)
        @ model["wing"]
    )
    star -= ph.design(FullPsf(model, wing_only=True), locs, pix_index, one) @ (
        flux * cpn
    )
    star = star.reshape(H, W)
    if known is not None:
        star = star + known
    rate = level + star
    var = rate / model["gain"] + model["dark_variance"] + (model["noise_c"] * star) ** 2
    return rate + rng.standard_normal((H, W)) * np.sqrt(var), star


def build_synthetic(
    name,
    seed,
    shape=(64, 64),
    tile=16,
    params_name="params_r",
    save=True,
    slot_density=None,
    latent_pad=None,
    psf_radius=None,
    count_prior="binomial",
):
    """A synthetic image from the new model and its prior (no
    misspecification, except what the preparation itself introduces): the
    region and its latent ring from the sampler's slot prior, the surroundings
    from a Poisson field with the same density and flux law, no saturated
    stars. Prepared exactly like a real region.

    slot_density (slots per square pixel; default study.SLOT_DENSITY) and
    latent_pad (how far beyond the image the slot prior reaches; default
    common.LATENT_PAD) set the slot prior the sources are drawn from.
    psf_radius: the sampler's patch radius, if shorter than the fitted
    model's (default: the cluster's PSF_RADIUS, if it sets one); the image is
    the same, and the light between the two radii moves from the sampler's
    sources to the fixed light.
    count_prior: the slot prior's count distribution, "binomial" or "poisson"
    (smcdet/cells.py); with "poisson" the sources of the region, its ring and
    the surroundings are one Poisson field (up to the slots' truncation)."""
    if psf_radius is None:
        psf_radius = patch_radius()
    from messier_shared.simulate import flux_kwargs, make_layout
    from smcdet.distributions import TruncatedBrokenPareto
    from smcdet.prior import CellPrior
    from messier_shared.study import SLOT_DENSITY

    model = pixel_model()
    params = common.load_params(params_name)
    H, W = shape
    density = SLOT_DENSITY if slot_density is None else slot_density
    P = common.LATENT_PAD if latent_pad is None else latent_pad
    layout = make_layout(params, H, W, tile, round(density * tile * tile), pad=P, count_prior=count_prior)  # fmt: skip
    g = layout.global_slots()
    low, high = g.low_high()
    count = {k: v[None] for k, v in g.prior_kwargs().items()}
    prior = CellPrior(low[None], high[None], **flux_kwargs(params), **count)
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    locs, fluxes = prior.sample(1)
    rng = np.random.default_rng(seed)
    area = (H + 2 * PAD) * (W + 2 * PAD)
    n = rng.poisson(params["counts_rate"] * area)
    ol = np.column_stack([rng.uniform(-PAD, H + PAD, n), rng.uniform(-PAD, W + PAD, n)])
    out = ~((ol[:, 0] > -P) & (ol[:, 0] < H + P) & (ol[:, 1] > -P) & (ol[:, 1] < W + P))
    of = TruncatedBrokenPareto(params["flux_alpha"], params["flux_lower"], params["flux_upper"], params["flux_alpha2"], params["flux_break"]).sample([n]).cpu().numpy().astype(np.float64)  # fmt: skip
    torch.random.set_rng_state(state)
    on = fluxes[0, 0] > 0
    tl, tf = locs[0, 0][on].cpu().numpy().astype(np.float64), fluxes[0, 0][on].cpu().numpy().astype(np.float64)  # fmt: skip
    al, af = np.concatenate([tl, ol[out]]), np.concatenate([tf, of[out]])
    level = float(params["background"])
    image, _ = render_new(al + PAD, af, (H + 2 * PAD, W + 2 * PAD), model, level, rng)
    sky = np.full(image.shape, level - model["background_offset"])
    none = np.zeros(image.shape, bool)
    valid, fixed, lv, info = new_prep(image, sky, none, none, model, radius=psf_radius)
    # what the preparation should have found: the light beyond the patch
    inner = (slice(PAD, -PAD), slice(PAD, -PAD))
    d = dict(name=name, rect=None, world="synthetic", seed=seed, params=params_name, model="new",
             image=torch.from_numpy(image[inner].astype(np.float32)), valid=torch.from_numpy(valid),
             fixed_light=torch.from_numpy(fixed.astype(np.float32)), psf_radius=psf_radius or model["psf_radius"],
             truths=dict(law=dict(locs=tl, flux=tf, V=np.full(len(tf), np.nan))), flux_to_r=1.0, slot_density=density, latent_pad=P, count_prior=count_prior,
             flux_lower_r=float(params["flux_lower"]), params_override=dict(background=lv), sat_rule="mask", prep=info)  # fmt: skip
    if save:
        _save(d, name)
    return d
