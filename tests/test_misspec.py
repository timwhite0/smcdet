"""Tests of the misspecification study's tools (experiments/m71):
the pixel partition and its guard, the SDSS frame reader, and the forced
photometry (recovery of fluxes, a common position shift and tied-group
scales on simulated images with the instrument's noise)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

from messier_shared import cluster  # noqa: E402

# the partition and frame-reader tests use the M71 frame and catalog
cluster.use(os.path.join(os.path.dirname(__file__), "..", "experiments", "m71"))

from messier_shared import photometry as ph  # noqa: E402
from messier_shared import regions as rg  # noqa: E402
from messier_shared import sdss  # noqa: E402

GAIN, DARK = 4.72, 1.3225
R, C = 150, 140


def test_partition_excludes_target_and_gap():
    out, forb = rg.outside(), rg.forbidden()
    r0, r1, c0, c1 = rg.TEST
    assert not (out & forb).any()
    assert forb[r0:r1, c0:c1].all()
    assert forb[r0 - rg.GAP : r1 + rg.GAP, c0 - rg.GAP : c1 + rg.GAP].all()
    assert not forb[r0 - rg.GAP - 1, c0] and not forb[r0, c1 + rg.GAP]
    rg.check_allowed(out)
    bad = out.copy()
    bad[r0 - 1, c0] = True  # one pixel of the gap
    with pytest.raises(Exception):
        rg.check_allowed(bad)


def test_frame_counts_and_psf():
    F = sdss.load_frame()
    back = (F["counts"] - F["sky"]) * F["calib"][None, :]
    assert np.allclose(back, F["nmgy"], atol=1e-4)
    kl = sdss.KLPsf()
    assert abs(kl.at(1000, 1800).sum() - 1) < 1e-6
    patch, origin = kl.render(1000.3, 1800.9)
    yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    cy = (patch * yy).sum() / patch.sum() + origin[0] + 0.5
    cx = (patch * xx).sum() / patch.sum() + origin[1] + 0.5
    ref = kl.at(1000, 1800)
    y0, x0 = np.mgrid[0:51, 0:51]
    # the PSF's own centroid offset from its central pixel carries over
    assert abs(cy - 1000.3 - ((ref * y0).sum() - 25)) < 0.03
    assert abs(cx - 1800.9 - ((ref * x0).sum() - 25)) < 0.03


@pytest.fixture(scope="module")
def sim():
    rng = np.random.default_rng(0)
    n = 160
    locs = np.stack([rng.uniform(-8, R + 8, n), rng.uniform(-8, C + 8, n)], -1)
    flux = 10 ** rng.uniform(0.3, 2.5, n)
    psf = ph.KLPsfRenderer()
    sky = np.full((R, C), 104.2)
    calib = np.full(C, 1 / 204.5)
    full = np.arange(R * C).reshape(R, C)
    mask = np.zeros((R, C), bool)
    mask[26:-26, 26:-26] = True
    ins = (np.abs(locs[:, 0] - R / 2) < R / 2 - 36) & (np.abs(locs[:, 1] - C / 2) < C / 2 - 36)  # fmt: skip

    def image(at, fl, seed):
        rate = (ph.design(psf, at, full, calib) @ fl).reshape(R, C) + sky
        noise = np.random.default_rng(seed).normal(size=(R, C))
        return rate + noise * np.sqrt(rate / GAIN + DARK)

    return dict(n=n, locs=locs, flux=flux, psf=psf, sky=sky, calib=calib, mask=mask, ins=ins, image=image)  # fmt: skip


def fit(s, counts, locs, **kw):
    kw.setdefault("free", np.ones(s["n"], bool))
    return ph.forced_photometry(counts, s["sky"], s["calib"], GAIN, DARK, s["mask"], locs, s["psf"], fixed_flux=s["flux"], **kw)  # fmt: skip


def test_fluxes_unbiased_with_honest_errors(sim):
    z = []
    for seed in range(4):
        o = fit(sim, sim["image"](sim["locs"], sim["flux"], seed), sim["locs"])
        Aw = o["A"][:, o["free"]].multiply(1 / np.sqrt(o["var"])[:, None]).tocsr()
        se = np.sqrt(np.diag(np.linalg.inv((Aw.T @ Aw).toarray())))
        z.append(((o["flux"] - sim["flux"])[o["free"]] / se)[sim["ins"][o["free"]]])
        assert abs(o["background"][0]) < 0.3
    z = np.concatenate(z)
    assert len(z) > 100
    assert abs(z.mean()) < 4 / np.sqrt(len(z))
    assert 0.85 < z.std() < 1.15


def test_common_shift_recovered(sim):
    true = np.array([0.10, -0.05])
    sel = sim["ins"] & (sim["flux"] > 30)
    o = fit(sim, sim["image"](sim["locs"] + true, sim["flux"], 1), sim["locs"], shift=sel)  # fmt: skip
    s = o["shift"][sel]
    assert sel.sum() > 10
    assert np.all(np.abs(np.median(s, 0) - true) < 0.02)


def test_tied_group_scales_recovered(sim):
    group = np.where(np.arange(sim["n"]) % 2 == 0, 0, 1)
    scale = np.array([1.3, 0.7])
    counts = sim["image"](sim["locs"], sim["flux"] * scale[group], 2)
    o = fit(sim, counts, sim["locs"], free=np.zeros(sim["n"], bool), tied=group)
    assert np.all(np.abs(o["scale"][:2] - scale) < 0.03)


# ---- pixel-model fitting (pixfit.py) and the truth conversion (truth.py)
from messier_shared import pixfit as pf  # noqa: E402
from messier_shared import truth  # noqa: E402


def test_spline_core_matches_psf_image_and_its_design():
    kl = sdss.KLPsf()
    img = kl.at(1000, 1800)
    sc = pf.SplineCore.from_image(img, 12)
    assert np.abs(pf.psf_patch(sc, None, 12) - img[13:38, 13:38]).max() < 1e-4
    rng = np.random.default_rng(0)
    locs = np.column_stack([rng.uniform(5, 55, 6), rng.uniform(5, 65, 6)])
    fl = rng.uniform(1, 5, 6)
    pix_index = np.arange(60 * 70).reshape(60, 70)
    D = pf.core_design(pix_index, locs, fl, 12)
    A = ph.design(sc, locs, pix_index, np.ones(70))
    assert np.abs(D @ sc.coef.ravel() - A @ fl).max() < 1e-12


def test_radial_columns_match_the_profile():
    rng = np.random.default_rng(1)
    pr, pc = np.nonzero(np.ones((60, 70), bool))
    locs = np.column_stack([rng.uniform(5, 55, 6), rng.uniform(5, 65, 6)])
    fl = rng.uniform(1, 5, 6)
    w = np.exp(-np.arange(len(pf.KNOTS) - 1) / 3.0) * 1e-5
    direct = sum(f * pf.wing_value(w, np.hypot(pr + 0.5 - r, pc + 0.5 - c)) for (r, c), f in zip(locs, fl))  # fmt: skip
    assert np.abs(pf.radial_columns(pr, pc, locs, fl) @ w - direct).max() < 1e-12
    centred = np.floor(locs) + 0.5  # the grid path rounds positions to pixel centres
    a = pf.radial_columns(pr, pc, centred, fl)
    b = pf.radial_columns(pr, pc, centred, fl, exact=np.zeros(6, bool))
    assert np.abs(a - b).max() < 1e-9 * np.abs(a).max()


def test_noise_parameters_recovered():
    rng = np.random.default_rng(2)
    n = 100000
    star = 10 ** rng.uniform(0, 4, n)
    rate = star + 100
    v = pf.variance(rate, star, GAIN, DARK, 3.0, 0.04)
    f = pf.fit_noise(rng.standard_normal(n) * np.sqrt(v), rate, star, GAIN, DARK, "floor+prop")  # fmt: skip
    assert abs(f["s0"] - 3.0) < 0.15 and abs(f["c"] - 0.04) < 0.002
    f = pf.fit_noise(rng.standard_t(5, n) * np.sqrt(v), rate, star, GAIN, DARK, "t")
    assert abs(f["c"] - 0.04) < 0.003 and 4.3 < f["nu"] < 5.8


def test_empirical_psf_recovered_on_a_simulated_image():
    """An image simulated with a distorted PSF plus a wing: starting from the
    undistorted PSF and catalog positions with errors, the alternating fit
    must recover the PSF, the fluxes and the background."""
    rng = np.random.default_rng(0)
    R_ = C_ = 200
    base = sdss.KLPsf().at(1000, 1800)
    yy, xx = np.mgrid[-25:26, -25:26]
    dist = base * (1 + 0.5 * xx * yy / (1 + xx**2 + yy**2))
    w_true = 40e-6 * (pf.KNOTS[1:] / 9.0) ** -2.5
    ct = pf.SplineCore.from_image(dist, 9)
    tot = pf.psf_patch(ct, w_true, 16).sum()
    ct, w_true = pf.SplineCore(ct.coef / tot), w_true / tot
    n = 300
    locs = np.column_stack([rng.uniform(-20, R_ + 20, n), rng.uniform(-20, C_ + 20, n)])
    flux = 10 ** rng.uniform(-0.3, 3.2, n)
    pix = np.ones((R_, C_), bool)
    pr, pc = np.nonzero(pix)
    calib = np.full(C_, 1 / 204.5)
    star = ph.design(ct, locs, np.arange(R_ * C_).reshape(R_, C_), calib) @ flux
    star = star + pf.radial_columns(pr, pc, locs, flux * 204.5) @ w_true
    sky = np.full((R_, C_), 104.0)
    rate = star.reshape(R_, C_) + sky + 7.0
    counts = rate + rng.standard_normal((R_, C_)) * np.sqrt(rate / GAIN + DARK)
    S = dict(F=dict(counts=counts, sky=sky, calib=calib, gain=GAIN, dark_variance=DARK))
    T = dict(locs=locs + rng.normal(0, 0.04, (n, 2)), guess=flux * np.exp(rng.normal(0, 0.1, n)), saturated=np.zeros(n, bool))  # fmt: skip
    tied, free, shift = np.where(flux < 2, 0, -1), flux >= 2, flux > 50
    core0 = pf.SplineCore.from_image(base, 9)
    core, w, l2 = pf.fit_empirical(S, T, core0, pix, free, tied, shift, rounds=3, log=lambda *a: None)  # fmt: skip
    pt, pe, p0 = (pf.psf_patch(c, ww, 16) for c, ww in ((ct, w_true), (core, w), (core0, None)))  # fmt: skip
    assert np.abs(p0 - pt).max() / pt.max() > 0.05  # the start is far off
    assert np.abs(pe - pt).max() / pt.max() < 0.01
    o = pf.fit_fluxes(S, T, core, w, pix, free, tied, locs=l2)
    s = free & (flux > 20) & (np.abs(locs - R_ / 2) < R_ / 2 - 30).all(1)
    assert abs(np.median(o["flux"][s] / flux[s]) - 1) < 0.005
    assert abs(o["block_bg"][0] - 7.0) < 0.5


def test_truth_conversion_versions():
    L = dict(intercept=0.35, slope=-0.4, cap=1.7, colour_range=[0.46, 2.35], intrinsic_sd=0.035)  # fmt: skip
    V, VI = np.full(4, 20.0), np.array([0.2, 1.0, 2.0, 3.0])
    a, b = truth.r_mag(V, VI, "law", L), truth.r_mag(V, VI, "capped", L)
    assert np.allclose(a, 20 + 0.35 - 0.4 * np.array([0.46, 1.0, 2.0, 2.35]))
    assert np.allclose(b, 20 + 0.35 - 0.4 * np.array([0.46, 1.0, 1.7, 1.7]))
    with pytest.raises(ValueError):
        truth.r_mag(V, VI, "other", L)


# ---- the sampler's tabulated pixel model (smcdet.tempered.TabulatedPixelModel)
import torch  # noqa: E402

from smcdet.tempered import TabulatedPixelModel  # noqa: E402


def _tabulated(radius=16):
    rng = np.random.default_rng(3)
    img = sdss.KLPsf().at(1000, 1800)
    table = pf.SplineCore.from_image(img, radius + 4).coef
    table = table * (1 + 0.05 * rng.standard_normal(table.shape))  # no symmetry
    pm = TabulatedPixelModel(100.0, 204.5, table, radius, GAIN, DARK, 0.025)
    return pm, pf.SplineCore(table)


def test_tabulated_psf_matches_the_spline():
    pm, ref = _tabulated()
    rng = np.random.default_rng(4)
    locs = rng.uniform(20, 40, (7, 2))
    locs[0] = [30.0, 25.0]  # on a pixel edge
    flux = rng.uniform(1, 50, 7)
    h, w = 37, 52
    origin = np.array([[5, 3]] * 7) + rng.integers(-3, 4, (7, 2))
    out = pm.contribution_flat(torch.tensor(locs, dtype=torch.float32), torch.tensor(flux, dtype=torch.float32), torch.tensor(origin, dtype=torch.float32), h, w).numpy()  # fmt: skip
    R = pm.psf_radius
    for k in range(7):
        rows, cols = origin[k, 0] + np.arange(h), origin[k, 1] + np.arange(w)
        val = ref.value((rows + 0.5 - locs[k, 0])[:, None], (cols + 0.5 - locs[k, 1])[None, :])  # fmt: skip
        inside = (np.abs(rows - np.floor(locs[k, 0])) <= R)[:, None] & (np.abs(cols - np.floor(locs[k, 1])) <= R)[None, :]  # fmt: skip
        want = 204.5 * flux[k] * val * inside
        assert np.abs(out[k] - want).max() < 2e-5 * want.max()
        assert (out[k][~inside] == 0).all()


def test_tabulated_variance_and_loglik():
    pm, _ = _tabulated(8)
    rate = torch.tensor([[[[100.0, 600.0]]]])
    v = pm.variance(rate)
    want = [100 / GAIN + DARK, 600 / GAIN + DARK + (0.025 * 500) ** 2]
    assert torch.allclose(v.flatten(), torch.tensor(want), rtol=1e-6)
    image = torch.tensor([[[103.0, 580.0]]])
    ll = pm.loglik(image, rate)
    ref = sum(-0.5 * ((x - r) ** 2 / s + np.log(2 * np.pi * s)) for x, r, s in zip([103.0, 580.0], [100.0, 600.0], want))  # fmt: skip
    assert abs(ll.item() - ref) < 1e-4


def _row_model(radius=16):
    """A fitted-model dict whose PSF depends on the row, and the sampler's
    parameters for it (as fit_pixel_model.py and fit_prior.py make them)."""
    from scipy import ndimage

    core = pf.SplineCore.from_image(sdss.KLPsf().at(1000, 1800), 9)
    w = 1e-5 * np.exp(-pf.KNOTS[1:] / 20)
    table = ndimage.spline_filter(pf.psf_patch(core, w, radius + 4), order=3, mode="mirror")  # fmt: skip
    theta = np.array([[0.01, -0.03, 0.02], [-0.02, 0.04, 0.01], [0.015, 0.02, -0.03]])
    model = dict(psf_table=table, core_coef=core.coef, wing=w, psf_radius=radius, psf_row=dict(theta=theta, range=(820.0, 1340.0, 1080.0, 260.0)))  # fmt: skip
    return model


def test_row_dependent_psf_with_zero_coefficients_is_the_single_psf():
    model = _row_model()
    rt = pf.row_tables(model)
    one = TabulatedPixelModel(100.0, 204.5, model["psf_table"], 16, GAIN, DARK, 0.025)
    zero = TabulatedPixelModel(100.0, 204.5, model["psf_table"], 16, GAIN, DARK, 0.025, **dict(rt, psf_row_coef=0 * rt["psf_row_coef"]), psf_row_offset=900.0)  # fmt: skip
    torch.manual_seed(0)
    locs = torch.rand(50, 2) * 60 - 5
    flux = torch.rand(50) * 30
    origin = (locs.floor() - 9).clone()
    a = one.contribution_flat(locs, flux, origin, 24, 30)
    b = zero.contribution_flat(locs, flux, origin, 24, 30)
    assert torch.equal(a, b)
    assert pf.row_tables(dict(model, psf_row=None)) is None


def test_row_dependent_psf_matches_the_fitted_core():
    model = _row_model()
    row0 = 880.0  # frame row of the image's first row
    one = TabulatedPixelModel(100.0, 204.5, model["psf_table"], 16, GAIN, DARK, 0.025)
    pm = TabulatedPixelModel(100.0, 204.5, model["psf_table"], 16, GAIN, DARK, 0.025, **pf.row_tables(model), psf_row_offset=row0)  # fmt: skip
    core = pf.model_core(model, row0)
    rng = np.random.default_rng(5)
    # rows inside the range, beyond both of its ends, and on a pixel edge
    locs = np.column_stack([rng.uniform(-80, 480, 40), rng.uniform(0, 60, 40)])
    locs[0] = [30.0, 25.0]
    flux = rng.uniform(1, 50, 40)
    P = 33
    org = np.floor(locs) - 16
    args = (torch.tensor(locs, dtype=torch.float32), torch.tensor(flux, dtype=torch.float32), torch.tensor(org, dtype=torch.float32), P, P)  # fmt: skip
    got = (pm.contribution_flat(*args) - one.contribution_flat(*args)).numpy()
    amp = core.amplitudes(locs[:, 0])
    x = (np.clip(locs[:, 0] + row0, 820, 1340) - 1080) / 260
    assert np.allclose(amp, np.stack([x**0, x, x * x], -1) @ model["psf_row"]["theta"].T)  # fmt: skip
    assert (x == x.min()).sum() > 1 and (x == x.max()).sum() > 1  # both ends clamped
    full, single = core.render_many(locs)[0], core.base.render_many(locs)[0]
    h = (P - core.SIZE) // 2
    want = np.zeros((40, P, P))
    want[:, h : h + core.SIZE, h : h + core.SIZE] = full - single
    want *= (204.5 * flux)[:, None, None]
    peak = 204.5 * flux * single.max((1, 2))
    assert (np.abs(got - want).max((1, 2)) < 3e-5 * peak).all()
    assert np.abs(want).max() > 0.01 * peak.max()  # the row terms are not negligible
    # every row's PSF keeps the flux: the terms sum to (nearly) zero
    assert np.abs((full - single).sum((1, 2))).max() < 2e-4
    # the core at one row, as a spline of its own
    k = 7
    assert np.allclose(core.at(locs[k, 0]).render_many(locs[[k]])[0][0], full[k])


def test_preparation_reads_the_light_on_masked_pixels():
    """The light beyond the PSF patch (regions_data.new_prep): without masks
    the rules agree exactly; with masks, taking the star light from masked
    pixels that have counts recovers what counting them as zero loses."""
    from messier_shared import regions_data as rd

    m = _row_model()
    m["wing"] = 2 * m["wing"]  # a few per cent of the light beyond the patch
    model = dict(m, psf_row=None, background_offset=2.0, counts_per_nmgy=200.0, gain=GAIN, dark_variance=DARK, noise_c=0.02)  # fmt: skip
    S = 48 + 2 * rd.PAD
    rng = np.random.default_rng(6)
    n = 2500
    locs, flux = rng.uniform(0, S, (n, 2)), rng.pareto(1.2, n) + 0.5
    # bright stars in the margin of a saturated block beside the region
    block = (slice(rd.PAD + 10, rd.PAD + 14), slice(rd.PAD - 30, rd.PAD - 26))
    extra = np.array([rd.PAD + 12.3, rd.PAD - 28.4]) + 6.5 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1.0]])  # fmt: skip
    locs, flux = (
        np.concatenate([locs, extra]),
        np.concatenate([flux, np.full(4, 2000.0)]),
    )
    level = 150.0
    image, star = rd.render_new(locs, flux, (S, S), model, level, rng)
    pix_index = np.arange(S * S).reshape(S, S)
    patch = (ph.design(rd.FullPsf(model), locs, pix_index, np.ones(S)) @ (flux * 200.0)).reshape(S, S)  # fmt: skip
    inner = (slice(rd.PAD, -rd.PAD), slice(rd.PAD, -rd.PAD))
    truth = (star - patch)[inner]
    sky = np.full((S, S), level - 2.0)
    none = np.zeros((S, S), bool)
    out = {k: rd.new_prep(image, sky, none, none, model, masked_light=k) for k in ("zero", "mean", "image")}  # fmt: skip
    assert all(v[0].all() and v[2] == level for v in out.values())
    assert np.array_equal(out["zero"][1], out["image"][1]) and np.array_equal(out["zero"][1], out["mean"][1])  # fmt: skip
    base = np.abs(out["image"][1] - truth).mean()
    assert truth.mean() > 0.5 and base < 0.15 * truth.mean()
    # a background level given from outside moves the star light by the change
    up = rd.new_prep(image, sky, none, none, model, level=level - 5.0)
    assert up[2] == level - 5.0 and (up[1] > out["image"][1]).all()
    # saturated pixels beside the region: their margin is masked but has counts
    sat = none.copy()
    sat[block] = True
    bad = none.copy()
    bad[rd.PAD + 30, rd.PAD + 60 : rd.PAD + 90] = True
    masked = rg.masked(sat, bad)
    assert masked.mean() > 0.002 and rg.corrupt(sat, bad).sum() < masked.sum() / 2
    assert masked[tuple(np.floor(extra).astype(int).T)].all()
    assert not rg.corrupt(sat, bad)[tuple(np.floor(extra).astype(int).T)].any()
    err = {}
    for k in ("zero", "image"):
        valid, fixed, lv, _ = rd.new_prep(image, sky, sat, bad, model, masked_light=k)
        assert np.array_equal(valid, ~masked[inner])
        err[k] = (fixed - truth)[valid].mean()
    free = (out["image"][1] - truth)[~masked[inner]].mean()  # the error without masks
    assert err["zero"] < free - 0.3  # the bright stars' light beyond the patch is lost
    assert abs(err["image"] - free) < 0.1 * abs(err["zero"] - free)
