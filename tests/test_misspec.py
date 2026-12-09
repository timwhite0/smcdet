"""Tests of the misspecification study's tools (experiments/m71region):
the pixel partition and its guard, the SDSS frame reader, and the forced
photometry (recovery of fluxes, a common position shift and tied-group
scales on simulated images with the instrument's noise)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "experiments", "m71region")
)

import photometry as ph  # noqa: E402
import regions as rg  # noqa: E402
import sdss  # noqa: E402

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
