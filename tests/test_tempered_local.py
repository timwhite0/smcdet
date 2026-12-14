"""LocalTemperedSMC scores each move on the pixels it changes; its kernel is
TemperedSMC's. In double precision the two give the same draws from the same
random numbers."""

import pytest
import torch

import smcdet.checkerboard as cb
from smcdet.cells import TileLayout
from smcdet.prior import CellPrior
from smcdet.tempered import PixelModel, PixelTerm, TemperedSMC
from smcdet.tempered_local import LocalTemperedSMC

from test_tempered import M71

FLUX = dict(flux_alpha=0.2, flux_lower=0.25, flux_upper=2000.0)
KERNEL = dict(
    num_sweeps=3,
    max_iters=40,
    flux_proposal="log",
    fluxes_stdev=0.5,
    locs_stdev=1.5,
    prior_proposal_prob=0.25,
)


@pytest.fixture
def double(monkeypatch):
    """Double precision throughout. TemperedSMC casts a few masks with
    .float(), which is single precision whatever the default; here it follows
    the default, so that the unmodified sampler runs in double precision."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", torch.Tensor.double)
    yield
    torch.set_default_dtype(old)


def _problem(cls, radius=2, seed=0, num_particles=40, mask=True, **kw):
    """Three windows of 14 x 12 pixels at different origins, six slots each
    in cells that reach beyond the window (so boxes are cut by its edge, and
    moves from the prior are far), masked pixels and a fixed light."""
    torch.manual_seed(seed)
    B, d, h, w = 3, 6, 14, 12
    pm = PixelModel(**{**M71, "psf_radius": radius})
    origin = torch.tensor([[0.0, 0.0], [5.0, 3.0], [-2.0, 4.0]])
    low = (origin[:, None, :] + torch.tensor([-3.0, -3.0])).expand(B, d, 2).clone()
    high = (origin[:, None, :] + torch.tensor([h + 3.0, w + 3.0])).expand(B, d, 2)
    low[:, 3:] += torch.tensor([4.0, 3.0])  # three smaller cells
    high = high.clone()
    prior = CellPrior(low, high, **FLUX, on_prob=torch.full((B, d), 0.5))
    base = pm.background + 20 * torch.rand(B, 1, h, w)
    tl, tf = prior.sample(1)
    rate = base + sum(
        pm.contribution(tl[:, :, k], tf[:, :, k], origin, h, w) for k in range(d)
    )
    image = pm.sample_image(rate)[:, 0]
    term = PixelTerm(
        image=image,
        origin=origin,
        slot_mask=torch.ones(d, dtype=torch.bool),
        a=0.0,
        b=1.0,
        base_rate=base,
        pixel_mask=(torch.rand(B, 1, h, w) > 0.1) if mask else None,
    )
    return cls(prior, pm, [term], num_particles, **{**KERNEL, **kw})


@pytest.mark.parametrize("radius", [1, 2, 4])
@pytest.mark.parametrize("fisher", [False, True])
@pytest.mark.parametrize("margin", [0, 2])
def test_same_draws_as_the_whole_window_sweep(double, radius, fisher, margin):
    kw = dict(rw_scale="fisher") if fisher else {}
    out = []
    for cls in (TemperedSMC, LocalTemperedSMC):
        smc = _problem(cls, radius, **kw)
        if cls is LocalTemperedSMC:
            smc.box_margin = margin
        torch.manual_seed(11)
        locs, fluxes = smc.run()
        out.append((locs, fluxes, smc.log_normalizing_constant, smc.num_iters))
    (l0, f0, z0, n0), (l1, f1, z1, n1) = out
    assert n0 == n1 and n0 > 3
    assert torch.allclose(l0, l1, rtol=0, atol=1e-9)
    assert torch.allclose(f0, f1, rtol=1e-9, atol=0)
    assert torch.allclose(z0, z1, rtol=0, atol=1e-7)
    assert (f0 > 0).any() and (f0 == 0).any()


def test_same_draws_without_a_mask(double):
    out = []
    for cls in (TemperedSMC, LocalTemperedSMC):
        smc = _problem(cls, mask=False)
        torch.manual_seed(5)
        out.append(smc.run())
    assert torch.allclose(out[0][0], out[1][0], rtol=0, atol=1e-9)
    assert torch.allclose(out[0][1], out[1][1], rtol=1e-9, atol=0)


@pytest.mark.parametrize("margin", [0, 1, 3])
def test_kept_rates_and_loglikelihoods_match_a_recomputation(double, margin):
    smc = _problem(LocalTemperedSMC, profile=True)
    smc.box_margin = margin
    smc.locs, smc.fluxes = smc.prior.sample(smc.N)
    smc.tau = torch.full((smc.B,), 0.6)
    smc._recompute()
    for _ in range(8):
        smc._sweep()
    # both kinds of move were made: one box, and two boxes
    assert 0 < smc.stats["two_boxes"] < smc.stats["pairs"]
    rate, ll, pix = smc.rates[0].clone(), smc.logliks[0].clone(), smc._flat_ll.clone()
    smc._recompute()
    assert torch.allclose(rate, smc.rates[0], rtol=0, atol=1e-8)
    assert torch.allclose(ll, smc.logliks[0], rtol=0, atol=1e-7)
    assert torch.allclose(pix[:-1], smc._flat_ll[:-1], rtol=0, atol=1e-8)
    # the summed log-likelihood is the masked sum of the per-pixel values
    t = smc.terms[0]
    per = smc._flat_ll[:-1].view(smc.B, smc.N, *t.shape)
    assert torch.allclose((per * t.pixel_mask).sum((-1, -2)), smc.logliks[0])


def test_single_precision_bookkeeping_does_not_drift():
    smc = _problem(LocalTemperedSMC, num_particles=200)
    smc.locs, smc.fluxes = smc.prior.sample(smc.N)
    smc.tau = torch.full((smc.B,), 1.0)
    smc._recompute()
    for _ in range(10):
        smc._sweep()
    rate, ll = smc.rates[0].clone(), smc.logliks[0].clone()
    smc._recompute()
    assert torch.allclose(rate, smc.rates[0], rtol=1e-4, atol=1e-2)
    assert torch.allclose(ll, smc.logliks[0], rtol=1e-4, atol=1e-2)


def test_without_a_single_term_the_sweep_is_the_parents(double):
    out = []
    for cls in (TemperedSMC, LocalTemperedSMC):
        smc = _problem(cls)
        smc.terms = []
        smc.locs, smc.fluxes = smc.prior.sample(smc.N)
        smc.tau = torch.ones(smc.B)
        torch.manual_seed(2)
        smc._mutate()
        out.append((smc.locs, smc.fluxes))
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])


def test_checkerboard_with_the_local_sweep_gives_the_same_catalogs(double):
    torch.manual_seed(0)
    lay = TileLayout(region_dim=16, tile_dim=4, pad=4, slots_per_core=2, on_rate=0.06)
    pm = PixelModel(**{**M71, "psf_radius": 2})
    g = lay.global_slots()
    low, high = g.low_high()
    prior = CellPrior(low[None], high[None], **FLUX, on_prob=g.on_prob()[None])
    image = pm.sample_image(pm.render(*prior.sample(1), torch.zeros(1, 2), 16, 16))
    image = image[0, 0]
    valid = torch.rand(16, 16) > 0.05
    fixed = 5 * torch.rand(16, 16)
    out = []
    for cls in (None, LocalTemperedSMC):
        torch.manual_seed(3)
        out.append(
            cb.run_checkerboard(
                image,
                lay,
                pm,
                FLUX,
                3,
                6,
                w=1,
                r=2,
                w_processed=2,
                valid=valid,
                fixed_light=fixed,
                smc_class=cls,
                **KERNEL,
            )  # fmt: skip
        )
    assert torch.allclose(out[0][0], out[1][0], rtol=0, atol=1e-9)
    assert torch.allclose(out[0][1], out[1][1], rtol=1e-9, atol=0)
    assert (out[0][1] > 0).any()
