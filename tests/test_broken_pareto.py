"""Tests of the two-segment power-law flux prior."""

import math

import numpy as np
import pytest
import torch
from scipy import stats

from smcdet.cells import TileLayout
from smcdet.distributions import TruncatedBrokenPareto, TruncatedPareto
from smcdet.prior import CellPrior
from smcdet.tempered import PixelModel, TemperedSMC, run_reference

from test_spikeslab import LOWER, SMC_PP, UPPER
from test_tempered import M71

BROKEN = dict(
    flux_alpha=0.05, flux_lower=LOWER, flux_upper=UPPER, flux_alpha2=1.1, flux_break=50.0
)  # fmt: skip


def _dist():
    return TruncatedBrokenPareto(0.05, LOWER, UPPER, 1.1, 50.0)


def test_density_is_normalized_and_continuous():
    d = _dist()
    x = torch.linspace(
        math.log(LOWER), math.log(UPPER), 400001, dtype=torch.float64
    ).exp()
    pdf = d.log_prob(x).exp()
    assert abs(torch.trapezoid(pdf, x).item() - 1) < 1e-4
    eps = 1e-6
    a = d.log_prob(torch.tensor(50.0 - eps, dtype=torch.float64))
    b = d.log_prob(torch.tensor(50.0 + eps, dtype=torch.float64))
    assert abs(a - b) < 1e-5
    # slopes of the log density in log flux
    lp = d.log_prob(torch.tensor([1.0, 10.0, 100.0, 1000.0], dtype=torch.float64))
    assert abs((lp[1] - lp[0]) / math.log(10) + 1.05) < 1e-9
    assert abs((lp[3] - lp[2]) / math.log(10) + 2.1) < 1e-9
    # cdf agrees with the integral of the density
    cdf_num = torch.cumulative_trapezoid(pdf, x)
    assert (d.cdf(x[1:]) - cdf_num).abs().max() < 1e-4
    assert abs(d.cdf(torch.tensor(LOWER))) < 1e-7
    assert abs(d.cdf(torch.tensor(UPPER)) - 1) < 1e-7


def test_samples_follow_the_cdf():
    torch.manual_seed(0)
    d = _dist()
    x = d.sample([200000])
    assert x.dtype == torch.get_default_dtype()
    assert x.min() >= LOWER and x.max() <= UPPER
    p = stats.kstest(
        x.double().numpy(), lambda v: d.cdf(torch.as_tensor(v)).numpy()
    ).pvalue
    assert p > 1e-3
    # both segments are populated in the right proportion
    frac = (x > 50.0).float().mean().item()
    assert abs(frac - (1 - d.cdf(torch.tensor(50.0)).item())) < 0.005


def test_equal_slopes_reduce_to_the_single_power_law():
    b = TruncatedBrokenPareto(0.3, LOWER, UPPER, 0.3, 20.0)
    s = TruncatedPareto(0.3, LOWER, UPPER)
    x = torch.tensor([0.3, 5.0, 20.0, 400.0, 2000.0])
    assert torch.allclose(b.log_prob(x), s.log_prob(x), atol=1e-5)


def test_bad_parameters_rejected():
    with pytest.raises(ValueError):
        TruncatedBrokenPareto(0.3, LOWER, UPPER, 1.0, UPPER * 2)
    low, high = torch.zeros(1, 2, 2), torch.ones(1, 2, 2)
    with pytest.raises(ValueError):
        CellPrior(low, high, 0.3, LOWER, UPPER, flux_alpha2=1.0)


def _prior():
    low = torch.tensor([[[0.0, 0.0]] * 3 + [[0.0, 4.0]] * 2])
    high = torch.tensor([[[4.0, 4.0]] * 3 + [[4.0, 6.0]] * 2])
    on = torch.tensor([[0.2] * 3 + [0.6] * 2])
    return CellPrior(low, high, **BROKEN, on_prob=on)


def test_cell_prior_log_prob_and_ratio():
    prior = _prior()
    d = _dist()
    locs = prior.low.unsqueeze(1) + 0.5
    f = torch.tensor([[[3.0, 0.0, 120.0, 0.0, 700.0]]])
    q = prior.on_prob[0]
    expect = (
        d.log_prob(f[0, 0, [0, 2, 4]]).sum()
        + q[[0, 2, 4]].log().sum()
        + torch.log1p(-q[[1, 3]]).sum()
        - prior.log_area[0]
    )
    assert torch.allclose(prior.log_prob(locs, f)[0, 0], expect, atol=1e-4)
    new, old = torch.tensor([200.0, 3.0]), torch.tensor([10.0, 80.0])
    r = prior.flux_log_ratio(new, old)
    assert torch.allclose(r, d.log_prob(new) - d.log_prob(old), atol=1e-5)
    # the single power law keeps its formula
    single = CellPrior(prior.low, prior.high, 0.3, LOWER, UPPER, on_prob=prior.on_prob)
    assert torch.allclose(
        single.flux_log_ratio(new, old), -1.3 * (new.log() - old.log())
    )


@pytest.mark.parametrize("fisher", [False, True])
def test_mh_kernel_leaves_broken_prior_invariant(fisher):
    torch.manual_seed(1)
    prior = _prior()
    pm = PixelModel(**{**M71, "psf_radius": 3})
    N = 20000
    kw = dict(SMC_PP, prior_proposal_prob=0.02)
    if fisher:
        kw.update(rw_scale="fisher", locs_stdev=2.0, fluxes_stdev=1.5)
    smc = TemperedSMC(prior, pm, [], N, **kw)
    smc.locs, smc.fluxes = prior.sample(N)
    smc.tau = torch.tensor([1.0])
    for _ in range(60):
        smc._mutate()
    on = smc.fluxes[0] > 0
    for k, q in enumerate([0.2] * 3 + [0.6] * 2):
        assert abs(on[:, k].float().mean() - q) < 5 * math.sqrt(q * (1 - q) / N)
    f = smc.fluxes[0][on].double().numpy()
    d = _dist()
    assert stats.kstest(f, lambda v: d.cdf(torch.as_tensor(v)).numpy()).pvalue > 1e-4
    # a single power law with the faint slope is rejected by the same test
    s = TruncatedPareto(0.05, LOWER, UPPER)
    xs = np.exp(np.linspace(np.log(LOWER), np.log(UPPER), 20001))
    cdf_s = np.cumsum(s.log_prob(torch.as_tensor(xs)).exp().numpy() * np.gradient(xs))
    assert stats.kstest(f, lambda v: np.interp(v, xs, cdf_s / cdf_s[-1])).pvalue < 1e-6


def test_posterior_matches_importance_sampling_with_broken_prior():
    torch.manual_seed(4)
    pm = PixelModel(**{**M71, "psf_radius": 3})
    lay = TileLayout(region_dim=4, tile_dim=4, pad=0, slots_per_core=4, on_rate=0.05)
    g = lay.global_slots()
    low, high = g.low_high()
    prior = CellPrior(low[None], high[None], **BROKEN, on_prob=g.on_prob()[None])
    tl = torch.tensor([[[[1.3, 2.2], [2.9, 0.8], [0, 0], [0, 0]]]])
    tf = torch.tensor([[[3.0, 1.0, 0.0, 0.0]]])
    image = pm.sample_image(pm.render(tl, tf, torch.zeros(1, 2), 4, 4))[0, 0]
    lls, cnts, tots = [], [], []
    for _ in range(5):
        locs, fluxes = prior.sample(400000)
        lls.append(pm.loglik(image[None], pm.render(locs, fluxes, torch.zeros(1, 2), 4, 4))[0].double())  # fmt: skip
        cnts.append((fluxes[0] > 0).sum(-1))
        tots.append(fluxes[0].sum(-1).double())
    ll, cnt, tot = torch.cat(lls), torch.cat(cnts), torch.cat(tots)
    w = (ll - ll.max()).exp()
    w = w / w.sum()
    assert 1 / (w**2).sum() > 1000
    p_is = torch.zeros(5, dtype=torch.float64).index_add_(0, cnt, w)
    flux_is = (w * tot).sum()
    kw = dict(
        SMC_PP, num_sweeps=10, rw_scale="fisher", locs_stdev=1.0, fluxes_stdev=1.0
    )
    _, f, smc = run_reference(image, lay, pm, BROKEN, 8000, **kw)
    assert (smc.tau == 1).all()
    p_smc = torch.bincount((f > 0).sum(-1), minlength=5).double() / f.shape[0]
    assert 0.5 * (p_smc - p_is).abs().sum() < 0.05, (p_smc, p_is)
    assert abs(f.sum(-1).double().mean() - flux_is) < 0.03 * flux_is
