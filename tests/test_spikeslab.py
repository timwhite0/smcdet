"""Tests for the spike-and-slab (binomial count) slot prior, rectangular
layouts, and the checkerboard's pixel masks and fixed light."""

import math

import pytest
import torch
from scipy import stats

import smcdet.checkerboard as cb
from smcdet.cells import TileLayout
from smcdet.prior import CellPrior
from smcdet.tempered import PixelModel, TemperedSMC, run_reference

from test_tempered import M71

LOWER = 10 ** ((22.5 - 24) / 2.5)  # detection threshold, r = 24
UPPER = 10 ** ((22.5 - 14) / 2.5)  # SDSS saturation, r = 14
FLUX = dict(flux_alpha=0.2043, flux_lower=LOWER, flux_upper=UPPER)
ON_RATE = 0.0312
SMC = dict(num_sweeps=2, max_iters=60, flux_proposal="log", fluxes_stdev=0.3)
SMC_PP = dict(SMC, prior_proposal_prob=0.25)


def _pareto_cdf(f):
    a = FLUX["flux_alpha"]
    return (LOWER**-a - f**-a) / (LOWER**-a - UPPER**-a)


# ---------------------------------------------------------------- layout


def test_rectangular_spike_layout_partitions_latent_region():
    lay = TileLayout(
        tile_dim=4, pad=4, slots_per_core=3, region_shape=(16, 8), on_rate=ON_RATE
    )
    assert (lay.nh, lay.nw) == (4, 2) and len(lay.tiles) == 8
    assert lay.region_dim is None and lay.n is None
    g = lay.global_slots()
    assert sum(r.area for r in g.rects) == lay.latent_rect.area == 24 * 16
    for a in range(len(g.rects)):
        for b in range(a + 1, len(g.rects)):
            assert g.rects[a].intersect(g.rects[b]).area == 0
    for r, n, q in zip(g.rects, g.counts, g.on_probs):
        assert n == max(1, math.ceil(r.area * lay.density - 1e-9))
        assert 0 < q <= 1
        assert math.isclose(n * q, ON_RATE * r.area)
    on = g.on_prob()
    assert on.shape == (g.num_slots,)
    # expected number of sources = density x latent area
    assert math.isclose(on.sum().item(), ON_RATE * lay.latent_rect.area, rel_tol=1e-5)


def test_spike_padding_has_expected_count_per_rectangle():
    lay = TileLayout(
        tile_dim=4, pad=4, slots_per_core=3, region_shape=(16, 8), on_rate=ON_RATE
    )
    tile, processed = (1, 0), [(0, 0)]
    window = lay.cond_window(tile, processed, 1, 2)
    pads = lay.cond_pad_slots(tile, processed, window, 2)
    assert pads.num_slots > 0
    for r, n, q in zip(pads.rects, pads.counts, pads.on_probs):
        assert n >= 1 and 0 < q <= 1
        assert math.isclose(n * q, ON_RATE * r.area)


def test_plain_layout_unchanged():
    lay = TileLayout(region_dim=16, tile_dim=8, pad=4, slots_per_core=8)
    g = lay.global_slots()
    assert lay.region_dim == 16 and lay.n == 2 and g.num_slots == 72
    assert g.on_probs is None and g.on_prob() is None


def test_on_rate_above_slot_density_rejected():
    with pytest.raises(ValueError):
        TileLayout(tile_dim=4, pad=4, slots_per_core=1, region_dim=8, on_rate=0.1)


# ----------------------------------------------------------------- prior


def _two_cell_prior():
    low = torch.tensor([[[0.0, 0.0]] * 3 + [[0.0, 4.0]] * 2])
    high = torch.tensor([[[4.0, 4.0]] * 3 + [[4.0, 6.0]] * 2])
    on = torch.tensor([[0.2] * 3 + [0.6] * 2])
    return CellPrior(low, high, **FLUX, on_prob=on)


def test_spike_prior_samples():
    torch.manual_seed(0)
    prior = _two_cell_prior()
    N = 40000
    locs, fluxes = prior.sample(N)
    on = fluxes[0] > 0
    for k, q in enumerate([0.2] * 3 + [0.6] * 2):
        assert abs(on[:, k].float().mean() - q) < 4 * math.sqrt(q * (1 - q) / N)
    # count per cell ~ Binomial(S, q)
    for sl, S, q in ((slice(0, 3), 3, 0.2), (slice(3, 5), 2, 0.6)):
        c = on[:, sl].sum(-1)
        obs = torch.bincount(c, minlength=S + 1).numpy()
        exp = stats.binom.pmf(range(S + 1), S, q) * N
        assert stats.chisquare(obs, exp).pvalue > 1e-3
    f = fluxes[0][on]
    assert (f >= LOWER).all() and (f <= UPPER).all()
    assert stats.kstest(f.numpy(), _pareto_cdf).pvalue > 1e-3
    assert ((locs[0] >= prior.low[0]) & (locs[0] <= prior.high[0])).all()
    # log_prob: off slots contribute log(1 - q), on slots log(q) + density
    lp = prior.log_prob(locs[:, :5], fluxes[:, :5])
    assert torch.isfinite(lp).all()


def test_spike_prior_never_turns_on_with_zero_probability():
    prior = CellPrior(
        torch.zeros(1, 2, 2), torch.ones(1, 2, 2), **FLUX, on_prob=torch.zeros(1, 2)
    )
    _, fluxes = prior.sample(1000)
    assert (fluxes == 0).all()
    _, f = prior.sample_slot(1, 1000)
    assert (f == 0).all()


def test_spike_prior_needs_prior_proposals():
    pm = PixelModel(**{**M71, "psf_radius": 3})
    with pytest.raises(ValueError, match="prior_proposal_prob"):
        TemperedSMC(_two_cell_prior(), pm, [], 10, **SMC)


def test_mh_kernel_leaves_spike_prior_invariant():
    """With no likelihood, the random-walk and prior-proposal moves must keep
    the prior: on-probabilities, Pareto fluxes, uniform locations."""
    torch.manual_seed(1)
    prior = _two_cell_prior()
    pm = PixelModel(**{**M71, "psf_radius": 3})
    N = 20000
    smc = TemperedSMC(prior, pm, [], N, **SMC_PP)
    # start away from the prior: all slots on, fluxes at the lower bound,
    # locations at the cell corners
    smc.locs = prior.low.unsqueeze(1).expand(1, N, 5, 2).clone() + 1e-3
    smc.fluxes = torch.full((1, N, 5), LOWER * 1.001)
    for _ in range(40):
        smc._mutate()
    on = smc.fluxes[0] > 0
    for k, q in enumerate([0.2] * 3 + [0.6] * 2):
        assert abs(on[:, k].float().mean() - q) < 5 * math.sqrt(q * (1 - q) / N)
    f = smc.fluxes[0][on]
    assert stats.kstest(f.numpy(), _pareto_cdf).pvalue > 1e-4
    u = (smc.locs[0] - prior.low[0]) / (prior.high[0] - prior.low[0])
    assert abs(u.mean() - 0.5) < 0.01 and abs(u.var() - 1 / 12) < 0.005


# ------------------------------------------------- posterior on a tiny problem


def test_reference_matches_importance_sampling_on_tiny_problem():
    """One 4x4 tile, 4 spike-and-slab slots: the SMC posterior over the number
    of sources and the total flux matches self-normalized importance sampling
    with many prior draws."""
    torch.manual_seed(2)
    pm = PixelModel(**{**M71, "psf_radius": 3})
    lay = TileLayout(region_dim=4, tile_dim=4, pad=0, slots_per_core=4, on_rate=0.05)
    g = lay.global_slots()
    low, high = g.low_high()
    prior = CellPrior(low[None], high[None], **FLUX, on_prob=g.on_prob()[None])
    true_locs = torch.tensor([[[[1.3, 2.2], [2.9, 0.8], [0, 0], [0, 0]]]])
    true_fluxes = torch.tensor([[[1.5, 0.8, 0.0, 0.0]]])
    rate = pm.render(true_locs, true_fluxes, torch.zeros(1, 2), 4, 4)
    image = pm.sample_image(rate)[0, 0]

    # importance sampling reference
    Ns = 400000
    locs, fluxes = prior.sample(Ns)
    ll = pm.loglik(image[None], pm.render(locs, fluxes, torch.zeros(1, 2), 4, 4))[0]
    w = (ll - ll.max()).exp()
    w = w / w.sum()
    ess = 1 / (w**2).sum()
    assert ess > 2000
    cnt = (fluxes[0] > 0).sum(-1)
    p_is = torch.zeros(5).index_add_(0, cnt, w)
    flux_is = (w * fluxes[0].sum(-1)).sum()

    _, f, smc = run_reference(image, lay, pm, FLUX, 8000, **dict(SMC_PP, num_sweeps=10))
    assert (smc.tau == 1).all()
    p_smc = torch.bincount((f > 0).sum(-1), minlength=5).float() / f.shape[0]
    tv = 0.5 * (p_smc - p_is).abs().sum()
    assert tv < 0.05, (p_smc, p_is)
    assert abs(f.sum(-1).mean() - flux_is) < 0.08 * flux_is, (f.sum(-1).mean(), flux_is)


# ------------------------------------------------------------ checkerboard


def _rect_problem(seed=0):
    torch.manual_seed(seed)
    lay = TileLayout(
        tile_dim=4, pad=4, slots_per_core=3, region_shape=(16, 8), on_rate=ON_RATE
    )
    pm = PixelModel(**{**M71, "psf_radius": 3})
    g = lay.global_slots()
    low, high = g.low_high()
    prior = CellPrior(low[None], high[None], **FLUX, on_prob=g.on_prob()[None])
    rate = pm.render(*prior.sample(1), torch.zeros(1, 2), 16, 8)
    return lay, pm, pm.sample_image(rate)[0, 0]


def test_spike_checkerboard_on_rectangular_grid_with_mask_and_fixed_light():
    lay, pm, image = _rect_problem()
    valid = torch.ones(16, 8, dtype=torch.bool)
    valid[6:10, 2:6] = False
    image[~valid] = 1e6  # garbage that must be ignored
    fixed = torch.zeros(16, 8)
    fixed[0:3, 0:3] = 5.0
    K, M = 2, 3
    locs, fluxes, diag = cb.run_checkerboard(
        image,
        lay,
        pm,
        FLUX,
        K,
        M,
        w=1,
        r=2,
        w_processed=2,
        valid=valid,
        fixed_light=fixed,
        **SMC_PP,
    )
    g = lay.global_slots()
    low, high = g.low_high()
    assert locs.shape == (K * M, g.num_slots, 2)
    assert ((locs >= low) & (locs <= high)).all()
    on = fluxes > 0
    assert ((fluxes == 0) | ((fluxes >= LOWER) & (fluxes <= UPPER))).all()
    assert on.any()
    assert all(d["cap_hit"] is not None for d in diag)
    assert sum(len(d["tiles"]) for d in diag) == 8


def test_checkerboard_passes_mask_and_fixed_light_to_terms(monkeypatch):
    import smcdet.tempered as tempered

    runs = []

    class Stub:
        def __init__(self, prior, pm, terms, n, **kw):
            self.prior, self.term, self.n = prior, terms[0], n
            self.num_iters, self.cost = 0, {}
            runs.append(self)

        def run(self):
            return self.prior.sample(self.n)

    monkeypatch.setattr(tempered, "TemperedSMC", Stub)
    lay, pm, image = _rect_problem()
    valid = torch.ones(16, 8, dtype=torch.bool)
    valid[1, 1] = False
    fixed = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
    cb.run_checkerboard(
        image,
        lay,
        pm,
        FLUX,
        2,
        3,
        w=1,
        r=2,
        w_processed=2,
        valid=valid,
        fixed_light=fixed,
        **SMC_PP,
    )
    first = runs[0]  # color 0: no processed tiles, base = background + fixed
    tiles = [t for t in lay.tiles if cb.checkerboard_color(*t) == 0]
    assert first.prior.on_prob is not None
    for q, t in enumerate(tiles):
        win, mask = lay.window_mask(lay.cond_window(t, [], 1, 2))
        h, w = win.h1 - win.h0, win.w1 - win.w0
        base = first.term.base_rate[q, 0, :h, :w]
        assert torch.allclose(
            base, pm.background + fixed[win.h0 : win.h1, win.w0 : win.w1]
        )
        pmask = first.term.pixel_mask[q, 0, :h, :w]
        exp = mask & valid[win.h0 : win.h1, win.w0 : win.w1]
        assert torch.equal(pmask, exp)
        # dummy (batch-padding) slots are never on
        d = (
            lay.own_slots(t).num_slots
            + lay.cond_pad_slots(t, [], lay.cond_window(t, [], 1, 2), 2).num_slots
        )
        assert (first.prior.on_prob[q, d:] == 0).all()


def test_cap_hit():
    lay = TileLayout(tile_dim=4, pad=0, slots_per_core=2, region_dim=4, on_rate=0.05)
    own = lay.own_slots((0, 0))
    assert own.counts == (2,)
    f = torch.tensor([[[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]]])
    assert cb._cap_hit(own, f) == 0.5


# ------------------------------------------- flux-dependent random-walk scales


def _fisher_smc(prior, pm, N, **kw):
    return TemperedSMC(
        prior, pm, [], N, **dict(SMC_PP, rw_scale="fisher", locs_stdev=2.0, fluxes_stdev=1.5, **kw)
    )  # fmt: skip


def test_fisher_scales_shrink_with_flux_and_temperature():
    prior = _two_cell_prior()
    pm = PixelModel(**{**M71, "psf_radius": 3})
    smc = _fisher_smc(prior, pm, 4)
    f = torch.tensor([0.3, 3.0, 30.0, 300.0, 2000.0]).view(1, 5, 1)
    smc.tau = torch.tensor([1.0])
    sl, sf = smc._rw_scales(f)
    assert (sl[0, 1:, 0] < sl[0, :-1, 0]).all() and (sf[0, 1:, 0] < sf[0, :-1, 0]).all()
    assert sl.max() <= 2.0 and sf.max() <= 1.5
    assert sl[0, -1, 0] < 0.02 and sf[0, -1, 0] < 0.02  # bright: far below a pixel
    smc.tau = torch.tensor([0.25])
    sl4, sf4 = smc._rw_scales(f)
    # uncapped scales double when the temperature is four times lower
    assert torch.allclose(sl4[0, 2:], 2 * sl[0, 2:], rtol=1e-4)
    assert torch.allclose(sf4[0, 2:], 2 * sf[0, 2:], rtol=1e-4)
    smc.tau = torch.tensor([0.0])
    sl0, sf0 = smc._rw_scales(f)
    assert (sl0 == 2.0).all() and (sf0 == 1.5).all()
    # the scale is kappa / sqrt(information): check against a direct
    # computation for one flux (location: move the source by 0.01 pixels)
    smc.tau = torch.tensor([1.0])
    R, flux = 3, torch.tensor([30.0])
    P = 2 * R + 1
    c = torch.tensor([[R + 0.5, R + 0.5]])
    z = torch.zeros(1, 2)
    mid = pm.contribution_reference(c[:, None], flux[:, None], z, P, P)[0, 0]
    up = pm.contribution_reference(c[:, None] + torch.tensor([0.01, 0.0]), flux[:, None], z, P, P)[0, 0]  # fmt: skip
    var = pm.noise_additive + pm.noise_multiplicative * (pm.background + mid)
    info_l = (((up - mid) / 0.01) ** 2 / var).sum()
    info_f = (mid**2 / var).sum()
    sl, sf = smc._rw_scales(flux.view(1, 1, 1))
    assert abs(sl.item() * info_l.sqrt().item() / 1.4 - 1) < 0.05
    assert abs(sf.item() * info_f.sqrt().item() / 1.4 - 1) < 0.02


def test_fisher_random_walk_leaves_spike_prior_invariant():
    """The scales depend on the current flux, so the proposal is asymmetric;
    with no likelihood (but scales as at tau = 1) the moves must keep the
    prior. Prior proposals are made rare so the random walk does the work."""
    torch.manual_seed(1)
    prior = _two_cell_prior()
    pm = PixelModel(**{**M71, "psf_radius": 3})
    N = 20000
    smc = _fisher_smc(prior, pm, N, prior_proposal_prob=0.02)
    smc.locs, smc.fluxes = prior.sample(N)
    smc.tau = torch.tensor([1.0])
    for _ in range(60):
        smc._mutate()
    on = smc.fluxes[0] > 0
    for k, q in enumerate([0.2] * 3 + [0.6] * 2):
        assert abs(on[:, k].float().mean() - q) < 5 * math.sqrt(q * (1 - q) / N)
    f = smc.fluxes[0][on]
    assert stats.kstest(f.numpy(), _pareto_cdf).pvalue > 1e-4
    u = (smc.locs[0] - prior.low[0]) / (prior.high[0] - prior.low[0])
    assert abs(u.mean() - 0.5) < 0.01 and abs(u.var() - 1 / 12) < 0.005


def test_fisher_scales_match_importance_sampling_on_tiny_problem():
    """Same check as test_reference_matches_importance_sampling_on_tiny_problem
    with flux-dependent scales and brighter sources (which fixed scales of 0.1
    pixels handle poorly)."""
    torch.manual_seed(3)
    pm = PixelModel(**{**M71, "psf_radius": 3})
    lay = TileLayout(region_dim=4, tile_dim=4, pad=0, slots_per_core=4, on_rate=0.05)
    g = lay.global_slots()
    low, high = g.low_high()
    prior = CellPrior(low[None], high[None], **FLUX, on_prob=g.on_prob()[None])
    true_locs = torch.tensor([[[[1.3, 2.2], [2.9, 0.8], [0, 0], [0, 0]]]])
    true_fluxes = torch.tensor([[[4.0, 1.0, 0.0, 0.0]]])
    image = pm.sample_image(pm.render(true_locs, true_fluxes, torch.zeros(1, 2), 4, 4))[0, 0]  # fmt: skip
    Ns = 400000
    w_all, cnt_all, flux_all = [], [], []
    for _ in range(5):
        locs, fluxes = prior.sample(Ns)
        ll = pm.loglik(image[None], pm.render(locs, fluxes, torch.zeros(1, 2), 4, 4))[0]
        w_all.append(ll.double())
        cnt_all.append((fluxes[0] > 0).sum(-1))
        flux_all.append(fluxes[0].sum(-1).double())
    ll, cnt, tot = torch.cat(w_all), torch.cat(cnt_all), torch.cat(flux_all)
    w = (ll - ll.max()).exp()
    w = w / w.sum()
    assert 1 / (w**2).sum() > 1000
    p_is = torch.zeros(5, dtype=torch.float64).index_add_(0, cnt, w)
    flux_is = (w * tot).sum()
    flux_sd_is = ((w * tot**2).sum() - flux_is**2).sqrt()

    kw = dict(
        SMC_PP, num_sweeps=10, rw_scale="fisher", locs_stdev=1.0, fluxes_stdev=1.0
    )
    _, f, smc = run_reference(image, lay, pm, FLUX, 8000, **kw)
    assert (smc.tau == 1).all()
    p_smc = torch.bincount((f > 0).sum(-1), minlength=5).double() / f.shape[0]
    assert 0.5 * (p_smc - p_is).abs().sum() < 0.05, (p_smc, p_is)
    tot_smc = f.sum(-1).double()
    assert abs(tot_smc.mean() - flux_is) < 0.02 * flux_is, (tot_smc.mean(), flux_is)
    assert abs(tot_smc.std() / flux_sd_is - 1) < 0.15, (tot_smc.std(), flux_sd_is)
