"""Tests of run_oracle_tiles: every tile sampled given the true sources of
all other tiles."""

import torch

import smcdet.checkerboard as cb
from smcdet.cells import TileLayout
from smcdet.prior import CellPrior
from smcdet.tempered import PixelModel

from test_spikeslab import FLUX, LOWER, ON_RATE, SMC_PP, UPPER
from test_tempered import M71


def _problem(seed=0):
    torch.manual_seed(seed)
    lay = TileLayout(
        tile_dim=4, pad=4, slots_per_core=3, region_shape=(16, 8), on_rate=ON_RATE
    )
    pm = PixelModel(**{**M71, "psf_radius": 3})
    g = lay.global_slots()
    low, high = g.low_high()
    prior = CellPrior(low[None], high[None], **FLUX, on_prob=g.on_prob()[None])
    locs, fluxes = prior.sample(1)
    image = pm.sample_image(pm.render(locs, fluxes, torch.zeros(1, 2), 16, 8))[0, 0]
    return lay, pm, image, locs[0, 0], fluxes[0, 0]


def test_oracle_conditions_each_tile_on_the_other_tiles_truth(monkeypatch):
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
    lay, pm, image, tl, tf = _problem()
    assert (tf > 0).sum() >= 3
    valid = torch.ones(16, 8, dtype=torch.bool)
    valid[1, 1] = False
    fixed = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
    K, M = 2, 3
    locs, fluxes, diag = cb.run_oracle_tiles(
        image, lay, pm, FLUX, tl, tf, K, M, w=1, w_processed=2,
        valid=valid, fixed_light=fixed, **SMC_PP,
    )  # fmt: skip
    assert len(runs) == 1 and runs[0].n == M
    run = runs[0]
    assert run.term.image.shape[0] == K * len(lay.tiles)
    full = pm.render(tl[None, None], tf[None, None], torch.zeros(1, 2), 16, 8)[0, 0]
    on = tf > 0
    for q, t in enumerate(lay.tiles):
        others = [u for u in lay.tiles if u != t]
        win, mask = lay.window_mask(lay.cond_window(t, others, 1, 2))
        h, w = win.h1 - win.h0, win.w1 - win.w0
        b = lay.block(t)
        own = (
            on
            & (tl[:, 0] >= b.h0)
            & (tl[:, 0] < b.h1)
            & (tl[:, 1] >= b.w0)
            & (tl[:, 1] < b.w1)
        )
        # light of the others = light of all sources - light of the tile's own
        own_light = (
            pm.render(tl[own][None, None], tf[own][None, None], torch.zeros(1, 2), 16, 8)[0, 0]
            - pm.background
        )  # fmt: skip
        exp = (full - own_light + fixed)[win.h0 : win.h1, win.w0 : win.w1]
        for k in range(K):
            row = q * K + k
            assert torch.allclose(run.term.base_rate[row, 0, :h, :w], exp, atol=1e-3)
            assert torch.equal(
                run.term.pixel_mask[row, 0, :h, :w],
                mask & valid[win.h0 : win.h1, win.w0 : win.w1],
            )
            assert not run.term.pixel_mask[row, 0, h:].any()
            assert not run.term.pixel_mask[row, 0, :, w:].any()
            assert torch.equal(
                run.term.image[row, :h, :w], image[win.h0 : win.h1, win.w0 : win.w1]
            )
            # only the tile's own slots can be on: no padding slots
            d = lay.own_slots(t).num_slots
            lo, hi = lay.own_slots(t).low_high()
            assert torch.equal(run.prior.low[row, :d], lo)
            assert torch.equal(run.prior.high[row, :d], hi)
            assert (run.prior.on_prob[row, :d] > 0).all()
            assert (run.prior.on_prob[row, d:] == 0).all()
    # some tile has other tiles' light in its window (the test is not vacuous)
    assert (run.term.base_rate - pm.background).abs().max() > 1.0
    g = lay.global_slots()
    low, high = g.low_high()
    assert locs.shape == (K * M, g.num_slots, 2)
    assert ((locs >= low) & (locs <= high)).all()
    assert ((fluxes == 0) | ((fluxes >= LOWER) & (fluxes <= UPPER))).all()


def test_oracle_matches_importance_sampling_on_tiny_problem():
    """Two 4x4 tiles. Tile (0, 0) has a faint source and its neighbor a bright
    one next to the shared edge. The oracle posterior of tile (0, 0) (count
    and total flux) matches importance sampling from the tile's prior, with
    the neighbor's true source as fixed light on the tile's window. Without
    that light the answer is different (so the conditioning matters)."""
    torch.manual_seed(5)
    pm = PixelModel(**{**M71, "psf_radius": 3})
    lay = TileLayout(
        tile_dim=4, pad=0, slots_per_core=4, region_shape=(4, 8), on_rate=0.05
    )
    tl = torch.tensor([[1.3, 2.2], [2.1, 4.6]])
    tf = torch.tensor([1.2, 6.0])
    image = pm.sample_image(
        pm.render(tl[None, None], tf[None, None], torch.zeros(1, 2), 4, 8)
    )[0, 0]
    K, M = 40, 200
    _, fluxes, diag = cb.run_oracle_tiles(
        image, lay, pm, FLUX, tl, tf, K, M, w=1, w_processed=2,
        **dict(SMC_PP, num_sweeps=10),
    )  # fmt: skip
    assert diag[0]["num_iters"] < 60
    f = fluxes[:, :4]  # tile (0, 0)'s slots
    p_smc = torch.bincount((f > 0).sum(-1), minlength=5).float() / f.shape[0]

    # importance sampling on the window: columns 0-5 (core + 2 into the other)
    own = lay.own_slots((0, 0))
    low, high = own.low_high()
    prior = CellPrior(low[None], high[None], **FLUX, on_prob=own.on_prob()[None])
    Ns = 400000
    locs, fl = prior.sample(Ns)
    win = image[:, :6]
    rate = pm.render(locs, fl, torch.zeros(1, 2), 4, 6)
    other = pm.render(tl[1:][None, None], tf[1:][None, None], torch.zeros(1, 2), 4, 6)
    res = {}
    for name, extra in dict(cond=other - pm.background, none=0.0).items():
        ll = pm.loglik(win[None], rate + extra)[0]
        wt = (ll - ll.max()).exp()
        wt = wt / wt.sum()
        # (without the conditioning light the weights are degenerate, but the
        # difference checked below is a factor of several)
        assert 1 / (wt**2).sum() > (2000 if name == "cond" else 10)
        p = torch.zeros(5).index_add_(0, (fl[0] > 0).sum(-1), wt)
        res[name] = (p, (wt * fl[0].sum(-1)).sum())
    p_is, flux_is = res["cond"]
    tv = 0.5 * (p_smc - p_is).abs().sum()
    assert tv < 0.05, (p_smc, p_is)
    assert abs(f.sum(-1).mean() - flux_is) < 0.08 * flux_is, (f.sum(-1).mean(), flux_is)
    # the unconditioned answer is clearly different
    assert abs(res["none"][1] - flux_is) > 0.3 * flux_is, (res["none"][1], flux_is)
