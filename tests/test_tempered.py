"""Tests for the cell layout, CellPrior, and the TemperedSMC engine."""

import pytest
import torch

from smcdet.cells import Rect, TileLayout
from smcdet.prior import CellPrior
from smcdet.tempered import PixelModel, PixelTerm, TemperedSMC

# M71 parameters (experiments/m71/data/legacy/params.pkl), hard-coded so tests are
# self-contained
M71 = dict(
    background=104.1486587524414,
    adu_per_nmgy=241.008056640625,
    psf_params=torch.tensor([1.1233, 2.1415, 2.5461, 5.3279, 0.6738, 0.4064]),
    psf_radius=8,
    noise_additive=1e-10,
    noise_multiplicative=1.9366955757141113,
)
FLUX = dict(flux_alpha=0.21411753249015655, flux_lower=5.69e-4, flux_upper=1804.68)
THRESHOLD = 0.25165176391601557


def test_layout_partitions_latent_region():
    lay = TileLayout(region_dim=16, tile_dim=8, pad=4, slots_per_core=8)
    g = lay.global_slots()
    assert g.num_slots == 72
    # cells are disjoint and cover the latent region
    assert sum(r.area for r in g.rects) == lay.latent_rect.area
    for a in range(len(g.rects)):
        for b in range(a + 1, len(g.rects)):
            assert g.rects[a].intersect(g.rects[b]).area == 0
    for t in lay.tiles:
        assert lay.own_slots(t).num_slots == 18
        assert lay.block(t).area == 144
        pads = lay.pad_slots(t)
        assert pads.num_slots == 14
        # padding lies outside the tile's own block and inside the padded core
        for r, blk in zip(pads.rects, pads.blocks):
            assert lay.block(t).intersect(r).area == 0
            assert lay.padded_core(t).contains(r)
            assert lay.block(blk).contains(r)
    # excluding processed tiles removes their padding
    pads = lay.pad_slots((1, 1), exclude=[(0, 0), (1, 0)])
    assert set(pads.blocks) == {(0, 1)}
    assert pads.num_slots == 6


def test_layout_window_clipped_to_image():
    lay = TileLayout()
    assert lay.window((0, 0), 4) == Rect(0, 12, 0, 12)
    assert lay.window((1, 1), 4) == Rect(4, 16, 4, 16)
    assert lay.window((0, 1), 8) == Rect(0, 16, 0, 16)


def test_cell_prior_support():
    torch.manual_seed(0)
    lay = TileLayout()
    low, high = lay.global_slots().low_high()
    prior = CellPrior(low[None], high[None], **FLUX)
    locs, fluxes = prior.sample(500)
    assert ((locs >= low) & (locs <= high)).all()
    assert (fluxes >= FLUX["flux_lower"]).all()
    assert torch.isfinite(prior.log_prob(locs, fluxes)).all()
    locs[0, 0, 0, 0] = low[0, 0] - 0.1  # move one slot out of its cell
    lp = prior.log_prob(locs, fluxes)
    assert lp[0, 0] == -torch.inf and torch.isfinite(lp[0, 1:]).all()


def _small_problem(num_particles, slots_per_core=2, seed=0):
    """A 4x4 image with a 2x2 tile grid of 2x2 tiles, pad 2."""
    torch.manual_seed(seed)
    lay = TileLayout(region_dim=4, tile_dim=2, pad=2, slots_per_core=slots_per_core)
    pm = PixelModel(**M71)
    low, high = lay.global_slots().low_high()
    prior = CellPrior(low[None], high[None], **FLUX)
    image = pm.sample_image(
        pm.render(*prior.sample(1), torch.zeros(1, 2), 4, 4)
    ).squeeze(1)
    term = PixelTerm(
        image=image,
        origin=torch.zeros(1, 2),
        slot_mask=torch.ones(prior.num_slots, dtype=torch.bool),
        a=0.0,
        b=1.0,
    )
    return TemperedSMC(prior, pm, [term], num_particles, num_sweeps=2)


def test_incremental_rates_match_recompute():
    smc = _small_problem(num_particles=50)
    smc.locs, smc.fluxes = smc.prior.sample(smc.N)
    smc.tau = torch.full((smc.B,), 0.7)
    smc._recompute()
    for _ in range(3):
        smc._sweep()
    rates, lls = smc.rates, smc.logliks
    smc._recompute()
    assert torch.allclose(rates[0], smc.rates[0], rtol=1e-4, atol=1e-2)
    assert torch.allclose(lls[0], smc.logliks[0], rtol=1e-4, atol=1e-2)


def test_engine_runs_and_reaches_tau_one():
    smc = _small_problem(num_particles=100)
    locs, fluxes = smc.run()
    assert (smc.tau == 1).all()
    assert locs.shape == (1, 100, smc.d, 2)
    assert torch.isfinite(smc.log_normalizing_constant).all()
    assert torch.isfinite(smc.prior.log_prob(locs, fluxes)).all()


@pytest.mark.parametrize(
    "true_flux,kernel",
    [
        (0.4, dict()),
        (1.5, dict()),
        (1.5, dict(flux_proposal="log", fluxes_stdev=0.3, prior_proposal_prob=0.25)),
        (5.0, dict(flux_proposal="log", fluxes_stdev=0.3, prior_proposal_prob=0.25)),
    ],
)
def test_engine_matches_grid_posterior(true_flux, kernel):
    """One source slot in a 4x4 cell, 4x4 image. Compare SMC to a grid posterior.

    A faint source near the detection threshold gives a posterior with real mass
    both on the faint reservoir and on a detection, so this exercises tempering
    and MH across the two regimes."""
    torch.manual_seed(1)
    pm = PixelModel(**M71)
    low, high = torch.zeros(1, 1, 2), torch.full((1, 1, 2), 4.0)
    prior = CellPrior(low, high, **FLUX)
    true_loc = torch.tensor([[[[1.7, 2.2]]]])
    rate = pm.render(true_loc, torch.tensor([[[true_flux]]]), torch.zeros(1, 2), 4, 4)
    image = pm.sample_image(rate).squeeze(1)  # [1, 4, 4]

    # grid posterior: uniform loc on [0,4)^2, Pareto flux on a log grid
    g = (torch.arange(80) + 0.5) * 0.05
    gh, gw = torch.meshgrid(g, g, indexing="ij")
    loc_grid = torch.stack([gh.flatten(), gw.flatten()], -1)  # [L, 2]
    f_grid = torch.logspace(
        torch.log10(torch.tensor(FLUX["flux_lower"])),
        torch.log10(torch.tensor(FLUX["flux_upper"])),
        3000,
    )
    L = loc_grid.shape[0]
    unit = pm.contribution(
        loc_grid[None], torch.ones(1, L), torch.zeros(1, 2), 4, 4
    )  # [1, L, 4, 4] light per unit flux
    logpost = torch.empty(L, f_grid.shape[0])
    for k in range(0, f_grid.shape[0], 250):
        fk = f_grid[k : k + 250]
        r = pm.background + unit[0, :, None] * fk[None, :, None, None]  # [L, F, 4, 4]
        ll = pm.loglik(image.expand(L, 4, 4), r)
        # Pareto density times Jacobian of the log grid (f d log f)
        logpost[:, k : k + 250] = ll - (FLUX["flux_alpha"] + 1) * fk.log() + fk.log()
    post = (logpost - logpost.max()).exp()
    post = post / post.sum()
    detected = f_grid > THRESHOLD
    p_detect_grid = post[:, detected].sum().item()
    mean_h_given_detect = (
        (post[:, detected].sum(-1) * loc_grid[:, 0]).sum() / post[:, detected].sum()
    ).item()

    term = PixelTerm(
        image=image,
        origin=torch.zeros(1, 2),
        slot_mask=torch.ones(1, dtype=torch.bool),
        a=0.0,
        b=1.0,
    )
    smc = TemperedSMC(prior, pm, [term], num_particles=4000, num_sweeps=10, **kernel)
    locs, fluxes = smc.run()
    det = fluxes[0, :, 0] > THRESHOLD
    p_detect_smc = det.float().mean().item()
    mean_f_grid = (post.sum(0) * f_grid).sum().item()
    mean_f_smc = fluxes[0, :, 0].mean().item()
    print(
        f"flux={true_flux} {kernel}: P(detect) grid={p_detect_grid:.3f} "
        f"smc={p_detect_smc:.3f}; E[flux] grid={mean_f_grid:.3f} smc={mean_f_smc:.3f}"
    )
    assert abs(p_detect_smc - p_detect_grid) < 0.05, (p_detect_smc, p_detect_grid)
    assert abs(mean_f_smc - mean_f_grid) < 0.05 * max(mean_f_grid, 1.0)
    if p_detect_grid > 0.2:
        mean_h_smc = locs[0, det, 0, 0].mean().item()
        assert abs(mean_h_smc - mean_h_given_detect) < 0.1


def test_sweep_does_not_depend_on_chunk_size(monkeypatch):
    """Rendering the slots' light one slot or many slots at a time gives the
    same chain."""
    outs = []
    for chunk in (1.0, 1e9):
        monkeypatch.setattr(TemperedSMC, "CHUNK_ELEMENTS", chunk)
        torch.manual_seed(3)
        smc = _small_problem(num_particles=40)
        outs.append(smc.run())
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])


def test_fast_contribution_matches_reference():
    """The separable PSF evaluation equals the original formula."""
    torch.manual_seed(0)
    for R in (3, 8, 16):
        pm = PixelModel(**{**M71, "psf_radius": R})
        locs = torch.rand(3, 50, 2) * 30 - 5
        fluxes = torch.rand(3, 50) * 500
        origin = torch.tensor([[0.0, 0.0], [4.0, -2.0], [10.0, 7.0]])
        a = pm.contribution(locs, fluxes, origin, 14, 11)
        b = pm.contribution_reference(locs, fluxes, origin, 14, 11)
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-2)
        assert (a[b == 0] == 0).all()  # same truncation
