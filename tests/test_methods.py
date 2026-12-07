"""Structural tests for the reference, DC-SMC, and grouped checkerboard runners.

Statistical agreement between methods is assessed by the head-to-head study
(experiments/headtohead), not here."""

import torch

import smcdet.checkerboard as cb
from smcdet.cells import TileLayout
from smcdet.dcsmc import run_dcsmc
from smcdet.prior import CellPrior
from smcdet.tempered import PixelModel, run_reference

from test_tempered import FLUX, M71

SMC_KWARGS = dict(num_sweeps=1, max_iters=50)


def _problem(seed=0):
    torch.manual_seed(seed)
    lay = TileLayout(region_dim=4, tile_dim=2, pad=2, slots_per_core=2)
    pm = PixelModel(**M71)
    low, high = lay.global_slots().low_high()
    prior = CellPrior(low[None], high[None], **FLUX)
    rate = pm.render(*prior.sample(1), torch.zeros(1, 2), 4, 4)
    image = pm.sample_image(rate)[0, 0]  # [4, 4]
    return lay, pm, image


def _check_catalog(lay, locs, fluxes, n):
    low, high = lay.global_slots().low_high()
    d = low.shape[0]
    assert locs.shape == (n, d, 2) and fluxes.shape == (n, d)
    assert ((locs >= low) & (locs <= high)).all()
    assert (fluxes >= FLUX["flux_lower"]).all()


def test_reference_runs():
    lay, pm, image = _problem()
    locs, fluxes, smc = run_reference(image, lay, pm, FLUX, 30, **SMC_KWARGS)
    _check_catalog(lay, locs, fluxes, 30)
    assert (smc.tau == 1).all()


def test_dcsmc_runs_and_drops_all_padding():
    lay, pm, image = _problem()
    for naive in (False, True):
        locs, fluxes, diag = run_dcsmc(
            image, lay, pm, FLUX, 30, naive=naive, **SMC_KWARGS
        )
        _check_catalog(lay, locs, fluxes, 30)
        stages = [d["stage"] for d in diag]
        assert stages == ["leaves", "level1", "level2"]
        assert diag[1]["num_dropped"] > 0 and diag[2]["num_dropped"] > 0
        if naive:
            assert diag[1]["num_iters"] == 0


def test_grouped_checkerboard_histories_are_consistent():
    """Every final particle's earlier-tile catalogs must equal the catalogs its
    group was conditioned on at the last tile."""
    lay, pm, image = _problem()
    K, M = 4, 5

    recorded = []
    original_render = pm.render

    def render(locs, fluxes, origin, h, w):
        recorded.append((locs.clone(), fluxes.clone()))
        return original_render(locs, fluxes, origin, h, w)

    pm.render = render
    locs, fluxes, diag = cb.run_grouped_checkerboard(
        image, lay, pm, FLUX, K, M, image_pad=2, **SMC_KWARGS
    )
    _check_catalog(lay, locs, fluxes, K * M)
    assert [d["num_cond_slots"] for d in diag] == [0, 8, 16, 24]

    # conditioning used for the last tile (0, 1): tiles (0,0), (1,0), (1,1)
    cond_locs, cond_fluxes = recorded[-1]  # [K, 1, 24, 2], [K, 1, 24]
    slots_per_tile = lay.own_slots((0, 0)).num_slots
    offset = {t: i * slots_per_tile for i, t in enumerate(lay.tiles)}
    order = [(0, 0), (1, 0), (1, 1)]  # processing order = conditioning order
    for g in range(K):
        rows = slice(g * M, (g + 1) * M)
        for i, t in enumerate(order):
            sl = slice(offset[t], offset[t] + slots_per_tile)
            cl = cond_locs[g, 0, i * slots_per_tile : (i + 1) * slots_per_tile]
            cf = cond_fluxes[g, 0, i * slots_per_tile : (i + 1) * slots_per_tile]
            assert torch.equal(locs[rows, sl], cl.expand(M, -1, -1))
            assert torch.equal(fluxes[rows, sl], cf.expand(M, -1))
