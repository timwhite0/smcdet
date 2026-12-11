"""Structural tests for the reference, DC-SMC, and grouped checkerboard runners.

Statistical agreement between methods is assessed by the head-to-head study
(experiments/headtohead), not here."""

import pytest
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


def test_dcsmc_general_grid():
    """4x4 tiles: four merge levels, all padding dropped, every slot of the
    returned catalog inside its global cell (checks the root slot mapping)."""
    torch.manual_seed(1)
    lay = TileLayout(region_dim=8, tile_dim=2, pad=2, slots_per_core=2)
    pm = PixelModel(**M71)
    low, high = lay.global_slots().low_high()
    prior = CellPrior(low[None], high[None], **FLUX)
    rate = pm.render(*prior.sample(1), torch.zeros(1, 2), 8, 8)
    image = pm.sample_image(rate)[0, 0]
    locs, fluxes, diag = run_dcsmc(image, lay, pm, FLUX, 20, **SMC_KWARGS)
    _check_catalog(lay, locs, fluxes, 20)
    levels = sorted({d["stage"] for d in diag if d["stage"] != "leaves"})
    assert levels == ["level1", "level2", "level3", "level4"]
    # leaves: one run per slot structure, covering all 16 tiles
    assert sum(d["num_nodes"] for d in diag if d["stage"] == "leaves") == 16
    # merges per level: 8, 4, 2, 1
    for lvl, n in zip(levels, (8, 4, 2, 1)):
        assert sum(d["num_nodes"] for d in diag if d["stage"] == lvl) == n
    assert all(d["cost"]["mh_proposals"] > 0 for d in diag)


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
        image, lay, pm, FLUX, K, M, w=1, r=2, **SMC_KWARGS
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


def _grid_problem(seed=0):
    """16x16 region of 4x4-px tiles (a 4x4 grid), density 1/8 per px^2."""
    torch.manual_seed(seed)
    lay = TileLayout(region_dim=16, tile_dim=4, pad=4, slots_per_core=2)
    pm = PixelModel(**{**M71, "psf_radius": 3})
    low, high = lay.global_slots().low_high()
    prior = CellPrior(low[None], high[None], **FLUX)
    rate = pm.render(*prior.sample(1), torch.zeros(1, 2), 16, 16)
    return lay, pm, pm.sample_image(rate)[0, 0]


def test_parallel_checkerboard_histories_are_consistent():
    """n x n grid: every final particle's earlier-color catalogs are shared
    within its group, and the fixed light each group was conditioned on is
    exactly part of that group's final catalog."""
    lay, pm, image = _grid_problem()
    K, M = 3, 4
    recorded = []
    original_render = pm.render

    def render(locs, fluxes, origin, h, w):
        if locs.shape[0] == K and locs.shape[1] == 1:  # conditioning renders
            recorded.append((locs[:, 0].clone(), fluxes[:, 0].clone()))
        return original_render(locs, fluxes, origin, h, w)

    pm.render = render
    locs, fluxes, diag = cb.run_checkerboard(
        image, lay, pm, FLUX, K, M, w=1, r=2, w_processed=2, **SMC_KWARGS
    )
    _check_catalog(lay, locs, fluxes, K * M)
    assert sorted({d["color"] for d in diag}) == [0, 1, 2, 3]
    assert sum(len(d["tiles"]) for d in diag) == 16

    # slot ranges of each tile in the global order
    d_own = {t: lay.own_slots(t).num_slots for t in lay.tiles}
    start, off = {}, 0
    for t in lay.tiles:
        start[t] = off
        off += d_own[t]
    last = [t for t in lay.tiles if cb.checkerboard_color(*t) == 3]
    earlier = [t for t in lay.tiles if t not in last]
    for k in range(K):
        rows = slice(k * M, (k + 1) * M)
        for t in earlier:
            sl = slice(start[t], start[t] + d_own[t])
            assert (locs[rows, sl] == locs[k * M, sl]).all()
            assert (fluxes[rows, sl] == fluxes[k * M, sl]).all()
    # the last color's conditioning catalogs are exactly the groups' catalogs
    last_calls = recorded[-len(last) :]
    for cl, cf in last_calls:
        for k in range(K):
            final = {
                (tuple(lc.tolist()), f.item())
                for lc, f in zip(locs[k * M], fluxes[k * M])
            }
            for lc, f in zip(cl[k], cf[k]):
                assert (tuple(lc.tolist()), f.item()) in final


def test_parallel_checkerboard_rejects_interacting_tiles():
    lay, pm, image = _grid_problem()
    with pytest.raises(ValueError, match="interact"):
        cb.run_checkerboard(image, lay, pm, FLUX, 2, 2, w=2, r=3, **SMC_KWARGS)


def test_dummy_slots_emit_no_light():
    pm = PixelModel(**{**M71, "psf_radius": 3})
    locs = torch.full((2, 3, 4, 2), cb.DUMMY_CELL + 0.5)
    fluxes = torch.full((2, 3, 4), 1e4)
    rate = pm.render(locs, fluxes, torch.tensor([[0.0, 0.0], [12.0, 8.0]]), 16, 16)
    assert torch.isfinite(rate).all()
    assert (rate == pm.background).all()


def _capture_runs(monkeypatch, tiles_per_batch):
    """Run run_checkerboard with a stub sampler (prior draws) and record the
    prior and pixel term of every TemperedSMC run."""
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
    lay, pm, image = _grid_problem()
    cb.run_checkerboard(
        image,
        lay,
        pm,
        FLUX,
        3,
        4,
        w=1,
        r=2,
        w_processed=2,
        tiles_per_batch=tiles_per_batch,
        **SMC_KWARGS,
    )
    return lay, pm, runs


def test_batched_tiles_have_the_unbatched_targets(monkeypatch):
    """Padding tiles to a common batch shape leaves each tile's target
    unchanged: same own and padding slots, and the same log-likelihood for
    any catalog (the dummy slots emit no light, the extra pixels are
    masked). Checked on the first color, whose inputs are deterministic."""
    lay, pm, single = _capture_runs(monkeypatch, 1)
    _, _, batched = _capture_runs(monkeypatch, None)
    first = [s for s in single if s.prior.batch_size == 1][:4]
    big = batched[0]
    B = big.prior.batch_size
    assert B == len(first) == 4  # one run for all four tiles of color 0
    torch.manual_seed(1)
    for q, s in enumerate(first):
        d = s.prior.num_slots
        lo, hi = big.prior.low[q], big.prior.high[q]
        assert torch.equal(lo[:d], s.prior.low[0])
        assert torch.equal(hi[:d], s.prior.high[0])
        assert (lo[d:] == cb.DUMMY_CELL).all()
        # random catalogs: real slots from the tile's prior, dummies from theirs
        locs, fluxes = s.prior.sample(50)
        dl, df = big.prior.sample(50)
        pl = torch.cat([locs[0], dl[q, :, d:]], dim=1)[None]
        pf = torch.cat([fluxes[0], df[q, :, d:]], dim=1)[None]
        h, w = s.term.shape
        ll1 = pm.loglik(
            s.term.image,
            pm.render(locs, fluxes, s.term.origin, h, w),
            s.term.pixel_mask,
        )
        H, W = big.term.shape
        ll2 = pm.loglik(
            big.term.image[q : q + 1],
            pm.render(pl, pf, big.term.origin[q : q + 1], H, W),
            big.term.pixel_mask[q : q + 1],
        )
        assert torch.allclose(ll1, ll2, rtol=1e-5)


def test_select_histories():
    """One row per group: every group exactly once, each of its rows equally
    likely. Random: the same call as before the option existed."""
    for K, M in ((3, 4), (25, 100), (7, 1)):
        idx = cb._select_histories(K, M, True)
        assert idx.shape == (K,)
        assert (idx // M == torch.arange(K)).all()
    K, M, reps = 4, 5, 20000
    torch.manual_seed(0)
    picks = torch.stack([cb._select_histories(K, M, True) for _ in range(reps)]) % M
    freq = torch.stack([torch.bincount(picks[:, k], minlength=M) for k in range(K)])
    assert ((freq / reps - 1 / M).abs() < 0.015).all()  # 5 standard errors
    torch.manual_seed(1)
    a = cb._select_histories(K, M, False)
    torch.manual_seed(1)
    assert torch.equal(a, torch.randperm(K * M)[:K])


def _distinct(lay, locs, fluxes):
    """Number of distinct draws of each tile's own slots among the catalogs."""
    out, off = {}, 0
    for t in lay.tiles:
        d = lay.own_slots(t).num_slots
        rows = torch.cat([locs[:, off : off + d].flatten(1), fluxes[:, off : off + d]], 1)  # fmt: skip
        out[t] = len(torch.unique(rows, dim=0))
        off += d
    return out


def test_history_selection_per_group_keeps_every_history():
    """With one history per group, tiles of the second and third colors keep
    K distinct draws; with random selection they lose some. The catalogs of a
    group still share their earlier tiles."""
    K, M = 6, 5
    lay, pm, image = _grid_problem()
    with pytest.raises(ValueError):
        cb.run_checkerboard(image, lay, pm, FLUX, K, M, w=1, r=2, w_processed=2, history_selection="x", **SMC_KWARGS)  # fmt: skip
    counts = {}
    for sel in ("per_group", "random"):
        torch.manual_seed(3)
        locs, fluxes, _ = cb.run_checkerboard(image, lay, pm, FLUX, K, M, w=1, r=2, w_processed=2, history_selection=sel, **SMC_KWARGS)  # fmt: skip
        _check_catalog(lay, locs, fluxes, K * M)
        n = _distinct(lay, locs, fluxes)
        counts[sel] = {c: [n[t] for t in lay.tiles if cb.checkerboard_color(*t) == c] for c in range(4)}  # fmt: skip
        off = 0
        for t in lay.tiles:
            d = lay.own_slots(t).num_slots
            if cb.checkerboard_color(*t) != 3:
                for k in range(K):
                    rows = slice(k * M, (k + 1) * M)
                    assert (locs[rows, off : off + d] == locs[k * M, off : off + d]).all()  # fmt: skip
                    assert (fluxes[rows, off : off + d] == fluxes[k * M, off : off + d]).all()  # fmt: skip
            off += d
    assert all(x == K for c in (1, 2) for x in counts["per_group"][c])
    assert all(x <= K for x in counts["per_group"][0])
    # random selection repeats histories: fewer distinct draws in total
    total = {s: sum(sum(counts[s][c]) for c in (0, 1)) for s in counts}
    assert total["random"] < total["per_group"]


def test_history_selection_default_is_unchanged():
    """The default reproduces a run made with the option spelled out."""
    lay, pm, image = _grid_problem()
    out = []
    for kw in ({}, {"history_selection": "random"}):
        torch.manual_seed(5)
        out.append(cb.run_checkerboard(image, lay, pm, FLUX, 3, 4, w=1, r=2, w_processed=2, **kw, **SMC_KWARGS)[:2])  # fmt: skip
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
