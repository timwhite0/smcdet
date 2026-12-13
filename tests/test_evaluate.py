"""Tests of the study's evaluation (experiments/m71region/evaluate.py).

The checks must come out nominal when the "posterior" draws and the truth are
exchangeable (here: independent prior draws, i.e. no data), and must flag
draws that are not.
"""

import os
import sys

import torch

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "experiments", "m71region")
)

import evaluate as ev  # noqa: E402
from smcdet.cells import TileLayout  # noqa: E402
from smcdet.prior import CellPrior  # noqa: E402

from test_spikeslab import FLUX, ON_RATE  # noqa: E402

H = W = 32


def _prior(on_rate):
    lay = TileLayout(
        tile_dim=8, pad=4, slots_per_core=20, region_shape=(H, W), on_rate=on_rate
    )
    g = lay.global_slots()
    low, high = g.low_high()
    return CellPrior(low[None], high[None], **FLUX, on_prob=g.on_prob()[None])


def _fake_run(P, draw_rate, oracle=False, index=0):
    tl, tf = _prior(ON_RATE).sample(1)
    locs, fluxes = _prior(draw_rate).sample(P)
    cat, slot = torch.nonzero(fluxes[0] > 0, as_tuple=True)
    on = tf[0, 0] > 0
    ll = torch.randn(P + 1)
    return dict(
        cat=cat.to(torch.int16),
        locs=locs[0][cat, slot],
        fluxes=fluxes[0][cat, slot],
        num_catalogs=P,
        true_locs=tl[0, 0][on],
        true_fluxes=tf[0, 0][on],
        shape=(H, W),
        seconds=1.0,
        config=dict(oracle=oracle, tile=16, groups=P, per_group=1),
        index=index,
        diagnostics=[dict(num_iters=3, cap_hit=[0.0])],
        loglik=ll[:P],
        loglik_true=ll[P].item(),
    )


def _summary(draw_rate, num_images=40, P=300, **kw):
    gen = torch.Generator().manual_seed(1)
    runs = [_fake_run(P, draw_rate, index=i, **kw) for i in range(num_images)]
    return ev.summarize([ev.image_metrics(o, gen, num_match=5) for o in runs], gen)


def _z(est_se, nominal):
    return abs(est_se[0] - nominal) / est_se[1]


def test_exchangeable_draws_are_judged_calibrated():
    torch.manual_seed(0)
    S = _summary(ON_RATE)
    for k in ("count8_all", "count16_all", "flux16_all", "count8_interior"):
        assert _z(S[k + "_cov50"], 0.5) < 4, (k, S[k + "_cov50"])
        assert _z(S[k + "_cov90"], 0.9) < 4, (k, S[k + "_cov90"])
        assert _z(S[k + "_pitmean"], 0.5) < 4, (k, S[k + "_pitmean"])
    assert _z(S["count8_all_bias"], 0.0) < 4
    for k in ("count_image", "flux_image", "loglik_image"):
        assert _z(S[k + "_pitmean"], 0.5) < 4, (k, S[k + "_pitmean"])
    # ranks are uniform: every decile holds about a tenth of the 16 * 40 units
    u = S["count8_all_pit"]
    assert len(u) == 16 * 40
    frac = torch.histc(u.float(), 10, 0, 1) / len(u)
    assert (frac - 0.1).abs().max() < 0.05
    # profiles and counts by magnitude: posterior / truth = 1
    e, s = S["boundary_all"]
    ok = torch.isfinite(e) & (s > 0)
    assert ok.sum() >= 4 and ((e[ok] - 1).abs() / s[ok] < 4).all(), (e, s)
    e, s = S["mag"]
    assert ((e - 1).abs() / s < 4).all(), (e, s)
    e, s = S["near"]
    ok = torch.isfinite(e) & (s > 0)
    assert ((e[ok] - 1).abs() / s[ok] < 4).all(), (e, s)


def test_overcounting_draws_are_flagged():
    torch.manual_seed(0)
    S = _summary(1.3 * ON_RATE)
    e, s = S["count_image_pitmean"]
    assert e < 0.5 - 4 * s  # the truth ranks low among the draws
    e, s = S["count16_all_bias"]
    assert e > 4 * s and abs(e - 0.3 * ON_RATE * 256) < 4 * s
    e, s = S["boundary_all"]
    ok = torch.isfinite(e) & (s > 0)
    assert (e[ok] > 1.1).all()
    assert _z(S["mag"], 1.3).max() < 4


def test_oracle_runs_skip_whole_image_ranks():
    torch.manual_seed(0)
    S = _summary(ON_RATE, num_images=3, oracle=True)
    assert "count8_all_pitmean" in S and "count16_all_pitmean" in S
    assert "count_image_pitmean" not in S and "loglik_image_pitmean" not in S


def test_units_larger_than_a_tile_get_no_ranks():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    o = _fake_run(30, ON_RATE, oracle=True)
    o["config"]["tile"] = 8
    m = ev.image_metrics(o, gen, num_match=2)
    assert "count8_all_pit" in m and "count16_all_pit" not in m


def test_multiplicity_follows_tile_colors():
    from smcdet.checkerboard import checkerboard_color

    cfg = dict(oracle=False, tile=16, groups=5, per_group=7)
    m16 = ev.multiplicity(cfg, (32, 48), 16)
    colors = [checkerboard_color(i, j) for i in range(2) for j in range(3)]
    assert m16.tolist() == [1.0 if c == 3 else 7.0 for c in colors]
    assert sorted(set(colors)) == [0, 1, 2, 3]
    m8 = ev.multiplicity(cfg, (32, 48), 8).view(4, 6)
    assert torch.equal(
        m8, m16.view(2, 3).repeat_interleave(2, 0).repeat_interleave(2, 1)
    )
    assert (ev.multiplicity(dict(cfg, oracle=True), (32, 48), 8) == 1).all()


def test_pit_with_repeated_draws():
    """K distinct exchangeable draws, each repeated M times: the rank is
    uniform with the multiplicity, and too coarse without it."""
    gen = torch.Generator().manual_seed(0)
    K, M, U = 25, 100, 20000
    x = torch.randn(K + 1, U, generator=gen, dtype=torch.float64)
    draws, truth = x[:K].repeat_interleave(M, 0), x[K]
    u = ev.pit(draws, truth, gen, M)
    cover = ((u >= 0.05) & (u <= 0.95)).float().mean()
    assert abs(cover - 0.9) < 0.01
    assert abs(u.mean() - 0.5) < 0.01 and abs(u.var() - 1 / 12) < 0.003
    naive = ev.pit(draws, truth, gen)
    assert ((naive >= 0.05) & (naive <= 0.95)).float().mean() < 0.86
    # discrete draws with ties
    c = torch.randint(0, 3, (K + 1, U), generator=gen).double()
    u = ev.pit(c[:K].repeat_interleave(M, 0), c[K], gen, torch.full((U,), float(M)))
    assert abs(((u >= 0.05) & (u <= 0.95)).float().mean() - 0.9) < 0.01


def test_unit_tables_and_boundary_distance():
    o = dict(
        shape=(16, 16),
        num_catalogs=2,
        cat=torch.tensor([0, 0, 1, 1, 1], dtype=torch.int16),
        locs=torch.tensor(
            [[1.0, 1.0], [9.0, 15.5], [7.9, 8.0], [-1.0, 3.0], [8.0, 8.0]]
        ),
        fluxes=torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0]),
        true_locs=torch.tensor([[15.0, 0.5], [16.5, 3.0]]),
        true_fluxes=torch.tensor([3.0, 5.0]),
    )
    t = ev.unit_tables(o, 8)
    # units in row-major order: (0,0), (0,1), (1,0), (1,1); outside dropped
    assert t["count"][0].tolist() == [[1, 0, 0, 1], [0, 1, 0, 1]]
    assert t["flux"][0].tolist() == [[1, 0, 0, 2], [0, 4, 0, 16]]
    assert t["count"][1].tolist() == [0, 0, 1, 0]
    assert t["flux"][1].tolist() == [0, 0, 3, 0]
    assert t["edge"].all()
    assert ev.unit_tables(dict(o, shape=(32, 32)), 8)["edge"].sum() == 12
    d = ev.boundary_distance(torch.tensor([[1.0, 4.0], [7.75, 3.0], [12.0, 12.5]]), 8)
    assert torch.allclose(d, torch.tensor([1.0, 0.25, 3.5]))


def test_pit_with_ties():
    gen = torch.Generator().manual_seed(0)
    draws = torch.tensor([[0.0], [1.0], [1.0], [2.0]]).repeat(1, 20000)
    u = ev.pit(draws, torch.ones(20000), gen)  # 1 below, 2 ties, 1 above
    assert u.min() >= 1 / 5 and u.max() <= 4 / 5
    assert abs(u.mean() - 0.5) < 0.01


def test_match():
    tl = torch.tensor([[1.0, 1.0], [5.0, 5.0], [9.0, 9.0]])
    tm = torch.tensor([20.0, 20.0, 20.0])
    el = torch.tensor([[1.2, 1.0], [1.1, 1.0], [5.0, 5.3], [9.0, 9.6], [3.0, 3.0]])
    em = torch.tensor([20.1, 20.1, 20.9, 20.0, 20.0])
    a, b = ev.match(tl, tm, el, em)
    # star 0 -> the closer of two candidates; star 1 fails on magnitude;
    # star 2 fails on distance
    assert a.tolist() == [True, False, False]
    assert b.tolist() == [False, True, False, False, False]
    a, b = ev.match(tl, tm, el[:0], em[:0])
    assert not a.any() and len(b) == 0


def test_drop_masked_removes_sources_on_masked_pixels_only():
    valid = torch.ones(8, 8, dtype=torch.bool)
    valid[2, 3] = False
    o = dict(
        valid=valid,
        cat=torch.tensor([0, 0, 1], dtype=torch.int16),
        locs=torch.tensor([[2.5, 3.9], [2.5, 4.0], [-1.0, 3.5]]),
        fluxes=torch.tensor([1.0, 2.0, 3.0]),
        true_locs=torch.tensor([[2.0, 3.0], [3.0, 3.0], [8.5, 9.0]]),
        true_fluxes=torch.tensor([4.0, 5.0, 6.0]),
    )
    out = ev.drop_masked(o)
    assert out["fluxes"].tolist() == [2.0, 3.0] and out["cat"].tolist() == [0, 1]
    assert out["true_fluxes"].tolist() == [5.0, 6.0]
    assert o["fluxes"].tolist() == [1.0, 2.0, 3.0]  # the input is not modified
