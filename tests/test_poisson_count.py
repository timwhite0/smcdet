"""Tests for the Poisson count prior on source slots: the number of slots
that are on in a cell is Poisson, truncated at the cell's slots."""

import itertools
import math

import pytest
import torch
from scipy import stats

import smcdet.checkerboard as cb
from smcdet.cells import TileLayout
from smcdet.prior import CellPrior
from smcdet.tempered import PixelModel, PixelTerm, TemperedSMC, run_reference
from smcdet.tempered_local import LocalTemperedSMC

from test_tempered import M71

LOWER = 10 ** ((22.5 - 24) / 2.5)
UPPER = 10 ** ((22.5 - 14) / 2.5)
FLUX = dict(flux_alpha=0.2043, flux_lower=LOWER, flux_upper=UPPER)
ON_RATE = 0.0312
SMC = dict(
    num_sweeps=2,
    max_iters=60,
    flux_proposal="log",
    fluxes_stdev=0.3,
    prior_proposal_prob=0.25,
)


def _truncated_poisson(lam, S):
    p = stats.poisson.pmf(range(S + 1), lam)
    return torch.tensor(p / p.sum())


def _cells_prior(slots=(3, 12, 5), means=(1.5, 2.0, 0.0), B=2):
    """One row of cells with the given slots and means, interleaved so that a
    cell's slots are not contiguous, repeated over B rows."""
    cell = torch.tensor([c for c, n in enumerate(slots) for _ in range(n)])
    perm = torch.randperm(len(cell), generator=torch.Generator().manual_seed(3))
    cell = cell[perm]
    q = torch.tensor([m / n for m, n in zip(means, slots)])[cell]
    d = len(cell)
    prior = CellPrior(
        torch.zeros(B, d, 2),
        torch.ones(B, d, 2) * 4,
        **FLUX,
        on_prob=q.expand(B, d),
        cell_index=cell.expand(B, d),
    )
    return prior, cell


# ---------------------------------------------------------------- layout


def test_poisson_layout_has_the_binomial_layouts_cells():
    kw = dict(tile_dim=4, pad=4, slots_per_core=3, region_shape=(16, 8))
    a = TileLayout(**kw, on_rate=ON_RATE)
    b = TileLayout(**kw, on_rate=ON_RATE, count_prior="poisson")
    ga, gb = a.global_slots(), b.global_slots()
    assert (ga.rects, ga.counts, ga.on_probs) == (gb.rects, gb.counts, gb.on_probs)
    assert ga.count_prior == "binomial" and gb.count_prior == "poisson"
    assert set(ga.prior_kwargs()) == {"on_prob"}
    assert torch.equal(ga.prior_kwargs()["on_prob"], ga.on_prob())
    kwb = gb.prior_kwargs()
    assert torch.equal(kwb["on_prob"], ga.on_prob())
    # the cell index counts the rectangles in order
    assert torch.equal(
        torch.bincount(kwb["cell_index"]), torch.tensor(gb.counts, dtype=torch.long)
    )
    assert (kwb["cell_index"].diff() >= 0).all()
    # padding and sums of slots keep the count prior
    tile, processed = (1, 0), [(0, 0)]
    window = b.cond_window(tile, processed, 1, 2)
    pads = b.cond_pad_slots(tile, processed, window, 2)
    assert pads.count_prior == "poisson"
    both = b.own_slots(tile) + pads
    assert both.count_prior == "poisson"
    assert int(both.cell_index().max()) + 1 == len(both.rects)


def test_poisson_slots_do_not_hand_out_bare_on_probabilities():
    lay = TileLayout(
        tile_dim=4, pad=4, slots_per_core=3, region_dim=8, on_rate=ON_RATE,
        count_prior="poisson",
    )  # fmt: skip
    with pytest.raises(ValueError, match="prior_kwargs"):
        lay.global_slots().on_prob()
    other = TileLayout(tile_dim=4, pad=4, slots_per_core=3, region_dim=8, on_rate=ON_RATE)  # fmt: skip
    with pytest.raises(ValueError, match="different count priors"):
        lay.own_slots((0, 0)) + other.own_slots((0, 1))


def test_poisson_layout_rejects_bad_arguments():
    kw = dict(tile_dim=4, pad=4, region_dim=8)
    with pytest.raises(ValueError, match="needs an on_rate"):
        TileLayout(**kw, slots_per_core=4, count_prior="poisson")
    with pytest.raises(ValueError, match="below the slot density"):
        TileLayout(**kw, slots_per_core=4, on_rate=0.25, count_prior="poisson")
    with pytest.raises(ValueError, match="count_prior"):
        TileLayout(**kw, slots_per_core=4, on_rate=0.1, count_prior="negbin")


def test_truncation_is_the_poisson_tail():
    lay = TileLayout(
        tile_dim=4, pad=4, slots_per_core=3, region_shape=(16, 8), on_rate=0.1,
        count_prior="poisson",
    )  # fmt: skip
    g = lay.global_slots()
    for n, q, t in zip(g.counts, g.on_probs, g.truncation()):
        assert math.isclose(t, stats.poisson.sf(n, n * q), rel_tol=1e-9, abs_tol=1e-15)


# ----------------------------------------------------------------- prior


def test_prior_rejects_inconsistent_cells():
    low, high = torch.zeros(1, 4, 2), torch.ones(1, 4, 2)
    cell = torch.tensor([[0, 0, 1, 1]])
    with pytest.raises(ValueError, match="needs on_prob"):
        CellPrior(low, high, **FLUX, cell_index=cell)
    with pytest.raises(ValueError, match="share"):
        CellPrior(low, high, **FLUX, on_prob=torch.tensor([[0.1, 0.2, 0.3, 0.3]]), cell_index=cell)  # fmt: skip
    with pytest.raises(ValueError, match="below its number of slots"):
        CellPrior(low, high, **FLUX, on_prob=torch.tensor([[1.0, 1.0, 0.3, 0.3]]), cell_index=cell)  # fmt: skip
    with pytest.raises(ValueError, match="shape"):
        CellPrior(low, high, **FLUX, on_prob=torch.full((1, 4), 0.2), cell_index=cell[0])  # fmt: skip


def test_prior_reports_its_count_prior():
    low, high = torch.zeros(1, 2, 2), torch.ones(1, 2, 2)
    assert CellPrior(low, high, **FLUX).count_prior is None
    on = torch.full((1, 2), 0.3)
    assert CellPrior(low, high, **FLUX, on_prob=on).count_prior == "binomial"
    cell = torch.zeros(1, 2, dtype=torch.long)
    assert CellPrior(low, high, **FLUX, on_prob=on, cell_index=cell).count_prior == "poisson"  # fmt: skip


def test_sample_counts_are_truncated_poisson_per_cell():
    """Counts per cell follow the truncated Poisson (a 3-slot cell with mean
    1.5 is truncated visibly), cells are independent, a cell with mean 0 is
    never on, and each set of slots is equally likely given the count."""
    torch.manual_seed(0)
    slots, means = (3, 12, 5), (1.5, 2.0, 0.0)
    prior, cell = _cells_prior(slots, means)
    N = 200000
    locs, fluxes = prior.sample(N)
    assert ((locs >= 0) & (locs <= 4)).all()
    on = fluxes > 0
    assert ((fluxes[on] >= LOWER) & (fluxes[on] <= UPPER)).all()
    n = prior.cell_counts(fluxes)  # [B, N, C]
    for b in range(2):
        for c, (S, lam) in enumerate(zip(slots, means)):
            emp = torch.bincount(n[b, :, c].long(), minlength=S + 1).double() / N
            assert emp.shape[0] == S + 1  # never more than the cell's slots
            assert (emp - _truncated_poisson(lam, S)).abs().max() < 0.005, (c, emp)
        # cells are independent
        assert abs(torch.corrcoef(n[b, :, :2].T)[0, 1]) < 0.01
        # every slot of a cell is on equally often: E n / S
        rate = on[b].double().mean(0)
        for c, (S, lam) in enumerate(zip(slots, means)):
            want = (_truncated_poisson(lam, S) * torch.arange(S + 1)).sum() / S
            assert (rate[cell == c] - want).abs().max() < 0.005
    # given two slots on in the 3-slot cell, each pair is equally likely
    three = on[0][:, cell == 0]
    pairs = three[three.sum(-1) == 2].double().mean(0)
    assert (pairs - 2 / 3).abs().max() < 0.01


def test_log_prob_sums_to_one_over_the_on_off_patterns():
    """A cell of 3 slots (mean 1.5) and one of 2 (mean 0.4): the density,
    integrated over locations and fluxes, sums to one over the 2^5 patterns,
    and each pattern has the probability Poisson(n) / Z / binom(S, n)."""
    slots, means = (3, 2), (1.5, 0.4)
    prior, cell = _cells_prior(slots, means, B=1)
    d = len(cell)
    torch.manual_seed(1)
    locs = torch.rand(1, 1, d, 2) * 4
    flux = prior.flux_prior.sample([d]).clamp(LOWER, UPPER)
    log_flux_density = prior.flux_prior.log_prob(flux)
    total = 0.0
    for z in itertools.product([0, 1], repeat=d):
        z = torch.tensor(z, dtype=torch.bool)
        lp = prior.log_prob(locs, torch.where(z, flux, torch.zeros(d))[None, None])
        # remove the densities of locations and of the fluxes that are on
        log_p = lp.item() + prior.log_area.item() - log_flux_density[z].sum().item()
        want = 0.0
        for c, (S, lam) in enumerate(zip(slots, means)):
            n = int(z[cell == c].sum())
            want += math.log(_truncated_poisson(lam, S)[n] / math.comb(S, n))
        assert math.isclose(log_p, want, rel_tol=1e-5, abs_tol=1e-5)
        total += math.exp(log_p)
    assert math.isclose(total, 1.0, rel_tol=1e-5)


def test_log_prob_is_minus_infinity_for_a_source_in_an_empty_cell():
    prior, cell = _cells_prior((3, 12, 5), (1.5, 2.0, 0.0), B=1)
    d = len(cell)
    fluxes = torch.zeros(1, 1, d)
    locs = torch.ones(1, 1, d, 2)
    assert torch.isfinite(prior.log_prob(locs, fluxes)).all()
    fluxes[0, 0, (cell == 2).nonzero()[0, 0]] = 1.0
    assert prior.log_prob(locs, fluxes).item() == -math.inf


def test_switch_log_ratio_is_the_prior_ratio_over_the_proposal_ratio():
    """log p(z') - log p(z) - [log q(on) - log q(off)] for every slot and
    every pattern of a small cell, from log_prob."""
    slots, means = (3, 2), (1.5, 0.4)
    prior, cell = _cells_prior(slots, means, B=1)
    d = len(cell)
    locs = torch.ones(1, 1, d, 2)
    q = prior.on_prob[0].double()
    for z in itertools.product([0.0, 1.0], repeat=d):
        z = torch.tensor(z)
        n = prior.cell_counts(z[None, None])[0, 0]  # [C]
        base = prior.log_prob(locs, z[None, None]).double().item()
        g = prior.flux_prior.log_prob(torch.tensor(1.0)).item()
        for j in range(d):
            z2 = z.clone()
            z2[j] = 1 - z[j]
            new = prior.log_prob(locs, z2[None, None]).double().item()
            on = bool(z2[j] > 0)
            # target ratio without the flux density of the slot switched
            target = new - base - (g if on else -g)
            proposal = (q[j].log() - torch.log1p(-q[j])).item() * (1 if on else -1)
            got = prior.switch_log_ratio(
                torch.tensor([0]), torch.tensor([j]), n[cell[j]][None], torch.tensor([on])
            ).item()  # fmt: skip
            assert math.isclose(got, target - proposal, rel_tol=1e-4, abs_tol=1e-4)


def test_sample_proposal_is_the_independent_marginal():
    torch.manual_seed(4)
    prior, cell = _cells_prior((3, 12, 5), (1.5, 2.0, 0.0), B=1)
    _, f = prior.sample_proposal(100000)
    rate = (f[0] > 0).double().mean(0)
    assert (rate - prior.on_prob[0]).abs().max() < 0.006
    # independent slots: the 12-slot cell's count is binomial, not Poisson
    n = (f[0][:, cell == 1] > 0).sum(-1).double()
    assert abs(n.var() - 2.0 * (1 - 2.0 / 12)) < 0.05


def test_binomial_sample_is_sample_proposal():
    low, high = torch.zeros(2, 5, 2), torch.ones(2, 5, 2)
    prior = CellPrior(low, high, **FLUX, on_prob=torch.full((2, 5), 0.3))
    torch.manual_seed(9)
    a = prior.sample(50)
    torch.manual_seed(9)
    b = prior.sample_proposal(50)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# --------------------------------------------------------------- sampler


@pytest.fixture
def double(monkeypatch):
    """Double precision throughout (as in test_tempered_local.py)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", torch.Tensor.double)
    yield
    torch.set_default_dtype(old)


def _flat_problem(cls, num_particles, slots=(3, 12, 5), means=(1.5, 2.0, 0.0)):
    """Cells of slots over a 6 x 6 window, for sweeps at tau = 0."""
    prior, cell = _cells_prior(slots, means)
    B, d = prior.batch_size, prior.num_slots
    pm = PixelModel(**{**M71, "psf_radius": 2})
    term = PixelTerm(
        image=torch.full((B, 6, 6), float(pm.background)),
        origin=torch.zeros(B, 2),
        slot_mask=torch.ones(d, dtype=torch.bool),
        a=0.0,
        b=1.0,
    )
    kw = dict(SMC, prior_proposal_prob=0.5)
    return cls(prior, pm, [term], num_particles, **kw), cell


@pytest.mark.parametrize("cls", [TemperedSMC, LocalTemperedSMC])
@pytest.mark.parametrize("start", ["empty", "full"])
def test_sweeps_at_zero_likelihood_weight_leave_the_poisson_prior(cls, start):
    """With no weight on the likelihood the sweeps target the prior. Started
    with every slot off, or with every cell full, the number of slots on in
    each cell converges to its truncated Poisson (not to the binomial of
    independent slots), cells are independent, and slots are exchangeable."""
    torch.manual_seed(0)
    slots, means = (3, 12, 5), (1.5, 2.0, 0.0)
    smc, cell = _flat_problem(cls, 6000, slots, means)
    locs, fluxes = smc.prior.sample(smc.N)
    if start == "empty":
        fluxes = torch.zeros_like(fluxes)
    else:  # every slot of a cell with a positive mean on
        fluxes = torch.where(
            (cell != 2).expand_as(fluxes), torch.ones_like(fluxes), 0.0
        )
    smc.locs, smc.fluxes = locs, fluxes
    smc.tau = torch.zeros(smc.B)
    smc._recompute()
    for _ in range(60):
        smc._sweep()
    n = smc.prior.cell_counts(smc.fluxes)  # [B, N, C]
    for b in range(smc.B):
        for c, (S, lam) in enumerate(zip(slots, means)):
            emp = torch.bincount(n[b, :, c].long(), minlength=S + 1).double() / smc.N
            assert (emp - _truncated_poisson(lam, S)).abs().max() < 0.025, (c, emp)
        assert abs(torch.corrcoef(n[b, :, :2].T)[0, 1]) < 0.05
    # the 12-slot cell: variance of a Poisson(2) (2.0), not of 12 independent
    # slots (2 x (1 - 2 / 12) = 1.67)
    var = n[:, :, 1].var().item()
    assert abs(var - 2.0) < 0.12, var
    rate = (smc.fluxes > 0).double().mean((0, 1))
    for c, (S, lam) in enumerate(zip(slots, means)):
        want = (_truncated_poisson(lam, S) * torch.arange(S + 1)).sum() / S
        assert (rate[cell == c] - want).abs().max() < 0.025
    on = smc.fluxes > 0
    assert ((smc.fluxes[on] >= LOWER) & (smc.fluxes[on] <= UPPER)).all()


def test_binomial_sweeps_at_zero_likelihood_weight_stay_binomial():
    """The same sweeps without cells keep independent slots: the control of
    the test above."""
    torch.manual_seed(0)
    prior, cell = _cells_prior()
    plain = CellPrior(prior.low, prior.high, **FLUX, on_prob=prior.on_prob)
    pm = PixelModel(**{**M71, "psf_radius": 2})
    term = PixelTerm(
        image=torch.full((2, 6, 6), float(pm.background)),
        origin=torch.zeros(2, 2),
        slot_mask=torch.ones(plain.num_slots, dtype=torch.bool),
        a=0.0,
        b=1.0,
    )
    smc = TemperedSMC(plain, pm, [term], 6000, **dict(SMC, prior_proposal_prob=0.5))
    smc.locs, smc.fluxes = plain.sample(smc.N)
    smc.fluxes = torch.zeros_like(smc.fluxes)
    smc.tau = torch.zeros(smc.B)
    smc._recompute()
    for _ in range(60):
        smc._sweep()
    n = (smc.fluxes[:, :, cell == 1] > 0).sum(-1).double()
    assert abs(n.var().item() - 2.0 * (1 - 2.0 / 12)) < 0.1


def test_local_sweep_makes_the_same_draws_under_a_poisson_prior(double):
    """As test_tempered_local.py, with a Poisson count prior: two cells of
    three slots, mean 1.5 each."""
    import test_tempered_local as tl

    out = []
    for cls in (TemperedSMC, LocalTemperedSMC):
        smc = tl._problem(cls, radius=2)
        p = smc.prior
        cell = torch.tensor([0, 0, 0, 1, 1, 1]).expand(p.batch_size, 6)
        smc.prior = CellPrior(p.low, p.high, **tl.FLUX, on_prob=p.on_prob, cell_index=cell)  # fmt: skip
        smc._poisson = True
        torch.manual_seed(11)
        locs, fluxes = smc.run()
        out.append((locs, fluxes, smc.log_normalizing_constant, smc.num_iters))
    (l0, f0, z0, n0), (l1, f1, z1, n1) = out
    assert n0 == n1 and n0 > 3
    assert torch.allclose(l0, l1, rtol=0, atol=1e-9)
    assert torch.allclose(f0, f1, rtol=1e-9, atol=0)
    assert torch.allclose(z0, z1, rtol=0, atol=1e-7)
    assert (f0 > 0).any() and (f0 == 0).any()


def test_sampler_detects_a_poisson_prior():
    smc, _ = _flat_problem(TemperedSMC, 4)
    assert smc._poisson
    p = smc.prior
    plain = CellPrior(p.low, p.high, **FLUX, on_prob=p.on_prob)
    assert not TemperedSMC(plain, smc.pm, smc.terms, 4, **SMC)._poisson
    assert TemperedSMC(plain, smc.pm, smc.terms, 4, **SMC)._cell_counts() is None


# ------------------------------------------------- posterior on a tiny problem


def test_reference_matches_importance_sampling_under_a_poisson_prior():
    """One 4 x 4 tile, 4 slots, mean 1.6 sources, one faint source in the
    image: the SMC posterior over the number of sources matches importance
    sampling from the Poisson prior, and differs from the posterior under
    independent slots, so the count prior's factor in the moves is tested."""
    torch.manual_seed(2)
    pm = PixelModel(**{**M71, "psf_radius": 3})
    kw = dict(region_dim=4, tile_dim=4, pad=0, slots_per_core=4, on_rate=0.1)
    lay = TileLayout(**kw, count_prior="poisson")
    true_locs = torch.tensor([[[[1.3, 2.2], [0, 0], [0, 0], [0, 0]]]])
    true_fluxes = torch.tensor([[[0.5, 0.0, 0.0, 0.0]]])
    rate = pm.render(true_locs, true_fluxes, torch.zeros(1, 2), 4, 4)
    image = pm.sample_image(rate)[0, 0]

    def importance(layout):
        g = layout.global_slots()
        low, high = g.low_high()
        count = {k: v[None] for k, v in g.prior_kwargs().items()}
        prior = CellPrior(low[None], high[None], **FLUX, **count)
        locs, fluxes = prior.sample(400000)
        ll = pm.loglik(image[None], pm.render(locs, fluxes, torch.zeros(1, 2), 4, 4))[0]
        w = (ll - ll.max()).exp()
        w = w / w.sum()
        assert 1 / (w**2).sum() > 2000
        cnt = (fluxes[0] > 0).sum(-1)
        return torch.zeros(5).index_add_(0, cnt, w), (w * fluxes[0].sum(-1)).sum()

    p_is, flux_is = importance(lay)
    p_binomial, _ = importance(TileLayout(**kw))
    assert 0.5 * (p_is - p_binomial).abs().sum() > 0.06  # the priors differ here

    _, f, smc = run_reference(image, lay, pm, FLUX, 8000, **dict(SMC, num_sweeps=10))
    assert smc._poisson and (smc.tau == 1).all()
    p_smc = torch.bincount((f > 0).sum(-1), minlength=5).float() / f.shape[0]
    assert 0.5 * (p_smc - p_is).abs().sum() < 0.03, (p_smc, p_is, p_binomial)
    assert abs(f.sum(-1).mean() - flux_is) < 0.08 * flux_is, (f.sum(-1).mean(), flux_is)


# ------------------------------------------------------------ checkerboard


def _rect_problem(seed=0, on_rate=ON_RATE):
    torch.manual_seed(seed)
    lay = TileLayout(
        tile_dim=4, pad=4, slots_per_core=3, region_shape=(16, 8), on_rate=on_rate,
        count_prior="poisson",
    )  # fmt: skip
    pm = PixelModel(**{**M71, "psf_radius": 3})
    g = lay.global_slots()
    low, high = g.low_high()
    count = {k: v[None] for k, v in g.prior_kwargs().items()}
    prior = CellPrior(low[None], high[None], **FLUX, **count)
    rate = pm.render(*prior.sample(1), torch.zeros(1, 2), 16, 8)
    return lay, pm, pm.sample_image(rate)[0, 0]


def test_checkerboard_builds_poisson_priors_with_a_dummy_cell(monkeypatch):
    import smcdet.tempered as tempered

    runs = []

    class Stub:
        def __init__(self, prior, pm, terms, n, **kw):
            self.prior, self.n = prior, n
            self.num_iters, self.cost = 0, {}
            runs.append(self)

        def run(self):
            return self.prior.sample(self.n)

    monkeypatch.setattr(tempered, "TemperedSMC", Stub)
    lay, pm, image = _rect_problem()
    cb.run_checkerboard(image, lay, pm, FLUX, 2, 3, w=1, r=2, w_processed=2, **SMC)
    assert len(runs) == 4
    processed = []
    for c, run in enumerate(runs):
        prior = run.prior
        assert prior.count_prior == "poisson"
        tiles = [t for t in lay.tiles if cb.checkerboard_color(*t) == c]
        rows = prior.batch_size // len(tiles)
        for q, t in enumerate(tiles):
            window = lay.cond_window(t, processed, 1, 2)
            slots = lay.own_slots(t) + lay.cond_pad_slots(t, processed, window, 2)
            d, C = slots.num_slots, len(slots.rects)
            row = q * rows
            assert torch.equal(prior.cell_index[row, :d], slots.cell_index())
            # slots, means and on-probabilities of the tile's cells
            assert prior.cell_slots[row, :C].tolist() == list(slots.counts)
            want = torch.tensor([n * p for n, p in zip(slots.counts, slots.on_probs)])
            assert torch.allclose(prior.cell_mean[row, :C].float(), want)
            # dummy (batch-padding) slots: a cell of their own that is never on
            assert (prior.cell_index[row, d:] == C).all()
            assert (prior.on_prob[row, d:] == 0).all()
            if d < prior.num_slots:
                assert prior.cell_mean[row, C] == 0
                assert prior.cell_slots[row, C] == prior.num_slots - d
        processed += tiles


def test_checkerboard_and_oracle_run_under_a_poisson_prior():
    lay, pm, image = _rect_problem()
    valid = torch.ones(16, 8, dtype=torch.bool)
    valid[6:10, 2:6] = False
    fixed = torch.zeros(16, 8)
    fixed[0:3, 0:3] = 5.0
    K, M = 2, 3
    g = lay.global_slots()
    low, high = g.low_high()
    for cls in (None, LocalTemperedSMC):
        locs, fluxes, diag = cb.run_checkerboard(
            image, lay, pm, FLUX, K, M, w=1, r=2, w_processed=2, valid=valid,
            fixed_light=fixed, smc_class=cls, **SMC,
        )  # fmt: skip
        assert locs.shape == (K * M, g.num_slots, 2)
        assert ((locs >= low) & (locs <= high)).all()
        assert ((fluxes == 0) | ((fluxes >= LOWER) & (fluxes <= UPPER))).all()
        assert sum(len(d["tiles"]) for d in diag) == 8
    locs, fluxes, _ = cb.run_oracle_tiles(
        image, lay, pm, FLUX, torch.tensor([[3.2, 4.1]]), torch.tensor([2.0]),
        K, M, 1, 2, **SMC,
    )  # fmt: skip
    assert fluxes.shape == (K * M, g.num_slots)


def test_checkerboard_returns_the_poisson_prior_when_no_pixel_is_valid():
    """With every pixel masked the likelihood is flat, so the catalogs are
    draws from the prior: per cell, the number of sources is the truncated
    Poisson (mean 1.6 in 3 slots for a core cell)."""
    lay, pm, image = _rect_problem(on_rate=0.1)
    torch.manual_seed(1)
    K, M = 40, 50
    _, fluxes, _ = cb.run_checkerboard(
        image, lay, pm, FLUX, K, M, w=1, r=2, w_processed=2,
        valid=torch.zeros(16, 8, dtype=torch.bool), **SMC,
    )  # fmt: skip
    g = lay.global_slots()
    cell = g.cell_index()
    pooled = {}
    for c, (r, S, q) in enumerate(zip(g.rects, g.counts, g.on_probs)):
        n = (fluxes[:, cell == c] > 0).sum(-1)
        pooled.setdefault((S, round(S * q, 6)), []).append(n)
    for (S, lam), ns in pooled.items():
        n = torch.cat(ns)
        emp = torch.bincount(n, minlength=S + 1).double() / len(n)
        assert (emp - _truncated_poisson(lam, S)).abs().max() < 0.03, (S, lam, emp)


def test_samplers_without_the_count_term_refuse_a_poisson_layout():
    from smcdet.dcsmc import run_leaves

    lay, pm, image = _rect_problem()
    with pytest.raises(ValueError, match="run_checkerboard"):
        cb.run_grouped_checkerboard(image, lay, pm, FLUX, 2, 3, w=1, r=2)
    with pytest.raises(ValueError, match="DC-SMC"):
        run_leaves(image, lay, pm, FLUX, 4, SMC)
