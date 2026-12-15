# isort: skip_file
import torch
from torch.distributions import Normal, Pareto, Uniform

from smcdet.distributions import TruncatedBrokenPareto, TruncatedPareto


class PointProcessPrior(object):
    def __init__(self, num_objects, h_lower, h_upper, w_lower, w_upper):
        self.num_objects = num_objects
        self.max_objects = num_objects
        self.h_lower = torch.tensor(h_lower).float()
        self.h_upper = torch.tensor(h_upper).float()
        self.w_lower = torch.tensor(w_lower).float()
        self.w_upper = torch.tensor(w_upper).float()
        self.update_attrs()

    def update_attrs(self):
        self.loc_prior = Uniform(
            torch.tensor((self.h_lower, self.w_lower)),
            torch.tensor((self.h_upper, self.w_upper)),
        )

    def sample(self, num_catalogs=1, num_tiles_h=1, num_tiles_w=1):
        self.num = num_catalogs
        counts = self.num_objects * torch.ones(num_tiles_h, num_tiles_w, num_catalogs)
        self.counts_mask = torch.arange(self.num_objects).unsqueeze(
            0
        ) < counts.unsqueeze(-1)
        locs = self.loc_prior.sample(
            [num_tiles_h, num_tiles_w, self.num, self.num_objects]
        )
        locs *= self.counts_mask.unsqueeze(-1)

        return [counts, locs]

    def log_prob(self, counts, locs):
        self.counts_mask = torch.arange(0, self.max_objects).unsqueeze(
            0
        ) < counts.unsqueeze(-1)

        log_prior = (self.loc_prior.log_prob(locs).sum(-1) * self.counts_mask).sum(-1)

        return log_prior


class PoissonProcessPrior(PointProcessPrior):
    def __init__(self, num_objects, counts_rate, h_lower, h_upper, w_lower, w_upper):
        self.counts_rate = counts_rate
        super().__init__(num_objects, h_lower, h_upper, w_lower, w_upper)


class GeometricProcessPrior(PointProcessPrior):
    pass


class StarPrior(PointProcessPrior):
    def __init__(self, *args, flux_mean, flux_stdev, **kwargs):
        super().__init__(*args, **kwargs)
        self.flux_mean = flux_mean
        self.flux_stdev = flux_stdev
        self.flux_prior = Normal(self.flux_mean, self.flux_stdev)

    def sample(self, num_catalogs=1, num_tiles_h=1, num_tiles_w=1):
        counts, locs = super().sample(
            num_catalogs,
            num_tiles_h=num_tiles_h,
            num_tiles_w=num_tiles_w,
        )

        fluxes = self.flux_prior.sample(
            [num_tiles_h, num_tiles_w, self.num, self.num_objects]
        )
        fluxes *= self.counts_mask

        return [counts, locs, fluxes]

    def log_prob(self, counts, locs, fluxes):
        log_prior = super().log_prob(counts, locs)

        return log_prior + (self.flux_prior.log_prob(fluxes) * self.counts_mask).sum(-1)


class ParetoStarPrior(PointProcessPrior):
    def __init__(self, *args, flux_scale, flux_alpha, **kwargs):
        super().__init__(*args, **kwargs)
        self.flux_scale = flux_scale
        self.flux_alpha = flux_alpha
        self.flux_prior = Pareto(self.flux_scale, self.flux_alpha)

    def sample(self, num_catalogs=1, num_tiles_h=1, num_tiles_w=1):
        counts, locs = super().sample(
            num_catalogs,
            num_tiles_h=num_tiles_h,
            num_tiles_w=num_tiles_w,
        )

        fluxes = self.flux_prior.sample(
            [num_tiles_h, num_tiles_w, self.num, self.num_objects]
        )
        fluxes *= self.counts_mask

        return [counts, locs, fluxes]

    def log_prob(self, counts, locs, fluxes):
        log_prior = super().log_prob(counts, locs)

        return log_prior + (
            self.flux_prior.log_prob(fluxes + self.flux_scale * (fluxes == 0))
            * self.counts_mask
        ).sum(-1)


class M71Prior(PoissonProcessPrior):
    def __init__(self, *args, flux_alpha, flux_lower, flux_upper, **kwargs):
        super().__init__(*args, **kwargs)
        self.flux_alpha = flux_alpha
        self.flux_lower = flux_lower
        self.flux_upper = flux_upper

        self.flux_prior = TruncatedPareto(flux_alpha, flux_lower, flux_upper)

    def sample(self, num_catalogs=1, num_tiles_h=1, num_tiles_w=1):
        counts, locs = super().sample(
            num_catalogs,
            num_tiles_h=num_tiles_h,
            num_tiles_w=num_tiles_w,
        )

        fluxes = self.flux_prior.sample(
            [num_tiles_h, num_tiles_w, self.num, self.num_objects]
        )
        fluxes *= self.counts_mask

        return [counts, locs, fluxes]

    def log_prob(self, counts, locs, fluxes):
        log_prior = super().log_prob(counts, locs)

        return log_prior + (
            self.flux_prior.log_prob(fluxes + self.flux_prior.lower * (fluxes == 0))
            * self.counts_mask
        ).sum(-1)


class CellPrior(object):
    """Prior with one rectangular cell per source slot.

    Slot k of batch element b has a location uniform on the box
    [low[b, k], high[b, k]) and an independent flux. By default every slot is
    a source with a TruncatedPareto(flux_alpha, flux_lower, flux_upper) flux
    (or, with ``flux_alpha2`` and ``flux_break``, a TruncatedBrokenPareto flux)
    (a fixed number of sources). With ``on_prob``, the flux prior is
    spike-and-slab: with probability on_prob[b, k] the slot is "on" and its
    flux is TruncatedPareto, otherwise its flux is exactly 0 (no source), so
    the number of sources in a cell of S slots is Binomial(S, on_prob).
    See smcdet/cells.py.

    With ``cell_index`` as well, the count prior is Poisson. Slots with the
    same index form a cell; with S slots of on-probability q, the number n of
    its slots that are on is Poisson(lam), lam = S q, truncated at S, and given
    n every set of n slots is equally likely to be the one that is on:

        p(which slots are on) = Poisson(n; lam) / Z / binom(S, n)
                              proportional to lam^n (S - n)!,

    with Z = P(Poisson(lam) <= S). Cells are independent, and locations and
    the fluxes of the slots that are on are as above. Each slot is still on
    with probability q marginally (up to the truncation), and that marginal is
    the proposal of the samplers' moves (``sample_proposal``): switching one
    slot on in a cell with n on has prior odds lam / (S - n), not the constant
    q / (1 - q) of independent slots (``switch_log_ratio``).

    Args:
        low, high: [B, d, 2] per-slot location bounds
        on_prob: optional [B, d] per-slot probabilities of being on
        cell_index: optional [B, d] long, each slot's cell (Poisson count
            prior); slots of a cell must share their on-probability
    """

    def __init__(
        self,
        low,
        high,
        flux_alpha,
        flux_lower,
        flux_upper,
        on_prob=None,
        flux_alpha2=None,
        flux_break=None,
        cell_index=None,
    ):
        self.low = low.float()
        self.high = high.float()
        self.flux_alpha = flux_alpha
        self.flux_lower = flux_lower
        self.flux_upper = flux_upper
        if (flux_alpha2 is None) != (flux_break is None):
            raise ValueError("give both flux_alpha2 and flux_break, or neither")
        self.broken = flux_break is not None
        if self.broken:
            # two-segment power law: slope flux_alpha below flux_break,
            # flux_alpha2 above
            self.flux_prior = TruncatedBrokenPareto(
                flux_alpha, flux_lower, flux_upper, flux_alpha2, flux_break
            )
        else:
            self.flux_prior = TruncatedPareto(flux_alpha, flux_lower, flux_upper)
        self.log_area = (self.high - self.low).prod(-1).log().sum(-1)  # [B]
        if on_prob is not None:
            on_prob = on_prob.float()
            if on_prob.shape != self.low.shape[:2]:
                raise ValueError("on_prob must have shape [B, d]")
            if ((on_prob < 0) | (on_prob > 1)).any():
                raise ValueError("on_prob must lie in [0, 1]")
        self.on_prob = on_prob
        self.cell_index = None
        if cell_index is not None:
            self._set_cells(cell_index)

    def _set_cells(self, cell_index):
        if self.on_prob is None:
            raise ValueError("a Poisson count prior needs on_prob")
        if cell_index.shape != self.on_prob.shape:
            raise ValueError("cell_index must have shape [B, d]")
        cell_index = cell_index.long()
        if (cell_index < 0).any():
            raise ValueError("cell_index must be non-negative")
        B, C = self.batch_size, int(cell_index.max()) + 1
        q = self.on_prob.double()
        # slots and mean number of sources per cell: [B, C]
        S = torch.zeros(B, C, dtype=torch.float64)
        S.scatter_add_(1, cell_index, torch.ones_like(q))
        lam = torch.zeros(B, C, dtype=torch.float64).scatter_add_(1, cell_index, q)
        shared = lam.gather(1, cell_index) / S.gather(1, cell_index)
        if not torch.allclose(shared, q, rtol=1e-5, atol=1e-7):
            raise ValueError("slots of a cell must share their on-probability")
        if (lam >= S)[S > 0].any():
            raise ValueError("a cell's mean count must be below its number of slots")
        self.cell_index = cell_index
        self.cell_slots = S  # [B, C], 0 for an index the row does not use
        self.cell_mean = lam
        # log pmf of the truncated Poisson count of each cell: [B, C, Smax + 1]
        k = torch.arange(int(S.max()) + 1, dtype=torch.float64)
        logp = k * lam.clamp(min=1e-300).log()[..., None] - torch.lgamma(k + 1)
        logp = torch.where((lam > 0)[..., None] | (k == 0), logp, -torch.inf)
        logp = torch.where(k <= S[..., None], logp, -torch.inf)
        self.count_log_pmf = logp - logp.logsumexp(-1, keepdim=True)
        # first position of each cell when slots are sorted by cell: [B, C]
        self._cell_start = S.cumsum(-1) - S

    @property
    def count_prior(self):
        """ "poisson", "binomial", or None (every slot is a source)."""
        if self.cell_index is not None:
            return "poisson"
        return None if self.on_prob is None else "binomial"

    def cell_counts(self, fluxes):
        """Number of slots that are on in each cell: fluxes [B, N, d] ->
        [B, N, C] (float64)."""
        idx = self.cell_index.unsqueeze(1).expand(fluxes.shape)
        out = torch.zeros(*fluxes.shape[:2], self.cell_slots.shape[1], dtype=torch.float64)  # fmt: skip
        return out.scatter_add_(2, idx, (fluxes > 0).double())

    def switch_log_ratio(self, b, j, n, turn_on):
        """Log of (prior ratio x proposal ratio) of the on/off indicator when
        slot j of batch row b is switched by a proposal from its marginal
        (``sample_proposal``), n slots of its cell being on before the move:
        log (S - lam) / (S - n) to switch on, log (S - n + 1) / (S - lam) to
        switch off. b, j, n, turn_on: [pairs]. Float64."""
        c = self.cell_index[b, j]
        S, lam = self.cell_slots[b, c], self.cell_mean[b, c]
        free = (S - lam).log()
        on = free - (S - n).clamp(min=1e-300).log()
        off = (S - n + 1).log() - free
        return torch.where(turn_on, on, off)

    @property
    def batch_size(self):
        return self.low.shape[0]

    @property
    def num_slots(self):
        return self.low.shape[1]

    @property
    def spike_and_slab(self):
        return self.on_prob is not None

    def flux_log_ratio(self, new, old):
        """log p(new) - log p(old) under the flux prior of an "on" source."""
        if self.broken:
            d = self.flux_prior.log_shape(new) - self.flux_prior.log_shape(old)
            return d.to(new.dtype)
        return -(self.flux_alpha + 1) * (new.log() - old.log())

    def sample_slot(self, j, num_catalogs):
        """Draw slot j's location and flux from its marginal (see
        ``sample_proposal``): [B, N, 2], [B, N]."""
        B, N = self.batch_size, num_catalogs
        lo, hi = self.low[:, j].unsqueeze(1), self.high[:, j].unsqueeze(1)
        locs = lo + torch.rand(B, N, 2) * (hi - lo)
        fluxes = self.flux_prior.sample([B, N]).clamp(
            min=self.flux_lower, max=self.flux_upper
        )
        if self.on_prob is not None:
            on = torch.rand(B, N) < self.on_prob[:, j].unsqueeze(1)
            fluxes = torch.where(on, fluxes, torch.zeros_like(fluxes))
        return locs, fluxes

    def sample_proposal(self, num_catalogs):
        """Draw every slot independently from its marginal: [B, N, d, 2] and
        [B, N, d]. This is the prior itself unless the count prior is Poisson,
        and the proposal of the samplers' moves in either case."""
        B, d = self.batch_size, self.num_slots
        u = torch.rand(B, num_catalogs, d, 2)
        locs = self.low.unsqueeze(1) + u * (self.high - self.low).unsqueeze(1)
        fluxes = self.flux_prior.sample([B, num_catalogs, d])
        fluxes = fluxes.clamp(min=self.flux_lower, max=self.flux_upper)
        if self.on_prob is not None:
            on = torch.rand(B, num_catalogs, d) < self.on_prob.unsqueeze(1)
            fluxes = torch.where(on, fluxes, torch.zeros_like(fluxes))
        return locs, fluxes

    def sample(self, num_catalogs):
        """Draw from the prior: locs [B, N, d, 2], fluxes [B, N, d]."""
        if self.cell_index is None:
            return self.sample_proposal(num_catalogs)
        B, N, d = self.batch_size, num_catalogs, self.num_slots
        u = torch.rand(B, N, d, 2)
        locs = self.low.unsqueeze(1) + u * (self.high - self.low).unsqueeze(1)
        fluxes = self.flux_prior.sample([B, N, d])
        fluxes = fluxes.clamp(min=self.flux_lower, max=self.flux_upper)
        # the number of slots on in each cell, from its truncated Poisson
        C = self.cell_slots.shape[1]
        pmf = self.count_log_pmf.exp().reshape(B * C, -1)
        n = torch.multinomial(pmf, N, replacement=True).reshape(B, C, N)
        n = n.permute(0, 2, 1).double()  # [B, N, C]
        # which slots: a uniformly random order of the slots within each cell
        # (sort by cell, ties broken at random), the first n of it switched on
        cell = self.cell_index.unsqueeze(1).expand(B, N, d)
        order = (cell.double() + torch.rand(B, N, d, dtype=torch.float64)).argsort(-1)
        position = torch.empty_like(order)
        position.scatter_(-1, order, torch.arange(d).expand(B, N, d))
        start = self._cell_start.unsqueeze(1).expand(B, N, C).gather(2, cell)
        on = (position.double() - start) < n.gather(2, cell)
        return locs, torch.where(on, fluxes, torch.zeros_like(fluxes))

    def log_prob(self, locs, fluxes):
        """locs [B, N, d, 2], fluxes [B, N, d] -> [B, N].

        With on_prob, the density is with respect to Lebesgue measure on
        locations times (Lebesgue + a point mass at 0) on each flux.
        """
        in_box = (
            (locs >= self.low.unsqueeze(1)) & (locs <= self.high.unsqueeze(1))
        ).all(-1)
        in_flux = (fluxes >= self.flux_lower) & (fluxes <= self.flux_upper)
        f = fluxes.clamp(min=self.flux_lower, max=self.flux_upper)
        if self.broken:
            lp = self.flux_prior.log_prob(f)
        else:
            lp = self.flux_prior.logpdf_norm_const - (self.flux_alpha + 1) * f.log()
        count_lp = 0.0
        if self.cell_index is not None:
            # per cell: log Poisson(n) - log binom(S, n); per slot on: flux
            off = fluxes == 0
            lp = torch.where(off, torch.zeros_like(lp), lp)
            in_flux = in_flux | off
            n = self.cell_counts(fluxes)  # [B, N, C]
            S = self.cell_slots.unsqueeze(1).expand_as(n)
            pmf = self.count_log_pmf.unsqueeze(1).expand(*n.shape, -1)
            count_lp = pmf.gather(-1, n.long().unsqueeze(-1)).squeeze(-1) - (
                torch.lgamma(S + 1) - torch.lgamma(n + 1) - torch.lgamma(S - n + 1)
            )
            count_lp = count_lp.sum(-1).to(lp.dtype)
        elif self.on_prob is not None:
            q = self.on_prob.unsqueeze(1)
            off = fluxes == 0
            lp = torch.where(off, torch.log1p(-q), torch.log(q) + lp)
            in_flux = in_flux | off
        ok = (in_box & in_flux).all(-1)
        out = lp.sum(-1) - self.log_area.unsqueeze(-1) + count_lp
        return torch.where(ok, out, torch.full_like(out, -torch.inf))
