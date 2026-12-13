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

    Args:
        low, high: [B, d, 2] per-slot location bounds
        on_prob: optional [B, d] per-slot probabilities of being on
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
        """Draw slot j's location and flux from its prior: [B, N, 2], [B, N]."""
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

    def sample(self, num_catalogs):
        B, d = self.batch_size, self.num_slots
        u = torch.rand(B, num_catalogs, d, 2)
        locs = self.low.unsqueeze(1) + u * (self.high - self.low).unsqueeze(1)
        fluxes = self.flux_prior.sample([B, num_catalogs, d])
        fluxes = fluxes.clamp(min=self.flux_lower, max=self.flux_upper)
        if self.on_prob is not None:
            on = torch.rand(B, num_catalogs, d) < self.on_prob.unsqueeze(1)
            fluxes = torch.where(on, fluxes, torch.zeros_like(fluxes))
        return locs, fluxes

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
        if self.on_prob is not None:
            q = self.on_prob.unsqueeze(1)
            off = fluxes == 0
            lp = torch.where(off, torch.log1p(-q), torch.log(q) + lp)
            in_flux = in_flux | off
        ok = (in_box & in_flux).all(-1)
        out = lp.sum(-1) - self.log_area.unsqueeze(-1)
        return torch.where(ok, out, torch.full_like(out, -torch.inf))
