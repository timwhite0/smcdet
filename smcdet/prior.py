# isort: skip_file
import torch
from torch.distributions import Normal, Pareto, Uniform

from smcdet.distributions import TruncatedPareto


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
    """Fixed-count prior with one rectangular cell per source slot.

    Slot k of batch element b is uniform on the box [low[b, k], high[b, k]) and
    has an independent TruncatedPareto(flux_alpha, flux_lower, flux_upper) flux.
    See smcdet/cells.py.

    Args:
        low, high: [B, d, 2] per-slot location bounds
    """

    def __init__(self, low, high, flux_alpha, flux_lower, flux_upper):
        self.low = low.float()
        self.high = high.float()
        self.flux_alpha = flux_alpha
        self.flux_lower = flux_lower
        self.flux_upper = flux_upper
        self.flux_prior = TruncatedPareto(flux_alpha, flux_lower, flux_upper)
        self.log_area = (self.high - self.low).prod(-1).log().sum(-1)  # [B]

    @property
    def batch_size(self):
        return self.low.shape[0]

    @property
    def num_slots(self):
        return self.low.shape[1]

    def sample(self, num_catalogs):
        B, d = self.batch_size, self.num_slots
        u = torch.rand(B, num_catalogs, d, 2)
        locs = self.low.unsqueeze(1) + u * (self.high - self.low).unsqueeze(1)
        fluxes = self.flux_prior.sample([B, num_catalogs, d])
        fluxes = fluxes.clamp(min=self.flux_lower, max=self.flux_upper)
        return locs, fluxes

    def log_prob(self, locs, fluxes):
        """locs [B, N, d, 2], fluxes [B, N, d] -> [B, N]."""
        in_box = (
            (locs >= self.low.unsqueeze(1)) & (locs <= self.high.unsqueeze(1))
        ).all(-1)
        in_flux = (fluxes >= self.flux_lower) & (fluxes <= self.flux_upper)
        ok = (in_box & in_flux).all(-1)
        f = fluxes.clamp(min=self.flux_lower, max=self.flux_upper)
        lp = self.flux_prior.logpdf_norm_const - (self.flux_alpha + 1) * f.log()
        out = lp.sum(-1) - self.log_area.unsqueeze(-1)
        return torch.where(ok, out, torch.full_like(out, -torch.inf))
