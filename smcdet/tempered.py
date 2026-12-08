"""A likelihood-tempered SMC sampler whose target can contain several pixel terms.

The target at temperature tau is

    log pi_tau(z) = log p(z) + sum_t (a_t + b_t * tau) * loglik_t(z),

where each term t is a Gaussian pixel likelihood over a rectangular window of the
image, computed from a subset of the source slots (plus fixed "base" light, e.g.
from sources we condition on). Ordinary likelihood tempering uses one term with
(a, b) = (0, 1). A divide-and-conquer merge bridges from the product of the
children's likelihoods to the parent's likelihood, using child terms with
(a, b) = (1, -1) and a parent term with (a, b) = (0, 1).

All samplers in the head-to-head study (reference, DC-SMC, grouped checkerboard)
use this engine, so they share identical tempering, resampling and MCMC code.

Shapes: B independent problems are batched (tiles, merges, or groups), each with
N particles and d source slots. locs are [B, N, d, 2] and fluxes are [B, N, d].
"""

import math
import warnings
from dataclasses import dataclass

import torch
from torch.special import ndtr, ndtri

from smcdet.images import M71ImageModel


class PixelModel(object):
    """Rasterizes point sources with the M71 (SDSS) PSF and evaluates the
    Gaussian pixel likelihood used by M71ImageModel."""

    def __init__(
        self,
        background,
        adu_per_nmgy,
        psf_params,
        psf_radius,
        noise_additive,
        noise_multiplicative,
    ):
        self.background = background
        self.adu_per_nmgy = adu_per_nmgy
        self.psf_radius = psf_radius
        self.noise_additive = noise_additive
        self.noise_multiplicative = noise_multiplicative
        # reuse the PSF profile and normalizing constant of M71ImageModel
        self._m71 = M71ImageModel(
            h_lower=0,
            h_upper=1,
            w_lower=0,
            w_upper=1,
            background=background,
            adu_per_nmgy=adu_per_nmgy,
            psf_params=psf_params,
            psf_radius=psf_radius,
            noise_additive=noise_additive,
            noise_multiplicative=noise_multiplicative,
        )

    def contribution(self, locs, fluxes, origin, h, w):
        """Light (ADU) from one slot per particle over a pixel window.

        Args:
            locs: [B, N, 2]; fluxes: [B, N]
            origin: [B, 2] global coordinates of the window's top-left pixel
            h, w: window size

        Returns:
            [B, N, h, w]

        Matches M71ImageModel.psf: the PSF is evaluated at pixel centers and
        truncated to the (2R+1) x (2R+1) square of pixels around floor(loc).
        """
        pix_h = origin[:, 0:1] + torch.arange(h)  # [B, h]
        pix_w = origin[:, 1:2] + torch.arange(w)  # [B, w]
        lh, lw = locs[..., 0], locs[..., 1]  # [B, N]
        dh = pix_h[:, None, :] + 0.5 - lh[..., None]  # [B, N, h]
        dw = pix_w[:, None, :] + 0.5 - lw[..., None]  # [B, N, w]
        R = self.psf_radius
        mh = (pix_h[:, None, :] - lh.floor()[..., None]).abs() <= R
        mw = (pix_w[:, None, :] - lw.floor()[..., None]).abs() <= R
        r = (dh[..., :, None] ** 2 + dw[..., None, :] ** 2).sqrt()  # [B, N, h, w]
        psf = self._m71._compute_normalized_psf(r)
        psf = psf * (mh[..., :, None] & mw[..., None, :])
        return (self.adu_per_nmgy * fluxes)[..., None, None] * psf

    def loglik(self, image, rate, mask=None):
        """image [B, h, w], rate [B, N, h, w] -> [B, N].

        mask: optional bool, [h, w] or broadcastable to [B, N, h, w] (e.g.
            [B, 1, h, w]); only pixels where it is True are scored.
        """
        var = self.noise_additive + self.noise_multiplicative * rate
        x = image.unsqueeze(1)
        ll = -0.5 * ((x - rate) ** 2 / var + var.log() + math.log(2 * math.pi))
        if mask is not None:
            ll = ll * mask.to(ll.dtype)
        return ll.sum([-2, -1])

    def render(self, locs, fluxes, origin, h, w):
        """Expected image (rate) for catalogs locs [B, N, d, 2], fluxes [B, N, d]."""
        rate = torch.full((locs.shape[0], locs.shape[1], h, w), self.background)
        for k in range(locs.shape[2]):
            rate = rate + self.contribution(
                locs[:, :, k], fluxes[:, :, k], origin, h, w
            )
        return rate

    def sample_image(self, rate):
        sd = (self.noise_additive + self.noise_multiplicative * rate).sqrt()
        return rate + sd * torch.randn_like(rate)


@dataclass
class PixelTerm:
    """One pixel-likelihood term of the tempered target.

    Attributes:
        image: [B, h, w] observed pixels in the window
        origin: [B, 2] global coordinates of the window's top-left pixel
        slot_mask: [d] bool, which slots emit light into this term
        a, b: the term's coefficient is a + b * tau
        base_rate: optional [B, 1, h, w] fixed light (background included);
            defaults to the constant background
        pixel_mask: optional bool, [h, w] or [B, 1, h, w]: the pixels scored by
            this term (for non-rectangular windows); defaults to all pixels
    """

    image: torch.Tensor
    origin: torch.Tensor
    slot_mask: torch.Tensor
    a: float
    b: float
    base_rate: torch.Tensor = None
    pixel_mask: torch.Tensor = None

    @property
    def shape(self):
        return self.image.shape[-2], self.image.shape[-1]


def _truncnorm_sample(mu, sigma, lo, hi):
    a = ndtr((lo - mu) / sigma)
    b = ndtr((hi - mu) / sigma)
    u = a + torch.rand_like(mu) * (b - a)
    x = mu + sigma * ndtri(u.clamp(1e-7, 1 - 1e-7))
    return torch.minimum(torch.maximum(x, lo), hi)


def _truncnorm_logpdf(x, mu, sigma, lo, hi):
    z = (x - mu) / sigma
    log_mass = (ndtr((hi - mu) / sigma) - ndtr((lo - mu) / sigma)).log()
    return -0.5 * z**2 - torch.log(sigma) - 0.5 * math.log(2 * math.pi) - log_mass


class TemperedSMC(object):
    """Adaptive likelihood-tempered SMC with multinomial resampling every
    iteration and single-site random-walk Metropolis-Hastings mutations.

    Args:
        prior: CellPrior with batch size B and d slots
        pixel_model: PixelModel
        terms: list of PixelTerm
        num_particles: N
        locs_stdev, fluxes_stdev: random-walk proposal scales (truncated to the
            slot's cell and to the flux prior's support)
        flux_proposal: "linear" (random walk on flux, scale fluxes_stdev) or
            "log" (random walk on log flux, scale fluxes_stdev)
        prior_proposal_prob: probability, per slot update and particle, of
            proposing the slot's location and flux afresh from its prior instead
            of a random-walk move. Prior and proposal cancel, so acceptance
            depends only on the likelihood ratio; these moves let a faint
            "reservoir" source become a detection anywhere in its cell, and
            vice versa (the fixed-dimensional analog of birth/death moves).
        num_sweeps: MH sweeps over all d slots per SMC iteration
        ess_threshold_prop: adaptive tempering keeps ESS at this fraction of N
        init_state: optional (locs, fluxes) to start from instead of the prior;
            they must be equally weighted draws from the tau = 0 target
        max_iters: maximum number of SMC iterations
    """

    def __init__(
        self,
        prior,
        pixel_model,
        terms,
        num_particles,
        locs_stdev=0.1,
        fluxes_stdev=2.5,
        num_sweeps=10,
        ess_threshold_prop=0.5,
        init_state=None,
        max_iters=200,
        flux_proposal="linear",
        prior_proposal_prob=0.0,
    ):
        self.prior = prior
        self.pm = pixel_model
        self.terms = terms
        self.N = num_particles
        self.B = prior.batch_size
        self.d = prior.num_slots
        self.locs_stdev = torch.tensor(locs_stdev)
        self.fluxes_stdev = torch.tensor(fluxes_stdev)
        self.num_sweeps = num_sweeps
        self.ess_threshold = ess_threshold_prop * num_particles
        self.init_state = init_state
        self.max_iters = max_iters
        if flux_proposal not in ("linear", "log"):
            raise ValueError("flux_proposal must be 'linear' or 'log'")
        self.flux_proposal = flux_proposal
        self.prior_proposal_prob = prior_proposal_prob
        if getattr(prior, "spike_and_slab", False) and prior_proposal_prob <= 0:
            raise ValueError(
                "a spike-and-slab prior needs prior_proposal_prob > 0: random "
                "walks never turn an off slot on"
            )
        self.cost = dict(mh_proposals=0, dense_pixel_evals=0, patch_pixel_evals=0)

        for t in terms:
            if t.slot_mask.shape != (self.d,):
                raise ValueError("slot_mask must have shape [d]")
            if t.image.shape[0] != self.B or t.origin.shape != (self.B, 2):
                raise ValueError("term image/origin batch size must equal B")

    # ----- likelihood caches -----

    def _count(self, h, w, num_contributions):
        """Cost counters: pixel evaluations of source contributions, as
        computed (dense over the window) and as a local-rendering
        implementation would compute them (PSF patch clipped to the window)."""
        P = 2 * self.pm.psf_radius + 1
        n = self.B * self.N * num_contributions
        self.cost["dense_pixel_evals"] += n * h * w
        self.cost["patch_pixel_evals"] += n * min(h, P) * min(w, P)

    def _term_rate(self, t, locs, fluxes):
        h, w = t.shape
        self._count(h, w, int(t.slot_mask.sum()))
        if t.base_rate is None:
            rate = torch.full((self.B, locs.shape[1], h, w), self.pm.background)
        else:
            rate = t.base_rate.expand(self.B, locs.shape[1], h, w).clone()
        for k in torch.nonzero(t.slot_mask).flatten().tolist():
            rate = rate + self.pm.contribution(
                locs[:, :, k], fluxes[:, :, k], t.origin, h, w
            )
        return rate

    def _recompute(self):
        self.rates = [self._term_rate(t, self.locs, self.fluxes) for t in self.terms]
        self.logliks = [
            self.pm.loglik(t.image, r, t.pixel_mask)
            for t, r in zip(self.terms, self.rates)
        ]

    def _coef(self, t):
        return (t.a + t.b * self.tau).unsqueeze(-1)  # [B, 1]

    def _loglik_slope(self):
        """d/dtau of the log target: sum_t b_t * loglik_t, shape [B, N]."""
        out = torch.zeros(self.B, self.N)
        for t, ll in zip(self.terms, self.logliks):
            if t.b != 0:
                out = out + t.b * ll
        return out

    # ----- tempering -----

    def _ess_objective(self, slope, delta):
        lw = delta.unsqueeze(-1) * slope
        return (
            2 * lw.logsumexp(-1) - (2 * lw).logsumexp(-1)
        ).exp() - self.ess_threshold

    def _next_delta(self, slope):
        upper = 1 - self.tau
        done = self._ess_objective(slope, upper) >= 0
        lo, hi = torch.zeros_like(upper), upper.clone()
        if not done.all():
            for _ in range(60):
                mid = (lo + hi) / 2
                ok = self._ess_objective(slope, mid) >= 0
                lo = torch.where(ok, mid, lo)
                hi = torch.where(ok, hi, mid)
        delta = torch.where(done, upper, lo)
        # snap to exactly 1 when within float tolerance
        new_tau = self.tau + delta
        new_tau = torch.where(new_tau > 1 - 1e-6, torch.ones_like(new_tau), new_tau)
        return new_tau - self.tau, new_tau

    def _reweight(self):
        slope = self._loglik_slope()
        delta, new_tau = self._next_delta(slope)
        logw = delta.unsqueeze(-1) * slope
        self.log_normalizing_constant += logw.logsumexp(-1) - torch.log(
            torch.tensor(float(self.N))
        )
        self.weights = logw.softmax(-1)
        self.tau = new_tau
        self.ess = 1 / (self.weights**2).sum(-1)
        self.tau_history.append(self.tau.clone())

    def _resample(self):
        idx = self.weights.multinomial(self.N, replacement=True)  # [B, N]
        self.locs = torch.gather(
            self.locs, 1, idx[..., None, None].expand(-1, -1, self.d, 2)
        )
        self.fluxes = torch.gather(
            self.fluxes, 1, idx[..., None].expand(-1, -1, self.d)
        )
        self.weights = torch.full_like(self.weights, 1 / self.N)

    # ----- mutation -----

    def _mh_step(self, j):
        lj = self.locs[:, :, j]  # [B, N, 2]
        fj_cur = self.fluxes[:, :, j]  # [B, N]
        lo_l = self.prior.low[:, j].unsqueeze(1)  # [B, 1, 2]
        hi_l = self.prior.high[:, j].unsqueeze(1)
        lo_f = torch.tensor(float(self.prior.flux_lower))
        hi_f = torch.tensor(float(self.prior.flux_upper))
        # spike-and-slab: random walks move only "on" slots (flux > 0); "off"
        # slots (flux exactly 0) change only through prior proposals
        on = fj_cur > 0 if self.prior.spike_and_slab else None
        fj = fj_cur if on is None else torch.where(on, fj_cur, lo_f)

        # random-walk proposal
        lp = _truncnorm_sample(lj, self.locs_stdev, lo_l, hi_l)
        log_q_ratio = _truncnorm_logpdf(lj, lp, self.locs_stdev, lo_l, hi_l).sum(
            -1
        ) - _truncnorm_logpdf(lp, lj, self.locs_stdev, lo_l, hi_l).sum(-1)
        if self.flux_proposal == "linear":
            fp = _truncnorm_sample(fj, self.fluxes_stdev, lo_f, hi_f)
            log_q_ratio = (
                log_q_ratio
                + _truncnorm_logpdf(fj, fp, self.fluxes_stdev, lo_f, hi_f)
                - _truncnorm_logpdf(fp, fj, self.fluxes_stdev, lo_f, hi_f)
            )
        else:
            # truncated normal on log flux; q(f'|f) = TN(log f'; log f) / f'
            lf, llo, lhi = fj.log(), lo_f.log(), hi_f.log()
            lfp = _truncnorm_sample(lf, self.fluxes_stdev, llo, lhi)
            fp = lfp.exp().clamp(min=lo_f, max=hi_f)
            lfp = fp.log()
            log_q_ratio = (
                log_q_ratio
                + _truncnorm_logpdf(lf, lfp, self.fluxes_stdev, llo, lhi)
                - lf
                - _truncnorm_logpdf(lfp, lf, self.fluxes_stdev, llo, lhi)
                + lfp
            )
        # uniform location prior within the cell cancels; Pareto flux prior:
        log_ratio = -(self.prior.flux_alpha + 1) * (fp.log() - fj.log()) + log_q_ratio
        if on is not None:
            # the random walk leaves "off" slots unchanged (an identity move);
            # from "on" slots it stays on, where the on-probability cancels
            lp = torch.where(on[..., None], lp, lj)
            fp = torch.where(on, fp, fj_cur)
            log_ratio = torch.where(on, log_ratio, torch.zeros_like(log_ratio))
            fj = fj_cur

        if self.prior_proposal_prob > 0:
            # independence proposal from the slot's prior (spike-and-slab if
            # the prior has on-probabilities): prior/proposal cancel
            use_prior = torch.rand(self.B, self.N) < self.prior_proposal_prob
            lp_prior, fp_prior = self.prior.sample_slot(j, self.N)
            lp = torch.where(use_prior[..., None], lp_prior, lp)
            fp = torch.where(use_prior, fp_prior, fp)
            log_ratio = torch.where(use_prior, torch.zeros_like(log_ratio), log_ratio)

        new_rates, new_lls = [], []
        for t, rate, ll in zip(self.terms, self.rates, self.logliks):
            if not t.slot_mask[j]:
                new_rates.append(None)
                new_lls.append(None)
                continue
            h, w = t.shape
            self._count(h, w, 2)
            old_c = self.pm.contribution(lj, fj, t.origin, h, w)
            new_c = self.pm.contribution(lp, fp, t.origin, h, w)
            r = rate - old_c + new_c
            nll = self.pm.loglik(t.image, r, t.pixel_mask)
            log_ratio = log_ratio + self._coef(t) * (nll - ll)
            new_rates.append(r)
            new_lls.append(nll)

        accept = torch.rand_like(log_ratio).log() < log_ratio  # [B, N]
        self.locs[:, :, j] = torch.where(accept[..., None], lp, lj)
        self.fluxes[:, :, j] = torch.where(accept, fp, fj)
        for k, (r, nll) in enumerate(zip(new_rates, new_lls)):
            if r is not None:
                self.rates[k] = torch.where(accept[..., None, None], r, self.rates[k])
                self.logliks[k] = torch.where(accept, nll, self.logliks[k])
        return accept

    def _mutate(self):
        self._recompute()  # avoid drift from incremental updates
        acc = torch.zeros(self.B)
        for _ in range(self.num_sweeps):
            for j in range(self.d):
                acc = acc + self._mh_step(j).float().mean(-1)
        self.cost["mh_proposals"] += self.B * self.N * self.num_sweeps * self.d
        self.acceptance_rate = acc / (self.num_sweeps * self.d)

    # ----- main loop -----

    def run(self):
        if self.init_state is None:
            self.locs, self.fluxes = self.prior.sample(self.N)
        else:
            self.locs = self.init_state[0].clone()
            self.fluxes = self.init_state[1].clone()
            if self.locs.shape != (self.B, self.N, self.d, 2):
                raise ValueError("init_state has the wrong shape")

        self.tau = torch.zeros(self.B)
        self.log_normalizing_constant = torch.zeros(self.B)
        self.tau_history = [self.tau.clone()]
        self.cost = dict(mh_proposals=0, dense_pixel_evals=0, patch_pixel_evals=0)
        self.acceptance_history = []

        self._recompute()
        self._reweight()
        self.num_iters = 0
        while (self.tau < 1).any():
            if self.num_iters >= self.max_iters:
                warnings.warn(
                    f"TemperedSMC stopped at max_iters={self.max_iters} with "
                    f"tau in [{self.tau.min():.3f}, {self.tau.max():.3f}]"
                )
                break
            self.num_iters += 1
            self._resample()
            self._mutate()
            self.acceptance_history.append(self.acceptance_rate.clone())
            self._reweight()
        self._resample()
        return self.locs, self.fluxes


def crop(image, rect):
    """Pixels of a 2-D image (local coordinates) inside a Rect."""
    return image[rect.h0 : rect.h1, rect.w0 : rect.w1]


def run_reference(image, layout, pixel_model, flux_kwargs, num_particles, **smc_kwargs):
    """One tempered SMC run on the whole region with all of the layout's slots.

    Args:
        image: [H, W] pixels of the region (layout.region_shape)
        flux_kwargs: flux_alpha, flux_lower, flux_upper for CellPrior (the
            slots are spike-and-slab if the layout has an on_rate)

    Returns:
        locs [N, d, 2], fluxes [N, d], and the TemperedSMC object
    """
    from smcdet.prior import CellPrior

    slots = layout.global_slots()
    low, high = slots.low_high()
    on = slots.on_prob()
    prior = CellPrior(
        low[None], high[None], **flux_kwargs, on_prob=None if on is None else on[None]
    )
    rect = layout.image_rect
    term = PixelTerm(
        image=crop(image, rect)[None],
        origin=torch.tensor([[rect.h0, rect.w0]]).float(),
        slot_mask=torch.ones(slots.num_slots, dtype=torch.bool),
        a=0.0,
        b=1.0,
    )
    smc = TemperedSMC(prior, pixel_model, [term], num_particles, **smc_kwargs)
    locs, fluxes = smc.run()
    return locs[0], fluxes[0], smc
