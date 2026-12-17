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
import time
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
        B, N = fluxes.shape
        out = self.contribution_flat(
            locs.reshape(B * N, 2),
            fluxes.reshape(B * N),
            origin[:, None, :].expand(B, N, 2).reshape(B * N, 2),
            h,
            w,
        )
        return out.reshape(B, N, h, w)

    def contribution_flat(self, locs, fluxes, origin, h, w):
        """Light (ADU) of S sources, each over its own pixel window.

        locs [S, 2], fluxes [S], origin [S, 2] -> [S, h, w]

        The PSF is (exp(-r^2 / 2 s1) + b exp(-r^2 / 2 s2)
        + p0 (1 + r^2 / (beta sp))^(-beta / 2)) / (1 + b + p0) / Z. The two
        Gaussian terms are separable in rows and columns, so they are
        evaluated on [S, h] and [S, w] and multiplied out; only the power-law
        term is evaluated on the full grid.
        """
        m = self._m71
        ar_h = torch.arange(h)
        ar_w = torch.arange(w)
        pix_h = origin[:, 0:1] + ar_h  # [S, h]
        pix_w = origin[:, 1:2] + ar_w  # [S, w]
        lh, lw = locs[:, 0:1], locs[:, 1:2]  # [S, 1]
        dh2 = (pix_h + 0.5 - lh) ** 2  # [S, h]
        dw2 = (pix_w + 0.5 - lw) ** 2  # [S, w]
        R = self.psf_radius
        mh = ((pix_h - lh.floor()).abs() <= R).to(dh2.dtype)
        mw = ((pix_w - lw.floor()).abs() <= R).to(dw2.dtype)
        a1, a2 = -0.5 / m.sigma1, -0.5 / m.sigma2
        g = ((dh2 * a1).exp() * mh)[:, :, None] * ((dw2 * a1).exp() * mw)[:, None, :]
        g = torch.addcmul(
            g,
            ((dh2 * a2).exp() * mh)[:, :, None],
            ((dw2 * a2).exp() * mw)[:, None, :],
            value=float(m.b),
        )
        c = 1.0 / (m.beta * m.sigmap)
        tail = ((1.0 + dh2 * c)[:, :, None] + (dw2 * c)[:, None, :]) ** (-m.beta / 2)
        g = torch.addcmul(g, tail * mh[:, :, None], mw[:, None, :], value=float(m.p0))
        amp = fluxes * (
            self.adu_per_nmgy / ((1 + m.b + m.p0) * m.psf_normalizing_constant)
        )
        return g * amp[:, None, None]

    def contribution_reference(self, locs, fluxes, origin, h, w):
        """The original, unoptimized evaluation of ``contribution`` (kept as a
        reference for tests)."""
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

    def variance(self, rate):
        """Noise variance of a pixel with expected value `rate`."""
        return self.noise_additive + self.noise_multiplicative * rate

    def loglik(self, image, rate, mask=None):
        """image [B, h, w], rate [B, N, h, w] -> [B, N].

        mask: optional bool, [h, w] or broadcastable to [B, N, h, w] (e.g.
            [B, 1, h, w]); only pixels where it is True are scored.
        """
        var = self.variance(rate)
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
        return rate + self.variance(rate).sqrt() * torch.randn_like(rate)


def _bspline3(x):
    ax = x.abs()
    return torch.where(
        ax < 1,
        2 / 3 - ax**2 + ax**3 / 2,
        torch.where(ax < 2, (2 - ax) ** 3 / 6, torch.zeros_like(ax)),
    )


class TabulatedPixelModel(PixelModel):
    """A pixel model with a tabulated PSF and the instrument's noise.

    The PSF is a cubic B-spline surface with knots on the pixel grid,

        P(u) = sum_m table[m] B(u_r - m_r) B(u_c - m_c),

    u = pixel centre - source position, and, as in PixelModel, it is
    truncated to the (2R+1) x (2R+1) pixels around floor(loc). The noise
    variance is

        rate / gain + dark_variance + (noise_c * (rate - background))^2:

    photon and read noise, plus a term proportional to the light above the
    background that stands in for errors of the PSF.

    The PSF may depend on the source's row: with psf_row_tables T_1 .. T_q,
    the table of a source at image row r is

        table + sum_k a_k(x) T_k,   a_k(x) = sum_j psf_row_coef[k, j] x^j,
        x = (clamp(r + psf_row_offset, lo, hi) - centre) / scale,

    with (lo, hi, centre, scale) = psf_row_range: polynomials in the row of
    the frame the image was cut from, constant beyond [lo, hi]. Each source is
    drawn with the PSF of its own row. Without psf_row_tables the PSF is the
    same everywhere and the arithmetic is unchanged.

    Args:
        psf_table: [n, n] spline coefficients, n odd and >= 2 * psf_radius + 5,
            the coefficient of offset (0, 0) in the middle
        adu_per_nmgy: counts per unit flux
        psf_row_tables: optional [q, n, n], tables like psf_table
        psf_row_coef: [q, J] polynomial coefficients, constant term first
        psf_row_range: (lo, hi, centre, scale), frame rows
        psf_row_offset: frame row of the image's row 0
    """

    def __init__(
        self,
        background,
        adu_per_nmgy,
        psf_table,
        psf_radius,
        gain,
        dark_variance,
        noise_c,
        psf_row_tables=None,
        psf_row_coef=None,
        psf_row_range=None,
        psf_row_offset=0.0,
    ):
        self.background = background
        self.adu_per_nmgy = adu_per_nmgy
        self.psf_radius = psf_radius
        self.gain = gain
        self.dark_variance = dark_variance
        self.noise_c = noise_c
        self._table = self._crop(psf_table)
        P = 2 * psf_radius + 1
        # the table's five column-shifted views [5, P + 4, P] used by patches
        self._shifted = torch.stack([self._table[:, b : b + P] for b in range(5)])
        self._row_shifted = None
        if psf_row_tables is not None:
            if psf_row_coef is None or psf_row_range is None:
                raise ValueError("psf_row_tables needs psf_row_coef and psf_row_range")
            dtype = torch.get_default_dtype()
            tabs = torch.as_tensor(psf_row_tables, dtype=dtype)
            self._row_coef = torch.as_tensor(psf_row_coef, dtype=dtype)
            if tabs.ndim != 3 or self._row_coef.shape[0] != tabs.shape[0]:
                raise ValueError("psf_row_tables [q, n, n] needs psf_row_coef [q, J]")
            self._row_range = tuple(float(v) for v in psf_row_range)
            self.psf_row_offset = float(psf_row_offset)
            # [1 + q, 5, P + 4, P]: the table's views, then each row table's
            views = [self._shifted]
            for k in range(tabs.shape[0]):
                t = self._crop(tabs[k])
                views.append(torch.stack([t[:, b : b + P] for b in range(5)]))
            self._row_shifted = torch.stack(views)

    def _crop(self, table):
        """Coefficients of offsets -R-2 .. R+2 of a table [n, n]."""
        table = torch.as_tensor(table, dtype=torch.get_default_dtype())
        c = (table.shape[0] - 1) // 2
        R = self.psf_radius
        if table.shape[0] != table.shape[1] or c < R + 2:
            raise ValueError("psf_table must be square, at least 2 * psf_radius + 5")
        return table[c - R - 2 : c + R + 3, c - R - 2 : c + R + 3].contiguous()

    def row_amplitudes(self, rows):
        """a_k(x) of sources at image rows `rows` [S]: [S, q]."""
        lo, hi, centre, scale = self._row_range
        x = ((rows + self.psf_row_offset).clamp(lo, hi) - centre) / scale
        powers = torch.stack([x**j for j in range(self._row_coef.shape[1])], -1)
        return powers @ self._row_coef.T

    def variance(self, rate):
        star = (rate - self.background).clamp(min=0.0)
        return (
            rate.clamp(min=1.0) / self.gain
            + self.dark_variance
            + (self.noise_c * star) ** 2
        )

    def patches(self, locs):
        """Unit-flux PSF on the (2R+1)^2 pixels around floor(loc): [S, P, P]."""
        R = self.psf_radius
        P = 2 * R + 1
        t = 0.5 - (locs - locs.floor())  # [S, 2], in (-0.5, 0.5]
        a = torch.arange(-2, 3, dtype=locs.dtype)
        kr = _bspline3(t[:, 0:1] - a)  # [S, 5]
        kc = _bspline3(t[:, 1:2] - a)
        if self._row_shifted is None:
            tmp = torch.einsum("sb,bij->sij", kc, self._shifted)  # [S, P + 4, P]
        else:  # each source's own mix of the tables
            g = torch.cat([torch.ones_like(t[:, :1]), self.row_amplitudes(locs[:, 0])], 1)  # fmt: skip
            tmp = torch.einsum("sk,sb,kbij->sij", g, kc, self._row_shifted)
        out = kr[:, 0, None, None] * tmp[:, 0:P]
        for i in range(1, 5):
            out = out + kr[:, i, None, None] * tmp[:, i : i + P]
        return out

    @property
    def patch_elements(self):
        """Elements per source of the temporary PSF patch in contribution_flat
        (it is built in full before the window is cut out of it)."""
        return (2 * self.psf_radius + 1) ** 2

    def contribution_flat(self, locs, fluxes, origin, h, w):
        """Light (ADU) of S sources, each over its own pixel window.

        locs [S, 2], fluxes [S], origin [S, 2] -> [S, h, w]
        """
        R = self.psf_radius
        P = 2 * R + 1
        patch = self.patches(locs) * (fluxes * self.adu_per_nmgy)[:, None, None]
        fl = locs.floor()
        # patch index of each window row and column
        ih = (origin[:, 0:1] + torch.arange(h) - fl[:, 0:1] + R).long()  # [S, h]
        iw = (origin[:, 1:2] + torch.arange(w) - fl[:, 1:2] + R).long()  # [S, w]
        mh = (ih >= 0) & (ih < P)
        mw = (iw >= 0) & (iw < P)
        rows = patch.gather(1, ih.clamp(0, P - 1)[:, :, None].expand(-1, -1, P))
        out = rows.gather(2, iw.clamp(0, P - 1)[:, None, :].expand(-1, h, -1))
        return out * (mh[:, :, None] & mw[:, None, :]).to(out.dtype)

    def contribution_reference(self, locs, fluxes, origin, h, w):
        return self.contribution(locs, fluxes, origin, h, w)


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


def _sync():
    """Wait for queued GPU work on the default device (for timing)."""
    dev = torch.get_default_device()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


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
        rw_scale: None (fixed scales), or "fisher": the random-walk scales of
            a source depend on its flux and on the temperature, as
            rw_kappa / sqrt(tau * I), where I is the Fisher information of an
            isolated source of that flux about its location or log flux (the
            posterior precision at tau = 1), capped at locs_stdev and
            fluxes_stdev. Bright sources are located to a small fraction of a
            pixel, so a fixed scale that suits faint sources is almost never
            accepted for them. The scale depends on the current flux, so the
            proposal is not symmetric and the MH ratio includes it. Needs
            flux_proposal="log".
        rw_kappa: see rw_scale (about 2.4 / sqrt(3) for three coordinates)
        num_sweeps: MH sweeps over all d slots per SMC iteration
        ess_threshold_prop: adaptive tempering keeps ESS at this fraction of N
        init_state: optional (locs, fluxes) to start from instead of the prior;
            they must be equally weighted draws from the tau = 0 target
        max_iters: maximum number of SMC iterations
    """

    # elements per tensor when rendering several slots' light at once
    CHUNK_ELEMENTS = 3e7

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
        profile=False,
        rw_scale=None,
        rw_kappa=1.4,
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
        # a Poisson count prior: switching a slot adds a term that depends on
        # the number of slots on in its cell (see _switch_term)
        self._poisson = getattr(prior, "count_prior", None) == "poisson"
        if rw_scale not in (None, "fisher"):
            raise ValueError("rw_scale must be None or 'fisher'")
        if rw_scale == "fisher" and flux_proposal != "log":
            raise ValueError("rw_scale='fisher' needs flux_proposal='log'")
        self.rw_scale = rw_scale
        self.rw_kappa = rw_kappa
        if rw_scale == "fisher":
            self._fisher = self._fisher_table()
        self.tau = torch.zeros(self.B)
        self.cost = dict(mh_proposals=0, dense_pixel_evals=0, patch_pixel_evals=0)
        # profiling (off by default): wall time per section, synchronizing the
        # GPU at each boundary, and proposal/acceptance counts per SMC iteration
        self.profile = profile
        self.timers = {}
        self.stats = {}
        self.stats_history = []

        for t in terms:
            if t.slot_mask.shape != (self.d,):
                raise ValueError("slot_mask must have shape [d]")
            if t.image.shape[0] != self.B or t.origin.shape != (self.B, 2):
                raise ValueError("term image/origin batch size must equal B")

    # ----- profiling -----

    def _tick(self):
        if not self.profile:
            return None
        _sync()
        return time.perf_counter()

    def _tock(self, key, t0):
        """Add the time since t0 to timers[key]; returns a new start time."""
        if not self.profile:
            return None
        _sync()
        now = time.perf_counter()
        self.timers[key] = self.timers.get(key, 0.0) + now - t0
        return now

    def _stat(self, key, mask, accept=None):
        """Count proposals in mask (and, of those, the accepted ones)."""
        self.stats[key] = self.stats.get(key, 0) + int(mask.sum())
        if accept is not None:
            k = key + "_acc"
            self.stats[k] = self.stats.get(k, 0) + int((mask & accept).sum())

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

    def _fisher_table(self, num=96):
        """Fisher information of an isolated source, on a grid of fluxes.

        For a source of flux f at the center of a pixel, on the background,
        with the pixel model's noise variance v (its dependence on the
        parameters is ignored), the information about a location coordinate is
        sum (d light / d x)^2 / v (averaged over the two coordinates) and
        about log f it is sum light^2 / v.

        Returns:
            (log f_0, step in log f, log I_loc [num], log I_logflux [num])
        """
        pm = self.pm
        R = pm.psf_radius
        P = 2 * R + 1
        lo, hi = math.log(self.prior.flux_lower), math.log(self.prior.flux_upper)
        f = torch.linspace(lo, hi, num).exp()
        origin = torch.zeros(num, 2)
        center = torch.tensor([R + 0.5, R + 0.5])

        def light(shift):
            loc = (center + torch.tensor(shift)).expand(num, 2)
            return pm.contribution_flat(loc, f, origin, P, P)  # [num, P, P]

        eps = 0.01
        mid = light([0.0, 0.0])
        var = pm.variance(pm.background + mid)
        dh = (light([eps, 0.0]) - light([-eps, 0.0])) / (2 * eps)
        dw = (light([0.0, eps]) - light([0.0, -eps])) / (2 * eps)
        info_loc = 0.5 * ((dh**2 + dw**2) / var).sum((-1, -2))
        info_flux = (mid**2 / var).sum((-1, -2))
        return lo, (hi - lo) / (num - 1), info_loc.log(), info_flux.log()

    def _rw_scales(self, f):
        """Random-walk scales (location, log flux) for sources of flux f
        [B, N, d] (> 0) at the current temperatures."""
        lo, step, log_il, log_if = self._fisher
        t = ((f.log() - lo) / step).clamp(0, len(log_il) - 1 - 1e-4)
        i = t.floor().long()
        w = t - i
        tau = self.tau.view(-1, 1, 1).clamp(min=1e-12)
        out = []
        for tab, cap in ((log_il, self.locs_stdev), (log_if, self.fluxes_stdev)):
            log_info = (1 - w) * tab[i] + w * tab[i + 1]
            out.append((self.rw_kappa / (tau * log_info.exp()).sqrt()).clamp(max=cap))
        return out

    def _propose_sweep(self):
        """Proposals for every slot, given the current state.

        A sweep updates each slot once, in order, and a slot's proposal
        depends only on that slot's own current state, which cannot change
        before its turn. So all proposals of a sweep can be drawn up front in
        one batched call; the Markov kernel is the same as drawing them slot
        by slot.

        Returns:
            lp [B, N, d, 2], fp [B, N, d]: proposed locations and fluxes
            log_ratio [B, N, d]: log of (prior ratio x proposal ratio), i.e.
                the MH log ratio without the likelihood
            use_prior [B, N, d] bool (or None): prior (independence) proposals
        """
        L, F = self.locs, self.fluxes
        lo_l = self.prior.low.unsqueeze(1)  # [B, 1, d, 2]
        hi_l = self.prior.high.unsqueeze(1)
        lo_f = torch.tensor(float(self.prior.flux_lower))
        hi_f = torch.tensor(float(self.prior.flux_upper))
        # spike-and-slab: random walks move only "on" slots (flux > 0); "off"
        # slots (flux exactly 0) change only through prior proposals
        on = F > 0 if self.prior.spike_and_slab else None
        fj = F if on is None else torch.where(on, F, lo_f)

        # random-walk proposal. sl, sf: scales of the forward move (from the
        # current state); sl_rev, sf_rev: of the reverse move (from the proposal)
        if self.rw_scale is None:
            sl = sl_rev = self.locs_stdev
            sf = sf_rev = self.fluxes_stdev
        else:
            sl, sf = self._rw_scales(fj)
            sl = sl[..., None]
        lp = _truncnorm_sample(L, sl, lo_l, hi_l)
        if self.flux_proposal == "linear":
            fp = _truncnorm_sample(fj, self.fluxes_stdev, lo_f, hi_f)
            log_q_ratio = (
                _truncnorm_logpdf(L, lp, sl, lo_l, hi_l).sum(-1)
                - _truncnorm_logpdf(lp, L, sl, lo_l, hi_l).sum(-1)
                + _truncnorm_logpdf(fj, fp, self.fluxes_stdev, lo_f, hi_f)
                - _truncnorm_logpdf(fp, fj, self.fluxes_stdev, lo_f, hi_f)
            )
        else:
            # truncated normal on log flux; q(f'|f) = TN(log f'; log f) / f'
            lf, llo, lhi = fj.log(), lo_f.log(), hi_f.log()
            lfp = _truncnorm_sample(lf, sf, llo, lhi)
            fp = lfp.exp().clamp(min=lo_f, max=hi_f)
            lfp = fp.log()
            if self.rw_scale is not None:
                sl_rev, sf_rev = self._rw_scales(fp)
                sl_rev = sl_rev[..., None]
            log_q_ratio = (
                _truncnorm_logpdf(L, lp, sl_rev, lo_l, hi_l).sum(-1)
                - _truncnorm_logpdf(lp, L, sl, lo_l, hi_l).sum(-1)
                + _truncnorm_logpdf(lf, lfp, sf_rev, llo, lhi)
                - lf
                - _truncnorm_logpdf(lfp, lf, sf, llo, lhi)
                + lfp
            )
        # uniform location prior within the cell cancels; flux prior ratio:
        log_ratio = self.prior.flux_log_ratio(fp, fj) + log_q_ratio
        if on is not None:
            # the random walk leaves "off" slots unchanged (an identity move);
            # from "on" slots it stays on, where the on-probability cancels
            lp = torch.where(on[..., None], lp, L)
            fp = torch.where(on, fp, F)
            log_ratio = torch.where(on, log_ratio, torch.zeros_like(log_ratio))

        use_prior = None
        if self.prior_proposal_prob > 0:
            # independence proposal from the slot's prior (spike-and-slab if
            # the prior has on-probabilities): prior/proposal cancel
            use_prior = torch.rand(self.B, self.N, self.d) < self.prior_proposal_prob
            # every slot from its marginal (the prior itself, unless the
            # count prior is Poisson)
            draw = getattr(self.prior, "sample_proposal", self.prior.sample)
            lp_prior, fp_prior = draw(self.N)
            lp = torch.where(use_prior[..., None], lp_prior, lp)
            fp = torch.where(use_prior, fp_prior, fp)
            log_ratio = torch.where(use_prior, torch.zeros_like(log_ratio), log_ratio)
        return lp, fp, log_ratio, use_prior

    # A Poisson count prior (smcdet.prior.CellPrior with cell_index). Slots
    # are proposed from their marginal, on with probability q = lam / S, as
    # for independent slots; but the prior odds of switching a slot on when n
    # slots of its cell are on are lam / (S - n), not q / (1 - q), so a move
    # that switches a slot has the extra factor CellPrior.switch_log_ratio.
    # Moves that leave a slot on, or off, have none. Each particle updates one
    # slot at a time, so the counts are those of the current state.

    def _cell_counts(self):
        """Slots on per cell, [B, N, C], at the start of a sweep (None unless
        the count prior is Poisson)."""
        return self.prior.cell_counts(self.fluxes) if self._poisson else None

    def _switch_term(self, counts, b, n, j, old_f, new_f):
        """Log MH factor of the count prior for the moves (b, n, j): [pairs]."""
        was, now = old_f > 0, new_f > 0
        c = self.prior.cell_index[b, j]
        term = self.prior.switch_log_ratio(b, j, counts[b, n, c], now)
        return torch.where(was != now, term, torch.zeros_like(term)).to(old_f.dtype)

    def _switch_update(self, counts, b, n, j, old_f, new_f, accept):
        """Update the counts for the accepted moves (one per particle)."""
        c = self.prior.cell_index[b, j]
        change = (new_f > 0).double() - (old_f > 0).double()
        counts[b, n, c] = counts[b, n, c] + torch.where(accept, change, 0.0)

    def _sweep(self):
        """One MH sweep: update every slot of every particle once, in slot
        order. Returns the per-batch sum over slots of the acceptance rates.

        Particles are independent, so only the order of updates within a
        particle matters. Updates that cannot change the light (a slot that is
        off, flux 0, before and after) have MH ratio exactly 1 (prior and
        proposal cancel, or the proposal is the identity); they are accepted
        up front. The remaining (particle, slot) pairs are processed by rank:
        at step s every particle updates its s-th such slot. This is the same
        Markov kernel as looping over slots, in max-pairs-per-particle steps
        instead of d steps.
        """
        t0 = self._tick()
        lp, fp, lr0, use_prior = self._propose_sweep()
        counts = self._cell_counts()
        need = (self.fluxes > 0) | (fp > 0)  # [B, N, d]: the light may change
        free = ~need
        if self.profile:
            self._record_free(free, lp, use_prior)
        acc = free.float().mean(1).sum(-1)  # [B]
        self.locs = torch.where(free[..., None], lp, self.locs)

        b_i, n_i, j_i = torch.nonzero(need, as_tuple=True)  # sorted by (b, n, j)
        if b_i.numel() == 0:
            self._tock("proposal", t0)
            return acc
        rank = (need.cumsum(-1) - 1)[b_i, n_i, j_i]
        order = torch.argsort(rank, stable=True)
        b_i, n_i, j_i = b_i[order], n_i[order], j_i[order]
        ends = torch.bincount(rank).cumsum(0).tolist()  # pairs with rank <= s
        t0 = self._tock("proposal", t0)

        single = len(self.terms) == 1 and bool(self.terms[0].slot_mask.all())
        hw = max([t.shape[0] * t.shape[1] for t in self.terms], default=1)
        # memory per pair: its light over the window, or the pixel model's
        # temporary per-source patch if that is larger (small windows)
        hw = max(hw, getattr(self.pm, "patch_elements", 0))
        s = 0
        while s < len(ends):
            # a block of ranks whose pairs' light fits in CHUNK_ELEMENTS
            start = ends[s - 1] if s > 0 else 0
            s1 = s + 1
            while s1 < len(ends) and (ends[s1] - start) * hw <= self.CHUNK_ELEMENTS:
                s1 += 1
            stop = ends[s1 - 1]
            bb, nn, jj = b_i[start:stop], n_i[start:stop], j_i[start:stop]
            old_l, old_f = self.locs[bb, nn, jj], self.fluxes[bb, nn, jj]
            new_l, new_f = lp[bb, nn, jj], fp[bb, nn, jj]
            lr = lr0[bb, nn, jj]
            use = use_prior[bb, nn, jj] if use_prior is not None else None
            delta = []  # per term: new light minus old light, [pairs, h, w]
            in_term = []
            for t in self.terms:
                h, w = t.shape
                self._count(h, w, 2 * (stop - start) / (self.B * self.N))
                org = t.origin[bb]
                dl = self.pm.contribution_flat(
                    new_l, new_f, org, h, w
                ) - self.pm.contribution_flat(old_l, old_f, org, h, w)
                if single:
                    in_term.append(None)
                else:
                    m = t.slot_mask[jj]
                    dl = dl * m[:, None, None]
                    in_term.append(m)
                delta.append(dl)
            t0 = self._tock("psf", t0)

            for step in range(s, s1):
                p0 = (ends[step - 1] if step > 0 else 0) - start
                p1 = ends[step] - start
                b, n, j = bb[p0:p1], nn[p0:p1], jj[p0:p1]
                log_ratio = lr[p0:p1]
                if counts is not None:
                    log_ratio = log_ratio + self._switch_term(
                        counts, b, n, j, old_f[p0:p1], new_f[p0:p1]
                    )
                new_rates, new_lls = [], []
                for q, t in enumerate(self.terms):
                    rate_old = self.rates[q][b, n]
                    ll_old = self.logliks[q][b, n]
                    r = rate_old + delta[q][p0:p1]
                    mask = t.pixel_mask
                    if mask is not None and mask.dim() == 4:
                        mask = mask[b]  # [S, 1, h, w]
                    nll = self.pm.loglik(t.image[b], r[:, None], mask)[:, 0]
                    diff = nll - ll_old
                    if in_term[q] is not None:
                        diff = diff * in_term[q][p0:p1]
                    log_ratio = log_ratio + self._coef(t)[b, 0] * diff
                    new_rates.append((r, rate_old))
                    new_lls.append((nll, ll_old))
                t0 = self._tock("loglik", t0)

                accept = torch.rand_like(log_ratio).log() < log_ratio  # [S]
                if self.profile:
                    self._record_stats(
                        old_f[p0:p1],
                        new_f[p0:p1],
                        None if use is None else use[p0:p1],
                        accept,
                    )
                self.locs[b, n, j] = torch.where(
                    accept[:, None], new_l[p0:p1], old_l[p0:p1]
                )
                self.fluxes[b, n, j] = torch.where(accept, new_f[p0:p1], old_f[p0:p1])
                if counts is not None:
                    self._switch_update(
                        counts, b, n, j, old_f[p0:p1], new_f[p0:p1], accept
                    )
                for q in range(len(self.terms)):
                    r, rate_old = new_rates[q]
                    nll, ll_old = new_lls[q]
                    self.rates[q][b, n] = torch.where(
                        accept[:, None, None], r, rate_old
                    )
                    self.logliks[q][b, n] = torch.where(accept, nll, ll_old)
                acc = (
                    acc + torch.zeros(self.B).index_add_(0, b, accept.float()) / self.N
                )
                t0 = self._tock("accept", t0)
            s = s1
        return acc

    def _record_free(self, free, lp, use_prior):
        """Profile counts for updates that cannot change the light."""
        self._stat("proposals", torch.ones_like(free))
        moved = (lp != self.locs).any(-1)
        self._stat("noop", free & ~moved)  # identity random walk on off slots
        self._stat("off_refresh", free & moved)  # off -> off prior proposals

    def _record_stats(self, fj, fpj, prior_move, accept):
        is_on = fj > 0
        if prior_move is None:
            prior_move = torch.zeros_like(is_on)
        rw = ~prior_move
        self._stat("rw_bright", rw & (fj > 10), accept)
        self._stat("rw_mid", rw & (fj > 1) & (fj <= 10), accept)
        self._stat("rw_faint", rw & (fj <= 1), accept)
        self._stat("birth", prior_move & ~is_on & (fpj > 0), accept)
        self._stat("death", prior_move & is_on & (fpj == 0), accept)
        self._stat("relocate", prior_move & is_on & (fpj > 0), accept)

    def _mutate(self):
        t0 = self._tick()
        self._recompute()  # avoid drift from incremental updates
        self._tock("recompute", t0)
        acc = torch.zeros(self.B)
        for _ in range(self.num_sweeps):
            acc = acc + self._sweep()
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
            t0 = self._tick()
            self._resample()
            self._tock("resample", t0)
            self.stats = {}
            self._mutate()
            self.acceptance_history.append(self.acceptance_rate.clone())
            if self.profile:
                self.stats_history.append(
                    dict(self.stats, tau=self.tau.mean().item(), iter=self.num_iters)
                )
            t0 = self._tick()
            self._reweight()
            self._tock("reweight", t0)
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
            slots are spike-and-slab if the layout has an on_rate, with the
            layout's count prior)

    Returns:
        locs [N, d, 2], fluxes [N, d], and the TemperedSMC object
    """
    from smcdet.prior import CellPrior

    slots = layout.global_slots()
    low, high = slots.low_high()
    count = {k: None if v is None else v[None] for k, v in slots.prior_kwargs().items()}
    prior = CellPrior(low[None], high[None], **flux_kwargs, **count)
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
