import torch
from torch.distributions import Distribution, Normal


class TruncatedDiagonalMVN(Distribution):
    """A truncated diagonal multivariate normal distribution."""

    def __init__(self, mu, sigma, lb, ub):
        super().__init__(validate_args=False)

        self.dim = mu.size()

        # Auto-expand lb/ub to broadcast against mu.
        # e.g. [numH, numW, 2] -> [numH, numW, 1, 1, 2] for mu [numH, numW, n, d, 2]
        while lb.dim() < mu.dim():
            lb = lb.unsqueeze(-2)
        while ub.dim() < mu.dim():
            ub = ub.unsqueeze(-2)

        self.lb = lb
        self.ub = ub

        self.base_dist = Normal(mu, sigma)
        prob_in_box_hw = self.base_dist.cdf(self.ub) - self.base_dist.cdf(self.lb)
        self.log_prob_in_box = prob_in_box_hw.log().nan_to_num()

    def __repr__(self):
        return f"{self.__class__.__name__}({self.base_dist})"

    def sample(self, shape=None):
        if shape is None:
            shape = tuple(self.dim)

        p = torch.rand(shape).clamp(min=1e-6, max=1.0 - 1e-6)
        p_tilde = self.base_dist.cdf(self.lb) + p * (self.log_prob_in_box.exp())
        x = self.base_dist.icdf(p_tilde.clamp(min=1e-6, max=1.0 - 1e-6))

        return x.clamp(min=self.lb, max=self.ub)

    def log_prob(self, value):
        assert (value >= self.lb).all() and (value <= self.ub).all()
        return self.base_dist.log_prob(value) - self.log_prob_in_box

    def cdf(self, value):
        cdf_at_val = self.base_dist.cdf(value)
        cdf_at_lb = self.base_dist.cdf(self.lb)
        log_cdf = (cdf_at_val - cdf_at_lb + 1e-9).log().sum(-1) - self.log_prob_in_box
        return log_cdf.exp()


class TruncatedPareto(Distribution):
    """See https://en.wikipedia.org/wiki/Pareto_distribution#Bounded_Pareto_distribution."""

    def __init__(self, alpha, lower, upper):
        self.alpha = torch.tensor(alpha)
        self.lower = torch.tensor(lower)
        self.upper = torch.tensor(upper)

        self.logpdf_norm_const = (
            self.alpha.log()
            + alpha * self.lower.log()
            + self.alpha * self.upper.log()
            - (self.upper**self.alpha - self.lower**self.alpha).log()
        )

    def sample(self, shape=[]):
        unif = torch.rand(shape)
        numerator = (
            self.upper**self.alpha
            - unif * (self.upper**self.alpha)
            + unif * (self.lower**self.alpha)
        )
        denominator = (self.lower**self.alpha) * (self.upper**self.alpha)
        exponent = -1 / self.alpha
        return (numerator / denominator) ** exponent

    def log_prob(self, value):
        assert (value >= self.lower).all() and (value <= self.upper).all()
        return self.logpdf_norm_const - (self.alpha + 1) * value.log()


class TruncatedBrokenPareto(Distribution):
    """Two-segment power law on [lower, upper], continuous at ``break_``:

        p(x) proportional to x^(-alpha - 1)                       for x < break_
                             break_^(alpha2 - alpha) x^(-alpha2 - 1)   for x >= break_

    A single power law with slope alpha fitted to stellar fluxes over ten
    magnitudes overstates the number of bright stars several times over; the
    second slope lets the bright end fall off faster. Computations are in
    float64 (alpha close to 0 makes the segment integrals differences of
    nearly equal numbers).
    """

    def __init__(self, alpha, lower, upper, alpha2, break_):
        if not lower < break_ < upper:
            raise ValueError("the break must lie strictly inside (lower, upper)")
        if alpha <= 0 or alpha2 <= 0:
            raise ValueError("slopes must be positive")
        f64 = torch.float64
        self.alpha = torch.tensor(alpha, dtype=f64)
        self.alpha2 = torch.tensor(alpha2, dtype=f64)
        self.lower = torch.tensor(lower, dtype=f64)
        self.upper = torch.tensor(upper, dtype=f64)
        self.break_ = torch.tensor(break_, dtype=f64)
        self.log_c2 = (self.alpha2 - self.alpha) * self.break_.log()
        # unnormalized masses of the two segments
        self.mass1 = (self.lower**-self.alpha - self.break_**-self.alpha) / self.alpha
        self.mass2 = (
            self.log_c2.exp()
            * (self.break_**-self.alpha2 - self.upper**-self.alpha2)
            / self.alpha2
        )
        self.logpdf_norm_const = -(self.mass1 + self.mass2).log()

    def log_shape(self, value):
        """Unnormalized log density (float64)."""
        x = value.to(torch.float64).log()
        return torch.where(
            value < self.break_,
            -(self.alpha + 1) * x,
            self.log_c2 - (self.alpha2 + 1) * x,
        )

    def log_prob(self, value):
        return (self.logpdf_norm_const + self.log_shape(value)).to(value.dtype)

    def cdf(self, value):
        x = value.to(torch.float64)
        below = (self.lower**-self.alpha - x**-self.alpha) / self.alpha
        above = (
            self.mass1
            + self.log_c2.exp()
            * (self.break_**-self.alpha2 - x**-self.alpha2)
            / self.alpha2
        )
        return torch.where(x < self.break_, below, above) / (self.mass1 + self.mass2)

    def sample(self, shape=[]):
        u = torch.rand(shape).to(torch.float64) * (self.mass1 + self.mass2)
        first = u < self.mass1
        x1 = (self.lower**-self.alpha - self.alpha * u) ** (-1 / self.alpha)
        rest = (u - self.mass1).clamp(min=0) * self.alpha2 / self.log_c2.exp()
        x2 = (self.break_**-self.alpha2 - rest) ** (-1 / self.alpha2)
        x = torch.where(first, x1, x2).clamp(min=self.lower, max=self.upper)
        return x.to(torch.get_default_dtype())
