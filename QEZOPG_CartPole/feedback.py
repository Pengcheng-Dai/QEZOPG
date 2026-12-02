"""Preference evaluators (same as the GridWorld / highway code).

Both see the batch return difference x = mean r(D1) - mean r(D0) and return o ~ Bernoulli(link(x)).
    true link   : sigma(x)     = 1 / (1 + exp(-x / zeta))
    biased link : sigma_hat(x) = 1 / (1 + exp(-(x - b) / zeta_hat))
"""
import numpy as np


class LogisticLink:
    def __init__(self, zeta=1.0, b=0.0):
        self.zeta = float(zeta)
        self.b = float(b)

    def __call__(self, x):
        z = (np.asarray(x, dtype=np.float64) - self.b) / self.zeta
        return 0.5 * (1.0 + np.tanh(0.5 * z))

    def sample(self, x, rng):
        p = self(x)
        return (rng.random(np.shape(p)) < p).astype(np.float64)

    def __repr__(self):
        return f"LogisticLink(zeta={self.zeta}, b={self.b})"


def _grid(x_max, n=200001):
    return np.linspace(-x_max, x_max, n)


def mismatch_error(link_true, link_biased, x_max):
    """eps_sigma = sup_{|x| <= x_max} |sigma_hat(x) - sigma(x)|."""
    x = _grid(x_max)
    return float(np.max(np.abs(link_biased(x) - link_true(x))))


def delta_sigma(link, x_max):
    p = link(_grid(x_max))
    return float(np.min(np.minimum(p, 1.0 - p)))


def alpha_bar(link_biased, x_max):
    """alpha_bar = 1 / (2 sigma_min), sigma_min^2 = delta (1 - delta)."""
    d = delta_sigma(link_biased, x_max)
    return float(1.0 / (2.0 * max(np.sqrt(d * (1.0 - d)), 1e-12)))
