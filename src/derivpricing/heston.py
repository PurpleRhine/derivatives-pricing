"""The Heston (1993) stochastic volatility model.

    dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW_t
    dv_t = kappa (theta - v_t) dt + sigma sqrt(v_t) dB_t,      d<W, B>_t = rho dt

v0: initial variance, theta: long-run variance, kappa: mean-reversion speed,
sigma: volatility of variance ("vol of vol"), rho: correlation between price and variance.
A negative rho produces the left-skewed implied volatility smile observed in equity markets.
"""

from dataclasses import dataclass

import numpy as np

from derivpricing.fourier import CharFn, fft_call_prices


@dataclass
class HestonParams:
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float

    def as_array(self) -> np.ndarray:
        return np.array([self.v0, self.kappa, self.theta, self.sigma, self.rho])

    @property
    def feller(self) -> bool:
        """Feller condition 2 kappa theta > sigma^2: the variance never touches zero."""
        return 2 * self.kappa * self.theta > self.sigma**2


def heston_charfn(p: HestonParams, F: float, T: float) -> CharFn:
    """Characteristic function of log S_T, written on the forward F.

    Uses the "little Heston trap" formulation (Albrecher et al., 2007), which avoids the branch
    cut problems of the original formula for long maturities.
    """

    def phi(u):
        u = np.asarray(u, dtype=complex)
        iu = 1j * u
        a = p.kappa - p.rho * p.sigma * iu
        d = np.sqrt(a**2 + p.sigma**2 * (iu + u**2))
        g = (a - d) / (a + d)
        e = np.exp(-d * T)
        C = p.kappa * p.theta / p.sigma**2 * ((a - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
        Dv = (a - d) / p.sigma**2 * (1 - e) / (1 - g * e)
        return np.exp(iu * np.log(F) + C + Dv * p.v0)

    return phi


def heston_call_prices(p: HestonParams, F: float, T: float, strikes, D: float = 1.0):
    """Discounted Heston call prices for many strikes with one Carr-Madan FFT."""
    return D * fft_call_prices(heston_charfn(p, F, T), strikes)


def heston_mc_paths(p: HestonParams, S0: float, T: float, r: float, n_paths: int, n_steps: int,
                    q: float = 0.0, seed: int = 0) -> np.ndarray:
    """Simulate terminal prices S_T with a full-truncation Euler scheme.

    Full truncation (Lord et al., 2010): v is allowed to become negative in the scheme, but
    only max(v, 0) enters drift and diffusion. Log-Euler for S keeps prices positive.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    x = np.full(n_paths, np.log(S0))
    v = np.full(n_paths, p.v0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = p.rho * z1 + np.sqrt(1 - p.rho**2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        x += (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v += p.kappa * (p.theta - vp) * dt + p.sigma * np.sqrt(vp * dt) * z2
    return np.exp(x)
