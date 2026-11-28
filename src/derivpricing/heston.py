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


# ------------------------------------------------------------------------------------------
# Course notation and path simulation
# ------------------------------------------------------------------------------------------
# In the Computational Finance course the Heston variance is written as
#     d gamma(t) = (kappa - lamb * gamma(t)) dt + sig_tilde * sqrt(gamma(t)) dW~(t)
# with gam0 = gamma(0). Compared with the notation above (dv = kappa (theta - v) dt + sigma sqrt(v) dB):
#     gam0 = v0,  lamb = kappa,  kappa_course = kappa * theta,  sig_tilde = sigma.


def to_course_notation(p: HestonParams) -> dict:
    """Translate HestonParams into the course notation (gam0, kappa, lamb, sig_tilde, rho)."""
    return {"gam0": p.v0, "kappa": p.kappa * p.theta, "lamb": p.kappa, "sig_tilde": p.sigma, "rho": p.rho}


def simulate_Heston(S0, T, r, gam0, kappa, lamb, sig_tilde, rho, N, m, seed=20):
    """Simulate N paths of the Heston model on m time steps (course notation).

    Variance: bias-free simulation as in Notebook 05. Given gamma(t_i), gamma(t_{i+1}) is distributed
    as Y / (2c) with c = 2 lamb / ((1 - e^{-lamb dt}) sig_tilde^2) and Y non-central chi-squared with
    4 kappa / sig_tilde^2 degrees of freedom and non-centrality 2 c e^{-lamb dt} gamma(t_i).

    Log-price: the Brownian motion of the variance can be recovered from the variance increment,
    sig_tilde sqrt(gamma) dW~ = d gamma - (kappa - lamb gamma) dt. With correlation rho this gives
        log S(t_{i+1}) = log S(t_i) + (r - gamma_i / 2) dt
                         + rho / sig_tilde * (gamma_{i+1} - gamma_i - (kappa - lamb gamma_i) dt)
                         + sqrt((1 - rho^2) gamma_i dt) Z_i
    Returns (S, gamma), both arrays of shape (N, m + 1).
    """
    dt = T / m
    rng = np.random.default_rng(seed=seed)
    c = 2 * lamb / ((1 - np.exp(-lamb * dt)) * sig_tilde**2)
    S = np.zeros((N, m + 1))
    gamma = np.zeros((N, m + 1))
    S[:, 0] = S0
    gamma[:, 0] = gam0
    for i in range(m):
        Y = rng.noncentral_chisquare(4 * kappa / sig_tilde**2, 2 * c * np.exp(-lamb * dt) * gamma[:, i])
        gamma[:, i + 1] = Y / (2 * c)
        Z = rng.normal(size=N)
        dlogS = ((r - gamma[:, i] / 2) * dt
                 + rho / sig_tilde * (gamma[:, i + 1] - gamma[:, i] - (kappa - lamb * gamma[:, i]) * dt)
                 + np.sqrt((1 - rho**2) * gamma[:, i] * dt) * Z)
        S[:, i + 1] = S[:, i] * np.exp(dlogS)
    return S, gamma


def call_Heston_paths(S, K, tau, r, q, v, p: HestonParams, u_max=1000.0, n_u=4000):
    """Heston call price and delta for many paths at once (each path has its own S and v).

    Uses the Gil-Pelaez representation C = e^{-r tau} (F P1 - K P2) with F = S e^{(r - q) tau},
    evaluated with the trapezoidal rule on one u-grid for all paths. The delta at fixed variance is
    dC/dS = e^{-q tau} P1. Returns (price, delta), arrays with the shape of S.
    """
    S, v = np.atleast_1d(S).astype(float), np.atleast_1d(v).astype(float)
    F = S * np.exp((r - q) * tau)
    u = np.linspace(1e-8, u_max, n_u)[:, None]                 # integration grid (column)
    lnK = np.log(K)

    def cf(w):                                                  # characteristic function, vectorised in v and F
        iw = 1j * w
        a = p.kappa - p.rho * p.sigma * iw
        d = np.sqrt(a**2 + p.sigma**2 * (iw + w**2))
        g = (a - d) / (a + d)
        e = np.exp(-d * tau)
        C = p.kappa * p.theta / p.sigma**2 * ((a - d) * tau - 2 * np.log((1 - g * e) / (1 - g)))
        Dv = (a - d) / p.sigma**2 * (1 - e) / (1 - g * e)
        return np.exp(iw * np.log(F)[None, :] + C + Dv * v[None, :])

    P1 = 0.5 + np.trapezoid(np.real(np.exp(-1j * u * lnK) * cf(u - 1j) / (1j * u * F[None, :])), u[:, 0], axis=0) / np.pi
    P2 = 0.5 + np.trapezoid(np.real(np.exp(-1j * u * lnK) * cf(u) / (1j * u)), u[:, 0], axis=0) / np.pi
    price = np.exp(-r * tau) * (F * P1 - K * P2)
    delta = np.exp(-q * tau) * P1
    return price, delta
