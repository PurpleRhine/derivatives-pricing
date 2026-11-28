"""Option pricing by Fourier methods from the characteristic function of log S_T.

Many models (Heston, Levy models) have no closed-form density, but a closed-form
characteristic function phi(u) = E[exp(i u log S_T)]. Two pricing methods:

* `call_price_integral`: Gil-Pelaez / Heston (1993) style inversion with numerical integration,
  one strike at a time, very accurate (reference values).
* `carr_madan_fft`: Carr & Madan (1999). Damped call prices are Fourier-transformed so that one
  FFT returns prices for a whole grid of strikes at once - ideal for calibration.

A characteristic function is passed as a callable u -> phi(u) (complex array) under the
risk-neutral measure, for a fixed maturity T. All prices are undiscounted (multiply by D).
"""

from collections.abc import Callable

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

CharFn = Callable[[np.ndarray], np.ndarray]


def bs_charfn(F: float, T: float, sigma: float) -> CharFn:
    """Characteristic function of log S_T in Black-Scholes, written on the forward F."""
    mu = np.log(F) - 0.5 * sigma**2 * T
    return lambda u: np.exp(1j * u * mu - 0.5 * sigma**2 * T * u**2)


def call_price_integral(phi: CharFn, F: float, K: float) -> float:
    """Undiscounted call price E[(S_T - K)^+] by Fourier inversion.

        C = F * P1 - K * P2,
        P2 = 1/2 + 1/pi * int_0^inf Re[ e^{-iu ln K} phi(u) / (iu) ] du               (= Q(S_T > K))
        P1 = 1/2 + 1/pi * int_0^inf Re[ e^{-iu ln K} phi(u - i) / (iu phi(-i)) ] du   (share measure)
    with phi(-i) = E[S_T] = F.
    """
    lnk = np.log(K)

    def p2_integrand(u):
        return np.real(np.exp(-1j * u * lnk) * phi(u) / (1j * u))

    def p1_integrand(u):
        return np.real(np.exp(-1j * u * lnk) * phi(u - 1j) / (1j * u * F))

    p1 = 0.5 + quad(p1_integrand, 1e-10, 200, limit=500)[0] / np.pi
    p2 = 0.5 + quad(p2_integrand, 1e-10, 200, limit=500)[0] / np.pi
    return float(F * p1 - K * p2)


def carr_madan_fft(phi: CharFn, alpha: float = 1.5, n: int = 4096, eta: float = 0.25):
    """Carr-Madan FFT: undiscounted call prices on a log-strike grid.

    The damped call price e^{alpha k} C(k) is square-integrable; its Fourier transform is
        psi(v) = phi(v - (alpha + 1) i) / (alpha^2 + alpha - v^2 + i (2 alpha + 1) v).
    Discretising v_j = j * eta and applying the FFT with Simpson weights gives the prices at
    log-strikes k_m = -b + m * lambda, lambda = 2 pi / (n eta), b = n lambda / 2.

    Returns (strikes, call prices).
    """
    lam = 2 * np.pi / (n * eta)
    b = n * lam / 2
    v = np.arange(n) * eta
    psi = phi(v - (alpha + 1) * 1j) / (alpha**2 + alpha - v**2 + 1j * (2 * alpha + 1) * v)
    simpson = (3 + (-1) ** (np.arange(n) + 1)) / 3.0     # 1/3, 4/3, 2/3, 4/3, ...
    simpson[0] = 1 / 3
    x = np.exp(1j * b * v) * psi * eta * simpson
    k = -b + lam * np.arange(n)
    calls = np.exp(-alpha * k) / np.pi * np.real(np.fft.fft(x))
    return np.exp(k), calls


def fft_call_prices(phi: CharFn, strikes, alpha: float = 1.5, n: int = 4096, eta: float = 0.25):
    """Undiscounted call prices at arbitrary strikes (cubic interpolation of the FFT grid in log-strike)."""
    grid_k, grid_c = carr_madan_fft(phi, alpha, n, eta)
    mask = (grid_k > 1e-8) & np.isfinite(grid_c)
    spline = CubicSpline(np.log(grid_k[mask]), grid_c[mask])
    return spline(np.log(np.asarray(strikes, float)))
