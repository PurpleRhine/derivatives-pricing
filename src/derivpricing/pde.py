"""Finite-difference solution of the Black-Scholes PDE (Crank-Nicolson).

In log-price x = ln S the Black-Scholes PDE has constant coefficients:

    dV/dtau = 1/2 sigma^2 V_xx + (r - q - sigma^2/2) V_x - r V,     tau = time to maturity

The theta-scheme with theta = 1/2 (Crank-Nicolson) is second-order accurate in time and space.
Because the payoff has a kink at the strike, the first steps use implicit Euler
("Rannacher smoothing"), which removes the oscillations Crank-Nicolson otherwise produces.
American options: after every time step the value is projected onto the exercise value
(V = max(V, payoff)), a simple and widely used approximation.
"""

import numpy as np
from scipy.linalg import solve_banded


def crank_nicolson(S, K, T, r, sigma, n_space=400, n_time=200, q=0.0, call=True,
                   american=False, width=6.0, rannacher_steps=2) -> float:
    """Option price from the Crank-Nicolson scheme on a log-price grid around S."""
    x0 = np.log(S)
    half = width * sigma * np.sqrt(T)
    x = np.linspace(x0 - half, x0 + half, n_space + 1)
    dx, dt = x[1] - x[0], T / n_time
    stock = np.exp(x)
    payoff = np.maximum(stock - K, 0) if call else np.maximum(K - stock, 0)
    V = payoff.copy()

    # Tridiagonal operator L: (L V)_i = a V_{i-1} + b V_i + c V_{i+1}
    nu = r - q - 0.5 * sigma**2
    a = 0.5 * sigma**2 / dx**2 - nu / (2 * dx)
    b = -sigma**2 / dx**2 - r
    c = 0.5 * sigma**2 / dx**2 + nu / (2 * dx)

    for step in range(n_time):
        tau = (step + 1) * dt
        theta = 1.0 if step < rannacher_steps else 0.5     # implicit Euler, then Crank-Nicolson
        # Right-hand side: (I + (1 - theta) dt L) V
        rhs = V[1:-1] + (1 - theta) * dt * (a * V[:-2] + b * V[1:-1] + c * V[2:])
        # Boundary values at the new time level (far out of / deep in the money)
        if call:
            lo, hi = 0.0, stock[-1] * np.exp(-q * tau) - K * np.exp(-r * tau)
        else:
            lo, hi = K * np.exp(-r * tau) - stock[0] * np.exp(-q * tau), 0.0
        if american:
            lo, hi = max(lo, payoff[0]), max(hi, payoff[-1])
        rhs[0] += theta * dt * a * lo
        rhs[-1] += theta * dt * c * hi
        # Left-hand side: (I - theta dt L) in banded form for solve_banded
        m = n_space - 1
        ab = np.zeros((3, m))
        ab[0, 1:] = -theta * dt * c
        ab[1, :] = 1 - theta * dt * b
        ab[2, :-1] = -theta * dt * a
        V[1:-1] = solve_banded((1, 1), ab, rhs)
        V[0], V[-1] = lo, hi
        if american:
            V = np.maximum(V, payoff)

    return float(np.interp(x0, x, V))


def call_BS_FiDi_theta(r, sigma, a, b, m, nu_max, T, K, theta=0.5, rannacher_steps=2):
    """Whole price surface V(t, S) of a European call from the theta-scheme.

    theta = 0   : explicit scheme, stable only if  sigma^2 dt / dx^2 <= 1  in these log-price
                  coordinates (equivalent to the course condition lambda = dtau / dx^2 <= 1/2 for the
                  heat equation, because the course uses the time variable tau = sigma^2 t / 2)
    theta = 1   : implicit Euler    (always stable, first order in time)
    theta = 1/2 : Crank-Nicolson    (always stable, second order; oscillates at the kink of the
                  payoff unless the first `rannacher_steps` steps are implicit Euler)

    Same idea as the course notebook (Notebook 06, Steps 3-4): a grid in log-moneyness
    x = log(S / K) on [a, b] with m intervals and nu_max time steps; here the scheme is applied
    directly to the Black-Scholes PDE in x (no transformation to the heat equation).
    Returns t (nu_max + 1,), S (m - 1,) and V of shape (nu_max + 1, m - 1), where row j belongs to
    calendar time t[j] (t = 0 today, t = T at expiry).
    """
    x = np.linspace(a, b, m + 1)
    delta_x = x[1] - x[0]
    delta_t = T / nu_max
    S_full = K * np.exp(x)

    alpha = 0.5 * sigma**2 / delta_x**2 - (r - 0.5 * sigma**2) / (2 * delta_x)   # coefficient of V_{i-1}
    beta = -sigma**2 / delta_x**2 - r                                               # coefficient of V_i
    gamma = 0.5 * sigma**2 / delta_x**2 + (r - 0.5 * sigma**2) / (2 * delta_x)   # coefficient of V_{i+1}

    w = np.zeros((nu_max + 1, m + 1))           # w[nu] = values at time to maturity nu * delta_t
    w[0] = np.maximum(S_full - K, 0)            # terminal condition (payoff)
    for nu in range(nu_max):
        tau = (nu + 1) * delta_t
        th = 1.0 if nu < rannacher_steps else theta
        upper_bc = S_full[-1] - K * np.exp(-r * tau)
        rhs = w[nu, 1:-1] + (1 - th) * delta_t * (alpha * w[nu, :-2] + beta * w[nu, 1:-1] + gamma * w[nu, 2:])
        if th == 0:                             # explicit: no linear system to solve
            w[nu + 1, 1:-1] = rhs
        else:
            rhs[-1] += th * delta_t * gamma * upper_bc
            ab = np.zeros((3, m - 1))
            ab[0, 1:] = -th * delta_t * gamma
            ab[1, :] = 1 - th * delta_t * beta
            ab[2, :-1] = -th * delta_t * alpha
            w[nu + 1, 1:-1] = solve_banded((1, 1), ab, rhs)
        w[nu + 1, 0], w[nu + 1, -1] = 0.0, upper_bc

    t = T - np.arange(nu_max + 1) * delta_t     # calendar time belonging to each row of w
    return t[::-1], S_full[1:-1], w[::-1, 1:-1]


def call_BS_FiDi_CN(r, sigma, a, b, m, nu_max, T, K):
    """Crank-Nicolson surface with Rannacher start steps (see call_BS_FiDi_theta)."""
    return call_BS_FiDi_theta(r, sigma, a, b, m, nu_max, T, K, theta=0.5, rannacher_steps=2)
