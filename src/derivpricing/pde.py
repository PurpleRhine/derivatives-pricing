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
