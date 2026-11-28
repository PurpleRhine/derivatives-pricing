"""Cox-Ross-Rubinstein binomial tree for European and American options."""

import numpy as np


def crr_price(S, K, T, r, sigma, n_steps=500, q=0.0, call=True, american=False) -> float:
    """Price an option in the CRR binomial model by backward induction.

    u = e^{sigma sqrt(dt)}, d = 1/u, risk-neutral up probability p = (e^{(r-q)dt} - d) / (u - d).
    For American options the value at every node is max(continuation, exercise).
    Vectorised: one numpy array per time layer, so 1,000+ steps run in milliseconds.
    """
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    sign = 1.0 if call else -1.0

    # Terminal stock prices: S u^j d^(n-j), j = 0..n
    j = np.arange(n_steps + 1)
    stock = S * u**j * d ** (n_steps - j)
    value = np.maximum(sign * (stock - K), 0.0)

    for step in range(n_steps - 1, -1, -1):
        value = disc * (p * value[1:] + (1 - p) * value[:-1])
        if american:
            stock = stock[1:] * d          # stock prices one layer earlier
            value = np.maximum(value, sign * (stock - K))
    return float(value[0])


def crr_exercise_boundary(S, K, T, r, sigma, n_steps=1000, q=0.0) -> tuple[np.ndarray, np.ndarray]:
    """Early-exercise boundary of an American put from the CRR tree.

    Returns (times, critical stock prices): at each time step, the largest stock price at
    which immediate exercise is optimal.
    """
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    j = np.arange(n_steps + 1)
    stock = S * u**j * d ** (n_steps - j)
    value = np.maximum(K - stock, 0.0)
    times, boundary = [], []
    for step in range(n_steps - 1, -1, -1):
        value = disc * (p * value[1:] + (1 - p) * value[:-1])
        stock = stock[1:] * d
        exercise = K - stock
        early = (exercise >= value) & (exercise > 0)
        value = np.maximum(value, exercise)
        if early.any():
            times.append(step * dt)
            boundary.append(stock[early].max())
    return np.array(times[::-1]), np.array(boundary[::-1])
