Snapshot: SPX options, 2026-11-27 (spot 7,297.5), risk-free rate 4.15 %, 4777 out-of-the-money options, 28 expiries

| Parameter | Value | Meaning |
|:--|--:|:--|
| v0 | 0.0625 | spot variance (vol 25.0 %) |
| theta | 0.0563 | long-run variance (vol 23.7 %) |
| kappa | 7.23 | mean-reversion speed (half-life 1.2 months) |
| sigma | 1.98 | volatility of variance |
| rho | -0.78 | correlation of price and variance |

Fit: RMSE 2.27 vol pts, mean absolute error 1.51 vol pts. Feller condition 2*kappa*theta > sigma^2: violated.

| expiry     |   Days |   Options |   RMSE (vol pts) |
|:-----------|-------:|----------:|-----------------:|
| 2026-12-28 |  31.00 |     90.00 |             2.74 |
| 2026-12-29 |  32.00 |     75.00 |             2.92 |
| 2026-12-30 |  33.00 |     63.00 |             2.11 |
| 2026-12-31 |  34.00 |    508.00 |             3.66 |
| 2027-01-04 |  38.00 |     39.00 |             2.57 |
| 2027-01-08 |  42.00 |    137.00 |             2.67 |
| 2027-01-15 |  49.00 |    416.00 |             2.26 |
| 2027-01-22 |  56.00 |    107.00 |             2.04 |
| 2027-01-29 |  63.00 |    351.00 |             2.89 |
| 2027-02-19 |  84.00 |    338.00 |             2.02 |
| 2027-02-26 |  91.00 |    228.00 |             2.49 |
| 2027-03-19 | 112.00 |    288.00 |             1.95 |
| 2027-03-31 | 124.00 |    311.00 |             2.26 |
| 2027-04-16 | 140.00 |    128.00 |             1.90 |
| 2027-04-30 | 154.00 |    135.00 |             1.79 |
| 2027-05-21 | 175.00 |    134.00 |             1.07 |
| 2027-06-17 | 202.00 |    137.00 |             0.89 |
| 2027-06-30 | 215.00 |    218.00 |             2.06 |
| 2027-07-16 | 231.00 |    134.00 |             1.46 |
| 2027-08-20 | 266.00 |    126.00 |             1.20 |
| 2027-09-17 | 294.00 |    126.00 |             1.11 |
| 2027-09-30 | 307.00 |    152.00 |             1.19 |
| 2027-10-15 | 322.00 |    127.00 |             1.06 |
| 2027-11-19 | 357.00 |    133.00 |             1.20 |
| 2027-12-17 | 385.00 |     69.00 |             1.34 |
| 2028-01-21 | 420.00 |     91.00 |             1.26 |
| 2028-06-16 | 567.00 |     63.00 |             1.65 |
| 2028-12-15 | 749.00 |     53.00 |             2.36 |

## Short maturities: Merton jump-diffusion vs. Heston

1786 options with 1-2 months to expiry (9 expiries).

| Model                                  |   RMSE vs. quotes (vol pts) |   RMSE vs. smoothed smile (vol pts) |
|:---------------------------------------|----------------------------:|------------------------------------:|
| Heston, calibrated to all maturities   |                        2.91 |                                1.23 |
| Heston, calibrated to 1-2 months only  |                        2.84 |                                1.04 |
| Merton jump-diffusion, 1-2 months only |                        2.93 |                                1.14 |

Merton parameters: sigma = 0.119, lamb = 1.32 jumps per year, beta = -0.154 (mean jump -13.7 %), gamma = 0.111.

Heston (1-2 months only): v0 = 0.0527, kappa = 15.00, theta = 0.0679, sigma = 2.92, rho = -0.77.
