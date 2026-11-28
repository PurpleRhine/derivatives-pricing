## Part 1: five models calibrated to the same SPX surface

4777 options, 28 expiries, 2026-11-27. RMSE in vol points against the smoothed market smile (last column: against raw quotes).

| Model                          |   Parameters |   1-2 months |   2-6 months |   6-12 months |   1-2.5 years |   All |   All (vs. raw quotes) |
|:-------------------------------|-------------:|-------------:|-------------:|--------------:|--------------:|------:|-----------------------:|
| Black-Scholes (one vol)        |            1 |         9.59 |         7.19 |          5.09 |          4.12 |  7.46 |                   8.13 |
| Black-Scholes (vol per expiry) |           28 |         9.71 |         7.15 |          5.00 |          3.67 |  7.46 |                   8.14 |
| Heston                         |            5 |         1.33 |         0.60 |          0.33 |          1.26 |  0.89 |                   2.27 |
| Merton                         |            4 |         2.01 |         1.05 |          1.77 |          2.66 |  1.68 |                   2.78 |
| Bates                          |            8 |         1.28 |         0.53 |          0.35 |          1.16 |  0.85 |                   2.26 |

Black-Scholes one vol: 18.4 %. Merton: sigma = 0.109, lamb = 0.82, beta = -0.189, gamma = 0.136. Bates: v0 = 0.0563, kappa = 5.31, theta = 0.0560, sigma = 1.99, rho = -0.80, lamb = 4.35, beta = -0.029, gamma = 0.016.

## Part 2: exotic options, maturity 2027-11-19 (0.98 years), strike = spot 7,297

Monte Carlo with 100,000 paths and daily monitoring; Black-Scholes uses the ATM implied vol of this expiry (20.3 %).

|                                 |   Black-Scholes (ATM vol) |   Heston |   Merton |   Bates |
|:--------------------------------|--------------------------:|---------:|---------:|--------:|
| Vanilla ATM call                |                     668.1 |    684.4 |    718.8 |   674.4 |
| Down-and-out call (barrier 85%) |                     639.4 |    632.0 |    711.8 |   617.4 |
| Up-and-out call (barrier 120%)  |                      92.2 |    257.6 |    184.1 |   243.4 |
| Down-and-in put (barrier 80%)   |                     339.5 |    450.1 |    449.9 |   436.8 |
| Asian call (daily average)      |                     378.3 |    385.3 |    391.8 |   380.8 |

Relative to Heston (%):

|                                 |   Black-Scholes (ATM vol) |   Heston |   Merton |   Bates |
|:--------------------------------|--------------------------:|---------:|---------:|--------:|
| Vanilla ATM call                |                        98 |      100 |      105 |      99 |
| Down-and-out call (barrier 85%) |                       101 |      100 |      113 |      98 |
| Up-and-out call (barrier 120%)  |                        36 |      100 |       71 |      94 |
| Down-and-in put (barrier 80%)   |                        75 |      100 |      100 |      97 |
| Asian call (daily average)      |                        98 |      100 |      102 |      99 |
