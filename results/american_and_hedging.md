## American put (K = 100, T = 1, r = 6 %, sigma = 20 %)

|        S |   European (BS) |   American (CRR) |   American (Crank-Nicolson) |   American (LSM) |   LSM std. error |   Early-exercise premium |
|---------:|----------------:|-----------------:|----------------------------:|-----------------:|-----------------:|-------------------------:|
|  80.0000 |         16.2000 |          20.0000 |                     20.0000 |          20.0000 |           0.0058 |                   3.8000 |
|  90.0000 |          9.6108 |          11.2168 |                     11.2151 |          11.1970 |           0.0164 |                   1.6060 |
| 100.0000 |          5.1660 |           5.7988 |                      5.7978 |           5.7865 |           0.0153 |                   0.6328 |
| 110.0000 |          2.5423 |           2.7825 |                      2.7817 |           2.7659 |           0.0114 |                   0.2402 |
| 120.0000 |          1.1608 |           1.2488 |                      1.2484 |           1.2413 |           0.0078 |                   0.0881 |

## Simulated delta hedging of a short 3-month ATM call (S = K = 100, premium 4.36)

| Case                                                           |   Mean P&L |   Std. P&L |   Std. in % of premium |
|:---------------------------------------------------------------|-----------:|-----------:|-----------------------:|
| Daily hedge                                                    |     -0.003 |      0.434 |                  9.955 |
| Weekly hedge                                                   |      0.000 |      0.926 |                 21.249 |
| Monthly hedge                                                  |      0.004 |      1.842 |                 42.271 |
| Daily hedge, sold and hedged at 15% implied vol (realised 20%) |     -0.997 |      0.613 |                 14.065 |
| Daily hedge, sold and hedged at 25% implied vol (realised 20%) |      0.993 |      0.544 |                 12.494 |

## Real data: short 1-month ATM S&P 500 call at VIX implied vol, delta-hedged daily

|                            | Value           |
|:---------------------------|:----------------|
| Months                     | 345             |
| Mean P&L (bp of notional)  | 45.2            |
| Median P&L (bp)            | 44.9            |
| Share of profitable months | 85 %            |
| Worst month (bp)           | -273 (Mar 2020) |
| Average implied vol (VIX)  | 20.2 %          |
| Average realised vol       | 16.5 %          |

## Hedging in a Heston world (short 3-month ATM call, premium 4.20, 2000 paths, daily rebalancing)

Heston: v0 = 0.04, kappa = 2.0, theta = 0.04, sigma = 0.5, rho = -0.7; implied vol at inception 19.22 %.

|                                                       |   Mean P&L |   Std. P&L |   5% quantile |
|:------------------------------------------------------|-----------:|-----------:|--------------:|
| Black-Scholes delta, implied vol at inception         |      0.031 |      1.071 |        -1.833 |
| Black-Scholes delta, current volatility sqrt(gamma_t) |      0.027 |      1.099 |        -1.929 |
| Heston delta                                          |      0.030 |      1.278 |        -2.265 |
| Heston minimum-variance delta                         |      0.034 |      0.952 |        -1.577 |
