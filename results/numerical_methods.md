## Variance reduction

| Case (100,000 paths)                         |   Std. error plain |   Std. error with technique |   Variance reduction |
|:---------------------------------------------|-------------------:|----------------------------:|---------------------:|
| European call: antithetic                    |           0.03959  |                   0.03265   |                1.47  |
| European call: control variate S_T           |           0.03959  |                   0.01922   |                4.241 |
| European call: antithetic + control          |           0.03959  |                   0.008432  |               22.04  |
| Deep OTM call (K = 160): importance sampling |           0.005329 |                   0.0004541 |              137.7   |
| Asian call: geometric Asian control variate  |           0.02475  |                   0.0006662 |             1381     |

## Down-and-out call (S = K = 100, barrier 90, T = 1): discretisation bias

| Method                                    |   Price |   Std. error |
|:------------------------------------------|--------:|-------------:|
| Closed form (continuous barrier)          |  7.7402 |       0.0000 |
| MC, 12 steps                              |  8.6126 |       0.0316 |
| MC, 12 steps, Brownian-bridge correction  |  7.7685 |       0.0306 |
| MC, 52 steps                              |  8.1880 |       0.0313 |
| MC, 52 steps, Brownian-bridge correction  |  7.7081 |       0.0307 |
| MC, 252 steps                             |  7.9740 |       0.0312 |
| MC, 252 steps, Brownian-bridge correction |  7.7383 |       0.0309 |
