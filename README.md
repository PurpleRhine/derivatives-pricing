# derivatives-pricing

**How accurate and how fast are the standard option-pricing methods, and how well does the Heston
model explain the real S&P 500 volatility surface?**

An option-pricing library in Python built from scratch: Black–Scholes, binomial trees, Fourier
methods (Carr–Madan FFT), Monte Carlo with variance reduction, a Crank–Nicolson PDE solver and
Longstaff–Schwartz for American options. It is calibrated to **4,777 real S&P 500 options** and
used to study risk-neutral densities and delta hedging on 28 years of market data.

![S&P 500 implied volatility surface: market vs. calibrated Heston model](figures/vol_surface_3d.png)

*Implied volatility is not one number, as Black–Scholes assumes, but a surface: it falls from low to
high strikes (the skew: crash protection is expensive) and the skew flattens with maturity. Heston
reproduces both with five parameters, but its surface is smoother than the market's at the short end.*

## Key findings

1. **Heston explains the equity skew, but not perfectly.** Calibrated to 28 expiries of SPX
   options, it fits the smile with a mean absolute error of 1.5 vol points (RMSE 2.3). The fit is
   best between 6 months and 1 year (RMSE around 1 vol point) and worst for the wings of 1–2-month
   options and for the long end. Against the *smoothed* market smile the short-dated error is only
   about 1 vol point: most of the remaining error is noise in the weekend quotes, not model error.
2. **Jumps explain the short-dated skew more naturally.** A Merton jump-diffusion fits 1–2-month
   options as well as Heston, with plausible parameters (about 1.3 jumps per year, average jump
   −14%), while Heston needs extreme ones (mean reversion at its bound, vol of vol near 3).
3. **Black–Scholes cannot describe the surface - and that matters for exotics.** One volatility
   per expiry still misses the market by 4–10 vol points because the problem is the skew, not
   the term structure; Heston and Bates fit it to about 1 vol point. Calibrated to the same
   options, the models agree on a vanilla call within a few percent, but Black–Scholes values an
   up-and-out call at only 36% and crash protection (a down-and-in put) at 75% of the Heston price.
4. **The market prices crash risk that Black–Scholes ignores.** The risk-neutral density extracted
   from SPX prices (Breeden–Litzenberger) has a far fatter left tail: a 25% fall within three months
   is about ten times as likely as under the lognormal distribution.
5. **The right method depends on the product.** For a European option, Fourier methods reach an
   error of 10⁻⁷ in under a millisecond; trees and PDE solvers need 10–100 times longer for 10⁻⁴;
   plain Monte Carlo is the slowest by orders of magnitude.
6. **Variance reduction is free accuracy.** At the same number of paths, combining antithetic and
   control variates cuts the variance 22-fold, importance sampling 138-fold for a deep
   out-of-the-money call, and a geometric-Asian control variate 1,381-fold for an Asian option.
7. **Delta hedging is never perfect, and selling volatility has been profitable.** Hedging
   daily instead of monthly cuts the P&L noise by a factor of four (square-root law). Selling
   delta-hedged one-month S&P 500 calls at the VIX earned on average 45 bp of notional per month
   in 1998–2026 (85% of months positive), because implied volatility (20.2%) exceeded realised
   volatility (16.5%) - the variance risk premium - with sharp losses in crashes (March 2020: −273 bp).
   In a stochastic-volatility world, the "correct" Heston delta hedges worse than the Black–Scholes
   delta; only a minimum-variance delta that accounts for the price-volatility correlation helps.

## Heston calibration to the S&P 500 surface

Snapshot of 27 November 2026: all SPX options from Yahoo Finance, forwards extracted from put-call
parity (no dividend assumption), Black implied vols of liquid out-of-the-money options with
moneyness 0.75–1.25 and maturities from one month to 2.5 years.

| Parameter | Value | Meaning |
|:--|--:|:--|
| v0 | 0.0625 | spot variance (vol 25.0 %) |
| theta | 0.0563 | long-run variance (vol 23.7 %) |
| kappa | 7.2 | mean-reversion speed (half-life about 1.2 months) |
| sigma | 1.98 | volatility of variance |
| rho | −0.78 | correlation of price and variance → skew |

In the notation of the Computational Finance course, d gamma(t) = (kappa − lamb gamma(t)) dt +
sig_tilde sqrt(gamma(t)) dW~(t), this corresponds to gam0 = v0, lamb = kappa, kappa_course =
kappa · theta and sig_tilde = sigma (see `heston.to_course_notation`).

Fit: RMSE 2.27 vol points, mean absolute error 1.51 vol points. Per-expiry errors are in
[`results/heston_calibration.md`](results/heston_calibration.md).

![Market smiles and Heston smiles for six maturities](figures/heston_smiles.png)

*Grey dots are market quotes, the orange line is the calibrated model. Scattered points above the
smile are stale weekend prices; the model passes through the bulk of the quotes at every maturity.*

![Five simulated paths of the calibrated Heston model](figures/heston_paths.png)

*What the calibrated model believes about the future. With rho ≈ −0.8, volatility (bottom) spikes
exactly when the index (top) falls - the leverage effect behind the skew. Fast mean reversion pulls
volatility back within weeks, and because the Feller condition is violated the variance repeatedly
touches zero. The variance is simulated exactly (non-central chi-squared, as in Notebook 05).*

<table>
<tr>
<td><img src="figures/heston_error_heatmap.png" alt="Heston calibration errors"></td>
<td><img src="figures/risk_neutral_density.png" alt="Risk-neutral density"></td>
</tr>
</table>

*Left: Heston minus market implied vol, averaged by moneyness and maturity. The model is too low in
the wings of 1–2-month options and about 1–2 vol points too high for maturities beyond a year.
Right: the risk-neutral density extracted from SPX prices has a much fatter left tail than the
lognormal distribution of Black–Scholes, and more mass slightly above the forward.*

The large volatility of variance, the fast mean reversion and the violated Feller condition are
typical for Heston fits that include short maturities: the model needs extreme variance dynamics to
produce the steep short-dated skew, which in reality comes largely from jump risk.

### Short maturities: jumps vs. stochastic volatility

![Short-dated smile: Merton vs. Heston](figures/merton_vs_heston_short.png)

| Model (1,786 options, 1–2 months) | RMSE vs. quotes | RMSE vs. smoothed smile |
|:--|--:|--:|
| Heston, calibrated to all maturities | 2.91 | 1.23 |
| Heston, calibrated to 1–2 months only | 2.84 | 1.04 |
| Merton jump-diffusion, 1–2 months only | 2.93 | 1.14 |

The Merton model (diffusion plus normally distributed jumps, characteristic function as in Test 2)
fits the short end as well as Heston. The difference lies in the parameters: Merton needs a
diffusion volatility of 11.9% plus 1.3 jumps per year with an average size of −13.7%, an
economically plausible description of crash risk. Heston fitted to the same options pushes the mean
reversion to its upper bound (15) and the vol of vol to 2.9. The errors against the raw quotes are
almost three times as large as against the smoothed smile, so on this weekend snapshot quote noise,
not the model, limits the fit.

## Model comparison: Black–Scholes vs. Heston vs. Merton vs. Bates

Five models calibrated to the same 4,777 SPX options. Errors are measured against the smoothed
market smile, which removes the noise of individual weekend quotes.

![Fit of five models by maturity](figures/model_comparison_rmse.png)

| Model | Parameters | 1–2 months | 2–6 months | 6–12 months | 1–2.5 years | All |
|:--|--:|--:|--:|--:|--:|--:|
| Black–Scholes, one volatility | 1 | 9.59 | 7.19 | 5.09 | 4.12 | 7.46 |
| Black–Scholes, one volatility per expiry | 28 | 9.71 | 7.15 | 5.00 | 3.67 | 7.46 |
| Heston | 5 | 1.33 | 0.60 | 0.33 | 1.26 | 0.89 |
| Merton jump-diffusion | 4 | 2.01 | 1.05 | 1.77 | 2.66 | 1.68 |
| **Bates** (Heston + jumps) | 8 | **1.28** | **0.53** | 0.35 | **1.16** | **0.85** |

*RMSE in vol points. Even 28 separate Black–Scholes volatilities are no better than one: within an
expiry the market smile is skewed, and a flat line cannot follow it. Stochastic volatility (Heston)
is the decisive ingredient; adding jumps (Bates) improves the fit only slightly on this date, and
pure jumps (Merton) cannot hold the skew across all maturities with one set of parameters.*

![Smiles of three maturities with all models](figures/model_comparison_smiles.png)

### Model risk: same vanilla prices, different exotic prices

All four models take their parameters from the same option market. For one-year options on the
S&P 500 (strike = spot, 100,000 Monte Carlo paths, daily monitoring):

![Exotic option prices relative to Heston](figures/exotic_model_risk.png)

| Product | Black–Scholes (ATM vol) | Heston | Merton | Bates |
|:--|--:|--:|--:|--:|
| Vanilla ATM call | 98 % | 100 % | 105 % | 99 % |
| Down-and-out call, barrier 85 % | 101 % | 100 % | 113 % | 98 % |
| Up-and-out call, barrier 120 % | **36 %** | 100 % | 71 % | 94 % |
| Down-and-in put, barrier 80 % | **75 %** | 100 % | 100 % | 97 % |
| Asian call | 98 % | 100 % | 102 % | 99 % |

*Prices relative to Heston. The vanilla call is pinned down by the market, so all models roughly
agree. Path-dependent products are not: the up-and-out call depends on how likely the index is to
rally through 120% - with negative correlation, volatility falls in rallies, so stochastic-volatility
models make the knock-out less likely and the option almost three times as valuable as in
Black–Scholes. Crash protection (down-and-in put) is 25% too cheap in Black–Scholes because a single
at-the-money volatility ignores the skew. This is model risk: the price depends on assumptions that
vanilla options do not reveal.* Details: [`results/model_comparison.md`](results/model_comparison.md).

## Numerical methods

![Accuracy vs. runtime](figures/accuracy_vs_runtime.png)

![Variance reduction](figures/variance_reduction.png)

![20 Monte Carlo trajectories with and without control variate](figures/mc_convergence_funnel.png)

*Every coloured line is one Monte Carlo estimator for an arithmetic Asian call as the number of
simulations grows (as in Notebook 04). Without variance reduction the 20 estimators still disagree
by about ±0.5 after 1,000 paths, and the 95% band narrows only like 1/√n. With the geometric Asian
as control variate the band is 37 times narrower: 1,000 paths beat a million plain ones.*

| Case (100,000 paths) | Std. error plain | Std. error with technique | Variance reduction |
|:--|--:|--:|--:|
| European call: antithetic | 0.0396 | 0.0327 | 1.5x |
| European call: control variate S_T | 0.0396 | 0.0192 | 4.2x |
| European call: antithetic + control | 0.0396 | 0.0084 | 22x |
| Deep OTM call (K = 160): importance sampling | 0.0053 | 0.00045 | 138x |
| Asian call: geometric Asian control variate | 0.0248 | 0.00067 | 1,381x |

Path-dependent options also need bias control: a down-and-out call monitored on 52 dates is
overpriced by 6% (8.19 vs. 7.74), because barrier crossings between monitoring dates are missed.
A Brownian-bridge correction removes this bias (7.71 ± 0.03). Details:
[`results/numerical_methods.md`](results/numerical_methods.md).

![Explicit vs. implicit vs. Crank-Nicolson](figures/finite_difference_schemes.png)

*Finite-difference schemes for the Black–Scholes PDE (as in Notebook 06). Left: the explicit scheme
is only conditionally stable - 2% beyond the limit σ²Δt/Δx² ≤ 1 (λ ≤ ½ in the course's heat-equation
form) the errors explode to 10⁶. Middle: Crank–Nicolson is unconditionally stable but rings at the kink
of the payoff; without implicit start steps the gamma oscillates and even becomes negative. Right:
implicit Euler converges with order 1 in the time step, Crank–Nicolson with order 2.*

## American options and delta hedging

![American put](figures/american_put.png)

Binomial tree (5,000 steps), Crank–Nicolson with early-exercise projection and Longstaff–Schwartz
Monte Carlo agree to about one cent (at the money: 5.799 / 5.798 / 5.787 ± 0.015). The
early-exercise premium grows from 0.09 for an out-of-the-money put to 3.80 deep in the money.

![Price and gamma surface from Crank-Nicolson](figures/cn_price_gamma_surface.png)

*The whole solution V(t, S) of the Crank–Nicolson scheme (as in Notebook 06). The price (left) bends
into the payoff as expiry approaches. Gamma (right) is flat far from expiry but becomes a sharp spike
at the strike in the last days. Gamma is exactly what a discrete delta hedge cannot capture between
two rebalancing dates, which explains where the hedging errors below come from.*

![Delta hedging](figures/delta_hedging.png)

| Delta hedge of a short 3-month ATM call (premium 4.36) | Std. of final P&L |
|:--|--:|
| Daily rebalancing | 0.43 (10% of premium) |
| Weekly rebalancing | 0.93 (21%) |
| Monthly rebalancing | 1.84 (42%) |

![Hedging in a Heston world](figures/hedging_heston_world.png)

*If the world follows Heston (v0 = θ = 0.04, κ = 2, σ = 0.5, ρ = −0.7), a stock-only hedge cannot
remove volatility risk. The minimum-variance delta (Heston delta + ρσ/S · ∂C/∂v) hedges best. The
"correct" Heston delta at fixed variance hedges worst, because it ignores that volatility rises
when the stock falls; the Black–Scholes delta lies in between. This is why practitioners use
skew-adjusted deltas (Hull & White, 2017).*

Sold at 25% implied vs. 20% realised volatility, the hedged position earns +0.99 on average; sold
at 15% it loses −1.00, in line with ½ Γ S² (σ²_implied − σ²_realised). Details:
[`results/american_and_hedging.md`](results/american_and_hedging.md).

## Method notes

* **Black–Scholes / Black-76** on the forward F and discount factor D; implied vols by Brent's method.
* **Binomial:** Cox–Ross–Rubinstein, vectorised backward induction, American exercise and exercise boundary.
* **Fourier:** Gil-Pelaez inversion by numerical integration (reference values) and Carr–Madan FFT
  with Simpson weights (all strikes of an expiry in one FFT).
* **Code style:** the newer parts (Merton model, Heston path simulation, surface figures, Monte
  Carlo trajectories) follow the notation and structure of the Computational Finance course
  notebooks: variable names such as `S0, K, T, r, sigma, gam0, kappa, lamb, sig_tilde, rho`,
  `rng = np.random.default_rng(seed=20)`, explicit loops over time steps and an `# Interpretation:`
  comment after every figure.
* **Merton:** characteristic function chi(u) = E(e^{iuX(T)}) priced with the Carr–Madan FFT,
  calibrated like Heston on vega-weighted price errors.
* **Heston:** characteristic function in the "little trap" form (Albrecher et al., 2007); Monte Carlo
  with full-truncation Euler; calibration by least squares on vega-weighted price errors
  (≈ implied-vol errors) with one FFT per expiry.
* **Monte Carlo:** antithetic variates, control variates (S_T, geometric Asian), importance sampling
  with a mean shift, Brownian-bridge correction for barriers.
* **PDE:** Crank–Nicolson in log-price with Rannacher smoothing (two implicit Euler start steps);
  American options by projection onto the exercise value.
* **Longstaff–Schwartz:** cubic polynomial regression on in-the-money paths, antithetic paths.
* **Market data:** forwards from put-call parity, F = K + (C − P)/D, as a median over near-the-money
  strikes with D from the 13-week T-bill; liquid out-of-the-money options only.

**Limitations.** The surface is a single snapshot taken on a weekend, so last traded prices are used
instead of bid/ask quotes; this adds noise (visible as scattered points in the smiles), which the
robust smile fit and the least-squares calibration absorb. The VIX is a model-free 30-day
volatility index that includes the skew and is usually above at-the-money implied volatility, so
the real-data hedging study overstates what an at-the-money call would have earned and ignores
transaction costs: it illustrates the variance risk premium, it is not a tradable backtest.

## Project structure

```
src/derivpricing/
    black_scholes.py  prices, Greeks, implied volatility
    binomial.py       CRR tree, American exercise boundary
    fourier.py        characteristic functions, Gil-Pelaez, Carr-Madan FFT
    heston.py         Heston characteristic function, FFT prices, Monte Carlo,
                      exact path simulation in course notation
    merton.py         Merton and Bates jump models: characteristic functions, FFT prices, calibration
    monte_carlo.py    variance reduction, Asian and barrier options
    pde.py            theta-scheme: explicit, implicit, Crank-Nicolson (price and surface V(t, S))
    lsm.py            Longstaff-Schwartz American put
    hedging.py        discrete delta hedging
    market_data.py    SPX option chains, forwards, implied-vol surface
    calibration.py    Heston calibration, Breeden-Litzenberger density
    plotting.py       shared style and all figures
scripts/
    run_numerical_methods.py      accuracy vs. runtime, variance reduction, barrier bias
    run_heston_calibration.py     calibration and risk-neutral density (--download for a fresh snapshot)
    run_model_comparison.py       five models on the SPX surface, exotic model risk
    run_american_and_hedging.py   American options, delta hedging (simulated, Heston world, real data)
    collect_option_chain.py       save one SPX chain snapshot per day
tests/            27 pytest tests: closed forms, cross-method agreement, unbiasedness,
                  parameter recovery from a synthetic surface, density recovery
```

## Reproduce

```bash
python -m venv .venv
pip install -r requirements.txt
pip install -e .
pytest
python scripts/run_numerical_methods.py
python scripts/run_heston_calibration.py --download
python scripts/run_model_comparison.py
python scripts/run_american_and_hedging.py
```

Market data (SPX option chain, S&P 500, VIX, T-bill yield) comes from Yahoo Finance; it is
downloaded by the scripts and not redistributed. A fresh snapshot gives slightly different
calibration numbers than the ones above.

## References

* Albrecher, H., Mayer, P., Schoutens, W. & Tistaert, J. (2007). The little Heston trap. *Wilmott Magazine*.
* Breeden, D. & Litzenberger, R. (1978). Prices of state-contingent claims implicit in option prices. *Journal of Business*.
* Carr, P. & Madan, D. (1999). Option valuation using the fast Fourier transform. *Journal of Computational Finance*.
* Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.
* Hull, J. & White, A. (2017). Optimal delta hedging for options. *Journal of Banking & Finance*.
* Bates, D. (1996). Jumps and stochastic volatility. *Review of Financial Studies*.
* Heston, S. (1993). A closed-form solution for options with stochastic volatility. *Review of Financial Studies*.
* Kemna, A. & Vorst, A. (1990). A pricing method for options based on average asset values. *Journal of Banking & Finance*.
* Longstaff, F. & Schwartz, E. (2001). Valuing American options by simulation. *Review of Financial Studies*.
