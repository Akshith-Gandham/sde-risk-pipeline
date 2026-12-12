# SDE risk pipeline: summary

Learn asset dynamics as an SDE with uncertainty, solve for the optimal control on the learned dynamics, and test it on real prices.

Built from three papers: Bae et al. (Bayesian NN for Langevin/SDE inference), Zhao et al. (NN drift estimation convergence, B-spline baseline), Dupret and Hainaut (GPI-PINN for HJB control).

## Pipeline

1. `estimation/`: Bayesian NN drift estimator, B-spline baseline, std rescaling
2. `control/`: GPI-PINN actor-critic, linear-quadratic benchmark, liquidation problem with nonlinear impact and full covariance
3. `risk/`: VaR/CVaR, coverage, scale calibration
4. `scripts/01-12`: validation, calibration, end-to-end, real-data backtest

## Results

| Stage | Result |
|---|---|
| Drift estimator vs B-spline (synthetic, d=2) | BNN MSE 0.100 vs 0.223 |
| Solver vs exact LQ (Riccati) | value 0.30%, control 0.65% error |
| Solver vs exact liquidation closed form | control error 13% at 12 iters, 5.5% at 30 |
| Error attribution (OU control) | solver error 1-2%; the 28-46% control error came from the drift estimate |
| Real data (EWA/EWC, test 2023-2026, 985 windows) | Almgren-Chriss policies beat TWAP by 0.1-0.2 on risk-adjusted cost; learned drift did **not** beat no-drift |

## What failed, and what it taught

1. **Default BNN uncertainty was badly calibrated.** With a small KL weight, nominal 95% bands covered 21% of the true drift. Setting kappa near the label noise variance gave about 85%, at the cost of doubling MSE. A validation-set scale factor brought coverage to 0.95-0.97. That scale factor needs the true drift, so it only works on synthetic data.
2. **Posterior-aware decisions gave nothing on the toy problem.** Bayes-average and worst-3-draw policies were worse on the true dynamics (cost 0.707-0.718 vs 0.7005 for plug-in) and gained under 0.3% on held-out draws. Averaging draws in the drift did help compared with any single draw.
3. **The first liquidation solver failed.** Plain MLP value and policy nets reached only a 77% control error against the closed form after 15 iterations. The value function is exactly V = -q.r + W(t,z,q), so building that in dropped the error to 13% (5.5% by iteration 30).
4. **The first real pair had no signal.** XOM/CVX has a Dickey-Fuller t-stat of -1.3 on the training years (half-life about 430 days). I then picked the pair from 10 fixed candidates using training data only (EWA/EWC, t-stat -5.2, half-life 33 days).
5. **Single-loss BNN fit mixed output scales.** The z-drift labels have a standard deviation of about 0.2 against about 1.5 for returns, so the posterior std was larger than the label noise. Standardizing outputs fixed that.
6. **Real-data backtest: learned drift is worse than no drift.** It costs +0.095 (seed 0) and +0.053 (seed 1) more on the risk-adjusted objective. Two seeds of the same no-drift problem differ by 0.039, so solver noise is comparable. The policy does use the signal (it sells the rich leg faster), but the signal does not pay out of sample.

7. **Out-of-sample diagnosis (`scripts/13-16`).** The mean-reversion signal did not vanish; the spread level moved. With the training-sample mean and hedge ratio, test-period z averaged -1.5 (and -3.9 in 2026), outside the range the nets trained on, so the neural drift extrapolated badly (out-of-sample R2 -0.17). Switching to a rolling local mean (window 250, chosen on training data only) fixed the extrapolation but the signal is still weak out of sample (test t about -1.9; relative-return R2 -0.016 for the parametric Bayesian drift and -0.010 for the neural one).
8. **Robust drift protects but does not add.** A drift soft-thresholded toward zero by k posterior sds (a first-order stand-in for a KL ambiguity ball around the drift posterior; not the exact algorithm of the DR-Bayesian-control papers) is statistically tied with no-drift (+0.000, CI [-0.012, +0.011] for k=2) and 0.045-0.047 better than the plain posterior-mean drift, whose harm is +0.047 [+0.036, +0.059]. A validity gate (trailing calibration slope of predictions >= 0.5) cuts the plug-in harm to +0.015 and leaves the robust policies tied with no-drift. Nothing beats no-drift.
9. **Conformal check (`scripts/15`).** For 90% intervals on 5-day relative returns, the fixed Gaussian model over-covers (97%, intervals about 28% too wide); rolling and adaptive conformal hit 89.6% with narrower intervals. This calibrates the observable return, which is dominated by noise, not the unobservable drift uncertainty.

10. **Kalman-filter signal, then a solver fix (`scripts/17-23`).** A Kalman-filtered hedge ratio gives the best signal: out-of-sample relative-return R2 +0.011 (test t about -3.3, 3 of 4 years positive). The PDE-solved policies for it were still worse than no-drift (+0.08 to +0.10), and an in-model check showed why: the policies were worse than the no-drift policy even inside their own model (seed 0 +0.10, seed 1 -0.02), so solver error (about 0.1) exceeded the benefit (a few hundredths). Refining each policy by gradient descent through simulated paths, starting from the no-drift policy (a departure from the GPI-PINN paper), made seeds agree (2.3367 vs 2.3361) and cut the solver noise floor from 0.039 to about 0.002.
11. **Result with the noise floor removed.** In the learned model, the drift-aware policy beats a no-drift policy refined the same way by only 0.011 +/- 0.003, but costs +0.040 in a zero-drift world, an asymmetry of about 4 to 1. On real prices, drift-aware policies are slightly worse than the refined no-drift control: posterior-mean +0.012 [+0.005, +0.019], robust +0.007 [+0.003, +0.011], gated +0.006 and +0.003. Precise, small, and consistent with the earlier runs: the signal is real but too weak to pay for trading on it after impact costs.

## Caveats

- Impact parameters (eta=2, alpha=0.6, gamma=0.1) and risk aversion are assumed, not calibrated.
- Overlapping 5-day windows make confidence intervals approximate.
- One asset pair, one test period.
- Before refinement the solver noise floor was 0.039 per run between seeds, so effects below about 0.04 were not resolvable (items 1-9 were run in that regime). After refinement it is about 0.002 (items 10-11).
- The std rescaling cannot be applied to real data.
- Prior work already covers Bayesian drift learning inside Almgren-Chriss for linear-quadratic models (Bismuth, Gueant and Pu). The contribution here is a nonlinear, learned-from-data version with an honest evaluation, not a new model class.
