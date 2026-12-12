# sde-risk-pipeline

Learn asset dynamics as an SDE with uncertainty, solve for the optimal control on the learned dynamics, and report risk with model-uncertainty bands.

## Pipeline

1. `sdepipe.estimation`: Bayesian NN drift/diffusion estimator (Bae et al.), B-spline baseline and convergence checks (Zhao et al.)
2. `sdepipe.control`: GPI-PINN actor-critic for the HJB equation (Dupret and Hainaut)
3. `sdepipe.risk`: VaR/CVaR with posterior propagation across BNN draws

References:
- Bae, Ha, Jeong. Inferring the Langevin Equation with Uncertainty via Bayesian Neural Networks. arXiv:2402.01338
- Zhao, Liu, Hoffmann. Drift Estimation for Diffusion Processes Using Neural Networks Based on Discretely Observed Independent Paths. arXiv:2511.11161
- Dupret, Hainaut. Deep learning for high-dimensional continuous-time stochastic optimal control without explicit solution. Operations Research, doi:10.1287/opre.2024.1102

## Setup

    conda env create -f environment.yml
    conda activate sde-risk
    pytest

## Reproduce the headline numbers

Given `data/prices.csv` and `data/pair.txt` (the price pair chosen by `scripts/08_fetch_prices.py`), `make reproduce` rebuilds everything in a clean `repro_run/` folder and checks every number in `CLAIMS.csv` against the result files: drift fit, Kalman signal, neural LQ benchmark, no-drift policies (two seeds), path-wise refinement, the control policy, the real-price backtest and the impact sweep. On a 20-core CPU it takes about 16 minutes and all 29 claims verify, including the 0.0376 seed noise floor, because CPU training is seeded and deterministic. `make reproduce-fast` skips retraining and re-scores the saved policies in about 1.5 minutes. Result files carry a manifest with git SHA, dirty flag, data checksums and seeds.

## Roadmap

- [x] Synthetic processes, BNN estimator, B-spline baseline
- [x] Calibrate BNN coverage (`scripts/02_calibrate.py`): kappa ~ sigma^2/dt = 100 gives ~0.85 coverage vs 0.2 at kappa=1e-3, but MSE doubles (0.10 -> 0.21). Next: post-hoc std rescaling on validation set, more paths, d=1 sanity check
- [x] Std rescaling (`scripts/04_rescale.py`, synthetic only: needs true drift on val set): test cov95 0.946 (d=2, N=1000), 0.967 (d=1), 0.953 (d=2, N=3000); MSE 0.22 / 0.028 / 0.158
- [x] GPI-PINN training loop, validated on 2D LQ control vs Riccati solution (`scripts/03_gpi_pinn_lq.py`): held-out rel L2 value 0.0030, control 0.0065 after 20 outer iterations (~5 min CPU). Merton / nonlinear-impact Almgren-Chriss still open
- [x] End-to-end on 2D OU control (`scripts/05_end_to_end.py`, `results/end_to_end.log`): 5 BNN posterior draws -> GPI-PINN each -> simulated under true dynamics. Mean cost 0.711 +- 0.004 vs exact optimal 0.698 vs zero control 0.758; CVaR95 2.316 +- 0.012 vs 2.282 vs 2.505. Control error vs exact 28-46%. Solver-only control (`scripts/06_solver_control.py`, true drift, same 12/4-iter budget): control error 0.9-1.8%, cost 0.6977 / CVaR95 2.2823 = optimal, so the 28-46% error and the 0.013 cost gap come from the drift estimate, not the solver
- [x] Posterior-aware decisions (`scripts/07_decision.py`, `results/decision.log`), null result on 2D OU: plug-in policy (GPI-PINN on mean of 10 draws) true cost 0.7005 / CVaR95 2.288 vs exact 0.6976 / 2.282; Bayes-average and worst-3-draw policies are worse on true dynamics (0.707-0.718) and gain <0.3% on held-out draws. Averaging draws in the drift beats any single draw (0.708-0.718)
- [x] Real prices, EWA/EWC pair (chosen by train-only Dickey-Fuller t-stat from 10 fixed candidates; train <=2022, test 2023-2026, 985 overlapping 5-day liquidation windows). Scripts 08-12, logs in results/. 5-D state (r1, r2, z, q1, q2), nonlinear impact alpha=0.6, V = -q.r + W(t,z,q) built into the nets. Solver check vs Riccati (alpha=1, no drift): control error 13% at 12 iters, 6.7% at 25.
  Backtest (risk-adjusted objective = realized cost + risk penalty): both Almgren-Chriss policies beat TWAP by 0.1-0.2 (2.33-2.42 vs 2.53). Plug-in learned drift is WORSE than no-drift: +0.095 (seed 0), +0.053 (seed 1), while two seeds of the same no-drift problem differ by 0.039, so solver noise is the same order as the effect. Policies do use the signal (sell the rich leg faster) but it does not pay out of sample.
- [x] Out-of-sample signal diagnosis, rolling-z parametric Bayesian drift, robust (soft-thresholded) drift, conformal intervals and validity gate (`scripts/13-16`, `results/backtest_v2.log`): robust and gated policies tie with no-drift; plug-in drift is +0.047 worse; nothing beats no-drift. See SUMMARY.md items 7-9
- [x] Kalman signal, in-model check, policy refinement, refined backtest (`scripts/17-23`, `results/backtest_refined.log`): drift-aware policies are +0.003 to +0.012 worse than the refined no-drift control, with solver noise about 0.002. See SUMMARY.md items 10-11
- [ ] Almgren-Chriss with nonlinear impact (Dupret-Hainaut sec. 6)
- [ ] Real data (yfinance), baselines: plug-in Merton, mean-variance, equal weight
- [ ] Posterior-propagated CVaR, out-of-sample backtest
- [ ] Head-to-head vs PPO agent from rl-market-maker

## License

MIT, see LICENSE.
