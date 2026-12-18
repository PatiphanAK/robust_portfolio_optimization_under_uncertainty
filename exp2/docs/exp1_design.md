# Experiment 1 design (decided 2026-11-12)

Goal: Nominal vs Wasserstein vs Possibility (A elliptical, B scenario) on the SAME AR(1)-GARCH(1,1)-t forecasts.

- Assets: 9 Select Sector SPDR ETFs (one per GICS sector): XLB XLE XLF XLI XLK XLP XLU XLV XLY. XLRE/XLC excluded (short history). Replaces AAPL/MSFT/JPM/XOM to avoid survivorship/hindsight + tech bias.
- Data: Yahoo adjusted close, weekly (W-FRI), log returns, 1999-01 to 2026-10.
- Rolling: 260-week window, refit GARCH every 4 weeks, decide weekly, OOS continuous ~2004-2026; regimes fixed in advance (GFC, Euro debt 2011, COVID 2020, Bear 2022).
- Scenarios: FHS, xi_s = mu + sigma * z_s (joint residual vectors), N = 259.
- Wasserstein: W1 ball in residual space, l2 ground metric -> F1 = E + eps||sigma*w||, F2 = CVaR + (eps/alpha)||sigma*w||; eps0 = 95% quantile of exact W1 (assignment) vs stationary bootstrap (block 4); scales 0.2, 1 (appendix 0.5, 2).
- Poss-A: standardized multivariate t, kappa_E = E[R], kappa_C = CVaR_alpha(R) -> both objectives -mu'w + kappa||S^1/2 D w||, so the front collapses (expected finding).
- Poss-B: nested empirical alpha-cuts by Mahalanobis rank, p(C_k) >= 1-gamma_k, gamma 0.05..0.95; LP dual for worst E and worst CVaR -> single LP.
- Objectives: weighted sum lambda 0..1 (11 points), alpha = 0.05, ridge 1e-6; Sharpe/MDD at lambda = 0.5.
- Evaluation: OOS front (1 point per lambda), HV min-max normalised jointly with ref (1.1, 1.1), block-bootstrap CI for HV diff vs Nominal, Ledoit-Wolf HAC Sharpe test + Holm, 10 bp costs, 1/N always.
- Caveat: HV rewards long fronts; read together with per-lambda metrics.
- Bias controls go on one slide after "การทดลอง 5 ระยะ"; config frozen in git before the OOS run.

## Real-data results (run 2026-11-11, commit 680df3f, config 813f008d8d, frozen since c6f84c1)
Plot-only change b6cbfec; post-hoc diagnostics 1756bc2. All main tables byte-identical across these commits.
OOS 1,191 weeks, 2004-01-09 .. 2026-10-30, 0 solver failures. lambda = 0.5, gross unless noted.

| Model | Sharpe | Sharpe net 10bp | MDD % | CVaR % | Turnover | OOS HV |
|---|---|---|---|---|---|---|
| Nominal | 0.718 | 0.539 | 38.89 | 4.64 | 0.478 | 0.476 |
| Wass x0.2 | 0.757 | 0.681 | 41.58 | 4.66 | 0.205 | 0.517 |
| Wass x1 | 0.747 | 0.706 | 43.89 | 4.89 | 0.117 | 0.333 |
| Poss-A | 0.743 | 0.611 | 38.56 | 4.56 | 0.348 | 0.189 |
| Poss-B | 0.752 | 0.613 | 36.67 | 4.96 | 0.405 | 0.547 |
| 1/N | 0.694 | 0.690 | 52.49 | 5.62 | 0.012 | - |

Findings:
1. Nothing significant: all Holm p = 1.00 (vs 1/N and vs Nominal); every dHV CI contains 0.
2. Wasserstein does NOT lower realised tail risk: CVaR and MDD rise with eps (toward 1/N, Pflug et al.) -> acts as regularisation.
3. Clearest effect = turnover 0.48 -> 0.21/0.12, net Sharpe 0.54 -> 0.68/0.71. Net returns not tested (not pre-registered).
4. Front spread (L1 lambda=0 vs 1): Nominal 1.73, Wass 0.97/0.42/0.20/0.10, Poss-A 0.07 (collapse confirmed), Poss-B 1.03.
5. No model best in every regime; 1/N beat Nominal and both Poss in 2022.

## Post-hoc (not pre-registered), commit 1756bc2
| Model | distinct portfolios /11 | L1 lambda 0 vs 0.9 | mean max weight @0.5 | weeks max weight > 0.9 |
|---|---|---|---|---|
| Nominal | 6.58 | 0.997 | 0.597 | 9.3% |
| Wass x0.2 | 10.99 | 0.272 | 0.313 | 0% |
| Wass x1 | 10.29 | 0.059 | 0.239 | 0% |
| Poss-A | 10.56 | 0.060 | 0.566 | 5.9% |
| Poss-B | 6.08 | 0.856 | 0.641 | 15.3% |

- Poss-A collapse = tiny movement, not few portfolios.
- Poss-B trade-off is real beyond the lambda=1 endpoint, but comes from ~6 LP vertex portfolios and is the most concentrated model (e.g. ~100% XLV on 2020-03-20).
- Wasserstein norm penalty keeps portfolios diversified at every radius.
- For Exp 2: pre-register a concentration control for Poss-B (e.g. max-weight constraint) before running; do not retro-fit Exp 1.
