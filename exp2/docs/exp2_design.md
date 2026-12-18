# Experiment 2 design (DRAFT 2026-12-18, not frozen)

Status: draft for review. Freeze config in git BEFORE any OOS run, as in Exp 1.

## Goal / claim under test
Robustness acts as regularisation (stability, cost savings), not tail protection. Test whether ambiguity-aware optimisation improves NET-of-cost risk-adjusted performance vs nominal mean-CVaR, and whether DRO beats conventionally tuned regularisation, on identical GARCH-t forecasts.

## Why new data
Exp 1 results (2004-2026 sector ETFs) motivated these hypotheses -> testing them on the same sample would be circular. Confirmatory test runs on a period/universe never used in Exp 1. Exp 1 universe is re-run only as a labelled replication.

## Data
- Primary (confirmatory): Kenneth French 12 Industry Portfolios, value-weighted, daily -> weekly (W-FRI) compounded, log returns, 1926-07 .. 2003-12. Disjoint from Exp 1 OOS period. No survivorship bias (portfolios, not stocks). Chosen over the 10-industry set because it separates Finance (Money) and Chemicals, giving the closest match to the 9 GICS sector ETFs of Exp 1 (SIC-based, so approximate):
  XLB ~ Chems (+ part of Manuf) | XLE ~ Enrgy | XLF ~ Money | XLI ~ Manuf | XLK ~ BusEq | XLP ~ NoDur | XLU ~ Utils | XLV ~ Hlth | XLY ~ Durbl + Shops | extra: Telcm (~ old GICS Telecom), Other (mixed: construction, transport, hotels, mining).
  Note: Other is a residual bucket; keep it (dropping it breaks market coverage) but report it.
- Secondary (confirmatory, higher dim): French 30 Industry Portfolios, same period. Estimation error larger -> regularisation hypothesis should show more strongly.
- Replication (non-confirmatory): Exp 1 sector ETFs 2004-2026, same code.
- Caveat: French portfolios are not tradeable; 10 bp is an approximation for costs.

## Forecasts and rolling scheme (unchanged from Exp 1)
AR(1)-GARCH(1,1)-t per asset, 260-week window, refit every 4 weeks, weekly decisions, FHS scenarios xi_s = mu + sigma*z_s, N = 259. alpha = 0.05, ridge 1e-6, long-only, fully invested.
OOS starts after first 260 weeks (~1931-07); ~3,800 OOS weeks.
Regimes fixed in advance: 1937-38 recession, 1973-74 bear, 1987 crash, 2000-02 dot-com.

## Models
| ID | Model | Notes |
|---|---|---|
| M0 | Nominal mean-CVaR | as Exp 1 |
| M1 | Wass x0.2 | eps0 rule as Exp 1 (95% quantile exact W1 vs stationary bootstrap, block 4) |
| M2 | Wass x1 | same rule |
| M3 | Poss-B-cap | Exp 1 Poss-B + w_i <= 0.40 (still an LP) |
| M4 | Nominal-cap | M0 + w_i <= 0.40 (isolates cap effect from possibility effect) |
| M5 | Nominal + L2 | + g||w||_2^2, g tuned |
| M6 | Nominal + turnover | + t||w - w_prev||_1, t tuned |
| M7 | Nominal + LW | Ledoit-Wolf shrunk covariance in scenario generation (rescale residuals) |
| B | 1/N | benchmark, always reported |
Appendix only: Poss-B uncapped, Poss-A (collapse already documented), Wass x0.5 / x2.

Tuning rule for M5/M6 (fixed in advance): grid of 7 log-spaced values; every 52 weeks pick the value maximising net-10bp Sharpe on the last 52 weeks of the training window (pseudo-OOS inside window). No use of OOS data.
Note: a baseline with the SAME norm ||sigma*w|| as Wasserstein gives identical portfolios, so baselines deliberately use different penalties.

## Hypotheses (primary, lambda = 0.5, net 10 bp Sharpe, 12-industry universe)
- H1: Sharpe_net(M1) > Sharpe_net(M0)   (DRO beats nominal)
- H2: Sharpe_net(M1) != max(Sharpe_net(M5), Sharpe_net(M6))  [best tuned regulariser chosen by ex-ante rule = M6 if tie-break needed]; two-sided (does DRO beat or lose to simple regularisation)
- H3: Sharpe_net(M3) > Sharpe_net(M0)   (capped possibility beats nominal)
Test: Ledoit-Wolf HAC Sharpe-difference test, Holm across H1-H3, family alpha 0.05.
Same 3 tests repeated on 30-industry universe as a second, separately Holm-corrected family.

## Secondary (descriptive + bootstrap CI, no claims of significance)
Turnover, mean max weight, HHI, weeks with max weight > 0.9, MDD, CVaR, gross Sharpe, OOS front + HV (min-max normalised jointly, ref (1.1, 1.1), block-bootstrap CI vs M0), per-regime metrics, cost sensitivity 25 / 50 bp.
Expected (from Exp 1, stated in advance): Wasserstein lower turnover and HHI, not lower CVaR/MDD.

## Power check (before freezing)
Simulate Sharpe-difference test power at ~3,800 weeks using Exp 1 effect size (net Sharpe diff ~0.15 ann.) and observed return correlation between M0 and M1. If power < 0.6, make turnover reduction (M1 vs M0) a co-primary hypothesis instead of adding more models.

## Bias controls
Config + code frozen in git before OOS; data period disjoint from Exp 1; tuning rules and cap value fixed here; all models reported including losers; 0 retro-fitting of Exp 1.

## Open decisions
1. Cap value 0.40 vs 0.30 (N = 12 -> 0.40 still allows concentration; 0.30 tighter).
2. H2 form: vs differently-penalised baselines (current) OR rule-based eps vs CV-tuned eps for the same norm.
3. Primary universe: French 12 (current, best GICS match) vs 30 industries.
4. Include M7 or drop to reduce model count.
