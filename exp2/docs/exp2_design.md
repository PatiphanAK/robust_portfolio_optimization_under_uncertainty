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
| M3 | Poss-B-cap | Exp 1 Poss-B + w_i <= 0.30 (still an LP) |
| M4 | Nominal-cap | M0 + w_i <= 0.30 (isolates cap effect from possibility effect) |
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
1. Cap value 0.40 vs 0.30 (N = 12 -> 0.40 still allows concentration; 0.30 tighter). **Decided 2026-12-18: 0.30.**
2. H2 form: vs differently-penalised baselines (current) OR rule-based eps vs CV-tuned eps for the same norm. **Decided 2026-12-18: draft default kept (vs differently-penalised baselines).**
3. Primary universe: French 12 (current, best GICS match) vs 30 industries. **Decided 2026-12-18: draft default kept (French 12).**
4. Include M7 or drop to reduce model count. **Decided 2026-12-18: draft default kept (keep M7).**

## Pre-freeze status (2026-12-18, branch `exp2`, tag `exp2-freeze-candidate`; NOT frozen)
Implementation: `exp2/src/` (imports the unchanged Exp 1 modules in `exp1/src/`), config `exp2/src/e2_config.py`,
entry point `exp2/exp2.ipynb` (paired `exp2/exp2.py`). Details: `exp2/REPO_MAP.md`, `exp2/STATUS.md`.
All open decisions are settled (2026-12-18): cap 0.30; decisions 2-4 at their draft defaults (H2 vs differently penalised baselines, French 12, keep M7). Design frozen at tag `exp2-frozen`.

**Conventions taken from the Exp 1 code** (used unchanged in Exp 2)
- Objective λ·F1 + (1−λ)·F2 + 1e-6‖w‖², F1 = expected loss, F2 = CVaR₀.₀₅ of loss (λ = 0 means pure CVaR). Primary λ = 0.5.
- Turnover Σ|w_t − w̃_{t−1}| against the drifted previous weights (first week vs 1/N); cost one-way on the full sum, net = gross − bp·turnover.
- Poss-B cuts: Mahalanobis distance from z = 0 with inv(cov(Z)), cut k = ceil((1−γ_k)N) most central scenarios, p(C_k) ≥ 1−γ_k, LP dual.
- Sharpe test: Ledoit-Wolf delta method, Bartlett HAC, Newey-West lag floor(4(T/100)^{2/9}), no prewhitening, two-sided p
  (Exp 2 uses one-sided p = p₂/2 for the ">" hypotheses H1/H3); Holm.
- HV: one OOS point per λ (gross), min-max normalised jointly over the main fronts, ref (1.1, 1.1); stationary bootstrap B = 500, block 8.
- ε₀ and κ are updated on refit weeks only; seed 20261112 (as Exp 1).

**Implementation choices not fixed by this design** (to confirm before freezing)
- Tuning grids for M5 (g) and M6 (τ): 7 values, logspace(1e-3, 1) (decided 2026-12-18; widened from the draft 1e-4..1e-1). Before 52 weeks of history: middle value. Re-pick at
  decisions 52, 104, …; ties go to the smaller penalty. Each grid value is its own weekly path (M6 penalises turnover against
  that path's drifted weights), and switching paths costs real turnover. In the Yahoo replication, g = 0.1 (the grid's upper edge)
  was chosen in 52% of weeks with the old grid, which is why it was widened.
  With 1e-3..1 the L2 tuner still picks an edge (g = 1 in 43% of weeks, g = 0.001 in 26%);
  **kept as final for the freeze (decided 2026-12-18)**; edge choices are reported, not re-tuned.
- H2 comparator = the better of M5/M6 by OOS net Sharpe (tie: M6), as drafted. This uses OOS data, unlike the "ex-ante rule" wording.
  **Kept as drafted (decided 2026-12-18).**
- Regime dates: 1937-03-01..1938-06-30, 1973-01-01..1974-12-31, 1987-08-01..1987-12-31, 2000-03-01..2002-10-31.
- M7: residual covariance shrunk to μI (Ledoit-Wolf 2004); residuals are linearly rescaled to that covariance, with the mean kept.
- French weeks: Σ log(1 + r_day) per W-FRI week; a week without trading is dropped (1933-03-10); the partial week after 2003-12-31 is dropped.
  The sample has 4,043 weeks (1926-07-02..2003-12-26) and 3,783 OOS decisions (first OOS week 1931-06-26).
- All Exp 2 solves are cold (warm_start = False), so results do not depend on solve order. Resume is exact, and λ = 0.5 results
  are identical with or without `RUN_FRONT`.

**Checks**
- Exp 1 byte-identical: no line under `exp1/` changed, Exp 1 config fingerprint still 813f008d8d, and `run_exp1.py --synthetic`
  from an empty cache gives byte-identical tables and figures before and after: PASS.
- Tests: `pytest exp2/tests`: 20 passed, 1 skipped (optional sklearn cross-check). This includes Exp 1 `tests.py`,
  `verification/run_all.py` and `test_data.py`.
- Synthetic smoke test with SIGKILL during forecasts and during decisions, then resume: all tables byte-identical to an uninterrupted run (PASS).
- French loader (download + parse only, no model run): 12 and 30 industries, 0 NaN.
- Yahoo replication (non-confirmatory, already-used sample): Nominal, Wass ×0.2/0.5/1/2, Poss-A, Poss-B and 1/N reproduce the
  Exp 1 code run on the same data to 4 decimals.

**Power** (Exp 1 HAC test, T = 3,800, 500 reps, normal returns, comparator Sharpe 0.55; one-sided, rejection at α/3 = Holm worst case / at α = Holm best case)

| ΔSharpe | ρ = 0.80 | ρ = 0.90 | ρ = 0.95 |
|---|---|---|---|
| 0.15 | 0.48 / 0.66 | 0.76 / 0.89 | 0.97 / 0.99 |
| 0.10 | 0.22 / 0.39 | 0.38 / 0.58 | 0.72 / 0.87 |

With t₅ returns at ρ = 0.9 the values are about the same (0.74 / 0.40 at α/3), and the size at ΔSharpe = 0 is 0.012 at α/3 and 0.052 at α.
Observed corr(net M0, net M1) on the Exp 1 sample is 0.958. At ρ ≈ 0.95, power is ≥ 0.6 for both effect sizes. Power is below 0.6
if ΔSharpe = 0.10 and ρ ≤ 0.9, or if ρ = 0.8. The co-primary rule in "Power check" is left to the user. **Decided 2026-12-18: turnover stays secondary (default); primary family unchanged. Confirmatory run uses `RUN_FRONT=True`.**

**Runtime estimate (French 12, 1 thread):** about 17–22 min with `RUN_FRONT=False`, or 47–60 min with `RUN_FRONT=True`.
French 30 takes about 2–3 times as long. Checkpoints every 200 decisions (see `exp2/runs/runtime_estimate.md`).

**Confirmatory command** (only after the open decisions are settled and the freeze commit exists; run from `exp2/`):
`source runs/thread_env.sh && source ../.venv/bin/activate && nohup papermill exp2.ipynb runs/french12_confirmatory.ipynb -p SOURCE french12 -p RUN_FRONT True -p CAP 0.30 -p OUT_DIR runs/french12_confirmatory --log-output > runs/french12_confirmatory.log 2>&1 &`
