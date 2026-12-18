# REPO_MAP — where Exp 1 lives and which conventions it actually uses

Exp 1 reference implementation: `exp1/src/` (config frozen at `c6f84c1`, OOS run `680df3f`,
post-hoc `1756bc2`). Exp 2 is built on top of it in `exp2/src/` and **imports** these modules
unchanged; no file under `exp1/` is edited.

## Components
| What | File | Key objects |
|---|---|---|
| Frozen settings | `exp1/src/config.py` | `Config` (frozen dataclass), `CFG`, `fingerprint()` = sha256(json(cfg))[:10] |
| Data (Yahoo, cache, validation) | `exp1/src/data.py` | `ensure_prices`, `weekly_log_returns` (last observed close per W-FRI week, no fill), `synthetic_returns` |
| Forecasts | `exp1/src/forecast.py` | `run_forecasts(R, cfg, cache)` → one dict per decision: `i, date, mu, sigma, Z (N×d), nu, refit` |
| Ambiguity ingredients | `exp1/src/ambiguity.py` | `eps_base` (W1 bootstrap radius), `kappas_elliptical` (Poss-A), `possibility_cuts` (Poss-B) |
| Optimisation models | `exp1/src/optimize.py` | `NominalWass`, `PossA`, `PossB` (CVXPY, DPP, Clarabel), `clean`, `objectives_fixed_w` |
| Backtest | `exp1/src/backtest.py` | `run_backtest` (weights `W[m]` shape T×11×d), `realized_returns` (gross/net/turnover) |
| Metrics / tests | `exp1/src/metrics.py` | `summary`, `sharpe`, `max_drawdown`, `cvar_loss`, `oos_front`, `normalised_hv`, `hv_diff_ci`, `sharpe_diff_test`, `holm` |
| Entry point | `exp1/src/run_exp1.py` | `--download` / (cached) / `--synthetic` |
| Post-hoc | `exp1/src/posthoc_front_diagnostics.py` | reads cached weights only |
| Checks | `exp1/src/tests.py`, `exp1/src/test_data.py` (unittest), `exp1/src/verification/run_all.py` | scripts: exit 0 = ALL PASS |

## How a run starts and where outputs go
`cd exp1/src && python run_exp1.py [--download|--synthetic]`. Data cache: `exp1/data/prices_daily.csv`
(+ `.meta.json`). Forecast/weight caches: `exp1/cache/<real|synthetic>/forecasts.npz`,
`weights_<fingerprint>.npz` (re-used if present, so delete them to force a re-run).
Tables/figures: `exp1/results/<real|synthetic>/` (`table_summary_all.csv`, `table_perf_main.tex`,
`table_front_main.tex`, `table_regimes*.{csv,tex}`, `front_spread.csv`, `run_meta.json`, PNGs).
None of `data/`, `cache/`, `results/` is committed. The documented Exp 1 numbers are in
`exp2/docs/exp1_design.md`.

## Conventions found in the code (answers to the notebook's `VERIFY` notes)
- **λ direction**: `λ·F1 + (1−λ)·F2 + 1e-6‖w‖²`, with F1 = worst-case **expected loss** and F2 = worst-case
  **CVaR₀.₀₅ of loss**. λ = 0 means pure CVaR, λ = 1 means pure expected loss. This is the **opposite** of the
  reference notebook (`(1−λ)F1 + λF2`). At λ = 0.5 the two are the same.
- **Losses/scenarios**: FHS `ξ_s = μ + σ⊙z_s` (simple scale: log-return forecast used as scenario),
  `L_s = −ξ_sᵀw`, N = 259 (AR lag drops 1 row of the 260-week window).
- **Turnover**: `Σ_j |w_t,j − w̃_{t−1,j}|`, where `w̃` is the previous weights **drifted** by the realised
  simple returns of the week just ended and renormalised. The first decision is measured against 1/N
  (the notebook sets it to 0). Cost is **one-way on the full sum**: `net = gross − (bp/1e4)·turnover`.
  Reported turnover is the mean over all OOS weeks, including the first one.
- **Timing**: weights chosen at the end of week i earn the simple returns `expm1(r_{i+1})`.
  1/N is rebalanced weekly under the same cost model.
- **Wasserstein**: `F1 = Ê[L] + ε‖σ⊙w‖₂`, `F2 = CVaR̂ + (ε/α)‖σ⊙w‖₂`; ε = scale·ε₀, ε₀ = 95% quantile of exact W1
  (assignment) between Z and B = 100 stationary-bootstrap resamples (mean block 4). ε₀ and the Poss-A κ are updated
  only on GARCH refit weeks (every 4th decision), drawn from one `default_rng(seed=20261112)` stream.
- **Poss-B cuts**: Mahalanobis distance of each residual row from **z = 0** (the forecast, *not* the sample mean),
  using `inv(cov(Z) + 1e-10 I)`; stable argsort; cut k = the `ceil((1−γ_k)N)` most central scenarios,
  γ = 0.05..0.95, constraint `p(C_k) ≥ 1−γ_k`. Dual LP: F1 = min t − bᵀy s.t. t − Aᵀy ≥ L; F2 = min η + (t − bᵀy)/α
  s.t. t − Aᵀy ≥ L − η, t − Aᵀy ≥ 0, y ≥ 0. (The notebook centres at the sample mean and uses pinv; it also
  orders the scenarios instead of using an indicator matrix.)
- **Sharpe test** (`metrics.sharpe_diff_test`): Ledoit-Wolf (2008) delta method on (r, r²) moments, HAC with a
  **Bartlett** kernel, Newey-West lag `floor(4(T/100)^(2/9))`, **no prewhitening**, normal reference,
  **two-sided** p; returns the per-period (not annualised) difference. Degenerate variance → p = 1.
  Holm (`metrics.holm`) within each family. Exp 1 tested **gross** returns at λ = 0.5 (vs 1/N and vs Nominal).
- **Sharpe** = mean/std(ddof=1)·√52. **CVaR** = Rockafellar-Uryasev on the sample with the `inverted_cdf` quantile.
  **MDD** from the wealth path starting at 1.
- **HV**: one OOS point per λ = (realised mean loss, realised CVaR) of gross returns; non-dominated filter; min-max
  normalised **jointly over all main-model fronts** (the 1/N point is not included), reference (1.1, 1.1).
  CI of HV(model) − HV(Nominal): stationary block bootstrap of weeks (same indices for all models, B = 500,
  mean block 8, `default_rng(seed+1)`), fronts re-normalised in every replicate, 95% percentile interval.
- **Failures**: a failed solve reuses the previous week's weights (1/N at the start); `optimal_inaccurate` is
  accepted and counted. Weights are clipped at 0 and renormalised (`clean`).
- **Regimes**: inclusive date masks on the evaluation dates; skipped if fewer than 8 weeks.
