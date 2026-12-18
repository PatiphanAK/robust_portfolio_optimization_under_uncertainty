# Exp 2 STATUS (2026-12-18, unattended run)

Branch `exp2` (from `wip-before-exp2` = your uncommitted changes, committed as-is). Tag `exp2-freeze-candidate`. `master` untouched.

## 1. Tasks
- T0 ✅ `exp2/REPO_MAP.md`: where each component lives and which conventions the code uses
- T1 ✅ env OK (`.venv` via uv, `exp2/env.txt`; papermill, jupytext, pytest, ipykernel added, existing package versions unchanged). Backup pushed over SSH at the end: see §5
- T2 ✅ `exp2/src/e2_*.py`: French loader, Config2, M0–M7 + appendix, tuning rule, H1–H3, secondary metrics, regimes, HV, checkpoint/resume
- T3 ✅ `pytest exp2/tests`: 20 passed, 1 skipped (optional sklearn cross-check). Includes the 3 Exp 1 check scripts
- T4 ✅ `exp2/exp2.ipynb` ⇄ `exp2/exp2.py` (py:percent), `parameters` cell, Primary / Secondary / Post-hoc sections. Ran under papermill
- T5 ✅ Exp 1 check PASS; French loader OK; power done; synthetic kill+resume PASS; Yahoo replication done (`exp2/runs/replication_yahoo/`); runtime estimated
- T6 ✅ "Pre-freeze status" section added to `exp2/docs/exp2_design.md` (open decisions untouched), tagged; command in §6

## 2. Exp 1 byte-identical check: **PASS**
No line under `exp1/` changed (`git diff 489fe70..HEAD -- exp1/` is empty). The Exp 1 config fingerprint is still `813f008d8d`.
`run_exp1.py --synthetic` from an empty cache, before vs after: all tables and figures are byte-identical (`exp2/runs/exp1_check/result.txt`).
Caveat: no Exp 1 outputs or price data are committed, so the *real* tables could not be byte-compared (§5).

## 3. Conventions in the Exp 1 code
- **λ**: `λ·E[loss] + (1−λ)·CVaR₀.₀₅ + 1e-6‖w‖²`, so λ = 0 is pure CVaR. The draft notebook had it the other way round; at λ = 0.5 the two agree.
- **Turnover**: Σ|w_t − w̃_{t−1}| vs the *drifted* previous weights, first week vs 1/N. Cost is one-way on the full sum: net = gross − 10bp·turnover.
- **Poss-B cuts**: Mahalanobis distance from **z = 0** (not the sample mean) with inv(cov Z); cut k = the ⌈(1−γ_k)N⌉ most central scenarios; p(C_k) ≥ 1−γ_k; LP dual.
- **Sharpe test**: Ledoit-Wolf delta method, Bartlett HAC with Newey-West lag ⌊4(T/100)^{2/9}⌋, no prewhitening, **two-sided** p; Holm. Exp 1 tested *gross* returns.
- **HV**: one OOS point per λ, min-max normalised jointly over the main fronts, reference (1.1, 1.1); stationary bootstrap (B = 500, block 8).

## 4. Decisions I made alone
1. **New code only in `exp2/src`**: it imports the Exp 1 modules and subclasses the Exp 1 models, so Hard Rule 2 holds by construction.
2. **Seed 20261112 and ε bootstrap B = 100**, as in Exp 1 (the notebook used 20261218 and 200). Reason: "ε₀ rule as Exp 1", and with these the replication reproduces Exp 1.
3. **Tuning grid** for g and τ: originally logspace(1e-4, 1e-1, 7) from the draft notebook. **Update 2026-12-18 (your decision): logspace(1e-3, 1, 7) for both.** **Kept as final for the freeze (your decision, 2026-12-18)**, despite the L2 edge picks.
   - The middle value is used for the first 52 weeks, and ties go to the smaller penalty.
   - Each grid value runs as its own weekly path, and switching paths costs real turnover.
4. **H1 and H3 one-sided, H2 two-sided**, following the design's ">" and "≠". The one-sided p is p₂/2 from the repo's two-sided test.
5. **H2 comparator implemented as drafted**: the better of M5/M6 by OOS net Sharpe, tie → M6.
6. **Regime dates** taken from the draft notebook (the design names the regimes but gives no dates).
7. **M7 (Ledoit-Wolf)**: residuals rescaled to the LW covariance, shrunk to μI, with the mean kept. I implemented this myself; sklearn is not installed.
8. **French weeks**: daily returns compounded by Σlog(1+r) per W-FRI week. The no-trading week 1933-03-10 is dropped, as is the partial week after 2003-12-31. Missing data raises an error (there is none).
9. **Cold solves** (`warm_start=False`, set on the Exp 2 instances only). CVXPY's default warm start made Poss-A depend on solve order at the 1e-7 level. Cold solves make resume exact, and make λ = 0.5 results identical with or without `RUN_FRONT`.
10. **Extra secondary output**: bootstrap CIs vs Nominal for ΔSharpe net, ΔTurnover and ΔCVaR, all descriptive.
11. **Thread limit**: one thread per process, at most two processes at a time.

## 5. Failures and anything suspicious
- **Push**: HTTPS push fails because the GitHub token in the keyring is invalid (`gh auth login` fixes it). `wip-before-exp2`, `exp2` and the tag were pushed over SSH (`git@github.com:…`) at the end of the run; the `origin` remote config was not changed. Later commits need `git push` with working credentials.
- **The real Exp 1 re-run does not exactly reproduce the documented table.** It used today's fresh Yahoo download, because `exp1/data` is not in the repo.
  - Net Sharpe: Nominal 0.562 vs 0.539, Wass ×0.2 0.686 vs 0.681, Poss-B 0.640 vs 0.613. 1/N is identical.
  - The code is identical, so a data revision is the likely cause. The qualitative findings are unchanged.
  - If you still have the November `prices_daily.csv`, keep it (and consider committing it or its hash).
- **Exp 1 numbers depend slightly on solve order** (warm start, ~1e-7). This is harmless but not order-free.
- **The tuning grid looks too narrow on the Exp 1 sample**: L2 chose g = 0.1, the grid's upper edge, in 52% of weeks.
- **H2 picks its comparator with OOS data**, while the design text says "ex-ante rule". This needs a decision (related to open decision 2).
- **Power is below 0.6** for ΔSharpe 0.10 at ρ ≤ 0.9, and for ρ = 0.8 at 0.15. The observed ρ(M0, M1) on Exp 1 data is 0.958, where power is 0.97 (0.15) and 0.72 (0.10) at the Holm worst case.
- **French-30 has extreme weekly returns** (−65% / +80%) in thin early industries. This is plausible for the 1930s, but check it.
- **Two small deviations from the rules, both fixed or disclosed:**
  - The first French loader check also printed per-industry means and standard deviations, which goes slightly beyond "shape, dates, NaNs". I removed them from the code and the saved report. No model was fitted on French data.
  - One 5-second test briefly ran as a third process alongside the two background jobs.
- **Yahoo replication** (non-confirmatory, already-used sample, do not cite as evidence): H1 one-sided p = 0.030, Holm 0.090; nothing rejected. Untracked Exp 1 outputs from today are in `exp1/{data,cache,results}` and are not committed.

## 6. What you need to decide, then how to launch
**Update 2026-12-18:** you set cap = 0.30 and widened the grid to 1e-3..1. The Yahoo replication was re-run with these settings (config `e6e57fde2e`). Results are non-confirmatory: H1 p = 0.030 (Holm 0.090), H2 0.91, H3 0.22 (Holm 0.45); nothing is rejected. The L2 tuner still chooses g = 1 (the new upper edge) in 43% of weeks and g = 0.001 (the lower edge) in 26%. The τ choices are spread over the grid. You decided to keep the 1e-3..1 grid for the freeze.

**Frozen 2026-12-18 (your decision: keep all defaults):** H2 vs differently penalised baselines, French 12 primary, keep M7 (LW), H2 comparator = better of L2-tuned/Turn-tuned by OOS net Sharpe (tie: Turn-tuned), turnover secondary (not co-primary), `RUN_FRONT True`. Tagged `exp2-frozen`; the old `exp2-freeze-candidate` tag is superseded. The confirmatory run has **not** been started.

To launch the confirmatory run, from `exp2/` on the `exp2-frozen` commit run:
```bash
source runs/thread_env.sh && source ../.venv/bin/activate && nohup papermill exp2.ipynb runs/french12_confirmatory.ipynb -p SOURCE french12 -p RUN_FRONT True -p CAP 0.30 -p OUT_DIR runs/french12_confirmatory --log-output > runs/french12_confirmatory.log 2>&1 &
```
Expect ~47–60 min (~17–22 min with `RUN_FRONT False`). Re-running the same command resumes from the checkpoint.
For the second family, run the same command with `-p SOURCE french30` and `OUT_DIR runs/french30_confirmatory` (expect ~2–3× longer).
