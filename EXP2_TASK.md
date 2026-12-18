# EXP2_TASK.md — Build Experiment 2 on the existing Exp 1 code (unattended run)

You are working ALONE. The user is away and cannot answer. Do not ask; decide, write down what you decided
and why in `exp2/STATUS.md`, and keep going until every task is done or truly blocked.

## Context
- This repo holds the frozen Exp 1 pipeline (config frozen at c6f84c1, OOS run at 680df3f, post-hoc at 1756bc2).
  It is the reference implementation. The user had thought it was lost; it is not.
- Research claim for Exp 2: robust optimisation acts as regularisation (stability, lower turnover,
  net-of-cost gains), not tail protection.
- Exp 2 design: `exp2/docs/exp2_design.md` (read it fully first). Exp 1 design: `exp2/docs/exp1_design.md`.
- `exp2/Exp2_backtest.ipynb` is a stand-alone re-implementation made without access to this repo. Use it only as
  a reference for WHAT Exp 2 needs. Build Exp 2 by reusing this repo's own code, not the notebook's code.
- The user prefers **Jupyter notebooks** as the entry point for experiments. The library code can stay in the
  repo's existing modules.

## HARD RULES (never break)
1. **Do NOT run the confirmatory OOS backtest** on French industry data (any run that solves models on French
   data). You MAY download and parse French data to check the loader (shape, dates, NaNs) and nothing more.
2. **Exp 1 must stay byte-identical.** Do not change any Exp 1 code path, default or config. New behaviour goes
   behind new options or new functions. After your changes, re-run whatever regenerates the Exp 1 main tables
   (or the repo's existing checks) and confirm they match the committed outputs. If they don't, revert your change.
3. Do not change Exp 2's hypotheses, primary endpoint or open decisions. Use the draft defaults
   (French 12, cap 0.40, H2 vs differently-penalised baselines, keep LW) and leave them marked as open.
4. Work on a new branch `exp2` created from the current HEAD. First run `git status`: if there are uncommitted
   changes, commit them on a branch `wip-before-exp2` before branching. Commit after each task. Never force-push,
   never rewrite history, never touch `main`/`master`. Push the branch if a remote exists.
5. Use at most 2 CPU threads (`OMP_NUM_THREADS=2`). Run long jobs with nohup, logging to `exp2/runs/*.log`.

## Tasks (in order)

### T0 Understand the repo
Read the README, the config, the data/forecast/model/evaluation code and the existing tests.
Write `exp2/REPO_MAP.md` (short): where each Exp 1 component lives, how a run is started, where outputs go,
and the actual conventions used (λ direction, turnover definition, Poss-B cut construction, HAC Sharpe test,
HV normalisation). These answer the `VERIFY` notes in the notebook.

### T1 Backup and environment
- If a git remote exists, push all branches now (backup). If none exists, say so in STATUS.md (the user should add one).
- Reuse the repo's environment if there is one; otherwise create `.venv`. Add papermill, ipykernel, jupytext and
  pytest if missing. Record versions in `exp2/env.txt`.

### T2 Implement Exp 2 inside the repo (behind new options)
Following `exp2_design.md`:
- Data: loader for Ken French 12/30 industry daily value-weighted returns, giving weekly W-FRI log returns for 1926-07..2003-12.
- Models: Poss-B with a max-weight cap (config, default 0.40); Nominal-cap; Nominal + L2 (g||w||²);
  Nominal + turnover (L1 on w minus drifted w_prev, written as a linear constraint); Ledoit-Wolf-shrunk
  scenarios. Tuning rule for L2/turnover: 7 log-spaced values; every 52 weeks pick the value with the best
  net-10bp Sharpe over the past 52 realised weeks.
- Evaluation: primary H1-H3 on net-10bp Sharpe at λ = 0.5 using the repo's existing Ledoit-Wolf HAC test with
  Holm; secondary metrics as in Exp 1 plus HHI and 25/50 bp cost sensitivity; regimes 1937-38, 1973-74, 1987, 2000-02.
- Checkpointing for long runs (save every ~200 weeks, resume on the same config hash), if the repo lacks it.
- Separate Exp 2 config file; Exp 1 config untouched.

### T3 Tests
Add tests (pytest, small synthetic data) on top of the repo's existing ones:
- Wasserstein with eps = 0 equals Nominal.
- Poss-B with the cap at 1.0 equals the Exp 1 Poss-B.
- Caps are respected; weights are >= 0 and sum to 1.
- The turnover-penalty model with tau = 0 equals Nominal.
- The tuning rule uses only past data. Test it by perturbing future returns and checking the choices don't change.
Run the full test suite, including the old tests.

### T4 Notebook entry point
Create `exp2/exp2.ipynb`: markdown design summary; a papermill `parameters` cell (SOURCE = french12 | french30 |
yahoo, QUICK_TEST, RUN_FRONT, CAP); calls into the repo code; sections Primary / Secondary / Post-hoc.
Pair it with jupytext (`py:percent`).

### T5 Pre-freeze checks
- Exp 1 byte-identical check (Hard Rule 2). Report the result.
- French loader check only (Hard Rule 1). If the download fails, note it and continue.
- Power simulation: T = 3,800, rho 0.8/0.9/0.95, dSharpe 0.15 and 0.10, 500 reps, using the repo's Sharpe test.
- Smoke test of the full Exp 2 pipeline on **synthetic data**, including kill-and-resume from a checkpoint.
- Non-confirmatory replication run: the Exp 2 pipeline on the Exp 1 Yahoo universe (SOURCE = yahoo) is allowed,
  because that sample is already used. Run it fully if time allows and save it under `exp2/runs/replication_yahoo/`.
- Estimate the full French-12 runtime.

### T6 Freeze candidate (do NOT freeze for real)
- Add a "Pre-freeze status" section to `exp2/docs/exp2_design.md` with: the conventions taken from the Exp 1 code,
  test results, power results and the runtime estimate. Leave "Open decisions" untouched.
- Commit and tag `exp2-freeze-candidate`.
- Write the exact command for the confirmatory run (papermill line) for the user to run after deciding.

## Final report: `exp2/STATUS.md` (write it last, keep it short)
1. T0-T6, one line each, ✅/⚠️/❌
2. Exp 1 byte-identical check: PASS/FAIL
3. Conventions found in the Exp 1 code (λ direction, turnover, Poss-B cuts, Sharpe test)
4. Decisions you made alone, each with its reason
5. Failures or anything suspicious
6. What the user must decide next, and the command to launch Exp 2
