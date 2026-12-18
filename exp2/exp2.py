# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Experiment 2: does robustness act as regularisation?
#
# **Claim under test:** robust optimisation acts as regularisation (stability, lower turnover,
# net-of-cost gains), not tail protection. Full design: `exp2/docs/exp2_design.md`.
# Repo conventions: `exp2/REPO_MAP.md`.
#
# **Pipeline:** the Exp 1 code is reused unchanged (`exp1/src`). The new parts are in `exp2/src`.
# Weekly log returns → rolling AR(1)-GARCH(1,1)-t (260 weeks, refit every 4) → FHS scenarios (N = 259)
# → mean-CVaR models, `λ·E-loss + (1−λ)·CVaR₀.₀₅ + 1e-6‖w‖²` (λ = 0.5 reported) → hold for one week,
# drifted turnover, 10 bp one-way cost.
#
# | ID | Model | |
# |---|---|---|
# | M0 | Nominal | Exp 1 |
# | M1 / M2 | Wass ×0.2 / ×1 | ε₀ rule as in Exp 1 |
# | M3 | Poss-B-cap | Exp 1 Poss-B + wᵢ ≤ cap (LP) |
# | M4 | Nominal-cap | M0 + wᵢ ≤ cap |
# | M5 | L2-tuned | M0 + g‖w‖², g from 7 log-spaced values |
# | M6 | Turn-tuned | M0 + τ‖w − w̃_prev‖₁, τ from 7 log-spaced values |
# | M7 | Nominal-LW | Ledoit-Wolf shrunk residual covariance |
# | B | 1/N | benchmark |
#
# Tuning (M5/M6): every 52 weeks, pick the grid value with the best net-10bp Sharpe over the previous 52 realised weeks.
# The appendix adds Poss-B (uncapped), Poss-A, and Wass ×0.5 / ×2.
#
# **Primary (λ = 0.5, net 10 bp Sharpe, one Holm family, α = 0.05):**
# H1 M1 > M0 · H2 M1 ≠ best(M5, M6) · H3 M3 > M0. Test: Ledoit-Wolf HAC Sharpe-difference test (Exp 1 `metrics.sharpe_diff_test`).
#
# **Sources:** `french12` (confirmatory, primary), `french30` (confirmatory, second family),
# `yahoo` (Exp 1 sample, replication only), `synthetic` (code test only, never report).
# ⚠️ Run French only after the config (`exp2/src/e2_config.py`) and code are frozen in git.

# %% tags=["parameters"]
SOURCE = "french12"      # french12 | french30 | yahoo | synthetic
QUICK_TEST = False       # True: only the first 150 decisions (smoke test)
RUN_FRONT = False        # True: all 11 lambdas for the non-tuned models (OOS front + HV), ~3x slower
CAP = 0.40               # max weight for Poss-B-cap / Nominal-cap (open decision: 0.40 vs 0.30)
OUT_DIR = None           # None -> exp2/runs/<source>[_quick][_front]_<config hash>/
REFRESH_DATA = False     # re-download the data
SYNTHETIC_WEEKS = 600    # only used when SOURCE is synthetic
BOOT = True              # bootstrap CIs (HV and differences vs Nominal)

# %%
import sys
from pathlib import Path

here = Path.cwd().resolve()
root = next(p for p in (here, *here.parents) if (p / "exp2" / "src" / "e2_pipeline.py").exists())
sys.path.insert(0, str(root / "exp2" / "src"))

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import e2_pipeline as P
from e2_eval import MAIN, APPENDIX

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
cfg = P.make_config(SOURCE, QUICK_TEST, RUN_FRONT, CAP)
print("config fingerprint:", cfg.fingerprint(), "| git:", P.git_state())
if SOURCE == "yahoo":
    print("REPLICATION ONLY: Exp 1 sample, not confirmatory")
if SOURCE == "synthetic":
    print("SYNTHETIC DATA: pipeline test only, never report these numbers")

# %% [markdown]
# ## Run (resumes from checkpoints in `<out>/cache/` if interrupted)

# %%
res = P.run(cfg, Path(OUT_DIR) if OUT_DIR else None, refresh=REFRESH_DATA,
            synthetic_weeks=SYNTHETIC_WEEKS, boot=BOOT)
meta = res["meta"]
print(f"OOS {meta['decisions']} weeks, {meta['oos_first']} .. {meta['oos_last']}, "
      f"assets {len(meta['assets'])}, failed solves {sum(meta['bad_solves'].values())}, "
      f"GARCH fit failures {meta['garch_fit_failures']}")

# %% [markdown]
# ## Primary: H1–H3 (net 10 bp Sharpe at λ = 0.5, Holm)

# %%
res["hypotheses"].round(4)

# %% [markdown]
# ## Secondary (descriptive, no significance claims)
# Turnover, concentration (mean max weight, HHI, weeks with max weight > 0.9), MDD, CVaR, gross Sharpe,
# cost sensitivity (25 / 50 bp), bootstrap CIs vs Nominal, OOS front + HV (if `RUN_FRONT`), regimes.

# %%
res["table"].round(3)

# %%
res["ci_vs_nominal"]

# %%
res["front"] if res["front"] is not None else "RUN_FRONT = False: no front / HV"

# %%
reg = res["regimes"]
reg.pivot_table(index="Model", columns="Regime", values="Sharpe net", sort=False).round(2)

# %%
reg.pivot_table(index="Model", columns="Regime", values="CVaR %", sort=False).round(2)

# %%
edates = pd.DatetimeIndex(res["info"]["eval_dates"])
fig, ax = plt.subplots(figsize=(8, 4))
for n in [m for m in MAIN if m in res["rets"]] + ["1/N"]:
    ax.plot(edates, np.cumprod(1 + res["rets"][n]["net"][:, 0]), lw=1.8 if n == "1/N" else 1,
            color="k" if n == "1/N" else None, label=n)
for _, s, e in cfg.regimes():
    ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="0.9", zorder=0)
ax.set_yscale("log"); ax.set_ylabel("Wealth, net 10 bp (log)"); ax.legend(fontsize=7, ncol=2)
ax.set_title(f"OOS wealth, λ = {cfg.lambda_report}"); fig.tight_layout()
fig.savefig(res["out"] / "fig_wealth_net.png", dpi=150)

# %%
if res["front"] is not None:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for n, Pf in res["front"].attrs["fronts"].items():
        ax.plot(100 * Pf[:, 0], 100 * Pf[:, 1], "o-", ms=3, lw=1, label=f"{n} (HV {res['front'].loc[n, 'OOS HV']:.3f})")
    ax.set_xlabel("Realised mean weekly loss (%)"); ax.set_ylabel("Realised CVaR 5% (%)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(res["out"] / "fig_oos_front.png", dpi=150)

# %% [markdown]
# ## Post-hoc (NOT pre-registered; for interpretation only)

# %%
tun = res["tuning"]
print("L2 g chosen (share of weeks):", tun["L2 g"].value_counts(normalize=True).round(3).to_dict())
print("Turn tau chosen (share of weeks):", tun["Turn tau"].value_counts(normalize=True).round(3).to_dict())
print("H2 comparator (better of M5/M6 by OOS net Sharpe):", res["best_regulariser"])
print("corr(net M0, net M1):", round(res["corr_net_M0_M1"], 3))

# %%
log = pd.read_csv(res["out"] / "decision_log.csv", parse_dates=["date"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].plot(log["date"], log["eps0"], lw=1); ax[0].set_title("Wasserstein base radius ε₀")
ax[1].plot(log["date"], log["lw_shrinkage"], lw=1); ax[1].set_title("Ledoit-Wolf shrinkage (M7)")
fig.tight_layout()

# %%
W = res["weights"]
conc = pd.DataFrame({n: pd.Series(W[n].max(1), index=edates).rolling(52).mean()
                     for n in ["Nominal", "Wass x0.2", "Poss-B-cap", "Poss-B", "Turn-tuned"] if n in W})
conc.plot(figsize=(8, 3), lw=1, title="Max weight at λ = 0.5 (52-week rolling mean)");

# %%
print("outputs in", res["out"])
sorted(p.name for p in res["out"].iterdir())
