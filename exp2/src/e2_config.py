"""Experiment 2 configuration (separate from the frozen Exp 1 config, which is not touched).

Every setting that can change the confirmatory results lives here. Freeze this file in
git BEFORE the confirmatory OOS run (see exp2/docs/exp2_design.md). Values marked
OPEN are the draft defaults of the design's "Open decisions" and still need a decision.

Forecasting, Wasserstein radius, Poss-B cuts, costs and the Sharpe test are inherited
from Exp 1 unchanged (`base_cfg()` builds an Exp 1 `Config` with the Exp 2 universe).
"""
from __future__ import annotations
import dataclasses
import hashlib
import json
from dataclasses import dataclass, asdict

import numpy as np

import e2_paths  # noqa: F401  (puts exp1/src on sys.path)
from config import Config as Exp1Config, CFG as EXP1_CFG

SOURCES = ("french12", "french30", "yahoo", "synthetic")

FRENCH_FILES = {"french12": "12_Industry_Portfolios_daily",
                "french30": "30_Industry_Portfolios_daily"}

# fixed in advance; dates not given in the design, taken from the draft notebook
REGIMES_FRENCH = (
    ("1937-38 recession", "1937-03-01", "1938-06-30"),
    ("1973-74 bear", "1973-01-01", "1974-12-31"),
    ("1987 crash", "1987-08-01", "1987-12-31"),
    ("2000-02 dot-com", "2000-03-01", "2002-10-31"),
)


def _logspace7(lo=-4, hi=-1):
    return tuple(float(x) for x in np.round(np.logspace(lo, hi, 7), 10))


@dataclass(frozen=True)
class Config2:
    # ---------------- data
    source: str = "french12"                 # OPEN decision 3: french12 (primary) vs french30
    french_start: str = "1926-07-01"
    french_end: str = "2003-12-31"           # disjoint from the Exp 1 OOS period (2004-2026)
    week_rule: str = "W-FRI"

    # ---------------- forecasting (as Exp 1)
    train_window: int = 260
    refit_every: int = 4
    scale: float = 100.0

    # ---------------- objectives (as Exp 1)
    alpha: float = 0.05
    lambdas: tuple = tuple(round(0.1 * i, 1) for i in range(11))
    lambda_report: float = 0.5
    ridge: float = 1e-6
    run_front: bool = False                  # True: all 11 lambdas for the non-tuned models (HV)

    # ---------------- Wasserstein (as Exp 1)
    eps_scales: tuple = (0.2, 1.0)                 # M1, M2
    eps_scales_appendix: tuple = (0.5, 2.0)
    eps_bootstrap_B: int = 100
    eps_quantile: float = 0.95
    eps_mean_block: float = 4.0

    # ---------------- Possibility
    poss_gammas: tuple = tuple(round(0.05 * i, 2) for i in range(1, 20))
    poss_mc_draws: int = 400_000
    cap: float = 0.30                         # decision 1, decided 2026-12-18: 0.30 (M3 Poss-B-cap, M4 Nominal-cap)

    # ---------------- tuned baselines (M5 L2, M6 turnover)
    # grids decided 2026-12-18: 7 log-spaced values 1e-3 .. 1 (was 1e-4 .. 1e-1; upper edge was binding)
    l2_grid: tuple = _logspace7(-3, 0)        # g in g*||w||_2^2
    turn_grid: tuple = _logspace7(-3, 0)      # tau in tau*||w - w_prev_drifted||_1
    tune_every: int = 52                      # re-pick every 52 decisions
    tune_lookback: int = 52                   # on the last 52 realised (past) weeks
    tune_init_index: int = 3                  # grid index used before 52 weeks of history (middle)

    # ---------------- models switched on
    include_lw: bool = True                   # OPEN decision 4: keep M7 (Nominal + Ledoit-Wolf)
    include_appendix: bool = True             # Poss-B uncapped, Poss-A, Wass x0.5 / x2

    # ---------------- evaluation
    cost_bp: float = 10.0
    cost_sens_bp: tuple = (25.0, 50.0)
    periods_per_year: int = 52
    hv_ref: tuple = (1.1, 1.1)
    hv_boot_B: int = 500
    hv_boot_block: float = 8.0
    # H2 form is OPEN decision 2 (current: vs differently penalised baselines)
    hypotheses: tuple = (
        ("H1", "Wass x0.2", "Nominal", "greater"),
        ("H2", "Wass x0.2", "best(L2-tuned, Turn-tuned)", "two-sided"),
        ("H3", "Poss-B-cap", "Nominal", "greater"),
    )
    family_alpha: float = 0.05
    seed: int = 20261112                      # same stream as Exp 1 (replication reproduces Exp 1 eps0)

    # ---------------- run control (not results-relevant; excluded from the fingerprint)
    checkpoint_every: int = 200
    max_decisions: int | None = None          # QUICK_TEST: only the first decisions

    _RUN_CONTROL = ("checkpoint_every",)

    # ------------------------------------------------------------------
    def as_dict(self):
        return asdict(self)

    def fingerprint(self) -> str:
        d = {k: v for k, v in self.as_dict().items() if k not in self._RUN_CONTROL}
        s = json.dumps(d, sort_keys=True, default=str)
        return hashlib.sha256(s.encode()).hexdigest()[:10]

    def regimes(self):
        return EXP1_CFG.regimes if self.source == "yahoo" else REGIMES_FRENCH

    def replace(self, **kw) -> "Config2":
        return dataclasses.replace(self, **kw)

    def base_cfg(self, tickers) -> Exp1Config:
        """Exp 1 Config with the Exp 2 universe and settings, for the reused Exp 1 functions."""
        kw = dict(tickers=tuple(tickers), train_window=self.train_window,
                  refit_every=self.refit_every, scale=self.scale, alpha=self.alpha,
                  lambdas=self.lambdas, lambda_report=self.lambda_report, ridge=self.ridge,
                  eps_scales=self.eps_scales, eps_scales_appendix=self.eps_scales_appendix,
                  eps_bootstrap_B=self.eps_bootstrap_B, eps_quantile=self.eps_quantile,
                  eps_mean_block=self.eps_mean_block, poss_gammas=self.poss_gammas,
                  poss_mc_draws=self.poss_mc_draws, cost_bp=self.cost_bp,
                  periods_per_year=self.periods_per_year, hv_ref=self.hv_ref,
                  hv_boot_B=self.hv_boot_B, hv_boot_block=self.hv_boot_block,
                  regimes=self.regimes(), seed=self.seed, week_rule=self.week_rule)
        if self.source != "yahoo":
            kw.update(start=self.french_start, end=self.french_end)
        return dataclasses.replace(EXP1_CFG, **kw)


CFG2 = Config2()
