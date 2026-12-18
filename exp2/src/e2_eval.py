"""Exp 2 evaluation: tuning rule for M5/M6, primary H1-H3, secondary metrics, regimes, HV.

Reuses exp1/src/backtest.realized_returns (timing, drifted turnover, one-way cost) and
exp1/src/metrics (Sharpe, MDD, CVaR, HV, bootstrap, Ledoit-Wolf HAC test, Holm) unchanged.
"""
from __future__ import annotations
import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

import e2_paths  # noqa: F401
import metrics as M                                   # Exp 1 (unchanged)
from backtest import realized_returns                 # Exp 1 (unchanged)
from e2_config import Config2
from e2_backtest import grid_names

MAIN = ["Nominal", "Wass x0.2", "Wass x1", "Poss-B-cap", "Nominal-cap", "L2-tuned", "Turn-tuned",
        "Nominal-LW"]
APPENDIX = ["Wass x0.5", "Wass x2", "Poss-B", "Poss-A"]
MODEL_ID = {"Nominal": "M0", "Wass x0.2": "M1", "Wass x1": "M2", "Poss-B-cap": "M3",
            "Nominal-cap": "M4", "L2-tuned": "M5", "Turn-tuned": "M6", "Nominal-LW": "M7",
            "1/N": "B"}


# ---------------------------------------------------------------- tuning rule (M5, M6)
def tune_choices(net: np.ndarray, every: int, lookback: int, init_index: int, m: int = 52):
    """net: (T, G) net-of-cost returns of the G grid paths, row k = return realised after
    decision k. At decisions k = lookback, lookback+every, ... pick the grid index with the
    highest Sharpe of rows k-lookback .. k-1 (all realised before decision k is taken: row k-1
    is the week that ends at decision k). Ties -> the smallest index (weakest penalty).
    Returns the chosen index for every decision."""
    T, G = net.shape
    choice = np.empty(T, dtype=int)
    cur = init_index
    for k in range(T):
        if k >= lookback and (k - lookback) % every == 0:
            past = net[k - lookback:k]
            sr = np.array([M.sharpe(past[:, g], m) for g in range(G)])
            sr = np.where(np.isfinite(sr), sr, -np.inf)
            cur = int(np.argmax(sr))
        choice[k] = cur
    return choice


def tuned_weights(Wgrid: list, choice: np.ndarray):
    """Stack the chosen grid path's weights (each (T, 1, d)) -> (T, 1, d)."""
    out = np.empty_like(Wgrid[0])
    for k, c in enumerate(choice):
        out[k] = Wgrid[c][k]
    return out


# ---------------------------------------------------------------- helpers
def _rets(R, fc, Wd, base, cost_bp):
    return realized_returns(R, fc, Wd, dataclasses.replace(base, cost_bp=float(cost_bp)))


def one_sided_p(diff, p_two):
    """One-sided p for H_a: SR1 > SR2 from the two-sided p of the (symmetric, normal) Exp 1 test."""
    return p_two / 2 if diff > 0 else 1 - p_two / 2


def report_weights(W, info, name):
    """(T, d) weights at lambda_report."""
    j = 0 if W[name].shape[1] == 1 else int(np.argmin(np.abs(info["lambdas"] - info["lambda_report"])))
    return W[name][:, j]


# ---------------------------------------------------------------- main evaluation
def evaluate(R: pd.DataFrame, fc: list, W: dict, info: dict, cfg: Config2, base_cfg, boot=True):
    m = cfg.periods_per_year
    l2n, tnn = grid_names(cfg)
    # 1) tuning on net-10bp returns of the grid paths (past data only)
    r_grid = _rets(R, fc, {n: W[n] for n in l2n + tnn}, base_cfg, cfg.cost_bp)
    ch_l2 = tune_choices(np.column_stack([r_grid[n]["net"][:, 0] for n in l2n]),
                         cfg.tune_every, cfg.tune_lookback, cfg.tune_init_index, m)
    ch_tn = tune_choices(np.column_stack([r_grid[n]["net"][:, 0] for n in tnn]),
                         cfg.tune_every, cfg.tune_lookback, cfg.tune_init_index, m)
    # 2) strategies at lambda_report, shape (T, 1, d)
    strat = {}
    for n in info["names"]:
        if n in l2n or n in tnn:
            continue
        strat[n] = report_weights(W, info, n)[:, None, :]
    strat["L2-tuned"] = tuned_weights([W[n] for n in l2n], ch_l2)
    strat["Turn-tuned"] = tuned_weights([W[n] for n in tnn], ch_tn)
    order = [n for n in MAIN + APPENDIX if n in strat] + ["1/N"]
    rets = {c: _rets(R, fc, strat, base_cfg, c) for c in (cfg.cost_bp,) + tuple(cfg.cost_sens_bp)}
    r10 = rets[cfg.cost_bp]
    Wrep = {n: strat[n][:, 0] for n in strat}
    d = info["d"]
    Wrep["1/N"] = np.full((len(fc), d), 1.0 / d)

    # 3) performance table
    rows = {}
    for n in order:
        g, net, to = r10[n]["gross"][:, 0], r10[n]["net"][:, 0], r10[n]["turnover"][:, 0]
        s = M.summary(g, to, cfg.alpha, m)
        s["Sharpe net 10bp"] = M.sharpe(net, m)
        for c in cfg.cost_sens_bp:
            s[f"Sharpe net {c:g}bp"] = M.sharpe(rets[c][n]["net"][:, 0], m)
        s["Ann. net return %"] = 100 * ((1 + net).prod() ** (m / len(net)) - 1)
        mx = Wrep[n].max(1)
        s["Mean max weight"] = float(mx.mean())
        s["HHI"] = float((Wrep[n] ** 2).sum(1).mean())
        s["% weeks max w > 0.9"] = 100 * float((mx > 0.9).mean())
        s["Group"] = "main" if n in MAIN or n == "1/N" else "appendix"
        s["ID"] = MODEL_ID.get(n, "app.")
        rows[n] = s
    table = pd.DataFrame(rows).T
    num_cols = [c for c in table.columns if c not in ("Group", "ID")]
    table[num_cols] = table[num_cols].astype(float)

    # 4) primary hypotheses on net-10bp returns, one Holm family
    net = {n: r10[n]["net"][:, 0] for n in order}
    sr_net = {n: M.sharpe(net[n], m) for n in order}
    # H2 comparator as drafted: the better of M5/M6 by net Sharpe; tie -> M6 (Turn-tuned)
    best_reg = "L2-tuned" if sr_net["L2-tuned"] > sr_net["Turn-tuned"] else "Turn-tuned"
    hyp = []
    for h, a, b, alt in cfg.hypotheses:
        b_ = best_reg if b.startswith("best(") else b
        diff, p2 = M.sharpe_diff_test(net[a], net[b_])
        p = one_sided_p(diff, p2) if alt == "greater" else p2
        z = np.sign(diff) * stats.norm.isf(min(max(p2, 1e-300), 1.0) / 2)
        hyp.append({"H": h, "A": a, "B": b_, "alternative": alt,
                    "Sharpe_net A": sr_net[a], "Sharpe_net B": sr_net[b_],
                    "dSharpe ann.": diff * np.sqrt(m), "z": z, "p": p})
    htab = pd.DataFrame(hyp).set_index("H")
    htab["p Holm"] = pd.Series(M.holm(htab["p"].to_dict()))
    htab["reject at family alpha"] = htab["p Holm"] < cfg.family_alpha

    # 5) bootstrap CIs vs Nominal (descriptive): net Sharpe, turnover, CVaR, MDD differences
    ci = None
    if boot:
        rng = np.random.default_rng(cfg.seed + 2)
        T = len(net["Nominal"])
        stat = {n: [] for n in order if n != "Nominal"}
        to = {n: r10[n]["turnover"][:, 0] for n in order}
        g = {n: r10[n]["gross"][:, 0] for n in order}
        for _ in range(cfg.hv_boot_B):
            idx = M.stationary_idx(T, cfg.hv_boot_block, rng)
            base = (M.sharpe(net["Nominal"][idx], m), to["Nominal"][idx].mean(),
                    M.cvar_loss(g["Nominal"][idx], cfg.alpha))
            for n in stat:
                stat[n].append((M.sharpe(net[n][idx], m) - base[0], to[n][idx].mean() - base[1],
                                100 * (M.cvar_loss(g[n][idx], cfg.alpha) - base[2])))
        ci_rows = {}
        for n, v in stat.items():
            v = np.array(v)
            lo, hi = np.quantile(v, 0.025, 0), np.quantile(v, 0.975, 0)
            ci_rows[n] = {"dSharpe net 95% CI": f"[{lo[0]:+.3f}, {hi[0]:+.3f}]",
                          "dTurnover 95% CI": f"[{lo[1]:+.3f}, {hi[1]:+.3f}]",
                          "dCVaR % 95% CI": f"[{lo[2]:+.3f}, {hi[2]:+.3f}]"}
        ci = pd.DataFrame(ci_rows).T

    # 6) regimes (fixed in advance): gross Sharpe / CVaR / MDD as Exp 1, plus cumulative net return
    edates = pd.DatetimeIndex(info["eval_dates"])
    reg_rows = []
    for name, s, e in tuple(cfg.regimes()) + (("Full", str(edates[0].date()), str(edates[-1].date())),):
        mask = (edates >= s) & (edates <= e)
        if mask.sum() < 8:
            continue
        for n in order:
            gr, nt = r10[n]["gross"][mask, 0], r10[n]["net"][mask, 0]
            reg_rows.append({"Regime": name, "Weeks": int(mask.sum()), "Model": n,
                             "Sharpe": M.sharpe(gr, m), "Sharpe net": M.sharpe(nt, m),
                             "CVaR %": 100 * M.cvar_loss(gr, cfg.alpha),
                             "MDD %": 100 * M.max_drawdown(gr),
                             "Cum. net return %": 100 * (np.prod(1 + nt) - 1)})
    regimes = pd.DataFrame(reg_rows)

    # 7) OOS front + HV (only with the full lambda grid)
    front = None
    if cfg.run_front:
        full = [n for n in MAIN if info["full_lambda"].get(n)]
        rf = _rets(R, fc, {n: W[n] for n in full}, base_cfg, cfg.cost_bp)
        fronts = {n: M.oos_front(rf[n]["gross"], cfg.alpha) for n in full}
        hv, (lo, span) = M.normalised_hv(fronts, cfg.hv_ref)
        hci = M.hv_diff_ci({n: rf[n]["gross"] for n in full}, "Nominal", cfg.alpha, cfg.hv_ref,
                           cfg.hv_boot_B, cfg.hv_boot_block, np.random.default_rng(cfg.seed + 1)) \
            if boot else {}
        front = pd.DataFrame({"OOS HV": pd.Series(hv),
                              "dHV vs Nominal (95% CI)": pd.Series(
                                  {n: f"[{c[0]:+.3f}, {c[1]:+.3f}]" for n, c in hci.items()})})
        front.attrs["fronts"] = fronts

    tuning = pd.DataFrame({"date": pd.DatetimeIndex(info["dates"]),
                           "L2 g": np.array(cfg.l2_grid)[ch_l2],
                           "Turn tau": np.array(cfg.turn_grid)[ch_tn]})
    return {"table": table, "hypotheses": htab, "ci_vs_nominal": ci, "regimes": regimes,
            "front": front, "tuning": tuning, "rets": r10, "rets_all_costs": rets,
            "weights": Wrep, "order": order, "best_regulariser": best_reg,
            "corr_net_M0_M1": float(np.corrcoef(net["Nominal"], net["Wass x0.2"])[0, 1])}
