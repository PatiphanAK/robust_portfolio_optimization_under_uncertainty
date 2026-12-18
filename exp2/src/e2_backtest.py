"""Exp 2 rolling-origin backtest with checkpointing.

Same scheme as exp1/src/backtest.py: every model sees the same AR-GARCH-t forecasts and FHS
scenarios; eps0 (Wasserstein) and the Poss-A kappas are updated on GARCH refit weeks from one
`default_rng(cfg.seed)` stream, exactly as in Exp 1; a failed solve reuses the previous week's
weights (1/N at the start).

Models (names are used in every table):
  Nominal (M0), Wass x0.2 (M1), Wass x1 (M2), Poss-B-cap (M3), Nominal-cap (M4),
  L2 grid -> L2-tuned (M5), Turn grid -> Turn-tuned (M6), Nominal-LW (M7);
  appendix: Wass x0.5, Wass x2, Poss-B (uncapped, = Exp 1), Poss-A.
Grid models are solved at lambda_report only; the others at all lambdas if cfg.run_front.

Checkpoints: forecasts and decisions are saved every `checkpoint_every` decisions to
<cache>/*.ckpt.pkl, keyed by the config fingerprint and a hash of the data. A rerun with the
same key resumes from the checkpoint and gives the same result as an uninterrupted run.
"""
from __future__ import annotations
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

import e2_paths  # noqa: F401
import forecast as F                                            # Exp 1 (unchanged)
from ambiguity import eps_base, kappas_elliptical, possibility_cuts
from optimize import NominalWass, PossA, PossB, clean
from e2_models import NominalCap, PossBCap, NominalL2, NominalTurn, drift, lw_residuals
from e2_config import Config2


def cold_start(model):
    """Solve this model's problem with warm_start=False (CVXPY's default is True, and Clarabel's
    warm start makes an SOCP solution depend, at the 1e-7 level, on which problem was solved
    before). Cold solves make every decision independent of solve order, so a resumed run is
    identical to an uninterrupted one. The Exp 1 classes are not modified: only this instance."""
    prob = model.prob
    orig = type(prob).solve
    prob.solve = lambda *a, **kw: orig(prob, *a, **{**kw, "warm_start": False})
    return model


class Interrupted(RuntimeError):
    """Raised by `stop_after` (tests only) to simulate a killed run right after a checkpoint."""


def _save(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _load(path: Path, key: str):
    if path is None or not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
    except Exception as e:                       # a torn file is ignored, never trusted
        print(f"  checkpoint {path.name} unreadable ({e}); starting fresh", flush=True)
        return None
    if obj.get("key") != key:
        print(f"  checkpoint {path.name} has key {obj.get('key')} != {key}; ignored", flush=True)
        return None
    return obj


# ---------------------------------------------------------------- forecasts (checkpointed)
def run_forecasts_ckpt(R: pd.DataFrame, base_cfg, ckpt: Path | None = None, key: str = "",
                       every: int = 200, verbose=True, stop_after: int | None = None):
    """Same loop and numbers as exp1 forecast.run_forecasts (it calls the same _fit/_filter),
    plus a checkpoint every `every` decisions. Returns the same list of dicts."""
    X = R.values * base_cfg.scale
    T, d = X.shape
    W = base_cfg.train_window
    decisions = list(range(W - 1, T - 1))
    st = _load(ckpt, key)
    if st is not None:
        out, params, n_fail, k0 = st["out"], st["params"], st["n_fail"], st["k_next"]
        if verbose:
            print(f"  resuming forecasts at {k0}/{len(decisions)}", flush=True)
    else:
        out, params, n_fail, k0 = [], [None] * d, 0, 0
    for k in range(k0, len(decisions)):
        i = decisions[k]
        win = X[i - W + 1: i + 1]
        assert win.shape[0] == W and i + 1 < T
        refit = k % base_cfg.refit_every == 0
        mu = np.empty(d); var = np.empty(d); nu = np.empty(d)
        Zcols = []
        for j in range(d):
            if refit or params[j] is None:
                params[j], ok = F._fit(win[:, j], params[j])
                n_fail += (not ok)
            m, v, z = F._filter(win[:, j], params[j])
            mu[j], var[j], nu[j] = m, v, params[j][-1]
            Zcols.append(z)
        Z = np.column_stack(Zcols)
        Z = Z[~np.isnan(Z).any(axis=1)]
        out.append({"i": i, "date": R.index[i], "mu": mu / base_cfg.scale,
                    "sigma": np.sqrt(var) / base_cfg.scale, "Z": Z, "nu": nu, "refit": refit})
        if verbose and k % 100 == 0:
            print(f"  forecast {k+1}/{len(decisions)}  {R.index[i].date()}  fails={n_fail}", flush=True)
        if ckpt is not None and (k + 1) % every == 0 and k + 1 < len(decisions):
            _save(ckpt, {"key": key, "k_next": k + 1, "out": out, "params": params, "n_fail": n_fail})
            if stop_after is not None and k + 1 >= stop_after:
                raise Interrupted(f"stopped after forecast checkpoint {k + 1}")
    return out, n_fail


# ---------------------------------------------------------------- model list
def model_plan(cfg: Config2):
    """(name, family, kwargs, full_lambda) for every model solved directly."""
    sc = list(cfg.eps_scales)
    plan = [("Nominal", "nw", {"scale": 0.0}, True)]
    plan += [(f"Wass x{s:g}", "nw", {"scale": s}, True) for s in sc]
    plan += [("Poss-B-cap", "pbc", {}, True), ("Nominal-cap", "nc", {}, True)]
    if cfg.include_lw:
        plan += [("Nominal-LW", "lw", {}, True)]
    if cfg.include_appendix:
        plan += [(f"Wass x{s:g}", "nw", {"scale": s}, True) for s in cfg.eps_scales_appendix]
        plan += [("Poss-B", "pb", {}, True), ("Poss-A", "pa", {}, True)]
    plan += [(f"L2 g={g:g}", "l2", {"g": g}, False) for g in cfg.l2_grid]
    plan += [(f"Turn tau={t:g}", "tn", {"tau": t}, False) for t in cfg.turn_grid]
    return plan


def grid_names(cfg: Config2):
    return ([f"L2 g={g:g}" for g in cfg.l2_grid], [f"Turn tau={t:g}" for t in cfg.turn_grid])


# ---------------------------------------------------------------- decisions (checkpointed)
def run_backtest2(R: pd.DataFrame, fc: list, cfg: Config2, ckpt: Path | None = None,
                  key: str = "", verbose=True, stop_after: int | None = None):
    lams_all = np.array(cfg.lambdas) if cfg.run_front else np.array([cfg.lambda_report])
    lam_rep = cfg.lambda_report
    plan = model_plan(cfg)
    N, d = fc[0]["Z"].shape
    K = len(cfg.poss_gammas)
    b = 1 - np.array(cfg.poss_gammas)
    Ssimple = np.expm1(R.values)
    T = len(fc)
    need_kappa = any(fam == "pa" for _, fam, _, _ in plan)

    nw = NominalWass(N, d, cfg.alpha, cfg.ridge)
    nc = NominalCap(N, d, cfg.alpha, cfg.ridge, cap=cfg.cap)
    pbc = PossBCap(N, d, K, b, cfg.alpha, cfg.ridge, cap=cfg.cap)
    pb = PossB(N, d, K, b, cfg.alpha, cfg.ridge)
    pa = PossA(d, cfg.ridge)
    l2 = NominalL2(N, d, cfg.alpha, cfg.ridge)
    tn = NominalTurn(N, d, cfg.alpha, cfg.ridge)
    for mdl in (nw, nc, pbc, pb, pa, l2, tn):
        cold_start(mdl)

    st = _load(ckpt, key)
    if st is not None:
        W, k0 = st["W"], st["k_next"]
        eps0, kE, kC, lw_shrink = st["eps0"], st["kE"], st["kC"], st["lw_shrink"]
        rng = np.random.default_rng(); rng.bit_generator.state = st["rng_state"]
        e0, ke, kc = st["cur"]
        bad, inacc, sec = st["bad"], st["inacc"], st["sec"]
        if verbose:
            print(f"  resuming decisions at {k0}/{T}", flush=True)
    else:
        rng = np.random.default_rng(cfg.seed)
        W = {name: np.full((T, len(lams_all) if full else 1, d), np.nan)
             for name, _, _, full in plan}
        eps0 = np.full(T, np.nan); kE = np.full(T, np.nan); kC = np.full(T, np.nan)
        lw_shrink = np.full(T, np.nan)
        e0 = ke = kc = np.nan
        bad = {name: 0 for name, *_ in plan}; inacc = dict(bad); sec = np.zeros(T)
        k0 = 0

    def store(name, k, j, w, status):
        inacc[name] += status == "optimal_inaccurate"
        if w is None or status not in ("optimal", "optimal_inaccurate"):
            bad[name] += 1
            w = W[name][k - 1, j] if k else np.ones(d) / d
        W[name][k, j] = clean(w)

    t0 = time.time()
    for k in range(k0, T):
        tk = time.time()
        f = fc[k]
        Z = f["Z"]
        if Z.shape[0] != N:
            Z = Z[-N:]
        Rsc = f["mu"] + f["sigma"] * Z
        if f["refit"] or k == 0:
            e0 = eps_base(Z, cfg.eps_bootstrap_B, cfg.eps_quantile, cfg.eps_mean_block, rng)
            if need_kappa:
                ke, kc = kappas_elliptical(np.median(f["nu"]), d, cfg.alpha, K=cfg.poss_mc_draws)
        eps0[k], kE[k], kC[k] = e0, ke, kc
        A, _, _ = possibility_cuts(Z, cfg.poss_gammas)
        Zlw, lw_shrink[k] = lw_residuals(Z) if cfg.include_lw else (None, np.nan)
        # drifted previous weights for the turnover penalty: last decision held over week i_k
        s_prev = Ssimple[fc[k - 1]["i"] + 1] if k else None

        for name, fam, kw, full in plan:
            lams = lams_all if full else np.array([lam_rep])
            if fam == "nw":
                nw.set_data(Rsc, f["sigma"], kw["scale"] * e0)
                for j, lam in enumerate(lams):
                    store(name, k, j, *nw.solve(lam))
            elif fam == "lw":
                nw.set_data(f["mu"] + f["sigma"] * Zlw, f["sigma"], 0.0)
                for j, lam in enumerate(lams):
                    store(name, k, j, *nw.solve(lam))
            elif fam == "nc":
                nc.set_data(Rsc, f["sigma"], 0.0)
                for j, lam in enumerate(lams):
                    store(name, k, j, *nc.solve(lam))
            elif fam in ("pbc", "pb"):
                mdl = pbc if fam == "pbc" else pb
                mdl.set_data(Rsc, A)
                for j, lam in enumerate(lams):
                    store(name, k, j, *mdl.solve(lam))
            elif fam == "pa":
                pa.set_data(f["mu"], f["sigma"], np.cov(Z, rowvar=False), ke, kc)
                for j, lam in enumerate(lams):
                    store(name, k, j, *pa.solve(lam))
            elif fam == "l2":
                l2.set_data(Rsc, f["sigma"], 0.0)
                store(name, k, 0, *l2.solve(lam_rep, kw["g"]))
            elif fam == "tn":
                wprev = drift(W[name][k - 1, 0], s_prev) if k else np.full(d, 1.0 / d)
                tn.set_data(Rsc, f["sigma"], 0.0)
                store(name, k, 0, *tn.solve(lam_rep, kw["tau"], wprev))
            else:
                raise ValueError(fam)
        sec[k] = time.time() - tk
        if verbose and (k % 50 == 0 or k == T - 1):
            el = time.time() - t0
            print(f"  decision {k+1}/{T}  {f['date'].date()}  eps0={e0:.3f}  "
                  f"{el:.0f}s this session, ~{el/(k-k0+1)*(T-k-1)/60:.1f} min left", flush=True)
        if ckpt is not None and (k + 1) % cfg.checkpoint_every == 0 and k + 1 < T:
            _save(ckpt, {"key": key, "k_next": k + 1, "W": W, "eps0": eps0, "kE": kE, "kC": kC,
                         "lw_shrink": lw_shrink, "rng_state": rng.bit_generator.state,
                         "cur": (e0, ke, kc), "bad": bad, "inacc": inacc, "sec": sec})
            if stop_after is not None and k + 1 >= stop_after:
                raise Interrupted(f"stopped after decision checkpoint {k + 1}")

    info = {"names": [p[0] for p in plan], "full_lambda": {p[0]: p[3] for p in plan},
            "lambdas": lams_all, "lambda_report": lam_rep,
            "dates": [f["date"] for f in fc], "eval_dates": [R.index[f["i"] + 1] for f in fc],
            "eps0": eps0, "kE": kE, "kC": kC, "lw_shrink": lw_shrink,
            "bad_solves": bad, "inaccurate_solves": inacc, "sec_per_decision": sec,
            "N": N, "d": d}
    return W, info
