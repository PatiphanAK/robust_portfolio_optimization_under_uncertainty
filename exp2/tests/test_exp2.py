"""Exp 2 tests (small synthetic data, no network). Run from the repo root:
    OMP_NUM_THREADS=2 pytest exp2/tests -q
The Exp 1 checks (tests.py, verification/run_all.py, test_data.py) are run as well, unchanged.
"""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cvxpy as cp
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import e2_paths  # noqa: E402,F401
from config import CFG as EXP1_CFG  # noqa: E402
import data as D  # noqa: E402
from forecast import run_forecasts  # noqa: E402
from ambiguity import possibility_cuts  # noqa: E402
from optimize import NominalWass, PossB, clean, SOLVER  # noqa: E402
from e2_config import CFG2, Config2  # noqa: E402
from e2_models import NominalCap, PossBCap, NominalL2, NominalTurn, lw_residuals, ledoit_wolf_cov  # noqa: E402
from e2_backtest import run_backtest2, run_forecasts_ckpt, Interrupted, grid_names  # noqa: E402
from e2_eval import tune_choices, evaluate, one_sided_p  # noqa: E402
from e2_data import parse_french_daily, french_weekly_log_returns, DataError  # noqa: E402

EXP1_SRC = e2_paths.EXP1_SRC
D_ASSETS = 5
EXTRA = 24                    # decisions in the mini backtests

# light settings for speed; everything else as the Exp 2 config
TCFG = CFG2.replace(source="synthetic", eps_bootstrap_B=10, poss_mc_draws=20_000,
                    tune_every=6, tune_lookback=6, checkpoint_every=5)


def synth(n_weeks, seed=3, d=D_ASSETS):
    base = TCFG.base_cfg([f"S{j}" for j in range(d)])
    return D.synthetic_returns(base, n_weeks=n_weeks, seed=seed), base


@pytest.fixture(scope="module")
def mini():
    R, base = synth(TCFG.train_window + EXTRA)
    fc, _ = run_forecasts_ckpt(R, base, verbose=False)
    return R, base, fc


@pytest.fixture(scope="module")
def scen(mini):
    R, base, fc = mini
    f = fc[3]
    Z = f["Z"]
    return dict(Z=Z, mu=f["mu"], sig=f["sigma"], Rsc=f["mu"] + f["sigma"] * Z, N=Z.shape[0], d=Z.shape[1])


def nominal_reference(Rsc, alpha, lam, ridge):
    """Independent textbook mean-CVaR LP (not the Exp 1 class)."""
    N, d = Rsc.shape
    w = cp.Variable(d, nonneg=True); eta = cp.Variable(); u = cp.Variable(N, nonneg=True)
    L = -Rsc @ w
    obj = lam * cp.sum(L) / N + (1 - lam) * (eta + cp.sum(u) / (alpha * N)) + ridge * cp.sum_squares(w)
    cp.Problem(cp.Minimize(obj), [cp.sum(w) == 1, u >= L - eta]).solve(solver=SOLVER)
    return clean(w.value)


LAMS = (0.0, 0.3, 0.5, 1.0)


# ---------------------------------------------------------------- 1. Wasserstein eps = 0 == Nominal
def test_wasserstein_eps0_equals_nominal(scen):
    nw = NominalWass(scen["N"], scen["d"], 0.05, 1e-6)
    nw.set_data(scen["Rsc"], scen["sig"], 0.0)
    for lam in LAMS:
        w, st = nw.solve(lam)
        assert st == "optimal"
        np.testing.assert_allclose(clean(w), nominal_reference(scen["Rsc"], 0.05, lam, 1e-6), atol=2e-5)


def test_backtest_wass_scale0_is_nominal(mini):
    R, base, fc = mini
    cfg = TCFG.replace(eps_scales=(0.0, 0.2), include_appendix=False, include_lw=False)
    W, _ = run_backtest2(R, fc[:6], cfg, verbose=False)
    np.testing.assert_array_equal(W["Wass x0"], W["Nominal"])


# ---------------------------------------------------------------- 2. Poss-B cap 1.0 == Exp 1 Poss-B
def test_possb_cap1_equals_exp1_possb(scen):
    A, b, _ = possibility_cuts(scen["Z"], CFG2.poss_gammas)
    b = 1 - np.array(CFG2.poss_gammas)
    ref = PossB(scen["N"], scen["d"], len(b), b, 0.05, 1e-6); ref.set_data(scen["Rsc"], A)
    for cap in (1.0, None):
        m = PossBCap(scen["N"], scen["d"], len(b), b, 0.05, 1e-6, cap=cap); m.set_data(scen["Rsc"], A)
        for lam in LAMS:
            w0, s0 = ref.solve(lam); v0 = ref.prob.value
            w1, s1 = m.solve(lam); v1 = m.prob.value
            assert s0 == s1 == "optimal"
            assert abs(v0 - v1) < 1e-7
            np.testing.assert_allclose(clean(w1), clean(w0), atol=1e-4)


def test_nominal_cap1_equals_nominal(scen):
    ref = NominalWass(scen["N"], scen["d"], 0.05, 1e-6); ref.set_data(scen["Rsc"], scen["sig"], 0.0)
    m = NominalCap(scen["N"], scen["d"], 0.05, 1e-6, cap=1.0); m.set_data(scen["Rsc"], scen["sig"], 0.0)
    for lam in LAMS:
        np.testing.assert_allclose(clean(m.solve(lam)[0]), clean(ref.solve(lam)[0]), atol=1e-5)


# ---------------------------------------------------------------- 3. caps, long-only, fully invested
def test_caps_respected_and_simplex(mini):
    R, base, fc = mini
    cap = 0.3                                   # tighter than the default so that it binds
    cfg = TCFG.replace(cap=cap, run_front=True)
    W, info = run_backtest2(R, fc[:8], cfg, verbose=False)
    assert all(v == 0 for v in info["bad_solves"].values())
    for name, Wm in W.items():
        assert not np.isnan(Wm).any(), name
        assert Wm.min() >= 0, name
        np.testing.assert_allclose(Wm.sum(-1), 1.0, atol=1e-9)
    for name in ("Poss-B-cap", "Nominal-cap"):
        assert W[name].max() <= cap + 1e-6, (name, W[name].max())
    # the cap is active somewhere, otherwise the check above would be empty
    assert max(W["Nominal"].max(), W["Poss-B"].max()) > cap + 1e-3


# ---------------------------------------------------------------- 4. tau = 0 / g = 0 == Nominal
def test_turnover_tau0_equals_nominal(scen):
    ref = NominalWass(scen["N"], scen["d"], 0.05, 1e-6); ref.set_data(scen["Rsc"], scen["sig"], 0.0)
    tn = NominalTurn(scen["N"], scen["d"], 0.05, 1e-6); tn.set_data(scen["Rsc"], scen["sig"], 0.0)
    wp = np.random.default_rng(1).dirichlet(np.ones(scen["d"]))
    for lam in LAMS:
        w0 = clean(ref.solve(lam)[0]); v0 = ref.prob.value
        w1, st = tn.solve(lam, 0.0, wp)
        assert st == "optimal" and abs(tn.prob.value - v0) < 1e-7
        np.testing.assert_allclose(clean(w1), w0, atol=1e-5)


def test_turnover_penalty_value_and_effect(scen):
    tn = NominalTurn(scen["N"], scen["d"], 0.05, 1e-6); tn.set_data(scen["Rsc"], scen["sig"], 0.0)
    wp = np.full(scen["d"], 1.0 / scen["d"])
    w_small = clean(tn.solve(0.5, 1e-4, wp)[0])
    w_big = clean(tn.solve(0.5, 10.0, wp)[0])
    assert np.abs(w_big - wp).sum() <= np.abs(w_small - wp).sum() + 1e-9
    np.testing.assert_allclose(w_big, wp, atol=1e-5)          # huge tau -> no trade


def test_l2_g0_equals_nominal(scen):
    ref = NominalWass(scen["N"], scen["d"], 0.05, 1e-6); ref.set_data(scen["Rsc"], scen["sig"], 0.0)
    l2 = NominalL2(scen["N"], scen["d"], 0.05, 1e-6); l2.set_data(scen["Rsc"], scen["sig"], 0.0)
    for lam in LAMS:
        np.testing.assert_allclose(clean(l2.solve(lam, 0.0)[0]), clean(ref.solve(lam)[0]), atol=1e-5)
    hhi = [np.sum(clean(l2.solve(0.5, g)[0]) ** 2) for g in (0.0, 1e-2, 1.0)]
    assert hhi[0] >= hhi[1] - 1e-9 >= hhi[2] - 2e-9               # more L2 -> more diversified


# ---------------------------------------------------------------- 5. tuning uses only past data
def test_tuning_rule_past_only_unit():
    rng = np.random.default_rng(0)
    net = rng.normal(0.001, 0.02, (300, 7)) + np.linspace(0, 0.004, 7)[None, :] * rng.normal(size=(300, 1))
    base = tune_choices(net, 52, 52, 3)
    assert (base[:52] == 3).all()
    for k0 in (52, 100, 104, 156, 250):
        net2 = net.copy()
        net2[k0:] = rng.normal(0, 0.05, net2[k0:].shape) + rng.permutation(7) * 0.01
        alt = tune_choices(net2, 52, 52, 3)
        assert (alt[:k0 + 1] == base[:k0 + 1]).all()          # choice at k uses rows < k only
    # choices only change on the 52-week schedule
    ch = np.flatnonzero(np.diff(base)) + 1
    assert all((c - 52) % 52 == 0 for c in ch)


def test_tuning_rule_past_only_end_to_end(mini):
    """Perturb the returns after decision k0's information set; every choice up to k0 is unchanged."""
    R, base, fc = mini
    cfg = TCFG.replace(include_appendix=False, include_lw=False)
    T = 20
    W, info = run_backtest2(R, fc[:T], cfg, verbose=False)
    res = evaluate(R, fc[:T], W, info, cfg, base, boot=False)
    k0 = 13
    i0 = fc[k0]["i"]                                            # data known at decision k0: rows <= i0
    R2 = R.copy()
    R2.iloc[i0 + 1:] = -R2.iloc[i0 + 1:] * 3 + 0.01
    fc2, _ = run_forecasts_ckpt(R2, base, verbose=False)
    W2, info2 = run_backtest2(R2, fc2[:T], cfg, verbose=False)
    res2 = evaluate(R2, fc2[:T], W2, info2, cfg, base, boot=False)
    for n in sum(grid_names(cfg), []):
        np.testing.assert_array_equal(W[n][:k0 + 1], W2[n][:k0 + 1])
    a, b = res["tuning"], res2["tuning"]
    pd.testing.assert_frame_equal(a.iloc[:k0 + 1], b.iloc[:k0 + 1])
    t0 = grid_names(cfg)[1][0]
    assert not np.array_equal(W[t0][k0 + 1:], W2[t0][k0 + 1:])


# ---------------------------------------------------------------- Ledoit-Wolf scenarios (M7)
def test_ledoit_wolf_residuals(scen):
    Z = scen["Z"]
    S_lw, s, emp = ledoit_wolf_cov(Z)
    assert 0 <= s <= 1
    Zlw, s2 = lw_residuals(Z)
    Xc = Zlw - Zlw.mean(0)
    np.testing.assert_allclose(Xc.T @ Xc / len(Z), S_lw, atol=1e-8)
    np.testing.assert_allclose(Zlw.mean(0), Z.mean(0), atol=1e-12)
    assert np.all(np.linalg.eigvalsh(S_lw) > 0)


def test_ledoit_wolf_vs_sklearn(scen):
    sk = pytest.importorskip("sklearn.covariance")       # optional cross-check (not a dependency)
    np.testing.assert_allclose(sk.LedoitWolf().fit(scen["Z"]).covariance_,
                               ledoit_wolf_cov(scen["Z"])[0], atol=1e-10)


# ---------------------------------------------------------------- checkpoint / resume
def test_forecasts_ckpt_equal_exp1_run_forecasts(mini):
    R, base, fc = mini
    ref = run_forecasts(R, base, verbose=False)
    assert len(ref) == len(fc)
    for a, b in zip(ref, fc):
        assert a["i"] == b["i"] and a["refit"] == b["refit"]
        for k in ("mu", "sigma", "Z", "nu"):
            np.testing.assert_array_equal(a[k], b[k])


def test_checkpoint_resume_identical(mini, tmp_path):
    R, base, fc = mini
    cfg = TCFG.replace(include_appendix=True, include_lw=True)
    T = 12
    full, info_full = run_backtest2(R, fc[:T], cfg, verbose=False)
    ck = tmp_path / "dec.ckpt.pkl"
    with pytest.raises(Interrupted):
        run_backtest2(R, fc[:T], cfg, ck, key="k1", verbose=False, stop_after=5)
    assert ck.exists()
    res, info = run_backtest2(R, fc[:T], cfg, ck, key="k1", verbose=False)
    for n in full:
        np.testing.assert_array_equal(res[n], full[n])
    np.testing.assert_array_equal(info["eps0"], info_full["eps0"])
    # a checkpoint with another key is ignored (fresh start, same result)
    res3, _ = run_backtest2(R, fc[:T], cfg, ck, key="other", verbose=False)
    np.testing.assert_array_equal(res3["Nominal"], full["Nominal"])
    # forecasts: interrupt + resume == uninterrupted
    fck = tmp_path / "fc.ckpt.pkl"
    with pytest.raises(Interrupted):
        run_forecasts_ckpt(R, base, fck, "f", every=5, verbose=False, stop_after=10)
    fc2, _ = run_forecasts_ckpt(R, base, fck, "f", every=5, verbose=False)
    for a, b in zip(fc, fc2):
        np.testing.assert_array_equal(a["Z"], b["Z"]); np.testing.assert_array_equal(a["mu"], b["mu"])


# ---------------------------------------------------------------- data loader (offline)
FRENCH_TXT = """This file was created using the 202510 CRSP database.
The portfolios are constructed at the end of June.
Missing data are indicated by -99.99 or -999.

  Average Value Weighted Returns -- Daily
         ,NoDur ,Durbl ,Money
19260701,   1.00,   0.50,  -0.20
19260702,  -0.50,   1.00,   0.10
19260706,   0.20,   0.20,   0.20
19260707,   0.10,  -0.10,   0.00
19260708,   0.30,   0.30,   0.30
19260709,   0.40,   0.10,  -0.10

  Average Equal Weighted Returns -- Daily
         ,NoDur ,Durbl ,Money
19260701,   9.00,   9.00,   9.00
"""


def test_french_parser_and_weekly_compounding():
    d = parse_french_daily(FRENCH_TXT)
    assert list(d.columns) == ["NoDur", "Durbl", "Money"] and len(d) == 6
    assert d.loc["1926-07-01", "NoDur"] == pytest.approx(0.01)      # VW table, not EW
    wk = french_weekly_log_returns(d, "1926-07-01", "1926-07-09", verbose=False)
    assert list(wk.index.strftime("%Y-%m-%d")) == ["1926-07-02", "1926-07-09"]
    exp = np.log(1.01) + np.log(0.995)
    assert wk.iloc[0, 0] == pytest.approx(exp)
    exp2 = np.log((1.002) * (1.001) * (1.003) * (1.004))
    assert wk.iloc[1, 0] == pytest.approx(exp2)
    # a trailing partial week after `end` is dropped
    assert french_weekly_log_returns(d, "1926-07-01", "1926-07-07", verbose=False).index[-1] \
        == pd.Timestamp("1926-07-02")
    bad = FRENCH_TXT.replace("19260706,   0.20", "19260706, -99.99")
    with pytest.raises(DataError):
        french_weekly_log_returns(parse_french_daily(bad), "1926-07-01", "1926-07-09", verbose=False)


# ---------------------------------------------------------------- tests and config of Exp 1
def test_one_sided_p():
    assert one_sided_p(0.1, 0.04) == pytest.approx(0.02)
    assert one_sided_p(-0.1, 0.04) == pytest.approx(0.98)


def test_exp1_config_untouched_and_base_cfg():
    assert EXP1_CFG.fingerprint() == "813f008d8d"                  # documented Exp 1 fingerprint
    yb = CFG2.replace(source="yahoo").base_cfg(EXP1_CFG.tickers)
    assert yb == EXP1_CFG                                          # replication uses Exp 1 settings


@pytest.mark.parametrize("script", ["tests.py", "verification/run_all.py", "test_data.py"])
def test_exp1_checks_pass(script):
    p = subprocess.run([sys.executable, script], cwd=EXP1_SRC, capture_output=True, text=True,
                       timeout=1800)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


# ---------------------------------------------------------------- RUN_FRONT does not change lambda = 0.5
def test_run_front_leaves_report_lambda_unchanged(mini):
    """Cold solves: the lambda = 0.5 portfolios (and so H1-H3) are the same with or without the front."""
    R, base, fc = mini
    cfg = TCFG.replace(include_lw=True, include_appendix=True)
    W0, i0 = run_backtest2(R, fc[:6], cfg, verbose=False)
    W1, i1 = run_backtest2(R, fc[:6], cfg.replace(run_front=True), verbose=False)
    j = list(np.round(i1["lambdas"], 10)).index(0.5)
    for n in W0:
        got = W1[n][:, j] if i1["full_lambda"][n] else W1[n][:, 0]
        np.testing.assert_array_equal(got, W0[n][:, 0])
