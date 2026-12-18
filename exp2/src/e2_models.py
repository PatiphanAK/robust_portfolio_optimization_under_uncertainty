"""Exp 2 models, built as subclasses of the unchanged Exp 1 CVXPY models (exp1/src/optimize.py).

All keep the Exp 1 objective  lambda*F1 + (1-lambda)*F2 + ridge*||w||^2  (lambda = 0: pure CVaR),
long-only, fully invested, DPP form (compiled once, re-solved with Clarabel).

  NominalCap   : Nominal (or Wasserstein) + w_i <= cap                     (M4; cap=None -> Exp 1)
  PossBCap     : Exp 1 Poss-B LP + w_i <= cap, still an LP                   (M3; cap=None -> Exp 1)
  NominalL2    : Nominal + g*||w||_2^2,   g a parameter                      (M5 grid)
  NominalTurn  : Nominal + tau*||w - w_prev||_1 via v >= +-(w - w_prev)      (M6 grid; w_prev = drifted)
  lw_scenarios : Ledoit-Wolf shrunk residual covariance -> rescaled residuals (M7)
"""
from __future__ import annotations
import numpy as np
import cvxpy as cp

import e2_paths  # noqa: F401
from optimize import NominalWass, PossB, SOLVER   # Exp 1 (unchanged)


def _add_constraints(model, extra):
    model.prob = cp.Problem(model.prob.objective, list(model.prob.constraints) + list(extra))


def _add_objective(model, term):
    model.prob = cp.Problem(cp.Minimize(model.prob.objective.args[0] + term), model.prob.constraints)


class NominalCap(NominalWass):
    """Exp 1 NominalWass with an optional max-weight cap (eps = 0 -> Nominal-cap)."""

    def __init__(self, N, d, alpha, ridge, cap=None):
        super().__init__(N, d, alpha, ridge)
        self.cap = cap
        if cap is not None:
            _add_constraints(self, [self.w <= cap])


class PossBCap(PossB):
    """Exp 1 Poss-B (nested alpha-cut LP dual) with an optional max-weight cap."""

    def __init__(self, N, d, K, b, alpha, ridge, cap=None):
        super().__init__(N, d, K, b, alpha, ridge)
        self.cap = cap
        if cap is not None:
            _add_constraints(self, [self.w <= cap])


class NominalL2(NominalWass):
    """Nominal + g * ||w||_2^2 (on top of the Exp 1 ridge). Call set_data(Rsc, sigma, 0.0)."""

    def __init__(self, N, d, alpha, ridge):
        super().__init__(N, d, alpha, ridge)
        self.g = cp.Parameter(nonneg=True)
        _add_objective(self, self.g * cp.sum_squares(self.w))

    def solve(self, lam, g=0.0):
        self.g.value = float(g)
        return super().solve(lam)


class NominalTurn(NominalWass):
    """Nominal + tau * ||w - w_prev||_1, the L1 term written with linear constraints:
    v >= w - w_prev, v >= w_prev - w, objective + tau * sum(v)."""

    def __init__(self, N, d, alpha, ridge):
        super().__init__(N, d, alpha, ridge)
        self.tau = cp.Parameter(nonneg=True)
        self.wp = cp.Parameter(d)
        v = cp.Variable(d)
        _add_constraints(self, [v >= self.w - self.wp, v >= self.wp - self.w])
        _add_objective(self, self.tau * cp.sum(v))

    def solve(self, lam, tau=0.0, wprev=None):
        self.tau.value = float(tau)
        self.wp.value = np.asarray(wprev, float)
        return super().solve(lam)


def drift(w, simple_ret):
    """Weights after one week of returns, renormalised (as in exp1 realized_returns)."""
    x = np.asarray(w) * (1 + np.asarray(simple_ret))
    return x / x.sum()


# ---------------------------------------------------------------- Ledoit-Wolf (M7)
def ledoit_wolf_cov(X):
    """Ledoit & Wolf (2004) shrinkage towards mu*I (same formula as sklearn.covariance.LedoitWolf,
    1/n normalisation, data centred). Returns (shrunk covariance, shrinkage, empirical covariance)."""
    X = np.asarray(X, float)
    n, p = X.shape
    Xc = X - X.mean(0)
    emp = Xc.T @ Xc / n
    X2 = Xc ** 2
    tr = X2.sum(0) / n
    mu = tr.sum() / p
    beta_ = float(np.sum(X2.T @ X2))
    delta_ = float(np.sum((Xc.T @ Xc) ** 2)) / n ** 2
    beta = (beta_ / n - delta_) / (p * n)
    delta = (delta_ - 2 * mu * tr.sum() + p * mu ** 2) / p
    beta = min(beta, delta)
    shrink = 0.0 if beta == 0 else beta / delta
    return (1 - shrink) * emp + shrink * mu * np.eye(p), float(shrink), emp


def lw_residuals(Z):
    """Rescale the joint residuals so that their (1/n) covariance equals the Ledoit-Wolf estimate;
    the residual mean and the scenario count are kept."""
    m = Z.mean(0)
    S_lw, shrink, emp = ledoit_wolf_cov(Z)
    p = Z.shape[1]
    L = np.linalg.cholesky(emp + 1e-12 * np.eye(p))
    Llw = np.linalg.cholesky(S_lw + 1e-12 * np.eye(p))
    T = np.linalg.solve(L.T, Llw.T).T        # = Llw @ inv(L)  ->  (Z-m) T' has covariance S_lw
    return m + (Z - m) @ T.T, shrink


__all__ = ["NominalCap", "PossBCap", "NominalL2", "NominalTurn", "drift", "ledoit_wolf_cov",
           "lw_residuals", "SOLVER"]
