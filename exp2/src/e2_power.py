"""Power of the Exp 1 Ledoit-Wolf HAC Sharpe-difference test (metrics.sharpe_diff_test, unchanged)
at the planned Exp 2 sample size. Pre-freeze check, no real data involved.

Two weekly return series with correlation rho, weekly vol 2%, annualised Sharpe of the comparator
0.55 (close to Exp 1 Nominal net 0.54) and a true annualised Sharpe difference dSR.
Rejection: one-sided (H_a: SR1 > SR2) at alpha/3 (Holm, worst case: the hypothesis has the smallest
p of the 3) and at alpha (Holm, best case: the other two are rejected too).

Run: python exp2/src/e2_power.py  ->  exp2/runs/power.csv
"""
from __future__ import annotations
import time

import numpy as np
import pandas as pd

import e2_paths
import metrics as M                         # Exp 1 (unchanged)
from e2_eval import one_sided_p


def simulate(T=3800, dsr_ann=0.15, rho=0.9, reps=500, sr_ann=0.55, vol=0.02, dist="normal",
             df=5, seed=1, alpha=0.05, n_hyp=3):
    rng = np.random.default_rng(seed)
    m2 = sr_ann / np.sqrt(52) * vol
    m1 = (sr_ann + dsr_ann) / np.sqrt(52) * vol
    C = np.linalg.cholesky(np.array([[1, rho], [rho, 1]]))
    rej_worst = rej_best = 0
    for _ in range(reps):
        e = rng.standard_normal((T, 2)) @ C.T
        if dist == "t":                     # common-scale multivariate t, unit variance
            g = rng.chisquare(df, (T, 1)) / df
            e = e / np.sqrt(g) * np.sqrt((df - 2) / df)
        x = np.array([m1, m2]) + vol * e
        diff, p2 = M.sharpe_diff_test(x[:, 0], x[:, 1])
        p = one_sided_p(diff, p2)
        rej_worst += p < alpha / n_hyp
        rej_best += p < alpha
    return rej_worst / reps, rej_best / reps


def main():
    rows = []
    t0 = time.time()
    grid = [(d, r, "normal") for d in (0.15, 0.10) for r in (0.8, 0.9, 0.95)]
    grid += [(0.15, 0.9, "t"), (0.10, 0.9, "t"), (0.0, 0.9, "normal")]      # tails; size check
    for k, (dsr, rho, dist) in enumerate(grid):
        pw, pb = simulate(dsr_ann=dsr, rho=rho, dist=dist, seed=100 + k)
        rows.append({"T": 3800, "dSharpe ann.": dsr, "rho": rho, "returns": dist if dist == "normal" else "t5",
                     "reps": 500, "power one-sided alpha/3 (Holm worst)": pw,
                     "power one-sided alpha (Holm best)": pb})
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(e2_paths.EXP2 / "runs" / "power.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
