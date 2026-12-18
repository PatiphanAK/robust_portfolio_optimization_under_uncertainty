"""Exp 2 pipeline: data -> forecasts -> decisions -> evaluation -> exp2/runs/<tag>/.

Called by exp2/exp2.ipynb (entry point) or from the shell:
  python exp2/src/e2_pipeline.py --source synthetic --quick
Long runs resume from checkpoints in <out>/cache/ when re-run with the same settings and data.

Sources: french12 / french30 (confirmatory: only after the config is frozen), yahoo (Exp 1
sample, replication only), synthetic (code test only, never report).
"""
from __future__ import annotations
import argparse
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import e2_paths
from e2_config import CFG2, Config2
from e2_data import load_returns, data_hash
from e2_backtest import run_forecasts_ckpt, run_backtest2, _save
from e2_eval import evaluate

RUNS = e2_paths.EXP2 / "runs"


def git_state():
    try:
        c = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=e2_paths.ROOT,
                                    stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "exp1", "exp2/src",
                                         "exp2/exp2.py", "exp2/exp2.ipynb"], cwd=e2_paths.ROOT,
                                        stderr=subprocess.DEVNULL).decode().strip()
        return c, bool(dirty)
    except Exception:
        return "not-a-git-repo", True


def make_config(source="french12", quick=False, run_front=False, cap=CFG2.cap, **kw) -> Config2:
    return CFG2.replace(source=source, run_front=bool(run_front), cap=float(cap),
                        max_decisions=150 if quick else None, **kw)


def _fmt_tex(df, path, fmt="%.3f"):
    path.write_text(df.to_latex(float_format=lambda x: fmt % x, escape=True, na_rep="--"))


def run(cfg: Config2, out: Path | None = None, refresh=False, synthetic_weeks=600,
        synthetic_d=12, verbose=True, stop_after: int | None = None, boot=True):
    t_start = time.time()
    R, meta = load_returns(cfg, refresh=refresh, synthetic_weeks=synthetic_weeks,
                           synthetic_d=synthetic_d)
    if cfg.max_decisions is not None:
        R = R.iloc[: cfg.train_window + cfg.max_decisions]
    dh = data_hash(R)
    fp = cfg.fingerprint()
    tag = f"{cfg.source}{'_quick' if cfg.max_decisions else ''}{'_front' if cfg.run_front else ''}_{fp}"
    out = Path(out) if out is not None else RUNS / tag
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    base = cfg.base_cfg(R.columns)
    if verbose:
        print(f"[exp2] source={cfg.source} config={fp} data={dh} weekly returns {R.shape} "
              f"{R.index[0].date()} .. {R.index[-1].date()} -> {out}", flush=True)

    # forecasts: keyed by data + forecast settings only (cap / models do not refit GARCH)
    fkey = f"fc_{dh}_{cfg.train_window}_{cfg.refit_every}_{cfg.scale:g}"
    fpath = cache / f"{fkey}.pkl"
    t0 = time.time()
    if fpath.exists():
        with open(fpath, "rb") as fh:
            fc, n_fail = pickle.load(fh)
    else:
        print("[1/3] AR(1)-GARCH(1,1)-t forecasts", flush=True)
        fc, n_fail = run_forecasts_ckpt(R, base, cache / f"{fkey}.ckpt.pkl", fkey,
                                        cfg.checkpoint_every, verbose, stop_after)
        _save(fpath, (fc, n_fail))
        (cache / f"{fkey}.ckpt.pkl").unlink(missing_ok=True)       # superseded by the final cache
    t_fc = time.time() - t0

    # decisions: keyed by config fingerprint + data
    key = f"w_{fp}_{dh}"
    wpath = cache / f"{key}.pkl"
    t0 = time.time()
    if wpath.exists():
        with open(wpath, "rb") as fh:
            W, info = pickle.load(fh)
    else:
        print("[2/3] portfolio decisions", flush=True)
        W, info = run_backtest2(R, fc, cfg, cache / f"{key}.ckpt.pkl", key, verbose, stop_after)
        _save(wpath, (W, info))
        (cache / f"{key}.ckpt.pkl").unlink(missing_ok=True)
    t_bt = time.time() - t0

    print("[3/3] evaluation", flush=True)
    res = evaluate(R, fc, W, info, cfg, base, boot=boot)
    t_ev = time.time() - t0 - t_bt

    # ------------------------------------------------------------ save
    res["table"].to_csv(out / "table_perf.csv")
    res["hypotheses"].to_csv(out / "table_hypotheses.csv")
    res["regimes"].to_csv(out / "table_regimes.csv", index=False)
    res["tuning"].to_csv(out / "tuning_choices.csv", index=False)
    if res["ci_vs_nominal"] is not None:
        res["ci_vs_nominal"].to_csv(out / "table_ci_vs_nominal.csv")
    if res["front"] is not None:
        res["front"].to_csv(out / "table_front_hv.csv")
    num = res["table"].drop(columns=["Group", "ID"]).astype(float)
    _fmt_tex(num, out / "table_perf.tex", "%.3f")
    _fmt_tex(res["hypotheses"].drop(columns=["reject at family alpha"]), out / "table_hypotheses.tex", "%.4f")
    pd.DataFrame({"date": pd.DatetimeIndex(info["dates"]), "eps0": info["eps0"],
                  "lw_shrinkage": info["lw_shrink"], "sec": info["sec_per_decision"]}
                 ).to_csv(out / "decision_log.csv", index=False)
    commit, dirty = git_state()
    run_meta = {"config_fingerprint": fp, "data_hash": dh, "git_commit": commit,
                "git_dirty_code": dirty, "config": cfg.as_dict(), "data": meta,
                "confirmatory": cfg.source in ("french12", "french30") and cfg.max_decisions is None,
                "weeks": int(R.shape[0]), "assets": list(map(str, R.columns)),
                "decisions": len(fc), "oos_first": str(pd.Timestamp(info["eval_dates"][0]).date()),
                "oos_last": str(pd.Timestamp(info["eval_dates"][-1]).date()),
                "scenarios_N": info["N"], "garch_fit_failures": int(n_fail),
                "bad_solves": info["bad_solves"], "inaccurate_solves": info["inaccurate_solves"],
                "best_regulariser_H2": res["best_regulariser"],
                "corr_net_M0_M1": res["corr_net_M0_M1"],
                "seconds": {"forecasts": t_fc, "decisions": t_bt, "evaluation": t_ev,
                            "total": time.time() - t_start,
                            "mean_sec_per_decision": float(np.mean(info["sec_per_decision"]))}}
    (out / "run_meta.json").write_text(json.dumps(run_meta, indent=2, default=str))
    res.update({"R": R, "fc": fc, "W": W, "info": info, "out": out, "meta": run_meta, "cfg": cfg})
    if verbose:
        print(f"saved to {out}  ({run_meta['seconds']['total']:.0f}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="french12", choices=["french12", "french30", "yahoo", "synthetic"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--front", action="store_true")
    ap.add_argument("--cap", type=float, default=CFG2.cap)
    ap.add_argument("--out", default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--synthetic-weeks", type=int, default=600)
    ap.add_argument("--synthetic-d", type=int, default=12)
    ap.add_argument("--checkpoint-every", type=int, default=CFG2.checkpoint_every)
    ap.add_argument("--no-boot", action="store_true")
    a = ap.parse_args()
    cfg = make_config(a.source, a.quick, a.front, a.cap, checkpoint_every=a.checkpoint_every)
    res = run(cfg, Path(a.out) if a.out else None, a.refresh, a.synthetic_weeks, a.synthetic_d,
              boot=not a.no_boot)
    pd.set_option("display.width", 220)
    print(res["hypotheses"].round(4))
    print(res["table"].drop(columns=["Group"]).round(3))


if __name__ == "__main__":
    main()
