"""T5 smoke test of the full Exp 2 pipeline on SYNTHETIC data, with real kill-and-resume.

1. uninterrupted run                                   -> <out>/A
2. same run, SIGKILL during forecasts, rerun, SIGKILL during decisions, rerun to the end -> <out>/B
3. every result table of A and B must be byte-identical.
Run: python exp2/src/e2_smoke_resume.py [--weeks 560] [--out exp2/runs/smoke_resume]
"""
from __future__ import annotations
import argparse
import filecmp
import json
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path

import e2_paths

PIPE = str(e2_paths.E2_SRC / "e2_pipeline.py")


def cmd(out, weeks, every):
    return [sys.executable, PIPE, "--source", "synthetic", "--synthetic-weeks", str(weeks),
            "--checkpoint-every", str(every), "--out", str(out)]


def ckpt_progress(cache: Path, prefix: str):
    best = 0
    for p in cache.glob(f"{prefix}*.ckpt.pkl"):
        try:
            with open(p, "rb") as fh:
                best = max(best, pickle.load(fh)["k_next"])
        except Exception:
            pass
    return best


def run_and_kill(c, log, cache, prefix, at, timeout=3600):
    with open(log, "a") as fh:
        p = subprocess.Popen(c, stdout=fh, stderr=subprocess.STDOUT)
        t0 = time.time()
        while p.poll() is None and time.time() - t0 < timeout:
            if ckpt_progress(cache, prefix) >= at:
                os.kill(p.pid, signal.SIGKILL)
                p.wait()
                fh.write(f"\n### SIGKILL after {prefix} checkpoint >= {at}\n"); fh.flush()
                return True
            time.sleep(0.5)
    raise RuntimeError(f"process ended before the {prefix} checkpoint {at} (rc={p.returncode})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=560)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--out", default=str(e2_paths.EXP2 / "runs" / "smoke_resume"))
    a = ap.parse_args()
    out = Path(a.out)
    A, B = out / "A", out / "B"
    for d in (A, B):
        d.mkdir(parents=True, exist_ok=True)
    report = {}
    t0 = time.time()
    rA = subprocess.run(cmd(A, a.weeks, a.every), stdout=open(out / "A.log", "w"), stderr=subprocess.STDOUT)
    report["A_returncode"] = rA.returncode
    report["A_seconds"] = round(time.time() - t0, 1)

    logB = out / "B.log"
    logB.write_text("")
    (B / "cache").mkdir(exist_ok=True)
    run_and_kill(cmd(B, a.weeks, a.every), logB, B / "cache", "fc_", 2 * a.every)
    run_and_kill(cmd(B, a.weeks, a.every), logB, B / "cache", "w_", 3 * a.every)
    with open(logB, "a") as fh:
        rB = subprocess.run(cmd(B, a.weeks, a.every), stdout=fh, stderr=subprocess.STDOUT)
    txt = logB.read_text()
    report["B_returncode"] = rB.returncode
    report["B_killed_twice"] = txt.count("### SIGKILL") == 2
    report["B_resumed_forecasts"] = "resuming forecasts at" in txt
    report["B_resumed_decisions"] = "resuming decisions at" in txt

    files = sorted(p.name for p in A.glob("*.csv") if p.name != "decision_log.csv") + \
        ["table_perf.tex", "table_hypotheses.tex"]
    same = {f: filecmp.cmp(A / f, B / f, shallow=False) for f in files}
    # decision_log: compare all columns except the timing column
    import pandas as pd
    la, lb = pd.read_csv(A / "decision_log.csv"), pd.read_csv(B / "decision_log.csv")
    same["decision_log.csv (without timing)"] = la.drop(columns="sec").equals(lb.drop(columns="sec"))
    ma, mb = json.loads((A / "run_meta.json").read_text()), json.loads((B / "run_meta.json").read_text())
    for k in ("config_fingerprint", "data_hash", "bad_solves", "decisions"):
        same[f"run_meta.{k}"] = ma[k] == mb[k]
    report["identical"] = same
    report["PASS"] = bool(rA.returncode == 0 and rB.returncode == 0 and report["B_killed_twice"]
                          and report["B_resumed_forecasts"] and report["B_resumed_decisions"]
                          and all(same.values()))
    report["timing_A"] = ma["seconds"]
    report["decisions"] = ma["decisions"]
    (out / "smoke_resume_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["PASS"] else 1)


if __name__ == "__main__":
    main()
