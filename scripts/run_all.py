#!/usr/bin/env python
"""One-command reproduction of the MemAudit-Lite programmatic deliverables.

Order: data -> benchmark -> dense -> main -> ablation -> fullpool -> cost ->
stats -> figures -> tests -> report -> UI data -> consistency check.  Steps that need heavy models
or artefacts can be skipped; all steps are resumable.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)


def run(name: str, args: list[str], *, log, check: bool = True, cwd: Path = ROOT) -> int:
    cmd = [PY, *args]
    log.write(f"\n=== [{datetime.now(UTC).isoformat(timespec='seconds')}] {name} ===\n")
    log.write("$ " + " ".join(cmd) + "\n")
    log.flush()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    elapsed = time.perf_counter() - t0
    log.write(proc.stdout or "")
    log.write(f"[exit={proc.returncode} elapsed={elapsed:.1f}s]\n")
    log.flush()
    tail = "\n".join((proc.stdout or "").splitlines()[-8:])
    print(f"[{name}] exit={proc.returncode} {elapsed:.1f}s\n{tail}", flush=True)
    if check and proc.returncode != 0:
        raise SystemExit(f"step failed: {name} (exit {proc.returncode}); see logs/run_all.log")
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument("--skip-fullpool", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--quick", action="store_true", help="small smoke run (not for final results)")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    limit = args.limit
    if args.quick and limit is None:
        limit = 24

    log_path = LOGS / "run_all.log"
    t0 = time.perf_counter()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n\n######## MemAudit-Lite run_all {datetime.now(UTC).isoformat()} ########\n")
        if not args.skip_download:
            run("download_data", ["scripts/download_data.py"], log=log)
        run("build_benchmark", ["scripts/build_benchmark.py"], log=log)
        if not args.skip_dense and not args.quick:
            run("dense_contriever", ["scripts/run_dense.py", "--model", "contriever"], log=log)
            run("dense_bge_m3", ["scripts/run_dense.py", "--model", "bge_m3"], log=log)
        main_args = ["scripts/run_main_experiments.py"]
        abl_args = ["scripts/run_ablation.py"]
        full_args = ["scripts/run_fullpool.py"]
        if limit:
            main_args += ["--limit", str(limit)]
            abl_args += ["--limit", str(limit)]
            full_args += ["--limit", str(limit)]
        run("main_experiments", main_args, log=log)
        run("ablation", abl_args, log=log)
        if not args.skip_fullpool:
            run("fullpool", full_args, log=log)
        if not args.skip_dense and not args.quick:
            run("cost", ["scripts/run_cost.py"], log=log)
        run("stats", ["scripts/run_stats.py"], log=log)
        run("tables", ["scripts/make_tables.py"], log=log)
        run("figures", ["scripts/make_figures.py"], log=log)
        if not args.skip_tests:
            run(
                "tests",
                [
                    "-m",
                    "pytest",
                    "-q",
                    "--cov=mia_lite",
                    "--cov=app",
                    "--cov-report=json:results/report/coverage.json",
                    "--cov-report=term",
                    "--junitxml=results/report/junit.xml",
                ],
                log=log,
                check=True,
            )
        else:
            log.write("tests skipped; results/report/test_summary.json and coverage.json may be stale\n")
        if not args.skip_report:
            run("audit_sample", ["scripts/build_audit_sample.py"], log=log)
            run("build_report", ["scripts/build_report.py"], log=log)
        run("build_dashboard", ["scripts/build_dashboard.py"], log=log)
        if not args.quick and args.limit is None and not args.skip_report:
            run("check_repro", ["scripts/check_repro.py"], log=log, check=True)
    elapsed = time.perf_counter() - t0
    print(f"run_all complete in {elapsed:.1f}s; log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
