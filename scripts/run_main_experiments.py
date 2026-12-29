#!/usr/bin/env python
"""Run the 5-fold main comparison experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mia_lite.experiment import DEFAULT_SEED, run_main_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="data/processed/benchmark_primary.jsonl")
    parser.add_argument("--out", default="results/main")
    parser.add_argument("--dense-dir", default="results/dense")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tuner", choices=["cv", "fixed"], default="cv")
    args = parser.parse_args()
    result = run_main_experiment(
        args.benchmark,
        args.out,
        dense_dir=args.dense_dir,
        n_folds=args.folds,
        seed=args.seed,
        limit=args.limit,
        tuner=args.tuner,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
