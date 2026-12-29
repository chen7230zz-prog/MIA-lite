#!/usr/bin/env python
"""Run alpha x half-life ablation, single-factor controls, and keyword variants."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mia_lite.experiment import DEFAULT_SEED, run_ablation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="data/processed/benchmark_primary.jsonl")
    parser.add_argument("--out", default="results/ablation")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[80, 200, 300, 500, 1000],
        help="Token budgets for the 25-cell grid",
    )
    args = parser.parse_args()
    result = run_ablation(
        args.benchmark,
        args.out,
        seed=args.seed,
        budgets=tuple(args.budgets),
        limit=args.limit,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
