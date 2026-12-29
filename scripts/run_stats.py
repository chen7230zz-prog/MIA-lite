#!/usr/bin/env python
"""Run paired Wilcoxon tests, effect sizes, bootstrap CIs and Holm correction."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mia_lite.analysis import compute_stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-query", default="results/main/per_query.csv")
    parser.add_argument("--out", default="results/stats")
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260101)
    args = parser.parse_args()
    summary = compute_stats(
        args.per_query,
        args.out,
        primary_budget=args.budget,
        primary_k=args.top_k,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
