#!/usr/bin/env python
"""Run lexical methods on the full candidate pool (>=200 candidates/query)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mia_lite.experiment import DEFAULT_SEED, run_fullpool


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="data/processed/benchmark_full.jsonl")
    parser.add_argument("--out", default="results/fullpool")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    manifest = run_fullpool(
        args.benchmark, args.out, seed=args.seed, limit=args.limit
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
