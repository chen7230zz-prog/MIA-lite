#!/usr/bin/env python
"""Build the MemAudit-Lite benchmark from raw files under ``data/raw``.

Usage (from the workspace root, project venv):

    python scripts/build_benchmark.py
    python scripts/build_benchmark.py --seed 20261229 --target-tokens 64

Outputs (all reproducible from raw files, no network):
    data/processed/benchmark_primary.jsonl   200 queries x 20 candidates = 4000 pairs
    data/processed/benchmark_full.jsonl      200 queries, full pool (>=200 candidates/query)
    data/processed/benchmark_stats.json      composition, pools, labels, recipe, raw SHA-256
    data/processed/composition.csv / .md     per-dataset x type composition tables
    data/labels/annotation_queue.jsonl       blind queue (no labels / evidence ids / answers)
    data/labels/annotation_template.csv      double-annotation template (A/B/adjudicated)
    data/labels/silver_labels.csv            silver labels + reasons for comparison
    data/manifests/datasets.json             provenance, licenses (verified), raw SHA-256
    data/manifests/build_manifest.json       output SHA-256 and key counts
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mia_lite.data.benchmark import (
    DEFAULT_SEED,
    BuildConfig,
    build_benchmark,
)

DATASETS = ("longmemeval", "locomo", "perltqa")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build the MemAudit-Lite benchmark.")
    parser.add_argument("--root", default=str(ROOT), help="workspace root (default: repo root)")
    parser.add_argument("--raw-dir", default=None, help="raw data dir (default: <root>/data/raw)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target-tokens", type=int, default=64)
    parser.add_argument(
        "--min-pool-size",
        type=int,
        default=200,
        help="minimum candidates per query; fallback targets 48/36/32 are tried before deviating",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(DATASETS),
        help="datasets to build (default: all three; partial builds are for debugging only)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = BuildConfig(seed=args.seed, target_tokens=args.target_tokens, min_pool_size=args.min_pool_size)
    started = time.time()
    print("[build] loading raw files and building benchmark ...", flush=True)
    stats = build_benchmark(
        root=args.root,
        config=config,
        datasets=tuple(args.datasets),
        raw_dir=args.raw_dir,
    )
    elapsed = time.time() - started

    primary = stats["primary"]
    full = stats["full"]
    pool = stats["candidate_pool"]
    print("\n=== MemAudit-Lite benchmark build summary ===")
    print(f"seed={stats['seed']}  label_policy={stats['label_policy']}  tokenizer={stats['chunking']['tokenizer']['mode']}/{stats['chunking']['tokenizer']['encoding']}")
    print(f"chunk target={stats['chunking']['target_tokens']} tokens; fallbacks={stats['chunking']['fallback_targets']}; min pool={stats['chunking']['min_pool_size']}")
    print(f"queries: {stats['counts']['queries_total']}  by dataset: {stats['counts']['queries_by_dataset']}")
    for dataset, values in stats["counts"]["queries_by_question_type"].items():
        print(f"  {dataset} by type: {values}")
    print(
        f"candidate pool min/mean/median/max: {pool['overall']['min']} / {pool['overall']['mean']} / "
        f"{pool['overall']['median']} / {pool['overall']['max']}; all >= {pool['validation']['min_pool_size_required']}: "
        f"{pool['validation']['all_queries_meet_min']}"
    )
    for dataset, values in pool["per_dataset"].items():
        print(f"  {dataset} pool min/mean/max: {values['min']} / {values['mean']} / {values['max']}")
    print(f"primary pairs: {primary['n_pairs']}  label dist 0/1/2: {primary['label_distribution']}")
    print(f"  by dataset: {primary['label_distribution_by_dataset']}")
    print(f"  primary label reasons: {primary['label_reason_distribution']}")
    print(f"  queries with >=1 label=2: {primary['queries_with_at_least_one_label2']} / {primary['n_queries']}")
    print(f"  rel=2 truncated queries: {primary['n_queries_with_rel2_truncation']} {primary['rel2_truncated_queries']}")
    print(f"  all-rel=2 primary queries: {primary['n_queries_all_rel2']} {primary['queries_all_rel2']}")
    obs = primary["observed"]
    print(
        f"  observed components: rel2={obs['rel2_selected_total']} rel1={obs['rel1_selected_total']} "
        f"bm25={obs['bm25_selected_total']} random={obs['random_fill_selected_total']} fallback={obs['fallback_fill_selected_total']} "
        f"(sum={obs['component_total_check']})"
    )
    print(f"full pairs: {full['n_pairs']}  label dist 0/1/2: {full['label_distribution']}")
    print(f"deviations: {stats['deviations']['n_deviations']}")
    for item in stats["deviations"]["items"]:
        print(f"  - {item['dataset']}/{item['scope']} {item['id']}: {item['issue']} -> {item['action']}")
    print("\noutputs:")
    for rel, info in stats["outputs"].items():
        print(f"  {rel}: {info}")
    print(f"raw files: { {k: v['sha256'][:12] + '...' for k, v in stats['raw_files'].items()} }")
    print(f"done in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
