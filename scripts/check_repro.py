#!/usr/bin/env python
"""Verify data/model/result reproducibility invariants for MIA-lite.

Checks are read-only.  Exit code 0 means all required invariants hold.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> int:
    ok = True
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        checks.append((name, bool(cond), detail))
        ok = ok and bool(cond)

    primary = ROOT / "data" / "processed" / "benchmark_primary.jsonl"
    full = ROOT / "data" / "processed" / "benchmark_full.jsonl"
    if not primary.exists():
        print("missing benchmark_primary.jsonl")
        return 1
    qs = read_jsonl(primary)
    fqs = read_jsonl(full) if full.exists() else []
    check("primary queries == 200", len(qs) == 200, str(len(qs)))
    check("primary pairs == 4000", sum(len(q["candidates"]) for q in qs) == 4000)
    check("every query has 20 candidates", all(len(q["candidates"]) == 20 for q in qs))
    check("pool >= 200 for every query", all(int(q.get("candidate_pool_size", 0)) >= 200 for q in qs))
    check("every query has >=1 label=2", all(any(int(c["label"]) == 2 for c in q["candidates"]) for q in qs))
    check("no all-rel=2 query", not any(all(int(c["label"]) == 2 for c in q["candidates"]) for q in qs))
    labels = Counter(int(c["label"]) for q in qs for c in q["candidates"])
    check("labels subset {0,1,2}", set(labels) <= {0, 1, 2}, str(dict(labels)))
    check("unique query ids", len({q["query_id"] for q in qs}) == len(qs))
    check("unique memory ids within query", all(len({c["memory_id"] for c in q["candidates"]}) == len(q["candidates"]) for q in qs))
    check("candidate pools >=200 in full file", bool(fqs) and all(int(q.get("candidate_pool_size", 0)) >= 200 for q in fqs))
    check("full pairs >= 200000", sum(len(q["candidates"]) for q in fqs) >= 200000, str(sum(len(q["candidates"]) for q in fqs)))

    manifest = ROOT / "data" / "manifests" / "build_manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        recorded = None
        for k, v in (m.get("outputs") or {}).items():
            if str(k).replace("\\", "/").endswith("data/processed/benchmark_primary.jsonl") and isinstance(v, dict):
                recorded = v.get("sha256")
        actual = sha256(primary)
        check("primary sha256 matches build_manifest", recorded == actual, f"{actual[:16]}… vs {str(recorded)[:16]}…")
    else:
        check("build_manifest exists", False)

    # Dense score coverage
    for model, filename in [("contriever", "scores_contriever.json"), ("bge_m3", "scores_bge_m3.json")]:
        p = ROOT / "results" / "dense" / filename
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            scores = data.get("scores", {})
            missing = 0
            for q in qs:
                s = scores.get(q["query_id"], {})
                missing += sum(1 for c in q["candidates"] if c["memory_id"] not in s)
            check(f"{model} scores cover all 4000 pairs", missing == 0, f"missing={missing}")
        else:
            check(f"{model} scores exist (optional)", False, "missing")

    # Main results
    main = ROOT / "results" / "main" / "main_summary.csv"
    per_query = ROOT / "results" / "main" / "per_query.csv"
    check("main_summary.csv exists", main.exists())
    check("per_query.csv exists", per_query.exists())
    if per_query.exists():
        import pandas as pd

        df = pd.read_csv(per_query)
        check("per_query has 200 query ids", df["query_id"].nunique() == 200, str(df["query_id"].nunique()))
        check("MIA rows present at B=200,K=10", bool(((df["method"] == "mia_lite") & (df["budget"] == 200) & (df["top_k"] == 10)).any()))
        # Random uses mean20; deterministic methods single row per query/condition
        det = df[(df["method"] == "mia_lite") & (df["budget"] == 200) & (df["top_k"] == 10)]
        check("MIA has one row per query at primary", len(det) == 200, str(len(det)))

    for name in [
        "results/stats/wilcoxon_primary.csv",
        "results/ablation/grid_summary.csv",
        "results/fullpool/fullpool_summary.csv",
        "results/cost/cost_summary.csv",
        "results/dashboard.json",
        "reports/过程报告.pdf",
        "reports/过程报告.docx",
        "reports/实验数据汇总.xlsx",
        "reports/审计报告样例.html",
        "reports/审计报告样例.pdf",
    ]:
        check(f"{name} exists", (ROOT / name).exists())

    # Report figures referenced exist
    report = ROOT / "reports" / "过程报告.md"
    if report.exists():
        import re

        text = report.read_text(encoding="utf-8")
        refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
        missing = [r for r in refs if not (ROOT / "reports" / r).exists()]
        check("all report figures exist", not missing, ",".join(missing))
        check("report has no placeholder markers", "TODO" not in text and "PLACEHOLDER" not in text)

    width = max(len(c[0]) for c in checks)
    for name, passed, detail in checks:
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {name:<{width}} {detail}")
    passed_n = sum(1 for c in checks if c[1])
    print(f"\n{passed_n}/{len(checks)} checks passed")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
