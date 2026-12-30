#!/usr/bin/env python
"""Export one real benchmark query as dialog.json/memory.json and audit it.

Produces a realistic standalone audit sample (Markdown/HTML/PDF/JSON/CSV) with
input hashes and the configured run manifest.  The edge-case demo (covering all
five decision reasons) is also copied when available.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pdf_utils import html_to_pdf

from mia_lite.audit import audit_files
from mia_lite.config import config_from_dict


def export_query(query: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dialog = {
        "conversation_id": query.get("conversation_id", query["query_id"]),
        "query_id": query["query_id"],
        "question": query["question"],
        "time_reference": query["time_reference"],
        "messages": [],
        "metadata": {
            "dataset": query.get("dataset"),
            "question_type": query.get("question_type"),
            "source_query_id": query.get("source_query_id"),
            "note": "Exported from the MemAudit-Lite primary benchmark; candidate labels are silver labels.",
        },
    }
    memories = []
    for c in query["candidates"]:
        memories.append(
            {
                "memory_id": c["memory_id"],
                "text": c["text"],
                "created_at": c.get("created_at"),
                "source_ids": c.get("source_ids", []),
                "metadata": {
                    "session_id": c.get("session_id"),
                    "silver_label": int(c.get("label", 0)),
                    "label_reason": c.get("label_reason"),
                    **(c.get("metadata") or {}),
                },
            }
        )
    memory = {
        "conversation_id": dialog["conversation_id"],
        "memories": memories,
    }
    dp = out_dir / "dialog.json"
    mp = out_dir / "memory.json"
    dp.write_text(json.dumps(dialog, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")
    return dp, mp


def edge_pdf(html_path: Path, pdf_path: Path) -> bool:
    return html_to_pdf(html_path, pdf_path, timeout=90.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="data/processed/benchmark_primary.jsonl")
    parser.add_argument("--query-id", default=None, help="default: first query with a budget-exceeded candidate")
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out", default="reports/审计报告样例")
    args = parser.parse_args()
    queries = []
    with open(args.benchmark, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                queries.append(json.loads(line))
    if not queries:
        print("no benchmark queries found", file=sys.stderr)
        return 1
    query = None
    if args.query_id:
        query = next((q for q in queries if q["query_id"] == args.query_id), None)
        if query is None:
            print(f"query not found: {args.query_id}", file=sys.stderr)
            return 1
    else:
        # Prefer a query whose gold evidence is not trivially at rank 1 after audit;
        # use the first LME query with at least one evidence label=2 and a token mix.
        for q in queries:
            if q["dataset"] == "longmemeval" and any(int(c["label"]) == 2 for c in q["candidates"]):
                query = q
                break
        query = query or queries[0]

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    data_dir = out / "data"
    dialog_path, memory_path = export_query(query, data_dir)
    cfg = config_from_dict(
        {
            "scoring": {"alpha": 0.8, "half_life_days": 30.0, "keyword_mode": "overlap"},
            "selection": {"budget": args.budget, "top_k": args.top_k},
        }
    )
    result, paths = audit_files(dialog_path, memory_path, config=cfg, out_dir=out)
    print(f"audited {query['query_id']} ({query['dataset']}) -> {out}")
    print("selected/rejected:", result.overview["n_selected"], result.overview["n_rejected"])

    # Copy to stable top-level names used by ui_data.json
    shutil.copyfile(out / "audit_report.html", ROOT / "reports" / "审计报告样例.html")
    shutil.copyfile(out / "audit_report.md", ROOT / "reports" / "审计报告样例.md")
    pdf_ok = edge_pdf(ROOT / "reports" / "审计报告样例.html", ROOT / "reports" / "审计报告样例.pdf")
    print("pdf:", pdf_ok)

    # Edge-case demo: all five reasons (synthetic, B=150, K=6)
    demo_html = ROOT / "results" / "audit_demo_edge" / "audit_report.html"
    if demo_html.exists():
        shutil.copyfile(demo_html, ROOT / "reports" / "审计报告样例_边缘情形.html")
        edge_pdf(
            ROOT / "reports" / "审计报告样例_边缘情形.html",
            ROOT / "reports" / "审计报告样例_边缘情形.pdf",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
