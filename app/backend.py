"""In-process data access for the desktop app (no HTTP, no server)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from mia_lite.workbench import (  # noqa: E402
    DASHBOARD,
    ROOT,
    get_overview,
    get_query,
    list_queries,
    run_custom_audit,
    run_query_audit,
)

__all__ = [
    "DASHBOARD",
    "ROOT",
    "dashboard",
    "documents",
    "file_index",
    "get_query",
    "list_queries",
    "readme",
    "resolve",
    "run_custom_audit",
    "run_query_audit",
    "verification",
]


def dashboard() -> dict[str, Any]:
    return get_overview()


def resolve(path: str | Path) -> Path:
    """Resolve a dashboard document path (``/reports/...``) to a local file."""
    p = str(path)
    if p.startswith("/"):
        return ROOT / p.lstrip("/")
    return ROOT / p


def documents() -> list[dict[str, Any]]:
    docs = []
    for item in dashboard().get("documents", []):
        p = resolve(item.get("path", ""))
        docs.append({**item, "local_path": str(p), "exists": p.exists()})
    return docs


def readme() -> str:
    for p in (ROOT / "README.md", ROOT / "reports" / "文档索引.md"):
        if p.exists():
            return p.read_text(encoding="utf-8")
    return "README.md 未找到。"


def file_index() -> str:
    for p in (ROOT / "FILE_INDEX.md", ROOT / "docs" / "文件索引.md"):
        if p.exists():
            return p.read_text(encoding="utf-8")
    return "FILE_INDEX.md 未找到。"


def verification() -> dict[str, Any]:
    out: dict[str, Any] = {"tests": None, "coverage": None, "benchmark": {}, "methods": []}
    ts = ROOT / "results" / "report" / "test_summary.json"
    if ts.exists():
        try:
            out["tests"] = json.loads(ts.read_text(encoding="utf-8"))
        except Exception:
            pass
    cov = ROOT / "results" / "report" / "coverage.json"
    if cov.exists():
        try:
            out["coverage"] = json.loads(cov.read_text(encoding="utf-8")).get("totals", {})
        except Exception:
            pass
    d = dashboard()
    out["benchmark"] = {
        "n_queries": d.get("meta", {}).get("n_queries"),
        "n_pairs": d.get("meta", {}).get("n_pairs"),
        "n_methods": d.get("meta", {}).get("n_methods"),
        "generated_at": d.get("meta", {}).get("generated_at"),
    }
    out["methods"] = [m.get("label") for m in d.get("leaderboard", [])]
    return out
