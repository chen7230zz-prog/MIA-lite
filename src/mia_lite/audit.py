"""End-to-end audit pipeline: validate -> score -> select -> report."""
from __future__ import annotations

import copy
import csv
import json
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from . import __version__
from .config import AuditConfig, load_config
from .schema import (
    AuditInputMeta,
    AuditResult,
    Dialog,
    InputValidationError,
    Memory,
    ScoredCandidate,
    ValidationIssue,
    iso,
    to_jsonable,
)
from .scoring import score_mia
from .selection import (
    REASON_LABELS_ZH,
    compare_greedy_dp,
    select_greedy,
    summarize_selection,
)
from .timeutil import ANOMALY_FUTURE, ANOMALY_INVALID, ANOMALY_MISSING
from .token_count import TokenCounter
from .validate import load_inputs, parse_dialog, parse_memory, sha256_text


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def environment_info() -> dict[str, Any]:
    """Runtime and dependency snapshot stored with every audit."""
    return {
        "mia_lite": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": {
            name: _pkg_version(name)
            for name in ("tiktoken", "numpy", "pandas", "scipy", "matplotlib")
        },
    }


def _fingerprint(dialog: Dialog, memories: list[Memory], config: AuditConfig) -> str:
    payload = {
        "dialog": {
            "conversation_id": dialog.conversation_id,
            "query_id": dialog.query_id,
            "question": dialog.question,
            "time_reference": iso(dialog.time_reference),
            "turns": [
                [t.turn_id, t.speaker, t.text, iso(t.timestamp)] for t in dialog.turns
            ],
        },
        "memories": [
            [
                m.memory_id,
                m.text,
                iso(m.created_at),
                m.source_ids,
                m.metadata.get("_time_anomaly"),
            ]
            for m in memories
        ],
        "config": config.to_dict(),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_text(raw)


_TIME_ISSUE_CODES = {ANOMALY_MISSING, ANOMALY_FUTURE, ANOMALY_INVALID}


def _collect_warnings(
    issues: list[ValidationIssue] | None,
    scored: list[ScoredCandidate],
) -> tuple[list[str], dict[str, int]]:
    """Count warnings once per source.

    Time-anomaly issues are re-derived from scored candidates (which include
    future timestamps that validation alone cannot know), so they are skipped
    in the issue pass to avoid double counting.
    """
    counts: Counter[str] = Counter()
    messages: list[str] = []
    for issue in issues or []:
        if issue.code in _TIME_ISSUE_CODES:
            continue
        counts[issue.code] += 1
    for c in scored:
        anomaly = c.components.get("time_anomaly")
        if anomaly:
            counts[str(anomaly)] += 1
    for code, n in counts.items():
        messages.append(f"{code} x{n}")
    return messages, dict(counts)


def run_audit(
    dialog: Dialog,
    memories: list[Memory],
    config: AuditConfig,
    *,
    counter: TokenCounter | None = None,
    issues: list[ValidationIssue] | None = None,
    input_meta: AuditInputMeta | None = None,
    include_dp: bool = True,
    reject_anomalies: bool = False,
) -> AuditResult:
    """Run one complete audit and return a serialisable result."""
    t0 = time.perf_counter()
    counter = counter or TokenCounter(config.tokenizer.mode, config.tokenizer.encoding)
    scored, score_warnings, ctx = score_mia(
        memories,
        dialog.question,
        dialog.time_reference,
        config,
        counter,
    )
    greedy = select_greedy(
        scored,
        config.selection.budget,
        config.selection.top_k,
        min_score=config.scoring.min_score,
        reject_anomalies=reject_anomalies,
    )
    warnings, warning_counts = _collect_warnings(issues, scored)
    for w in score_warnings:
        if w not in warnings:
            warnings.append(w)
    if counter.fallback:
        warnings.append(f"tokenizer_fallback: {counter.fallback_reason}")
        warning_counts["tokenizer_fallback"] = warning_counts.get("tokenizer_fallback", 0) + 1

    dp_reference: dict[str, Any] | None = None
    if include_dp:
        dp_source = [
            c
            for c in scored
            if not (reject_anomalies and c.components.get("time_anomaly") is not None)
        ]
        primary = compare_greedy_dp(
            copy.deepcopy(dp_source),
            config.selection.budget,
            config.selection.top_k,
            min_score=config.scoring.min_score,
            enforce_k=True,
        )
        budget_only = compare_greedy_dp(
            copy.deepcopy(dp_source),
            config.selection.budget,
            config.selection.top_k,
            min_score=config.scoring.min_score,
            enforce_k=False,
        )
        dp_reference = {
            "note": (
                "DP objective maximises the sum of the given audit scores under "
                "the budget (and, for the primary reference, the K cap). It is "
                "not a ground-truth relevance optimum."
            ),
            "same_constraints": primary,
            "budget_only": budget_only,
        }

    overview = summarize_selection(
        scored,
        config.selection.budget,
        config.selection.top_k,
        min_score=config.scoring.min_score,
    )
    overview.update(
        {
            "question": dialog.question,
            "query_keywords": ctx.query_tokens,
            "query_keyword_count": len(ctx.query_tokens),
            "alpha": config.scoring.alpha,
            "beta": round(config.scoring.beta, 12),
            "half_life_days": config.scoring.half_life_days,
            "keyword_mode": config.scoring.keyword_mode,
            "min_score": config.scoring.min_score,
            "token_min": min((c.token_count for c in scored), default=0),
            "token_max": max((c.token_count for c in scored), default=0),
            "token_mean": round(
                sum(c.token_count for c in scored) / len(scored), 3
            )
            if scored
            else 0.0,
            "warning_counts": warning_counts,
            "dp_same_constraints_gap_rel": (
                dp_reference["same_constraints"]["gap_rel"] if dp_reference else None
            ),
            "dp_budget_only_gap_rel": (
                dp_reference["budget_only"]["gap_rel"] if dp_reference else None
            ),
        }
    )

    fp = _fingerprint(dialog, memories, config)
    audit_id = "mia-" + fp[:12]
    generated_at = datetime.now(UTC)
    meta = input_meta or AuditInputMeta(memory_count=len(memories))
    result = AuditResult(
        audit_id=audit_id,
        generated_at=generated_at,
        config=config.to_dict(),
        input_meta=meta,
        dialog={
            "conversation_id": dialog.conversation_id,
            "query_id": dialog.query_id,
            "question": dialog.question,
            "time_reference": iso(dialog.time_reference),
            "n_turns": len(dialog.turns),
            "first_turn_time": iso(dialog.turns[0].timestamp) if dialog.turns else None,
            "last_turn_time": iso(dialog.turns[-1].timestamp) if dialog.turns else None,
            "query_keywords": ctx.query_tokens,
        },
        tokenizer=counter.describe(),
        environment=environment_info(),
        candidates=scored,
        overview=overview,
        warnings=warnings,
        dp_reference=dp_reference,
        runtime_ms=round((time.perf_counter() - t0) * 1000, 3),
    )
    return result


def audit_files(
    dialog_path: str | Path,
    memory_path: str | Path,
    *,
    config: AuditConfig | None = None,
    config_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    include_html: bool = True,
    reject_anomalies: bool = False,
) -> tuple[AuditResult, dict[str, str]]:
    """Load two input files, audit them, and write reports if out_dir is given."""
    cfg = config or load_config(config_path)
    loaded = load_inputs(dialog_path, memory_path, default_tz=cfg.timezone)
    result = run_audit(
        loaded.dialog,
        loaded.memories,
        cfg,
        issues=loaded.warnings,
        input_meta=loaded.meta,
        reject_anomalies=reject_anomalies,
    )
    paths: dict[str, str] = {}
    if out_dir is not None:
        paths = write_audit_outputs(result, out_dir, include_html=include_html)
    return result, paths


def audit_dicts(
    dialog_obj: Any,
    memory_obj: Any,
    *,
    config: AuditConfig | None = None,
    include_dp: bool = True,
    reject_anomalies: bool = False,
) -> AuditResult:
    """Audit in-memory JSON objects (used by the web API and tests)."""
    cfg = config or load_config()
    dialog, d_issues = parse_dialog(dialog_obj, default_tz=cfg.timezone)
    memories, m_issues = parse_memory(
        memory_obj, default_tz=cfg.timezone, conversation_id=dialog.conversation_id
    )
    issues = d_issues + m_issues
    errors = [i for i in issues if i.level == "error"]
    if errors:
        raise InputValidationError(errors)
    return run_audit(
        dialog,
        memories,
        cfg,
        issues=[i for i in issues if i.level == "warning"],
        input_meta=AuditInputMeta(memory_count=len(memories)),
        include_dp=include_dp,
        reject_anomalies=reject_anomalies,
    )


def candidates_to_rows(result: AuditResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in result.candidates:
        comp = c.components
        rows.append(
            {
                "audit_id": result.audit_id,
                "rank": c.rank,
                "memory_id": c.memory_id,
                "selected": int(c.selected),
                "selection_order": c.selection_order,
                "reason": c.reason,
                "reason_zh": REASON_LABELS_ZH.get(c.reason, c.reason),
                "reason_detail": c.reason_detail,
                "score": c.score,
                "keyword_score": comp.get("keyword"),
                "time_score": comp.get("time"),
                "matched_keywords": " ".join(comp.get("matched_keywords", [])),
                "tokens": c.token_count,
                "cumulative_tokens": c.cumulative_tokens,
                "created_at": iso(c.created_at),
                "time_anomaly": comp.get("time_anomaly"),
                "source_ids": " ".join(c.source_ids),
                "text": c.text,
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_audit_outputs(
    result: AuditResult,
    out_dir: str | Path,
    *,
    include_html: bool = True,
) -> dict[str, str]:
    """Write JSON, Markdown, CSV, manifest and optional HTML artefacts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    json_path = out / "audit_result.json"
    json_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["json"] = str(json_path)

    rows = candidates_to_rows(result)
    csv_path = out / "candidates.csv"
    fieldnames = [
        "audit_id",
        "rank",
        "memory_id",
        "selected",
        "selection_order",
        "reason",
        "reason_zh",
        "reason_detail",
        "score",
        "keyword_score",
        "time_score",
        "matched_keywords",
        "tokens",
        "cumulative_tokens",
        "created_at",
        "time_anomaly",
        "source_ids",
        "text",
    ]
    _write_csv(csv_path, rows, fieldnames)
    paths["csv"] = str(csv_path)

    from .report import render_audit_markdown

    md = render_audit_markdown(result)
    md_path = out / "audit_report.md"
    md_path.write_text(md, encoding="utf-8")
    paths["markdown"] = str(md_path)

    manifest = {
        "schema_version": result.schema_version,
        "audit_id": result.audit_id,
        "generated_at": iso(result.generated_at),
        "config": result.config,
        "input": asdict(result.input_meta),
        "tokenizer": result.tokenizer,
        "environment": result.environment,
        "artefacts": {
            "audit_result.json": "complete machine-readable audit",
            "candidates.csv": "one row per candidate with scores and reasons",
            "audit_report.md": "human-readable audit report",
            "run_manifest.json": "subset of provenance needed to reproduce the run",
        },
    }
    manifest_path = out / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(to_jsonable(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["manifest"] = str(manifest_path)

    if include_html:
        from .report import render_audit_html

        html = render_audit_html(result)
        html_path = out / "audit_report.html"
        html_path.write_text(html, encoding="utf-8")
        paths["html"] = str(html_path)
    return paths


def run_audit_from_files(
    dialog_path: str | Path,
    memory_path: str | Path,
    out_dir: str | Path,
    *,
    config: AuditConfig | None = None,
    config_path: str | Path | None = None,
) -> tuple[AuditResult, dict[str, str]]:
    return audit_files(
        dialog_path,
        memory_path,
        config=config,
        config_path=config_path,
        out_dir=out_dir,
    )
