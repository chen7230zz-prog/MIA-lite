from __future__ import annotations

import csv
import json
from pathlib import Path

from mia_lite.audit import audit_dicts, audit_files
from mia_lite.cli import main
from mia_lite.config import config_from_dict
from mia_lite.report import render_audit_html, render_audit_markdown
from mia_lite.selection import (
    REASON_BUDGET,
    REASON_K_CAP,
    REASON_RELEVANCE,
    REASON_SELECTED,
    REASON_SINGLE_OVER,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO_D = ROOT / "data" / "samples" / "demo_dialog.json"
DEMO_M = ROOT / "data" / "samples" / "demo_memory.json"


def test_demo_audit_all_five_reasons_and_dp():
    cfg = config_from_dict(
        {
            "scoring": {"alpha": 0.8, "half_life_days": 30.0},
            "selection": {"budget": 150, "top_k": 6},
        }
    )
    result, paths = audit_files(DEMO_D, DEMO_M, config=cfg, out_dir=None)
    ov = result.overview
    assert ov["n_candidates"] == 16
    assert ov["n_selected"] == 6
    assert ov["tokens_used"] == 141
    assert ov["reason_counts"][REASON_SELECTED] == 6
    assert ov["reason_counts"][REASON_RELEVANCE] == 1
    assert ov["reason_counts"][REASON_SINGLE_OVER] == 1
    assert ov["reason_counts"][REASON_K_CAP] == 7
    assert ov["reason_counts"][REASON_BUDGET] == 1
    assert sum(ov["reason_counts"].values()) == 16
    # future memory and missing-time memory are both flagged
    assert ov["n_time_anomalies"] == 2
    assert ov["warning_counts"]["missing_created_at"] == 1
    assert ov["warning_counts"]["future_created_at"] == 1
    # DP reference present and feasible
    same = result.dp_reference["same_constraints"]
    assert same["greedy_feasible"] and same["dp_feasible"]
    assert same["dp_score"] >= same["greedy_score"] - 1e-9
    assert same["gap_rel"] >= 0.0
    assert len(result.selected) == 6
    assert len(result.rejected) == 10
    assert all(c.selected for c in result.selected)
    # selected cumulative tokens are monotone and within budget
    cums = [c.cumulative_tokens for c in result.selected]
    assert cums == sorted(cums)
    assert cums[-1] == 141
    assert paths == {}


def test_audit_id_deterministic_and_config_sensitive():
    cfg = config_from_dict({})
    r1, _ = audit_files(DEMO_D, DEMO_M, config=cfg)
    r2, _ = audit_files(DEMO_D, DEMO_M, config=cfg)
    assert r1.audit_id == r2.audit_id
    cfg2 = cfg.with_overrides(budget=500)
    r3, _ = audit_files(DEMO_D, DEMO_M, config=cfg2)
    assert r3.audit_id != r1.audit_id


def test_write_outputs_roundtrip(tmp_path):
    cfg = config_from_dict({"selection": {"budget": 150, "top_k": 6}})
    result, paths = audit_files(DEMO_D, DEMO_M, config=cfg, out_dir=tmp_path)
    for key in ["json", "csv", "markdown", "manifest", "html"]:
        assert key in paths and Path(paths[key]).exists()
    data = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert data["audit_id"] == result.audit_id
    assert len(data["candidates"]) == 16
    assert data["overview"]["n_selected"] == 6
    assert data["schema_version"] == "mia-lite.audit.v1"
    assert data["dp_reference"]["same_constraints"]["dp_score"] >= 0
    md = Path(paths["markdown"]).read_text(encoding="utf-8")
    for heading in ["## 1 运行信息", "## 2 筛选概览", "## 3 入选记忆", "## 4 淘汰记忆", "## 5 评分与筛选规则", "## 7 复现方式"]:
        assert heading in md
    assert "单条超预算" in md and "条数上限" in md and "预算不足" in md
    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "<table>" in html and "MemAudit-Lite" in html
    with open(paths["csv"], encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 16
    assert {"rank", "memory_id", "reason", "score", "tokens"} <= set(rows[0])
    manifest = json.loads(Path(paths["manifest"]).read_text(encoding="utf-8"))
    assert manifest["audit_id"] == result.audit_id
    assert manifest["config"]["selection"]["budget"] == 150


def test_audit_dicts_minimal_and_tokenizer_char():
    dialog = {
        "conversation_id": "c",
        "query_id": "q",
        "question": "Where did Alice go?",
        "time_reference": "2024-01-10T00:00:00Z",
        "messages": [],
    }
    memory = {
        "memories": [
            {"memory_id": "a", "text": "Alice went to the museum.", "created_at": "2024-01-09T00:00:00Z"},
            {"memory_id": "b", "text": "Bob stayed home.", "created_at": "2024-01-09T00:00:00Z"},
        ]
    }
    cfg = config_from_dict({"tokenizer": {"mode": "char"}, "selection": {"budget": 100, "top_k": 5}})
    result = audit_dicts(dialog, memory, config=cfg)
    assert result.tokenizer["mode"] == "char"
    assert result.tokenizer["fallback"] is False
    assert result.tokenizer["requested_mode"] == "char"
    assert result.overview["n_selected"] >= 1
    assert result.selected[0].memory_id == "a"
    # explicit char mode is a deliberate estimate, not an error fallback
    assert not any("tokenizer_fallback" in w for w in result.warnings)
    # char estimator: "Alice went to the museum." (25 non-CJK chars) -> 7
    by_id = {c.memory_id: c for c in result.candidates}
    assert by_id["a"].token_count == 7
    assert by_id["b"].token_count == 4


def test_audit_empty_query_and_zero_budget():
    dialog = {
        "conversation_id": "c",
        "query_id": "q",
        "question": "the and of",
        "time_reference": "2024-01-10T00:00:00Z",
        "messages": [],
    }
    memory = {
        "memories": [
            {"memory_id": "a", "text": "content words", "created_at": "2024-01-10T00:00:00Z"},
        ]
    }
    cfg = config_from_dict({"selection": {"budget": 0, "top_k": 5}})
    result = audit_dicts(dialog, memory, config=cfg)
    assert result.overview["query_keyword_count"] == 0
    assert result.overview["n_selected"] == 0
    assert result.candidates[0].reason == REASON_SINGLE_OVER
    assert any("empty_query_keywords" in w for w in result.warnings)


def test_cli_audit_and_validation_exit_codes(tmp_path, capsys):
    out = tmp_path / "out"
    code = main(
        [
            "audit",
            "--dialog",
            str(DEMO_D),
            "--memory",
            str(DEMO_M),
            "--out",
            str(out),
            "--budget",
            "150",
            "--top-k",
            "6",
        ]
    )
    assert code == 0
    captured = capsys.readouterr().out
    assert "Audit mia-" in captured
    assert (out / "audit_report.md").exists()

    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    code2 = main(["audit", "--dialog", str(bad), "--memory", str(DEMO_M), "--out", str(out)])
    assert code2 == 2
    assert "ERROR" in capsys.readouterr().err

    code3 = main(["version"])
    assert code3 == 0
    assert "MemAudit-Lite" in capsys.readouterr().out


def test_cli_validate(tmp_path, capsys):
    dpath = tmp_path / "d.json"
    mpath = tmp_path / "m.json"
    dpath.write_text(
        json.dumps(
            {
                "conversation_id": "c",
                "query_id": "q",
                "question": "What?",
                "time_reference": "2024-01-01",
                "messages": [],
            }
        ),
        encoding="utf-8",
    )
    mpath.write_text(
        json.dumps({"memories": [{"memory_id": "m", "text": "hello"}]}), encoding="utf-8"
    )
    assert main(["validate", "--dialog", str(dpath), "--memory", str(mpath)]) == 0
    out = capsys.readouterr().out
    assert "dialog OK" in out and "memory OK" in out
    assert "missing_created_at" in out


def test_reports_escape_memory_html():
    dialog = {
        "conversation_id": "c",
        "query_id": "q",
        "question": "What did Alice save?",
        "time_reference": "2024-01-10T00:00:00Z",
        "messages": [],
    }
    payload = '<img src=x onerror="alert(1)"> & Alice saved the note.'
    memory = {
        "memories": [
            {"memory_id": "m1", "text": payload, "created_at": "2024-01-09T00:00:00Z"}
        ]
    }
    result = audit_dicts(dialog, memory)
    md = render_audit_markdown(result)
    html = render_audit_html(result)
    assert "<img src=x" not in md
    assert "<img src=x" not in html
    assert "&lt;img src=x" in md
    assert "&lt;img src=x" in html
    assert "&amp; Alice" in md
