"""Command-line interface for MemAudit-Lite."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from . import assistant, desktop_ai
from .audit import audit_files
from .config import ConfigError, load_config
from .schema import InputValidationError
from .validate import load_dialog_file, load_memory_file

DEFAULT_SAMPLES = Path("data") / "samples"


def _reconfigure_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover - non-reconfigurable streams
        pass


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="JSON config file")
    parser.add_argument("--budget", type=int, default=None, help="Token budget B")
    parser.add_argument("--top-k", type=int, default=None, help="Maximum selected items K")
    parser.add_argument("--alpha", type=float, default=None, help="Keyword weight alpha")
    parser.add_argument(
        "--half-life", type=float, default=None, help="Recency half-life H in days"
    )
    parser.add_argument(
        "--keyword-mode",
        choices=["overlap", "idf", "idf_len"],
        default=None,
        help="Keyword scoring variant",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["tiktoken", "char"],
        default=None,
        help="Token counter (char is a clearly-labelled fallback estimate)",
    )
    parser.add_argument("--encoding", type=str, default=None, help="tiktoken encoding")


def _build_config(args: argparse.Namespace):
    cfg = load_config(args.config)
    return cfg.with_overrides(
        alpha=args.alpha,
        half_life_days=args.half_life,
        keyword_mode=args.keyword_mode,
        budget=args.budget,
        top_k=args.top_k,
        tokenizer_mode=args.tokenizer,
        encoding=args.encoding,
    )


def cmd_audit(args: argparse.Namespace) -> int:
    try:
        cfg = _build_config(args)
        result, paths = audit_files(
            args.dialog,
            args.memory,
            config=cfg,
            out_dir=args.out,
            include_html=not args.no_html,
            reject_anomalies=bool(getattr(args, "reject_anomalies", False)),
        )
    except (InputValidationError, ConfigError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    ov = result.overview
    print(f"Audit {result.audit_id} completed in {result.runtime_ms:.2f} ms")
    print(
        f"candidates={ov['n_candidates']} selected={ov['n_selected']} "
        f"tokens={ov['tokens_used']}/{ov['budget']} "
        f"utilization={ov['budget_utilization']*100:.1f}%"
    )
    print("reasons: " + ", ".join(f"{k}={v}" for k, v in ov["reason_counts"].items()))
    if result.dp_reference:
        same = result.dp_reference["same_constraints"]
        print(
            f"DP same-constraint gap={same['gap_rel']*100:.3f}% "
            f"jaccard={same['jaccard']:.3f}"
        )
    for key, path in paths.items():
        print(f"  {key}: {path}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    exit_code = 0
    try:
        dialog, d_issues = load_dialog_file(args.dialog, default_tz=cfg.timezone)
        print(
            f"dialog OK: conversation={dialog.conversation_id} query={dialog.query_id} "
            f"turns={dialog.message_count} question={dialog.question[:80]!r}"
        )
        for issue in d_issues:
            print(f"  [{issue.level}] {issue.code}: {issue.message}")
    except InputValidationError as exc:
        for issue in exc.issues:
            print(f"  [error] {issue.code}: {issue.message}")
        exit_code = 1
    try:
        memories, m_issues, sha = load_memory_file(
            args.memory,
            default_tz=cfg.timezone,
            conversation_id=None,
        )
        print(f"memory OK: count={len(memories)} sha256={sha[:12]}")
        for issue in m_issues:
            print(f"  [{issue.level}] {issue.code}: {issue.message}")
    except InputValidationError as exc:
        for issue in exc.issues:
            print(f"  [error] {issue.code}: {issue.message}")
        exit_code = 1
    return exit_code


def cmd_demo(args: argparse.Namespace) -> int:
    base = Path(args.samples_dir)
    dialog = base / "demo_dialog.json"
    memory = base / "demo_memory.json"
    if not dialog.exists() or not memory.exists():
        print(
            f"ERROR: demo samples not found under {base}. "
            "Run scripts/create_demo.py or pass --samples-dir.",
            file=sys.stderr,
        )
        return 2
    args.dialog = str(dialog)
    args.memory = str(memory)
    if args.out is None:
        args.out = "reports/audit_demo"
    return cmd_audit(args)


def cmd_version(_: argparse.Namespace) -> int:
    print(f"MemAudit-Lite {__version__}")
    return 0


def cmd_desktop_ai(args: argparse.Namespace) -> int:
    result = desktop_ai.detect_desktop_ai()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(desktop_ai.summary_text(result))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """Execute parsed commands without opening the window (for scripts/AI)."""
    from . import workbench

    state: dict[str, object] = {
        "method": "mia_lite",
        "budget": 200,
        "top_k": 10,
        "alpha": 0.8,
        "half_life": 30.0,
        "query_id": None,
        "payload": None,
    }
    actions = assistant.parse_commands(args.text)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_payload = None
    for item in actions:
        action = item.get("action")
        if action == "detect":
            print(desktop_ai.summary_text(desktop_ai.detect_desktop_ai()))
        elif action == "help":
            print(assistant.HELP)
        elif action == "method":
            state["method"] = item["method"]
            print(f"method={item['method']}")
        elif action == "budget":
            state["budget"] = int(item["value"])
            print(f"B={state['budget']}")
        elif action == "topk":
            state["top_k"] = int(item["value"])
            print(f"K={state['top_k']}")
        elif action == "alpha":
            state["alpha"] = float(item["value"])
            print(f"alpha={state['alpha']}")
        elif action == "half_life":
            state["half_life"] = float(item["value"])
            print(f"H={state['half_life']}")
        elif action in {"query", "audit"}:
            if action == "query":
                state["query_id"] = item["query_id"]
            qid = state.get("query_id")
            if qid:
                payload = workbench.run_query_audit(
                    str(qid),
                    method=str(state["method"]),
                    budget=int(state["budget"]),
                    top_k=int(state["top_k"]),
                    alpha=float(state["alpha"]),
                    half_life=float(state["half_life"]),
                )
                last_payload = payload
                ov = payload["overview"]
                print(
                    f"{qid}: method={payload['method_label']} selected={ov['n_selected']}/{ov['n_candidates']} "
                    f"tokens={ov['tokens_used']}/{ov['budget']} utilization={ov['budget_utilization']*100:.1f}%"
                )
                (out_dir / "audit_report.md").write_text(payload.get("report_markdown", ""), encoding="utf-8")
                (out_dir / "audit_result.json").write_text(
                    json.dumps({k: v for k, v in payload.items() if k not in {"report_markdown", "report_html"}}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                (out_dir / "audit_report.html").write_text(payload.get("report_html", ""), encoding="utf-8")
                print(f"written: {out_dir / 'audit_report.md'}, {out_dir / 'audit_result.json'}")
            else:
                print("No query selected. Use a query id such as lme_0001, e.g. 'audit lme_0001'.")
        elif action == "export":
            if last_payload:
                fmt = item.get("format", "md")
                key = "report_markdown" if fmt == "md" else "report_html"
                suffix = "md" if fmt == "md" else "html"
                path = out_dir / f"assistant_audit.{suffix}"
                path.write_text(last_payload.get(key, ""), encoding="utf-8")
                print(f"exported: {path}")
            else:
                print("No audit result to export yet.")
        elif action == "switch":
            print(f"CLI does not switch tabs; requested: {item.get('tab')}")
        elif action == "unknown":
            print(f"unrecognized: {item.get('text')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mem-audit-lite",
        description=(
            "MemAudit-Lite: offline observability for dialogue-memory filtering. "
            "Scores candidate memories, applies a Token budget and emits an audit report."
        ),
    )
    parser.add_argument("--version", action="version", version=f"MemAudit-Lite {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run an audit on dialog.json + memory.json")
    p_audit.add_argument("--dialog", required=True, help="Path to dialog.json")
    p_audit.add_argument("--memory", required=True, help="Path to memory.json")
    p_audit.add_argument("--out", default="reports/audit", help="Output directory")
    p_audit.add_argument("--no-html", action="store_true", help="Skip standalone HTML report")
    p_audit.add_argument(
        "--reject-data-anomalies",
        action="store_true",
        dest="reject_anomalies",
        help="Reject candidates with time anomalies as data_anomaly (off by default)",
    )
    _add_config_args(p_audit)
    p_audit.set_defaults(func=cmd_audit)

    p_val = sub.add_parser("validate", help="Validate dialog.json and memory.json")
    p_val.add_argument("--dialog", required=True)
    p_val.add_argument("--memory", required=True)
    p_val.add_argument("--config", default=None)
    p_val.set_defaults(func=cmd_validate)

    p_demo = sub.add_parser("demo", help="Audit the bundled demo inputs")
    p_demo.add_argument("--samples-dir", default=str(DEFAULT_SAMPLES))
    p_demo.add_argument("--out", default="reports/audit_demo")
    p_demo.add_argument("--no-html", action="store_true")
    _add_config_args(p_demo)
    p_demo.set_defaults(func=cmd_demo)

    p_ver = sub.add_parser("version", help="Print version")
    p_ver.set_defaults(func=cmd_version)

    p_ai = sub.add_parser("desktop-ai", help="Detect AI clients and local model services on the desktop")
    p_ai.add_argument("--json", action="store_true")
    p_ai.set_defaults(func=cmd_desktop_ai)

    p_ask = sub.add_parser("ask", help="Execute a Chinese/English command such as 'budget 300, audit lme_0001'")
    p_ask.add_argument("text")
    p_ask.add_argument("--out", default="reports/assistant")
    p_ask.set_defaults(func=cmd_ask)
    return parser


def main(argv: list[str] | None = None) -> int:
    _reconfigure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
