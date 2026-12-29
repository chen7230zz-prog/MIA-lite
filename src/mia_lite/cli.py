"""Command-line interface for MIA-lite."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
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
    print(f"MIA-lite {__version__}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mia-lite",
        description=(
            "MIA-lite: offline observability for dialogue-memory filtering. "
            "Scores candidate memories, applies a Token budget and emits an audit report."
        ),
    )
    parser.add_argument("--version", action="version", version=f"MIA-lite {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run an audit on dialog.json + memory.json")
    p_audit.add_argument("--dialog", required=True, help="Path to dialog.json")
    p_audit.add_argument("--memory", required=True, help="Path to memory.json")
    p_audit.add_argument("--out", default="reports/audit", help="Output directory")
    p_audit.add_argument("--no-html", action="store_true", help="Skip standalone HTML report")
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
    return parser


def main(argv: list[str] | None = None) -> int:
    _reconfigure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
