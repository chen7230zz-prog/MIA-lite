#!/usr/bin/env python
"""Command-line entry point for MemAudit-Lite.

Examples:
    python main.py                         # audit data/dialog.json + data/memory.json
    python main.py --budget 300 --top-k 5
    python main.py ask "budget 300, audit lme_0001"
    python main.py desktop-ai
    python main.py validate --dialog data/dialog.json --memory data/memory.json
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mia_lite.cli import main as cli_main  # noqa: E402

COMMANDS = {"audit", "validate", "demo", "version", "desktop-ai", "ask"}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        args = [
            "audit",
            "--dialog",
            str(ROOT / "data" / "dialog.json"),
            "--memory",
            str(ROOT / "data" / "memory.json"),
            "--out",
            str(ROOT / "reports"),
        ]
    elif args[0] not in COMMANDS and args[0] not in {"-h", "--help"}:
        args = [
            "audit",
            "--dialog",
            str(ROOT / "data" / "dialog.json"),
            "--memory",
            str(ROOT / "data" / "memory.json"),
            "--out",
            str(ROOT / "reports"),
        ] + args
    return int(cli_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
