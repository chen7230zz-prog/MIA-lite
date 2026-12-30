#!/usr/bin/env python
"""Create the source archive (tracked plus new, non-ignored files).

Build artefacts, virtual environments, raw data and models are excluded by
``.gitignore``; the resulting zip mirrors what a fresh checkout contains plus
the working-tree updates that are about to be committed.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_VERSION = "1.2.0"


def _git_executable() -> str:
    found = shutil.which("git")
    if found:
        return found
    for rel in ("_tools/git/extract/cmd/git.exe", "_tools/git/extract/ucrt64/bin/git.exe"):
        candidate = ROOT / rel
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError("git executable not found; install Git or add it to PATH")


def main() -> int:
    git = _git_executable()
    proc = subprocess.run(
        [git, "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=str(ROOT),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(proc.stderr.decode("utf-8", "replace"), file=sys.stderr)
        return proc.returncode
    names = sorted({n for n in proc.stdout.decode("utf-8").split("\0") if n})
    files = []
    for name in names:
        if name.startswith("reports/screenshots_test/"):
            continue
        path = ROOT / name
        if path.is_file():
            files.append(path)
    out = ROOT / "release" / f"MemAudit-Lite-{APP_VERSION}-source.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in files:
            z.write(path, path.relative_to(ROOT).as_posix())
    print(f"source zip: {out} ({len(files)} files, {out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
