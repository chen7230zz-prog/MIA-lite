#!/usr/bin/env python
"""Create a zip installer for MemAudit-Lite.

The archive contains the application payload, an install script that copies
it to ``%LOCALAPPDATA%\\Programs\\MemAudit-Lite``, creates shortcuts, registers an
uninstall entry and starts the program.  The user extracts the archive and
double-clicks ``安装 MemAudit-Lite.bat``.
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_VERSION = "1.2.0"


def main() -> int:
    app_dir = ROOT / "release" / "MemAudit-Lite"
    if not (app_dir / "MemAudit-Lite.exe").exists():
        print(f"missing {app_dir}; run scripts/build_exe.py first", file=sys.stderr)
        return 1
    build = ROOT / "build" / "setup_zip"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    payload = build / "payload.zip"
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(app_dir.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(app_dir))
    src = ROOT / "scripts" / "installer"
    out = ROOT / "release" / f"MemAudit-Lite-{APP_VERSION}-Setup.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        z.write(payload, "payload.zip")
        z.write(src / "install_zip.bat", "install.bat")
        z.write(src / "install_zip.bat", "安装 MemAudit-Lite.bat")
        z.write(src / "install.ps1", "install.ps1")
        z.write(src / "安装说明.txt", "安装说明.txt")
    print(f"installer zip: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
