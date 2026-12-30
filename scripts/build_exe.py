#!/usr/bin/env python
"""Build the MemAudit-Lite desktop program in directory mode.

A directory build is used instead of a one-file executable so that startup
does not depend on extracting a bundled runtime into the system temporary
directory.  The output folder can be zipped for portable use or packaged by
``scripts/build_installer.py``.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
APP_VERSION = "1.2.0"


def add(src: str, dest: str) -> list[str]:
    p = ROOT / src
    if not p.exists():
        print(f"[warn] missing bundle input: {src}")
        return []
    return ["--add-data", f"{p};{dest}"]


QUICK_START = """MemAudit-Lite 1.2.0（Windows x64）

1. 双击 MemAudit-Lite.exe 启动程序；无需 Python，不启动网络服务。
2. 窗口顶部为菜单栏、工具栏与七个页签：审计、实时审计、方法比较、参数与成本、数据与标注、文档与结果、AI 联动。
3. 审计页切换查询、方法、B、K、α、H 后立即重算；可点击“暂停实时重算”冻结自动刷新，“继续实时重算”恢复。
4. 实时审计页选择范围与节流间隔后点击“开始实时审计”，逐题流式输出指标与趋势图；可随时“暂停”“继续”“停止”，并导出 CSV。
5. 文件 → 打开审计输入：选择 dialog.json 与 memory.json 可运行离线审计。
6. 帮助 → “使用说明与联系方式…”（F1）可查看完整使用方法；联系邮箱：chen7230zz@gmail.com。
7. 首次启动如被 SmartScreen 提示，请核对来源后选择“更多信息 → 仍要运行”。

数据：200 题，4,000 候选对；7 种方法；CPU 成本测量；主实验使用银标准标签。
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--console", action="store_true", help="build a console debug executable")
    parser.add_argument("--name", default="MemAudit-Lite")
    args = parser.parse_args()

    adds: list[str] = []
    adds += add("app/assets", "app/assets")
    adds += add("src/mia_lite/resources", "mia_lite/resources")
    for rel, dest in [
        ("results/dashboard.json", "results"),
        ("results/report", "results/report"),
        ("results/dense/scores_contriever.json", "results/dense"),
        ("results/dense/scores_bge_m3.json", "results/dense"),
        ("results/dense/dense_summary.json", "results/dense"),
        ("results/main/run_manifest.json", "results/main"),
        ("results/fullpool/run_manifest.json", "results/fullpool"),
        ("data/processed/benchmark_primary.jsonl", "data/processed"),
        ("data/processed/benchmark_stats.json", "data/processed"),
        ("data/manifests", "data/manifests"),
        ("data/samples", "data/samples"),
        ("data/labels", "data/labels"),
        ("docs", "docs"),
        ("README.md", "."),
        ("FILE_INDEX.md", "."),
        ("reports/论文.pdf", "reports"),
        ("reports/文档索引.md", "reports"),
        ("reports/项目清单.md", "reports"),
        ("reports/标注手册.md", "reports"),
        ("reports/质量与复现清单.md", "reports"),
        ("reports/审计报告样例.pdf", "reports"),
        ("reports/实验数据汇总.xlsx", "reports"),
    ]:
        adds += add(rel, dest)

    dist_root = ROOT / ("dist_debug" if args.console else "dist")
    cmd = [
        PY, "-m", "PyInstaller",
        "--noconfirm", "--clean" if args.clean else "--noconfirm",
        "--onedir",
        "--console" if args.console else "--windowed",
        "--name", args.name,
        "--icon", str(ROOT / "app" / "assets" / "mia-lite.ico"),
        "--distpath", str(dist_root),
        "--workpath", str(ROOT / "build" / "pyinstaller"),
        "--specpath", str(ROOT / "build"),
        "--paths", str(ROOT / "src"),
        "--exclude-module", "PySide6.QtWebEngineCore",
        "--exclude-module", "PySide6.QtWebEngineWidgets",
        "--exclude-module", "PySide6.QtWebEngineQuick",
        "--exclude-module", "PySide6.QtWebChannel",
        "--exclude-module", "PySide6.QtQml",
        "--exclude-module", "PySide6.QtQuick",
        "--exclude-module", "PySide6.QtQuickWidgets",
        "--exclude-module", "PySide6.Qt3DCore",
        "--exclude-module", "PySide6.Qt3DRender",
        "--exclude-module", "PySide6.QtMultimedia",
        "--exclude-module", "PySide6.QtPdf",
        "--exclude-module", "PySide6.QtPdfWidgets",
        "--exclude-module", "PySide6.QtCharts",
        "--exclude-module", "tkinter",
        "--exclude-module", "matplotlib",
        "--exclude-module", "scipy",
        "--exclude-module", "pandas",
        "--exclude-module", "fastapi",
        "--exclude-module", "uvicorn",
        *adds,
        str(ROOT / "app" / "main.py"),
    ]
    print("building:", " ".join(cmd[:12]), "...")
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        print("PyInstaller failed", file=sys.stderr)
        return proc.returncode

    built_dir = dist_root / args.name
    exe = built_dir / f"{args.name}.exe"
    if not exe.exists():
        print(f"exe not produced: {exe}", file=sys.stderr)
        return 1
    if args.console:
        print(f"debug exe: {exe} ({exe.stat().st_size / 1e6:.1f} MB); folder {built_dir}")
        return 0

    rel = ROOT / "release"
    rel.mkdir(exist_ok=True)
    target = rel / args.name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(built_dir, target)
    for name in ("README.md", "FILE_INDEX.md"):
        src = ROOT / name
        if src.exists():
            shutil.copyfile(src, target / name)
    (target / "使用说明.txt").write_text(QUICK_START, encoding="utf-8")
    exe_size = exe.stat().st_size / 1e6
    total_size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1e6
    print(f"app folder: {target} ({total_size:.1f} MB; exe {exe_size:.1f} MB)")

    if not args.no_zip:
        zpath = rel / f"MemAudit-Lite-{APP_VERSION}-win64.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(target.rglob("*")):
                if p.is_file():
                    z.write(p, Path("MemAudit-Lite") / p.relative_to(target))
            z.writestr(
                "启动 MemAudit-Lite.bat",
                '@echo off\r\nstart "" "%~dp0MemAudit-Lite\\MemAudit-Lite.exe"\r\n',
            )
        print(f"zip: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
