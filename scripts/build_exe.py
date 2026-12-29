#!/usr/bin/env python
"""Build the standalone Windows desktop executable with PyInstaller.

Outputs:
    dist/MIA-lite.exe               one-file windowed executable
    release/MIA-lite.exe            copy of the built executable
    release/MIA-lite-<version>-win64.zip  exe + quick-start documents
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
APP_VERSION = "1.1.0"


def add(src: str, dest: str) -> list[str]:
    p = ROOT / src
    if not p.exists():
        print(f"[warn] missing bundle input: {src}")
        return []
    return ["--add-data", f"{p};{dest}"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--console", action="store_true", help="build a console debug executable")
    parser.add_argument("--name", default="MIA-lite")
    args = parser.parse_args()

    adds: list[str] = []
    adds += add("app/assets", "app/assets")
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
        ("reports/过程报告.pdf", "reports"),
        ("reports/交付说明.md", "reports"),
        ("reports/项目清单.md", "reports"),
        ("reports/标注手册.md", "reports"),
        ("reports/质量与复现清单.md", "reports"),
        ("reports/审计报告样例.pdf", "reports"),
        ("reports/实验数据汇总.xlsx", "reports"),
    ]:
        adds += add(rel, dest)

    cmd = [
        PY, "-m", "PyInstaller",
        "--noconfirm", "--clean" if args.clean else "--noconfirm",
        "--onefile", "--console" if args.console else "--windowed",
        "--name", args.name,
        "--icon", str(ROOT / "app" / "assets" / "mia-lite.ico"),
        "--distpath", str(ROOT / ("dist_debug" if args.console else "dist")),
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
    exe = ROOT / "dist" / "MIA-lite.exe"
    if not exe.exists():
        print("exe not produced", file=sys.stderr)
        return 1
    rel = ROOT / "release"
    rel.mkdir(exist_ok=True)
    if args.console:
        target = rel / "MIA-lite-debug.exe"
    else:
        target = rel / "MIA-lite.exe"
    shutil.copyfile(exe, target)
    print(f"exe: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    if (not args.no_zip) and (not args.console):
        zpath = rel / f"MIA-lite-{APP_VERSION}-win64.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.write(target, "MIA-lite.exe")
            for name in ["README.md", "FILE_INDEX.md"]:
                if (ROOT / name).exists():
                    z.write(ROOT / name, name)
            for name in ["交付说明.md", "项目清单.md", "质量与复现清单.md"]:
                if (ROOT / "reports" / name).exists():
                    z.write(ROOT / "reports" / name, f"docs/{name}")
            z.writestr("快速开始.txt", "MIA-lite 桌面版（Windows x64）\n\n1. 双击 MIA-lite.exe；无需 Python，无需启动 HTTP 服务。\n2. 左侧切换：审计工作台 / 方法对照 / 消融与成本 / 数据与标注 / 报告与交付。\n3. 审计工作台可切换查询、方法、B/K/α/H；点击候选行查看评分与淘汰原因。\n4. 文件 → 打开自定义 JSON：选择 dialog.json 与 memory.json 运行离线审计。\n5. 首次启动如被 SmartScreen 提示，请核对来源后选择“更多信息 → 仍要运行”。\n\n数据：200 题 / 4,000 候选对；7 种方法；CPU-only 成本测评；标签为银标准标签。\n")
        print(f"zip: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
