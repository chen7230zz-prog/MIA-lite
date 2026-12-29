"""Robust HTML -> PDF helper using Playwright + the installed Edge channel.

Headless Edge CLI is unreliable on this Windows host (it often hangs after
writing the PDF, or never writes it).  Playwright's PDF API is deterministic;
we point its temp directory at ``logs/tmp`` because the default user temp
directory can be restricted by the harness sandbox.
"""
from __future__ import annotations

import os
from pathlib import Path

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_edge() -> Path | None:
    for p in EDGE_CANDIDATES:
        if p.exists():
            return p
    return None


def _ensure_temp() -> Path:
    root = Path(__file__).resolve().parents[1]
    tmp = root / "logs" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(tmp)
    os.environ["TMP"] = str(tmp)
    return tmp


def html_to_pdf(html_path: str | Path, pdf_path: str | Path, *, timeout: float = 120.0) -> bool:
    html_path = Path(html_path).resolve()
    pdf_path = Path(pdf_path).resolve()
    if not html_path.exists():
        return False
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_temp()
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel="msedge",
                headless=True,
                args=["--disable-gpu", "--no-sandbox", "--disable-dev-shm-usage"],
            )
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(html_path.as_uri(), wait_until="networkidle", timeout=int(timeout * 1000))
            page.emulate_media(media="print")
            page.pdf(
                path=str(pdf_path),
                format="A4",
                print_background=True,
                prefer_css_page_size=True,
                margin={"top": "0", "bottom": "0", "left": "0", "right": "0"},
            )
            browser.close()
        ok = pdf_path.exists() and pdf_path.stat().st_size > 1000
        if not ok:
            print(f"PDF conversion produced no/short file: {pdf_path}")
        return ok
    except Exception as exc:
        print(f"PDF conversion failed for {html_path}: {type(exc).__name__}: {exc}")
        return False
