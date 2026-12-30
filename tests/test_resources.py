"""Runtime data files required for offline, exact-token audits."""
from __future__ import annotations

from pathlib import Path

from mia_lite.text import stopwords_en, stopwords_zh
from mia_lite.token_count import _RESOURCE_DIR, TokenCounter


def test_stopword_resources_are_present_and_loaded():
    assert (_RESOURCE_DIR / "stopwords_en.txt").exists()
    assert (_RESOURCE_DIR / "stopwords_zh.txt").exists()
    assert "the" in stopwords_en()
    assert "的" in stopwords_zh()


def test_bundled_tiktoken_cache_works_without_network(monkeypatch):
    cache = _RESOURCE_DIR / "tiktoken"
    files = list(cache.glob("*"))
    assert files, "bundled tiktoken cache is missing"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)
    counter = TokenCounter("tiktoken", "cl100k_base")
    assert counter.fallback is False
    assert counter.describe()["mode"] == "tiktoken"
    assert counter.count("hello world") == 2


def test_build_script_bundles_runtime_resources():
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_exe.py"
    text = script.read_text(encoding="utf-8")
    assert 'add("src/mia_lite/resources", "mia_lite/resources")' in text


def test_packaging_metadata_declares_desktop_dependencies():
    root = Path(__file__).resolve().parents[1]
    requirements = (root / "requirements.txt").read_text(encoding="utf-8")
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "PySide6==" in requirements
    assert "PyInstaller==" in requirements
    assert 'requires-python = ">=3.11"' in pyproject
    assert 'desktop = ["PySide6' in pyproject
