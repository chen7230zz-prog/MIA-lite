"""Token counting with tiktoken and a clearly-labelled character fallback."""
from __future__ import annotations

import importlib.metadata
import math
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_RESOURCE_DIR = Path(__file__).resolve().parent / "resources"


def configure_tiktoken_cache() -> None:
    """Point tiktoken at the bundled encoding cache when no cache is configured."""
    if "TIKTOKEN_CACHE_DIR" in os.environ or "DATA_GYM_CACHE_DIR" in os.environ:
        return
    bundled = _RESOURCE_DIR / "tiktoken"
    if bundled.is_dir():
        os.environ["TIKTOKEN_CACHE_DIR"] = str(bundled)


configure_tiktoken_cache()


class TokenizerUnavailable(RuntimeError):
    """Raised when the requested tokenizer cannot be initialised."""


@dataclass
class TokenCountInfo:
    mode: str
    requested_mode: str
    encoding: str
    library_version: str | None
    fallback: bool
    fallback_reason: str | None
    estimator: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "requested_mode": self.requested_mode,
            "encoding": self.encoding,
            "library_version": self.library_version,
            "fallback": self.fallback,
            "fallback_reason": self.fallback_reason,
            "estimator": self.estimator,
        }


def estimate_char_tokens(text: str) -> int:
    """Deterministic character-based estimate used only as a fallback.

    One token per CJK character plus one token per four non-CJK characters,
    rounded up, with a minimum of one token for non-empty text.  This is an
    explicit approximation, not a BPE tokenizer; every report records it.
    """
    if not text or not text.strip():
        return 0
    cjk = len(_CJK_CHAR_RE.findall(text))
    other = len(text) - cjk
    return max(1, cjk + math.ceil(other / 4.0))


class TokenCounter:
    """Count tokens for a fixed tokenizer configuration."""

    def __init__(self, mode: str = "tiktoken", encoding: str = "cl100k_base"):
        if mode not in {"tiktoken", "char"}:
            raise ValueError(f"unknown tokenizer mode: {mode}")
        self.requested_mode = mode
        self.encoding = encoding
        self._enc = None
        self.fallback = False
        self.fallback_reason: str | None = None
        self.mode = mode
        if mode == "tiktoken":
            try:
                import tiktoken

                self._enc = tiktoken.get_encoding(encoding)
            except Exception as exc:  # network/cache/import failures
                self.fallback = True
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                self.mode = "char"
        try:
            self.library_version = importlib.metadata.version("tiktoken")
        except importlib.metadata.PackageNotFoundError:  # pragma: no cover
            self.library_version = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None and self.mode == "tiktoken":
            return len(self._enc.encode(text, disallowed_special=()))
        return estimate_char_tokens(text)

    def count_many(self, texts: Iterable[str]) -> list[int]:
        items = list(texts)
        if self._enc is not None and self.mode == "tiktoken":
            return [len(self._enc.encode(t, disallowed_special=())) if t else 0 for t in items]
        return [self.count(t) for t in items]

    def describe(self) -> dict[str, object]:
        info = TokenCountInfo(
            mode=self.mode,
            requested_mode=self.requested_mode,
            encoding=self.encoding if self.mode == "tiktoken" else "char_estimate",
            library_version=self.library_version,
            fallback=self.fallback,
            fallback_reason=self.fallback_reason,
            estimator=(
                "cjk_chars + ceil(non_cjk_chars / 4)"
                if self.mode == "char"
                else None
            ),
        )
        return info.to_dict()
