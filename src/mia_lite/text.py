"""Deterministic bilingual preprocessing for keyword overlap and BM25.

Design decisions (documented in docs/02_系统设计与契约.md):
* Unicode NFKC, full-width to half-width, lower-case for Latin text.
* Possessive ``'s`` is removed before tokenisation.
* Chinese runs are segmented with jieba; English/digit runs use ``[a-z0-9]+``.
* Numeric tokens are normalised (leading zeros and trailing decimal zeros
  removed) so that "05", "5" and "5.0" compare equal.
* Stop words are removed; single-character Latin tokens are dropped, while
  single-character Chinese content words are retained.
"""
from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path

_RESOURCE_DIR = Path(__file__).resolve().parent / "resources"
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_LATIN_RE = re.compile(r"[a-z0-9]+")
_POSSESSIVE_RE = re.compile(r"(?<=[a-z])['\u2019]s\b")
_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
_WS_RE = re.compile(r"\s+")

_jieba_ready = False


def _ensure_jieba() -> None:
    global _jieba_ready
    if _jieba_ready:
        return
    try:
        import jieba

        jieba.setLogLevel(logging.WARNING)
        jieba.initialize()
    except Exception:  # pragma: no cover - optional dependency fallback
        pass
    _jieba_ready = True


@lru_cache(maxsize=1)
def _load_stopwords() -> tuple[frozenset[str], frozenset[str]]:
    def read(name: str) -> frozenset[str]:
        path = _RESOURCE_DIR / name
        if not path.exists():
            return frozenset()
        return frozenset(
            line.strip().lower()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        )

    return read("stopwords_en.txt"), read("stopwords_zh.txt")


def stopwords_en() -> frozenset[str]:
    return _load_stopwords()[0]


def stopwords_zh() -> frozenset[str]:
    return _load_stopwords()[1]


def normalize_text(text: str) -> str:
    """Apply Unicode NFKC and collapse whitespace."""
    if text is None:
        return ""
    out = unicodedata.normalize("NFKC", str(text))
    out = out.replace("\u00a0", " ").replace("\u200b", "")
    out = out.replace("\u2019", "'").replace("\u2018", "'")
    out = out.replace("\u201c", '"').replace("\u201d", '"')
    return _WS_RE.sub(" ", out).strip()


def normalize_number(token: str) -> str:
    """Canonical textual form of a numeric token."""
    if not _NUMBER_RE.match(token):
        return token
    if "." in token:
        token = token.rstrip("0").rstrip(".")
        if not token:
            token = "0"
    if token.isdigit():
        token = str(int(token))
    return token


def detect_language(text: str) -> str:
    """Return 'zh' when the text contains CJK characters, else 'en'."""
    return "zh" if _CJK_RE.search(normalize_text(text)) else "en"


def tokenize(text: str, language: str = "auto") -> list[str]:
    """Tokenise mixed Chinese/English text into a deterministic token list."""
    text = normalize_text(text).lower()
    if not text:
        return []
    if language not in {"auto", "zh", "en"}:
        raise ValueError(f"unsupported language: {language}")
    sw_en, sw_zh = _load_stopwords()
    text = _POSSESSIVE_RE.sub("", text)

    tokens: list[str] = []
    pos = 0
    for match in _CJK_RE.finditer(text):
        # Latin/digit span before this Chinese run
        latin = text[pos : match.start()]
        tokens.extend(_tokenize_latin(latin, sw_en))
        cjk = match.group(0)
        if language != "en":
            _ensure_jieba()
            try:
                parts = __import__("jieba").lcut(cjk)
            except Exception:  # pragma: no cover - defensive
                parts = list(cjk)
            for part in parts:
                p = part.strip().lower()
                if not p or p in sw_zh:
                    continue
                if _CJK_RE.fullmatch(p) or len(p) > 0:
                    tokens.append(p)
        else:
            tokens.extend(_tokenize_latin(cjk, sw_en))
        pos = match.end()
    tokens.extend(_tokenize_latin(text[pos:], sw_en))
    return tokens


def _tokenize_latin(span: str, sw_en: frozenset[str]) -> list[str]:
    out: list[str] = []
    for raw in _LATIN_RE.findall(span):
        tok = normalize_number(raw)
        if not tok or tok in sw_en:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        out.append(tok)
    return out


def unique_preserve(tokens: Iterable[str]) -> list[str]:
    """Deduplicate while preserving first-occurrence order."""
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def query_keywords(question: str) -> list[str]:
    """Ordered unique keyword set Q for a query."""
    return unique_preserve(tokenize(question))


def keyword_overlap(query_tokens: Sequence[str], memory_tokens: Sequence[str]) -> tuple[float, list[str]]:
    """Equation (1): K_i = |Q ∩ M_i| / |Q|.

    ``query_tokens`` and ``memory_tokens`` are treated as sets.  If Q is empty
    the score is 0 by definition.
    """
    q = set(query_tokens)
    if not q:
        return 0.0, []
    m = set(memory_tokens)
    matched = sorted(q & m)
    return len(matched) / len(q), matched


def idf_table(documents: Sequence[Sequence[str]]) -> dict[str, float]:
    """Positive BM25-style IDF values over a candidate pool."""
    n = len(documents)
    df: Counter[str] = Counter()
    for tokens in documents:
        df.update(set(tokens))
    out: dict[str, float] = {}
    for term, freq in df.items():
        # Always positive, including terms that occur in every document.
        out[term] = math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)
    return out


def keyword_score(
    query_tokens: Sequence[str],
    memory_tokens: Sequence[str],
    mode: str = "overlap",
    idf: dict[str, float] | None = None,
) -> tuple[float, list[str]]:
    """Score a memory against a query using the selected keyword variant.

    Modes
    -----
    overlap : Eq. (1), |Q ∩ M| / |Q|.
    idf     : sum_{t in Q ∩ M} idf(t) / sum_{t in Q} idf(t).
    idf_len : IDF-weighted cosine over binary term vectors (length-normalised).
    """
    q = set(query_tokens)
    if not q:
        return 0.0, []
    m = set(memory_tokens)
    matched = sorted(q & m)
    if mode == "overlap":
        return len(matched) / len(q), matched
    if idf is None:
        raise ValueError("idf table is required for keyword modes 'idf' and 'idf_len'")
    if mode == "idf":
        denom = sum(idf.get(t, 0.0) for t in q)
        num = sum(idf.get(t, 0.0) for t in matched)
        return (num / denom if denom > 0 else 0.0), matched
    if mode == "idf_len":
        # Cosine between binary IDF-weighted term vectors.
        dot = sum(idf.get(t, 0.0) ** 2 for t in matched)
        norm_q = math.sqrt(sum(idf.get(t, 0.0) ** 2 for t in q))
        norm_m = math.sqrt(sum(idf.get(t, 0.0) ** 2 for t in m))
        if norm_q <= 0 or norm_m <= 0:
            return 0.0, matched
        return dot / (norm_q * norm_m), matched
    raise ValueError(f"unknown keyword mode: {mode}")


def truncate_text(text: str, max_chars: int = 120) -> str:
    """Collapse whitespace and truncate for Markdown tables."""
    clean = _WS_RE.sub(" ", str(text)).strip()
    if len(clean) <= max_chars:
        return clean
    return clean[: max(0, max_chars - 1)].rstrip() + "…"


def escape_markdown_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r", " ")
        .replace("\n", "<br>")
    )
