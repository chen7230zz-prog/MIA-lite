"""Deterministic token-budgeted chunking for the MemAudit-Lite benchmark.

Design (``docs/02_系统设计与契约.md`` Section 4.3): target ``target_tokens``
tiktoken ``cl100k_base`` tokens per chunk.  Consecutive turns are packed
greedily in order; a turn that alone exceeds the budget is split on sentence
boundaries and, if a single sentence is still too long, on word boundaries.
Chunks are allowed to slightly exceed the target only when a single indivisible
piece does.  Every decision is deterministic: no sampling, no randomness and
no dependence on hash order.

The chunk text format for conversations is ``"Speaker: text"`` lines joined by
``\\n`` so that speaker labels survive chunking.  Long plain texts (PerLTQA
event bodies) are packed with a single space between sentences.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..token_count import TokenCounter

_WS_RE = re.compile(r"\s+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")

DEFAULT_TARGET_TOKENS = 64
MIN_PIECE_TOKEN_BUDGET = 8


@dataclass
class TurnChunk:
    """One deterministic chunk built from one or more conversation turns."""

    text: str
    token_count: int
    turn_ids: list[str] = field(default_factory=list)
    speakers: list[str] = field(default_factory=list)
    turn_start: int = 0
    turn_end: int = 0
    chunk_index: int = 0


def normalize_whitespace(text: object) -> str:
    if text is None:
        return ""
    return _WS_RE.sub(" ", str(text)).strip()


def split_sentences(text: str) -> list[str]:
    """Split on sentence-final punctuation followed by whitespace.

    Conservative by design: it may split at abbreviations, which only makes
    chunks smaller, never larger.  Empty pieces are dropped.
    """
    clean = normalize_whitespace(text)
    if not clean:
        return []
    parts = [p.strip() for p in _SENT_RE.split(clean)]
    return [p for p in parts if p]


def _split_long_sentence(sentence: str, counter: TokenCounter, budget: int) -> list[str]:
    """Split a sentence that exceeds ``budget`` tokens on word boundaries."""
    words = sentence.split()
    if not words:
        return []
    pieces: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join(current + [word])
        if current and counter.count(trial) > budget:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _pieces_with_speaker(
    text: str, speaker: str, counter: TokenCounter, target_tokens: int
) -> list[str]:
    prefix = f"{speaker}: "
    budget = max(MIN_PIECE_TOKEN_BUDGET, target_tokens - counter.count(prefix))
    pieces: list[str] = []
    for sentence in split_sentences(text):
        if counter.count(sentence) <= budget:
            pieces.append(sentence)
        else:
            pieces.extend(_split_long_sentence(sentence, counter, budget))
    return pieces


def _plain_pieces(text: str, counter: TokenCounter, target_tokens: int) -> list[str]:
    pieces: list[str] = []
    for sentence in split_sentences(text):
        if counter.count(sentence) <= target_tokens:
            pieces.append(sentence)
        else:
            pieces.extend(_split_long_sentence(sentence, counter, target_tokens))
    return pieces


def chunk_turns(
    turns: Sequence[dict],
    counter: TokenCounter,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
) -> list[TurnChunk]:
    """Pack conversation turns into deterministic chunks.

    ``turns`` items need ``speaker``, ``text`` and optionally ``turn_id``.
    Turn indices (``turn_start`` / ``turn_end``) are 0-based positions in the
    supplied sequence, inclusive.
    """
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    chunks: list[TurnChunk] = []
    current: list[tuple[int, str, str, str]] = []  # (turn_idx, speaker, turn_id, piece)
    current_text = ""
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_text, current_tokens
        if not current:
            return
        turn_ids: list[str] = []
        speakers: list[str] = []
        for _idx, speaker, turn_id, _piece in current:
            if turn_id not in turn_ids:
                turn_ids.append(turn_id)
            if speaker not in speakers:
                speakers.append(speaker)
        chunks.append(
            TurnChunk(
                text=current_text,
                token_count=current_tokens,
                turn_ids=turn_ids,
                speakers=speakers,
                turn_start=current[0][0],
                turn_end=current[-1][0],
                chunk_index=len(chunks),
            )
        )
        current = []
        current_text = ""
        current_tokens = 0

    for turn_idx, turn in enumerate(turns):
        text = normalize_whitespace(turn.get("text", ""))
        if not text:
            continue
        speaker = normalize_whitespace(turn.get("speaker", "")) or "unknown"
        turn_id = str(turn.get("turn_id") or f"t{turn_idx + 1:04d}")
        pieces = _pieces_with_speaker(text, speaker, counter, target_tokens)
        for piece in pieces:
            line = f"{speaker}: {piece}"
            candidate = f"{current_text}\n{line}" if current_text else line
            candidate_tokens = counter.count(candidate)
            if not current or candidate_tokens <= target_tokens:
                current.append((turn_idx, speaker, turn_id, piece))
                current_text = candidate
                current_tokens = candidate_tokens
            else:
                flush()
                current = [(turn_idx, speaker, turn_id, piece)]
                current_text = line
                current_tokens = counter.count(line)
    flush()
    return chunks


def chunk_plain_text(
    text: str,
    counter: TokenCounter,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
) -> list[tuple[str, int]]:
    """Pack a long plain text (no speaker labels) into chunks."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    pieces = _plain_pieces(text, counter, target_tokens)
    chunks: list[tuple[str, int]] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}" if current else piece
        if not current or counter.count(candidate) <= target_tokens:
            current = candidate
        else:
            chunks.append((current, counter.count(current)))
            current = piece
    if current:
        chunks.append((current, counter.count(current)))
    return chunks


def parse_speaker_line(line: str) -> tuple[str, str]:
    """Split ``"Speaker: text"`` into ``(speaker, text)``.

    Falls back to ``("unknown", line)`` when no short speaker prefix exists.
    """
    clean = normalize_whitespace(line)
    if ":" in clean:
        head, _, tail = clean.partition(":")
        candidate = head.strip()
        # PerLTQA speaker names may contain spaces ("Zhang Xiaohong"); time-like
        # prefixes ("10:30") are rejected because they start with a digit.
        if (
            0 < len(candidate) <= 40
            and len(candidate.split()) <= 4
            and not candidate[0].isdigit()
            and re.fullmatch(r"[A-Za-z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff .'\-]*", candidate)
        ):
            return candidate, tail.strip()
    return "unknown", clean
