"""Deterministic dataset-specific timestamp parsing for the MemAudit-Lite benchmark.

All returned datetimes are timezone-aware UTC.  Every parser returns ``None``
instead of guessing when a value cannot be interpreted; callers convert
``None`` to JSON ``null`` (never to a fabricated date).

Dataset formats handled here
----------------------------
* LoCoMo: ``"1:56 pm on 8 May, 2023"`` (session date strings).
* LongMemEval-S: ``"2023/05/30 (Tue) 23:40"`` (question and session dates).
* PerLTQA v2 events: ``"May 12, 2022"`` (full date), ``"October 2021"``
  (month precision), ``"2012"`` / ``"year 2010"`` (year precision), plus
  narrative values such as ``"during an election"`` that are left ``None``.
* PerLTQA v2 dialogues: ``"2022-05-12 10:00"`` (also ``2022-9-5`` and
  ``2022-05-12 10:00:00``).

Coarse-date convention for PerLTQA events
-----------------------------------------
When only a month or year is given, the timestamp is normalised to the first
day of that period (``October 2021 -> 2021-10-01``, ``2012 -> 2012-01-01``).
The original string and the precision (``day`` / ``month`` / ``year``) are
kept in candidate metadata so downstream consumers can apply their own policy.
Values that are not calendar dates (e.g. ``"during an election"``) remain
``None``.  This convention is documented in ``docs/03_标注手册.md`` and
``data/manifests/build_notes.md``.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))

_LOC_AMPM_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\s*$",
    re.IGNORECASE,
)
_LOC_ISO_RE = re.compile(
    r"^\s*(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?\s*$"
)
_LME_RE = re.compile(
    r"^\s*(\d{4})/(\d{1,2})/(\d{1,2})\s*(?:\([^)]*\))?\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$"
)
_LME_DATE_ONLY_RE = re.compile(r"^\s*(\d{4})/(\d{1,2})/(\d{1,2})\s*$")
_ISO_DT_RE = re.compile(
    r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?\s*$"
)
_MONTH_DAY_YEAR_RE = re.compile(
    rf"^\s*({_MONTH_ALT})\s+(\d{{1,2}}),?\s+(\d{{4}})\s*$", re.IGNORECASE
)
_MONTH_YEAR_RE = re.compile(rf"^\s*({_MONTH_ALT})\s+(\d{{4}})\s*$", re.IGNORECASE)
_YEAR_RE = re.compile(r"^\s*year\s+(\d{4})\s*$", re.IGNORECASE)
_YEAR_ONLY_RE = re.compile(r"^\s*(\d{4})\s*$")

_MIN_YEAR = 1900
_MAX_YEAR = 2100


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0):
    try:
        dt = datetime(year, month, day, hour, minute, second, tzinfo=UTC)
    except ValueError:
        return None
    if not (_MIN_YEAR <= year <= _MAX_YEAR):
        return None
    return dt


def to_iso(dt: datetime | None) -> str | None:
    """Serialise an aware UTC datetime as ISO-8601 with ``+00:00``."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="seconds")


def iso_or_none(value: datetime | None) -> str | None:
    return to_iso(value)


def add_days(dt: datetime | None, days: float) -> datetime | None:
    if dt is None:
        return None
    return dt + timedelta(days=days)


def parse_locomo_datetime(value) -> datetime | None:
    """Parse a LoCoMo session date such as ``"1:56 pm on 8 May, 2023"``."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    m = _LOC_AMPM_RE.match(raw)
    if m:
        hour, minute, ampm, day, month_name, year = m.groups()
        hour_i = int(hour)
        if not 1 <= hour_i <= 12:
            return None
        if ampm.lower() == "pm" and hour_i != 12:
            hour_i += 12
        elif ampm.lower() == "am" and hour_i == 12:
            hour_i = 0
        month = _MONTHS.get(month_name.lower())
        if month is None:
            return None
        return _utc(int(year), month, int(day), hour_i, int(minute))
    m = _LOC_ISO_RE.match(raw)
    if m:
        y, mo, d, hh, mm, ss = m.groups()
        return _utc(int(y), int(mo), int(d), int(hh or 0), int(mm or 0), int(ss or 0))
    return None


def parse_lme_datetime(value) -> datetime | None:
    """Parse a LongMemEval date such as ``"2023/05/30 (Tue) 23:40"``."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    m = _LME_RE.match(raw)
    if m:
        y, mo, d, hh, mm, ss = m.groups()
        return _utc(int(y), int(mo), int(d), int(hh), int(mm), int(ss or 0))
    m = _LME_DATE_ONLY_RE.match(raw)
    if m:
        y, mo, d = m.groups()
        return _utc(int(y), int(mo), int(d))
    # Fall back to ISO-like strings (not used by the released files, harmless).
    return parse_iso_datetime(raw)


def parse_iso_datetime(value) -> datetime | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    m = _ISO_DT_RE.match(raw)
    if m:
        y, mo, d, hh, mm, ss = m.groups()
        return _utc(int(y), int(mo), int(d), int(hh or 0), int(mm or 0), int(ss or 0))
    return None


def parse_perltqa_datetime(value) -> tuple[datetime | None, str | None]:
    """Parse a PerLTQA event/dialogue timestamp.

    Returns ``(utc_datetime_or_None, precision)`` where precision is one of
    ``"day"``, ``"month"``, ``"year"`` or ``None`` when unparseable.
    """
    if value is None:
        return None, None
    raw = str(value).strip()
    if not raw:
        return None, None
    m = _ISO_DT_RE.match(raw)
    if m:
        y, mo, d, hh, mm, ss = m.groups()
        dt = _utc(int(y), int(mo), int(d), int(hh or 0), int(mm or 0), int(ss or 0))
        return (dt, "day") if dt is not None else (None, None)
    m = _MONTH_DAY_YEAR_RE.match(raw)
    if m:
        month_name, day, year = m.groups()
        month = _MONTHS.get(month_name.lower())
        if month is None:
            return None, None
        dt = _utc(int(year), month, int(day))
        return (dt, "day") if dt is not None else (None, None)
    m = _MONTH_YEAR_RE.match(raw)
    if m:
        month_name, year = m.groups()
        month = _MONTHS.get(month_name.lower())
        if month is None:
            return None, None
        dt = _utc(int(year), month, 1)
        return (dt, "month") if dt is not None else (None, None)
    m = _YEAR_RE.match(raw)
    if m:
        dt = _utc(int(m.group(1)), 1, 1)
        return (dt, "year") if dt is not None else (None, None)
    m = _YEAR_ONLY_RE.match(raw)
    if m:
        dt = _utc(int(m.group(1)), 1, 1)
        return (dt, "year") if dt is not None else (None, None)
    return None, None


def parse_perltqa_dialogue_timestamp(value) -> datetime | None:
    """Parse a PerLTQA dialogue timestamp; unparseable -> ``None``.

    Dialogue turns require at least a full calendar day; month/year-only or
    malformed values (``"20XX-04-15 10:00"``, ``"YYYY-MM-DD 10:00"``) are left
    ``None`` rather than imputed.
    """
    dt, precision = parse_perltqa_datetime(value)
    if precision != "day":
        return None
    return dt
