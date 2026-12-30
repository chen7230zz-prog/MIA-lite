"""Time parsing and the exponential recency kernel used by MemAudit-Lite."""
from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from .schema import iso

ANOMALY_MISSING = "missing_created_at"
ANOMALY_FUTURE = "future_created_at"
ANOMALY_INVALID = "invalid_created_at"


def parse_datetime(value, default_tz: str = "UTC") -> datetime | None:
    """Best-effort ISO-8601 parser returning an aware UTC datetime.

    Accepted forms: datetime objects, ``YYYY-MM-DD``, ``YYYY-MM-DD HH:MM[:SS]``,
    ``YYYY-MM-DDTHH:MM[:SS][Z|±HH:MM]`` and ``YYYY/MM/DD``.  Naive values are
    interpreted in ``default_tz`` and converted to UTC.  Returns ``None`` when
    the value cannot be parsed.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo(default_tz))
        return dt.astimezone(UTC)
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    raw = raw.replace("Z", "+00:00")
    raw = raw.replace("/", "-", 2) if raw[:4].isdigit() and raw[4:5] == "/" else raw
    # Normalise "YYYY-MM-DD HH:MM" -> ISO with T
    if "T" not in raw and " " in raw and raw[:4].isdigit():
        date_part, _, time_part = raw.partition(" ")
        raw = f"{date_part}T{time_part}"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(default_tz))
    return dt.astimezone(UTC)


def age_days(created_at: datetime, reference: datetime) -> float:
    """Age of a memory in days (reference - created_at)."""
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=UTC)
    return (reference - created_at).total_seconds() / 86400.0


def recency_score(
    created_at: datetime | None,
    reference: datetime,
    half_life_days: float,
    *,
    anomaly: str | None = None,
) -> tuple[float, float | None, str | None]:
    """Equation (2): T_i = 2 ** (-d_i / H).

    Returns ``(score, age_days, anomaly_code)``.  A missing, future-dated or
    invalid timestamp receives a score of 0 and an anomaly code.  A memory that
    is exactly at the reference time scores 1.
    """
    if anomaly == ANOMALY_INVALID or created_at is None:
        return 0.0, None, anomaly or ANOMALY_MISSING
    age = age_days(created_at, reference)
    if age < 0:
        return 0.0, age, ANOMALY_FUTURE
    score = 2.0 ** (-age / half_life_days)
    return min(1.0, max(0.0, score)), age, None


def time_metadata(created_at: datetime | None) -> dict[str, str | None]:
    """Compact time fields for reports."""
    return {"created_at": iso(created_at)}
