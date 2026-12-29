from __future__ import annotations

from datetime import UTC, datetime

import pytest

from mia_lite.config import ConfigError, config_from_dict
from mia_lite.schema import Memory
from mia_lite.scoring import build_query_context, score_mia
from mia_lite.timeutil import age_days, parse_datetime, recency_score
from mia_lite.token_count import TokenCounter

REF = datetime(2024, 1, 1, tzinfo=UTC)


def mem(mid, text, created="2024-01-01T00:00:00+00:00"):
    return Memory(
        memory_id=mid,
        text=text,
        created_at=parse_datetime(created) if created else None,
    )


def test_parse_datetime_variants():
    assert parse_datetime("2024-01-01") == REF
    assert parse_datetime("2024-01-01T00:00:00Z") == REF
    assert parse_datetime("2024-01-01 00:00:00+00:00") == REF
    assert parse_datetime("2024-01-01T08:00:00+08:00") == REF
    assert parse_datetime("nonsense") is None
    assert parse_datetime(None) is None


def test_age_and_recency_kernel():
    assert age_days(REF, REF) == 0.0
    t, age, anomaly = recency_score(REF, REF, 30.0)
    assert t == pytest.approx(1.0)
    assert age == 0.0
    assert anomaly is None
    old = datetime(2023, 12, 2, tzinfo=UTC)  # 30 days earlier
    t2, age2, anomaly2 = recency_score(old, REF, 30.0)
    assert t2 == pytest.approx(0.5, abs=1e-9)
    assert age2 == pytest.approx(30.0)
    assert anomaly2 is None


def test_recency_missing_and_future():
    t, age, anomaly = recency_score(None, REF, 30.0)
    assert t == 0.0 and age is None and anomaly == "missing_created_at"
    future = datetime(2024, 1, 2, tzinfo=UTC)
    t2, age2, anomaly2 = recency_score(future, REF, 30.0)
    assert t2 == 0.0 and age2 == -1.0 and anomaly2 == "future_created_at"


def test_composite_score_exact():
    cfg = config_from_dict({})
    counter = TokenCounter("tiktoken", "cl100k_base")
    memories = [
        mem("m1", "Caroline attended the LGBTQ support group", "2024-01-01T00:00:00+00:00"),
        mem("m2", "Melanie painted a sunrise", "2023-12-02T00:00:00+00:00"),
        mem("m3", "Caroline attended the LGBTQ support group", None),
    ]
    scored, warnings, ctx = score_mia(
        memories,
        "When did Caroline go to the LGBTQ support group?",
        REF,
        cfg,
        counter,
    )
    by_id = {c.memory_id: c for c in scored}
    # Q = {caroline, go, lgbtq, support, group}; M1 has 4/5 and T=1
    assert by_id["m1"].components["keyword"] == pytest.approx(0.8)
    assert by_id["m1"].components["time"] == pytest.approx(1.0)
    assert by_id["m1"].score == pytest.approx(0.8 * 0.8 + 0.2 * 1.0)
    assert by_id["m2"].components["keyword"] == 0.0
    assert by_id["m2"].components["time"] == pytest.approx(0.5, abs=1e-9)
    assert by_id["m2"].score == pytest.approx(0.2 * 0.5, abs=1e-9)
    assert by_id["m3"].components["time"] == 0.0
    assert by_id["m3"].components["time_anomaly"] == "missing_created_at"
    assert by_id["m3"].score == pytest.approx(0.8 * 0.8)
    assert scored[0].memory_id == "m1"
    assert [c.rank for c in scored] == [1, 2, 3]
    assert "empty_query_keywords" not in " ".join(warnings)


def test_tie_break_keyword_then_id():
    cfg = config_from_dict(
        {"scoring": {"alpha": 0.5, "half_life_days": 30.0, "keyword_mode": "overlap"}}
    )
    counter = TokenCounter("tiktoken", "cl100k_base")
    # Both composite scores equal 0.5: K=1,T=0 vs K=0,T=1.
    memories = [
        mem("z-match", "alpha beta", None),
        mem("a-recent", "gamma delta", "2024-01-01T00:00:00+00:00"),
    ]
    scored, _, _ = score_mia(memories, "alpha beta", REF, cfg, counter)
    assert scored[0].memory_id == "z-match"
    assert scored[0].score == pytest.approx(0.5)
    assert scored[1].memory_id == "a-recent"
    assert scored[1].score == pytest.approx(0.5)
    assert scored[0].secondary > scored[1].secondary


def test_tie_break_same_keyword_by_memory_id():
    cfg = config_from_dict({"scoring": {"alpha": 0.5, "half_life_days": 30.0}})
    counter = TokenCounter("tiktoken", "cl100k_base")
    memories = [
        mem("b", "alpha beta", None),
        mem("a", "alpha beta", None),
    ]
    scored, _, _ = score_mia(memories, "alpha beta", REF, cfg, counter)
    assert [c.memory_id for c in scored] == ["a", "b"]


def test_future_timestamp_flagged():
    cfg = config_from_dict({})
    counter = TokenCounter("tiktoken", "cl100k_base")
    scored, _, _ = score_mia(
        [mem("future", "alpha", "2024-02-01T00:00:00+00:00")],
        "alpha",
        REF,
        cfg,
        counter,
    )
    assert scored[0].components["time_anomaly"] == "future_created_at"
    assert scored[0].components["time"] == 0.0


def test_empty_query_warning():
    cfg = config_from_dict({})
    counter = TokenCounter("tiktoken", "cl100k_base")
    scored, warnings, ctx = score_mia([mem("m1", "alpha beta")], "the and of", REF, cfg, counter)
    assert ctx.query_tokens == []
    assert captured_has_warning(warnings, "empty_query_keywords")
    assert scored[0].components["keyword"] == 0.0


def captured_has_warning(warnings, token):
    return any(token in w for w in warnings)


def test_keyword_modes_idf_and_idf_len():
    for mode in ["idf", "idf_len"]:
        cfg = config_from_dict({"scoring": {"alpha": 0.8, "keyword_mode": mode}})
        counter = TokenCounter("tiktoken", "cl100k_base")
        scored, _, _ = score_mia(
            [mem("m1", "alpha beta"), mem("m2", "gamma delta"), mem("m3", "alpha gamma")],
            "alpha gamma",
            REF,
            cfg,
            counter,
        )
        for c in scored:
            assert 0.0 <= c.components["keyword"] <= 1.0
            assert 0.0 <= c.score <= 1.0
        assert scored[0].memory_id == "m3"


def test_build_query_context_idf():
    ctx, toks = build_query_context(
        "alpha beta",
        [mem("m1", "alpha beta"), mem("m2", "alpha"), mem("m3", "gamma")],
        keyword_mode="idf",
    )
    assert ctx.idf is not None
    assert set(ctx.idf) == {"alpha", "beta", "gamma"}
    assert ctx.n_docs == 3
    assert ctx.avgdl == pytest.approx(4 / 3)
    assert len(toks) == 3


def test_invalid_config_rejected():
    with pytest.raises(ConfigError):
        config_from_dict({"scoring": {"alpha": 1.2}})
    with pytest.raises(ConfigError):
        config_from_dict({"scoring": {"half_life_days": 0}})
    with pytest.raises(ConfigError):
        config_from_dict({"selection": {"budget": -1}})
    with pytest.raises(ConfigError):
        config_from_dict({"tokenizer": {"mode": "wordpiece"}})
