"""Tests for the MemAudit-Lite data pipeline, silver labels, benchmark and annotation tools.

No network access is used.  Tests either use small synthetic fixtures (time
parsing, chunking, label rules, kappa, adjudication) or validate the built
artefacts under ``data/`` (which are produced by ``scripts/build_benchmark.py``).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mia_lite.bm25 import BM25Index
from mia_lite.data import benchmark as B
from mia_lite.data.annotation import (
    adjudicate_rows,
    cohens_kappa_weighted,
    kappa_analysis,
    load_annotation_csv,
    summarize_annotations,
)
from mia_lite.data.chunking import (
    chunk_plain_text,
    chunk_turns,
    parse_speaker_line,
    split_sentences,
)
from mia_lite.data.labeling import (
    LABEL_POLICY,
    build_primary,
    equidistant_pick,
    label_locomo,
    label_longmemeval,
    label_perltqa,
)
from mia_lite.data.loaders import (
    normalize_locomo_evidence,
    social_relationship_items,
)
from mia_lite.data.timeparse import (
    add_days,
    parse_lme_datetime,
    parse_locomo_datetime,
    parse_perltqa_datetime,
    parse_perltqa_dialogue_timestamp,
    to_iso,
)
from mia_lite.text import query_keywords, tokenize
from mia_lite.token_count import TokenCounter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
LABELS = ROOT / "data" / "labels"
MANIFESTS = ROOT / "data" / "manifests"

ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00$")
FORBIDDEN_QUEUE_KEYS = {
    "label",
    "label_reason",
    "silver_label",
    "gold_evidence",
    "evidence",
    "answer",
    "session_id",
    "source_ids",
    "reference_memory_raw",
    "memory_ids",
    "turn_ids",
    "dia_ids",
    "evidence_raw",
    "evidence_unresolved",
}

ARTIFACT_FILES = {
    "primary": PROCESSED / "benchmark_primary.jsonl",
    "full": PROCESSED / "benchmark_full.jsonl",
    "stats": PROCESSED / "benchmark_stats.json",
    "queue": LABELS / "annotation_queue.jsonl",
    "template": LABELS / "annotation_template.csv",
    "silver": LABELS / "silver_labels.csv",
    "datasets": MANIFESTS / "datasets.json",
    "build": MANIFESTS / "build_manifest.json",
}


def _require_artifacts():
    missing = [str(p) for p in ARTIFACT_FILES.values() if not p.exists()]
    if missing:
        pytest.skip(f"benchmark artefacts not built: {missing}")


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _walk_keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from _walk_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_keys(item)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def counter():
    return TokenCounter("tiktoken", "cl100k_base")


# ---------------------------------------------------------------------------
# 1. Time parsing
# ---------------------------------------------------------------------------
def test_time_parsing_is_utc_iso():
    loc = parse_locomo_datetime("1:56 pm on 8 May, 2023")
    assert loc == datetime(2023, 5, 8, 13, 56, tzinfo=UTC)
    assert parse_locomo_datetime("12:19 am on 4 January, 2024") == datetime(
        2024, 1, 4, 0, 19, tzinfo=UTC
    )
    assert parse_locomo_datetime("not a date") is None
    assert to_iso(loc).endswith("+00:00")

    lme = parse_lme_datetime("2023/05/30 (Tue) 23:40")
    assert lme == datetime(2023, 5, 30, 23, 40, tzinfo=UTC)
    assert parse_lme_datetime("2023/05/20 (Sat) 02:21") == datetime(
        2023, 5, 20, 2, 21, tzinfo=UTC
    )
    assert parse_lme_datetime("2023/13/40 (X) 25:99") is None

    assert parse_perltqa_datetime("May 12, 2022") == (
        datetime(2022, 5, 12, tzinfo=UTC),
        "day",
    )
    assert parse_perltqa_datetime("October 2021") == (
        datetime(2021, 10, 1, tzinfo=UTC),
        "month",
    )
    assert parse_perltqa_datetime("year 2010") == (
        datetime(2010, 1, 1, tzinfo=UTC),
        "year",
    )
    assert parse_perltqa_datetime("2012") == (
        datetime(2012, 1, 1, tzinfo=UTC),
        "year",
    )
    assert parse_perltqa_datetime("during an election") == (None, None)
    assert parse_perltqa_datetime("73 BC") == (None, None)
    assert parse_perltqa_datetime("2022-13-40 10:00") == (None, None)

    # Dialogue timestamps require a full day; malformed values are null.
    assert parse_perltqa_dialogue_timestamp("2022-05-12 10:00") == datetime(
        2022, 5, 12, 10, 0, tzinfo=UTC
    )
    assert parse_perltqa_dialogue_timestamp("2022-9-5") == datetime(
        2022, 9, 5, tzinfo=UTC
    )
    assert parse_perltqa_dialogue_timestamp("20XX-04-15 10:00") is None
    assert parse_perltqa_dialogue_timestamp("YYYY-MM-DD 10:00") is None
    assert parse_perltqa_dialogue_timestamp("October 2021") is None

    assert add_days(loc, 1) == datetime(2023, 5, 9, 13, 56, tzinfo=UTC)
    assert add_days(None, 1) is None


def test_locomo_evidence_normalisation():
    valid, unresolved = normalize_locomo_evidence(["D8:6; D9:17", "D:11:26", "D 4"])
    assert valid == ["D8:6", "D9:17", "D11:26"]
    assert unresolved == ["?D", "?4"]
    assert normalize_locomo_evidence(None) == ([], [])


# ---------------------------------------------------------------------------
# 2. Chunking
# ---------------------------------------------------------------------------
def test_chunk_turns_invariants(counter):
    turns = [
        {"speaker": "Alice", "text": "Hello Bob! How are you doing today?", "turn_id": "t1"},
        {"speaker": "Bob", "text": "I am fine. I visited the museum yesterday. It was great.", "turn_id": "t2"},
        {"speaker": "Alice", "text": "word " * 90, "turn_id": "t3"},
        {"speaker": "Bob", "text": "Short reply.", "turn_id": "t4"},
        {"speaker": "Alice", "text": "", "turn_id": "t5"},
    ]
    chunks = chunk_turns(turns, counter, target_tokens=48)
    again = chunk_turns(turns, counter, target_tokens=48)
    assert chunks == again, "chunking must be deterministic"
    assert chunks, "non-empty turns must yield chunks"

    # every non-empty turn is represented in at least one chunk
    represented = {tid for chunk in chunks for tid in chunk.turn_ids}
    assert represented == {"t1", "t2", "t3", "t4"}

    for chunk in chunks:
        assert chunk.token_count == counter.count(chunk.text)
        assert chunk.token_count <= 48, "all chunks here should fit the target"
        lines = chunk.text.split("\n")
        assert len(lines) == len(chunk.turn_ids) or len(set(chunk.turn_ids)) <= len(lines)
        for line in lines:
            assert re.match(r"^(Alice|Bob): ", line), line
        assert 0 <= chunk.turn_start <= chunk.turn_end <= len(turns) - 1
        assert chunk.speakers and set(chunk.speakers) <= {"Alice", "Bob"}
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert [c.turn_start for c in chunks] == sorted(c.turn_start for c in chunks)


def test_chunk_turns_long_turn_split_and_speaker(counter):
    long_text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(40))
    chunks = chunk_turns(
        [{"speaker": "User", "text": long_text, "turn_id": "x1"}], counter, target_tokens=32
    )
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count == counter.count(chunk.text)
        assert chunk.token_count <= 32
        assert chunk.text.startswith("User: ")
        assert chunk.turn_ids == ["x1"]
    # No content lost: strip every "Speaker: " line prefix and compare word multisets.
    bodies = []
    for chunk in chunks:
        for line in chunk.text.split("\n"):
            assert line.startswith("User: ")
            bodies.append(line[len("User: "):])
    joined = " ".join(bodies)
    assert Counter(joined.split()) == Counter(long_text.split())


def test_chunk_plain_text_and_sentence_split(counter):
    text = " ".join(f"Event sentence {i} happened on day {i}." for i in range(30))
    chunks = chunk_plain_text(text, counter, target_tokens=32)
    assert len(chunks) > 1
    for body, tokens in chunks:
        assert tokens == counter.count(body)
        assert tokens <= 32
        assert body
    assert Counter(" ".join(body for body, _ in chunks).split()) == Counter(text.split())
    assert chunk_plain_text("", counter, 32) == []
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert parse_speaker_line("Zhang Xiaohong: Hello there.") == (
        "Zhang Xiaohong",
        "Hello there.",
    )
    assert parse_speaker_line("no speaker prefix") == ("unknown", "no speaker prefix")


# ---------------------------------------------------------------------------
# 3. Label rules on synthetic candidates
# ---------------------------------------------------------------------------
def _cand(memory_id, session_id, dia_ids):
    return {
        "memory_id": memory_id,
        "text": "text",
        "created_at": None,
        "source_ids": [],
        "session_id": session_id,
        "metadata": {"session_id": session_id, "dia_ids": dia_ids},
        "token_count": 1,
    }


def test_locomo_label_rules():
    candidates = [
        _cand("c1", "D2", ["D2:5", "D2:6"]),
        _cand("c2", "D2", ["D2:9"]),
        _cand("c3", "D1", ["D1:1"]),
        _cand("c4", "D5", ["D5:1"]),
    ]
    labelled = label_locomo(candidates, ["D2:5"])
    by_id = {c["memory_id"]: c for c in labelled}
    assert (by_id["c1"]["label"], by_id["c1"]["label_reason"]) == (2, "evidence_turn")
    assert (by_id["c2"]["label"], by_id["c2"]["label_reason"]) == (1, "same_session_context")
    assert (by_id["c3"]["label"], by_id["c3"]["label_reason"]) == (0, "not_relevant")
    assert (by_id["c4"]["label"], by_id["c4"]["label_reason"]) == (0, "not_relevant")


def test_longmemeval_label_rules_including_fallback():
    def cand(memory_id, session_id, turn_ids):
        return {
            "memory_id": memory_id,
            "text": "text",
            "created_at": None,
            "source_ids": [],
            "session_id": session_id,
            "metadata": {"session_id": session_id, "turn_ids": turn_ids},
            "token_count": 1,
        }

    candidates = [
        cand("c1", "answer_a", ["answer_a#t01"]),  # contains answer turn
        cand("c2", "answer_a", ["answer_a#t03"]),  # same answer session, no answer turn
        cand("c3", "answer_b", ["answer_b#t00"]),  # answer session without marker -> fallback
        cand("c4", "distractor", ["distractor#t00"]),
    ]
    labelled = label_longmemeval(
        candidates,
        answer_session_ids=["answer_a", "answer_b"],
        answer_turn_ids=["answer_a#t01"],
    )
    by_id = {c["memory_id"]: c for c in labelled}
    assert (by_id["c1"]["label"], by_id["c1"]["label_reason"]) == (2, "answer_turn")
    assert (by_id["c2"]["label"], by_id["c2"]["label_reason"]) == (
        1,
        "answer_session_context",
    )
    assert (by_id["c3"]["label"], by_id["c3"]["label_reason"]) == (
        2,
        "answer_session_fallback",
    )
    assert (by_id["c4"]["label"], by_id["c4"]["label_reason"]) == (0, "not_relevant")


def test_perltqa_units_labels_and_social_repr(counter):
    record = {
        "profile": {"Gender": "female", "Age": 28},
        "social_relationship": {
            "4_0": {
                "Supporting Characters": "Zhang Xiaoming",
                "Description": "younger brother",
                "Relationship": "brother",
            }
        },
        "events": {
            "4_0_0": {
                "content": "Zhang Xiaoming visited his sister. They talked about work and family. "
                "She gave him advice on healthy habits.",
                "summary": "Zhang Xiaoming asked his sister for advice.",
                "Creation Time": "May 12, 2022",
                "Theme": "family",
                "Characters": "Zhang Xiaoming",
            }
        },
        "dialogues": {
            "4_0_0#0": {
                "events": "4_0_0",
                "contents": {
                    "2022-05-12 10:00": [
                        "Zhang Xiaoming: I feel overwhelmed.",
                        "Zhang Xiaohong: Let us talk about it.",
                    ]
                },
            }
        },
    }
    units = B.build_perltqa_units("Zhang Xiaohong", record, counter, target=64)
    by_type = Counter(u["metadata"]["unit_type"] for u in units)
    assert by_type["profile"] == 2
    assert by_type["social"] == 1
    assert by_type["event_content"] >= 1
    assert by_type["event_summary"] == 1
    assert by_type["dialogue"] >= 1
    ids = [u["memory_id"] for u in units]
    assert len(ids) == len(set(ids))
    assert all(i.startswith("perltqa_zhang_xiaohong_") for i in ids)

    gender = next(u for u in units if u["metadata"].get("field") == "Gender")
    assert gender["text"] == "Gender: female"
    social = next(u for u in units if u["metadata"]["unit_type"] == "social")
    assert "Zhang Xiaoming (brother): younger brother" == social["text"]
    summary = next(u for u in units if u["metadata"]["unit_type"] == "event_summary")
    assert summary["label"] if "label" in summary else True  # unlabeled until assigned
    event_units = [
        u
        for u in units
        if u["metadata"].get("event_id") == "4_0_0"
        and u["metadata"]["unit_type"] in {"event_content", "event_summary"}
    ]
    assert event_units, "event 4_0_0 must have content and/or summary units"
    assert all(u["created_at"] == "2022-05-12T00:00:00+00:00" for u in event_units)
    dialogue = next(u for u in units if u["metadata"]["unit_type"] == "dialogue")
    assert dialogue["created_at"] == "2022-05-12T10:00:00+00:00"
    assert "Zhang Xiaoming: I feel overwhelmed." in dialogue["text"]

    # Event query: event chunks + summary -> 2; same-event dialogue -> 1.
    labelled = label_perltqa(units, {"memory_type": "events", "event_ids": ["4_0_0"]})
    reasons = {
        (c["metadata"]["unit_type"], c["label"], c["label_reason"]) for c in labelled
    }
    assert ("event_summary", 2, "evidence_event") in reasons
    assert ("event_content", 2, "evidence_event") in reasons
    assert ("dialogue", 1, "same_event_dialogue_context") in reasons
    assert ("profile", 0, "not_relevant") in reasons

    # Dialogue query: dialogue -> 2; same-event event/summary -> 1.
    labelled = label_perltqa(
        units,
        {
            "memory_type": "dialogues",
            "dialogue_ids": ["4_0_0#0"],
            "same_event_ids": ["4_0_0"],
        },
    )
    by_id = {c["memory_id"]: c for c in labelled}
    assert any(
        c["label"] == 2 and c["label_reason"] == "evidence_dialogue" for c in labelled
    )
    assert any(
        c["label"] == 1 and c["label_reason"] == "same_event_context" for c in labelled
    )

    # Profile and social queries.
    labelled = label_perltqa(units, {"memory_type": "profile", "profile_fields": ["Gender"]})
    by_id = {c["memory_id"]: c for c in labelled}
    assert by_id["perltqa_zhang_xiaohong_pf_gender"]["label"] == 2
    assert by_id["perltqa_zhang_xiaohong_pf_gender"]["label_reason"] == "evidence_profile"
    assert by_id["perltqa_zhang_xiaohong_pf_age"]["label"] == 0

    labelled = label_perltqa(
        units, {"memory_type": "social_relationship", "social_keys": ["4_0"]}
    )
    by_id = {c["memory_id"]: c for c in labelled}
    assert by_id["perltqa_zhang_xiaohong_sr_4_0"]["label"] == 2
    assert by_id["perltqa_zhang_xiaohong_sr_4_0"]["label_reason"] == "evidence_social"

    # Python-repr social string (upstream serialisation bug) is parsed.
    parsed = social_relationship_items(
        "{'13_0': {'Supporting Characters': 'Xu Liang', 'Description': 'old man', 'Relationship': 'family'}}"
    )
    assert len(parsed) == 1 and parsed[0][0] == "13_0"
    assert social_relationship_items("not a dict")[0][0] == "_raw"

    # Time reference: latest parseable event/dialogue + 1 day; unparseable -> null.
    info = B.perltqa_time_info(record)
    assert info["time_reference_iso"] == "2022-05-13T10:00:00+00:00"
    assert info["event_null"] == 0 and info["dialogue_null"] == 0
    record2 = {
        "events": {"e1": {"content": "x", "Creation Time": "during an election"}},
        "dialogues": {"d1": {"events": "e1", "contents": {"20XX-04-15 10:00": ["A: hi"]}}},
    }
    info2 = B.perltqa_time_info(record2)
    assert info2["event_null"] == 1 and info2["dialogue_null"] == 1
    assert info2["time_reference"] is None

    # Unresolvable reference memory -> None.
    evidence, unresolved = B.resolve_perltqa_evidence(
        record,
        {"memory_type": "events", "Reference Memory": "['999_0_0']"},
    )
    assert evidence is None and unresolved == ["999_0_0"]


# ---------------------------------------------------------------------------
# 4. Primary selection recipe
# ---------------------------------------------------------------------------
def _selection_fixture():
    question = "What is the capital of France and where did the user study?"
    candidates = []
    # 6 label=2 candidates
    for i in range(6):
        candidates.append(
            {
                "memory_id": f"c_rel2_{i:02d}",
                "text": f"The capital of France is Paris. Answer evidence number {i}.",
                "created_at": None,
                "source_ids": [],
                "session_id": "s1",
                "metadata": {},
                "token_count": 5,
                "label": 2,
                "label_reason": "evidence_turn",
            }
        )
    # 7 label=1 candidates
    for i in range(7):
        candidates.append(
            {
                "memory_id": f"c_rel1_{i:02d}",
                "text": f"Context about France and the capital city, number {i}.",
                "created_at": None,
                "source_ids": [],
                "session_id": "s1",
                "metadata": {},
                "token_count": 5,
                "label": 1,
                "label_reason": "same_session_context",
            }
        )
    # 27 label=0 candidates; a few share query terms (hard negatives)
    for i in range(27):
        text = (
            f"Random unrelated note about cooking and weather number {i}."
            if i >= 5
            else f"France capital study mention in a distractor note number {i}."
        )
        candidates.append(
            {
                "memory_id": f"c_rel0_{i:02d}",
                "text": text,
                "created_at": None,
                "source_ids": [],
                "session_id": f"s{i}",
                "metadata": {},
                "token_count": 5,
                "label": 0,
                "label_reason": "not_relevant",
            }
        )
    return question, candidates


def test_primary_selection_recipe_and_determinism():
    question, candidates = _selection_fixture()
    primary, meta = build_primary(candidates, question, "test_0001", seed=1234)
    again, meta2 = build_primary(candidates, question, "test_0001", seed=1234)
    assert [c["memory_id"] for c in primary] == [c["memory_id"] for c in again]
    assert meta == meta2

    assert len(primary) == 20
    ids = [c["memory_id"] for c in primary]
    assert len(ids) == len(set(ids))
    assert ids == sorted(ids), "primary candidates are sorted by memory_id"

    labels = Counter(c["label"] for c in primary)
    assert labels[2] == 6, "all rel=2 candidates must be included"
    assert labels[1] == 3, "up to 3 rel=1 candidates"
    assert labels[0] == 11
    assert meta["rel2_selected"] == 6 and meta["rel1_selected"] == 3
    assert meta["bm25_positive_score_selected"] <= 5
    assert len(meta["bm25_selected"]) == 5
    assert meta["random_fill_selected"] == 6
    assert meta["fallback_fill_selected"] == 0
    assert meta["rel2_truncated"] == 0

    # rel=1 equidistant pick over memory_id-sorted list: indices 0, 3, 6
    assert meta["rel1_picked_ids"] == ["c_rel1_00", "c_rel1_03", "c_rel1_06"]

    # BM25 selection matches an independent BM25 run over rel=0 candidates.
    rel1 = meta["rel1_picked_ids"]
    assert len(rel1) == 3
    rel0 = sorted((c for c in candidates if c["label"] == 0), key=lambda c: c["memory_id"])
    index = BM25Index([tokenize(c["text"]) for c in rel0], k1=1.5, b=0.75)
    scores = index.score(query_keywords(question))
    ranked = sorted(zip(rel0, scores), key=lambda pair: (-pair[1], pair[0]["memory_id"]))
    expected_top5 = [c["memory_id"] for c, _ in ranked[:5]]
    assert meta["bm25_selected"] == expected_top5
    assert set(expected_top5) <= set(ids)

    # Random fill uses only rel=0 candidates that were not BM25 picks.
    random_ids = {
        c["memory_id"] for c in primary if c["label"] == 0
    } - set(expected_top5)
    assert len(random_ids) == 6


def test_primary_rel2_truncation_and_equidistant_helper():
    assert equidistant_pick([0, 1, 2, 3, 4], 3) == [0, 2, 4]
    assert equidistant_pick([0, 1, 2, 3], 3) == [0, 2, 3]
    assert equidistant_pick([0, 1], 3) == [0, 1]
    assert equidistant_pick([], 3) == []

    question = "q"
    candidates = [
        {
            "memory_id": f"m{i:02d}",
            "text": f"text {i}",
            "created_at": None,
            "source_ids": [],
            "session_id": None,
            "metadata": {},
            "token_count": 2,
            "label": 2 if i < 25 else (1 if i < 28 else 0),
            "label_reason": "evidence_turn" if i < 25 else "not_relevant",
        }
        for i in range(40)
    ]
    primary, meta = build_primary(candidates, question, "trunc_0001", seed=7)
    assert len(primary) == 20
    assert all(c["label"] == 2 for c in primary)
    assert meta["rel2_total"] == 25 and meta["rel2_selected"] == 20
    assert meta["rel2_truncated"] == 5
    assert meta["rel1_selected"] == 0 and len(meta["bm25_selected"]) == 0
    assert meta["random_fill_selected"] == 0 and meta["fallback_fill_selected"] == 0
    assert [c["memory_id"] for c in primary] == [f"m{i:02d}" for i in range(20)]


# ---------------------------------------------------------------------------
# 5. Weighted Cohen's kappa and adjudication
# ---------------------------------------------------------------------------
def test_weighted_kappa_known_values_and_degenerate_cases():
    a = [0, 0, 0, 1, 1, 2]
    b = [0, 0, 1, 1, 2, 2]
    # Hand-computed reference values (quadratic 3x3 weights, linear, identity):
    # quadratic 0.75, linear 0.625, unweighted 0.5.
    assert cohens_kappa_weighted(a, b, weights="quadratic") == pytest.approx(0.75)
    assert cohens_kappa_weighted(a, b, weights="linear") == pytest.approx(0.625)
    assert cohens_kappa_weighted(a, b, weights="identity") == pytest.approx(0.5)

    analysis = kappa_analysis(a, b, weights="quadratic")
    assert analysis["n"] == 6
    assert analysis["confusion_matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert analysis["observed_agreement"] == pytest.approx(4 / 6, abs=1e-6)
    assert analysis["expected_agreement"] == pytest.approx(1 / 3, abs=1e-6)
    assert analysis["degenerate"] is False

    assert cohens_kappa_weighted([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    # Systematic disagreement: kappa is negative.
    assert cohens_kappa_weighted([0, 0, 1, 1], [1, 1, 0, 0]) < 0.0
    degenerate = kappa_analysis([1, 1, 1], [1, 1, 1])
    assert degenerate["degenerate"] is True

    with pytest.raises(ValueError):
        cohens_kappa_weighted([0, 1], [0])
    with pytest.raises(ValueError):
        cohens_kappa_weighted([0, 1], [0, 3])
    with pytest.raises(ValueError):
        cohens_kappa_weighted([], [])


def test_adjudication_workflow(tmp_path):
    rows = [
        {"query_id": "q1", "candidate_id": "c1", "annotator_a": 2, "annotator_b": 2, "adjudicated": None},
        {"query_id": "q1", "candidate_id": "c2", "annotator_a": 0, "annotator_b": 0, "adjudicated": None},
        {"query_id": "q1", "candidate_id": "c3", "annotator_a": 1, "annotator_b": 2, "adjudicated": 2},
        {"query_id": "q2", "candidate_id": "c1", "annotator_a": 2, "annotator_b": 2, "adjudicated": None},
        {"query_id": "q2", "candidate_id": "c2", "annotator_a": 0, "annotator_b": 1, "adjudicated": None},
        {"query_id": "q2", "candidate_id": "c3", "annotator_a": 1, "annotator_b": 1, "adjudicated": None},
    ]
    summary = adjudicate_rows(rows)
    assert summary["n_double_annotated"] == 6
    assert summary["n_disagree"] == 2
    assert summary["n_pending_adjudications"] == 1
    assert summary["n_missing_pair"] == 0
    assert summary["pending_adjudications"] == [{"query_id": "q2", "candidate_id": "c2"}]
    assert summary["n_adjudicated_disagreements"] == 1
    assert summary["kappa_primary"] == summary["kappa_weighted_quadratic"]
    assert summary["kappa_weighted_quadratic"] is not None
    assert summary["threshold"] == 0.70

    # Adjudicate the pending disagreement; final labels then cover all 6 rows.
    rows[4]["adjudicated"] = 1
    rows[4]["reason"] = "synthetic adjudication"
    summary2 = adjudicate_rows(rows)
    assert summary2["n_pending_adjudications"] == 0
    assert summary2["n_final_labels"] == 6
    assert summary2["final_label_distribution"] == {"0": 1, "1": 2, "2": 3}
    assert summary2["meets_threshold"] == (summary2["kappa_primary"] >= 0.70)

    # CSV round-trip and validation.
    csv_path = tmp_path / "synthetic_annotations.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "query_id",
                "candidate_id",
                "text",
                "annotator_a",
                "annotator_b",
                "adjudicated",
                "reason",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "query_id": row["query_id"],
                    "candidate_id": row["candidate_id"],
                    "text": "synthetic candidate text",
                    "annotator_a": row["annotator_a"],
                    "annotator_b": row["annotator_b"],
                    "adjudicated": "" if row["adjudicated"] is None else row["adjudicated"],
                    "reason": row.get("reason", ""),
                }
            )
    loaded = load_annotation_csv(csv_path)
    assert len(loaded) == 6
    assert loaded[0]["annotator_a"] == 2
    report = summarize_annotations(csv_path)
    assert report["source"] == str(csv_path)
    assert report["n_double_annotated"] == 6

    bad_path = tmp_path / "bad_annotations.csv"
    bad_path.write_text(
        "query_id,candidate_id,text,annotator_a,annotator_b,adjudicated,reason\n"
        "q1,c1,text,3,0,,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_annotation_csv(bad_path)


def test_annotation_cli_demo_synthetic(tmp_path, capsys):
    from mia_lite.data.annotation import main as annotation_main

    out = tmp_path / "synthetic_report.json"
    rc = annotation_main(["--demo-synthetic", "--output", str(out)])
    assert rc == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["n_double_annotated"] == 7
    assert "SYNTHETIC" in payload["source"]
    assert out.exists()
    # The shipped template is empty: no human kappa can be computed yet.
    template = LABELS / "annotation_template.csv"
    if template.exists():
        with template.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            row = next(reader)
            assert row["annotator_a"] == "" and row["annotator_b"] == ""


# ---------------------------------------------------------------------------
# 6. Built artefacts
# ---------------------------------------------------------------------------
def test_built_primary_outputs(counter):
    _require_artifacts()
    queries = list(_read_jsonl(ARTIFACT_FILES["primary"]))
    assert len(queries) == 200
    ids = [q["query_id"] for q in queries]
    assert len(ids) == len(set(ids))
    assert ids[:100] == [f"lme_{i:04d}" for i in range(1, 101)]
    assert ids[100:150] == [f"locomo_{i:04d}" for i in range(1, 51)]
    assert ids[150:] == [f"perltqa_{i:04d}" for i in range(1, 51)]

    dataset_counts = Counter(q["dataset"] for q in queries)
    assert dataset_counts == {"longmemeval": 100, "locomo": 50, "perltqa": 50}
    type_counts = Counter(q["dataset"] + ":" + q["question_type"] for q in queries)
    assert type_counts["longmemeval:temporal-reasoning"] == 27
    assert type_counts["longmemeval:multi-session"] == 27
    assert type_counts["longmemeval:knowledge-update"] == 15
    assert type_counts["longmemeval:single-session-user"] == 14
    assert type_counts["longmemeval:single-session-assistant"] == 11
    assert type_counts["longmemeval:single-session-preference"] == 6
    assert type_counts["perltqa:profile"] == 12
    assert type_counts["perltqa:social_relationship"] == 9
    assert type_counts["perltqa:events"] == 17
    assert type_counts["perltqa:dialogues"] == 12

    total_pairs = 0
    label_counts = Counter()
    for query in queries:
        candidates = query["candidates"]
        assert len(candidates) == 20
        assert query["num_candidates"] == 20
        assert query["candidate_pool_size"] >= 200
        assert query["label_policy"] == LABEL_POLICY
        assert query["annotation_status"] == "silver"
        assert query["question"] and query["answer"]
        assert query["source_query_id"]
        assert query["conversation_id"]
        assert query["gold_evidence"]["memory_ids"], "every query needs rel=2 evidence"
        assert query["time_reference"] is not None
        assert ISO_UTC_RE.match(query["time_reference"]), query["time_reference"]
        memory_ids = [c["memory_id"] for c in candidates]
        assert len(memory_ids) == len(set(memory_ids))
        assert memory_ids == sorted(memory_ids)
        labels = [c["label"] for c in candidates]
        assert set(labels) <= {0, 1, 2}
        assert labels.count(2) >= 1, f"{query['query_id']} has no label=2 candidate"
        assert all(isinstance(c["label_reason"], str) and c["label_reason"] for c in candidates)
        for candidate in candidates:
            assert candidate["memory_id"] in query["gold_evidence"]["memory_ids"] or candidate["label"] != 2
            assert candidate["text"]
            if candidate["created_at"] is not None:
                assert ISO_UTC_RE.match(candidate["created_at"]), candidate["created_at"]
            if query["dataset"] == "longmemeval":
                assert candidate["memory_id"].startswith("lme_")
                assert candidate["session_id"]
            elif query["dataset"] == "locomo":
                assert candidate["memory_id"].startswith("locomo_")
                assert candidate["session_id"]
            else:
                assert candidate["memory_id"].startswith("perltqa_")
                assert candidate["session_id"] is None
            assert candidate["token_count"] == counter.count(candidate["text"])
        total_pairs += len(candidates)
        label_counts.update(labels)

    assert total_pairs == 4000
    assert label_counts[2] >= 200
    assert sum(label_counts.values()) == 4000

    # PerLTQA empty-speaker artefact: 7 primary candidates (2 queries), no invention.
    unknown_queries = set()
    unknown_candidates = 0
    for query in queries:
        for candidate in query["candidates"]:
            if re.search(r"(?:^|\n)unknown: ", candidate["text"]):
                unknown_candidates += 1
                unknown_queries.add(query["query_id"])
    assert unknown_candidates == 7
    assert unknown_queries == {"perltqa_0037", "perltqa_0049"}
    assert all("unknown: : " in c["text"] for q in queries for c in q["candidates"] if re.search(r"(?:^|\n)unknown: ", c["text"]))
    # Every query has >= 1 label=2 and none is all-rel=2 (final eligibility rule).
    assert all(any(c["label"] == 2 for c in q["candidates"]) for q in queries)
    assert not any(all(c["label"] == 2 for c in q["candidates"]) for q in queries)


def test_built_full_pool_and_primary_subset(counter):
    _require_artifacts()
    primary_queries = {q["query_id"]: q for q in _read_jsonl(ARTIFACT_FILES["primary"])}
    full_count = 0
    full_pairs = 0
    full_labels = Counter()
    seen_queries = []
    pairs_per_query = []
    for query in _read_jsonl(ARTIFACT_FILES["full"]):
        seen_queries.append(query["query_id"])
        candidates = query["candidates"]
        assert len(candidates) == query["num_candidates"]
        assert len(candidates) >= 200
        assert len(candidates) == query["candidate_pool_size"]
        pairs_per_query.append(len(candidates))
        full_pairs += len(candidates)
        memory_ids = [c["memory_id"] for c in candidates]
        assert len(memory_ids) == len(set(memory_ids))
        assert memory_ids == sorted(memory_ids)
        labels = [c["label"] for c in candidates]
        assert set(labels) <= {0, 1, 2}
        rel2_ids = sorted(c["memory_id"] for c in candidates if c["label"] == 2)
        assert rel2_ids, f"{query['query_id']} has no rel=2 candidate in full pool"
        assert query["gold_evidence"]["memory_ids"] == rel2_ids
        assert len(rel2_ids) <= 20, "final eligibility rule keeps rel=2 sets <= 20"
        full_labels.update(labels)
        full_count += 1

        # Primary must be a labelled subset of the full pool.
        primary = primary_queries[query["query_id"]]
        full_map = {c["memory_id"]: c for c in candidates}
        for pc in primary["candidates"]:
            fc = full_map[pc["memory_id"]]
            assert (pc["text"], pc["label"], pc["label_reason"], pc["created_at"]) == (
                fc["text"],
                fc["label"],
                fc["label_reason"],
                fc["created_at"],
            )
        assert primary["candidate_pool_size"] == query["candidate_pool_size"]
        assert primary["question"] == query["question"]
        assert primary["time_reference"] == query["time_reference"]

    assert full_count == 200
    assert seen_queries == list(primary_queries.keys())
    assert full_pairs == sum(pairs_per_query)
    assert min(pairs_per_query) >= 200
    assert full_labels[2] >= 200
    # The primary has 4000 pairs; the full pool is much larger.
    assert full_pairs > 4000 * 10


def test_stats_and_manifests_consistency():
    _require_artifacts()
    stats = json.loads(ARTIFACT_FILES["stats"].read_text(encoding="utf-8"))
    manifest = json.loads(ARTIFACT_FILES["build"].read_text(encoding="utf-8"))
    datasets = json.loads(ARTIFACT_FILES["datasets"].read_text(encoding="utf-8"))

    assert stats["seed"] == 20261229
    assert stats["label_policy"] == LABEL_POLICY
    assert stats["annotation_status"] == "silver"
    assert stats["chunking"]["target_tokens"] == 64
    assert stats["chunking"]["tokenizer"]["mode"] == "tiktoken"
    assert stats["chunking"]["tokenizer"]["encoding"] == "cl100k_base"
    assert stats["chunking"]["tokenizer"]["fallback"] is False

    assert stats["counts"]["queries_total"] == 200
    assert stats["counts"]["queries_by_dataset"] == {
        "longmemeval": 100,
        "locomo": 50,
        "perltqa": 50,
    }
    assert stats["counts"]["primary_pairs"] == 4000
    assert stats["counts"]["full_pairs"] == manifest["key_counts"]["full_pairs"]
    assert stats["counts"]["full_pairs"] > 200000

    validation = stats["candidate_pool"]["validation"]
    assert validation["all_queries_meet_min"] is True
    assert validation["n_violations"] == 0
    assert validation["min_observed"] >= 200
    for dataset, values in stats["candidate_pool"]["per_dataset"].items():
        assert values["min"] >= 200
    selected_pools = stats["candidate_pool"]["perltqa_pool_sizes_selected_characters"]
    assert selected_pools and all(v >= 200 for v in selected_pools.values())
    # The two excluded PerLTQA characters are recorded (Chen Zhi's pool stays < 200).
    excluded = {e["character"]: e for e in stats["sampling"]["perltqa"]["excluded_characters"]}
    assert set(excluded) == {"Chen Zhi", "dragon beautiful"}
    assert excluded["Chen Zhi"]["pool_size"] < 200
    assert stats["candidate_pool"]["perltqa_pool_sizes"]["Chen Zhi"] == excluded["Chen Zhi"]["pool_size"]

    primary = stats["primary"]
    assert primary["n_queries"] == 200
    assert primary["n_pairs"] == 4000
    assert sum(primary["label_distribution"].values()) == 4000
    assert primary["queries_with_at_least_one_label2"] == 200
    assert primary["n_queries_all_rel2"] == 0
    assert primary["queries_all_rel2"] == []
    assert primary["n_queries_with_rel2_truncation"] == 0
    assert primary["rel2_truncated_queries"] == []
    assert primary["answer_session_fallback"]["primary_candidates"] == 0
    assert primary["answer_session_fallback"]["full_candidates"] == 0
    obs = primary["observed"]
    assert obs["component_total_check"] == 4000
    assert (
        obs["rel2_selected_total"]
        + obs["rel1_selected_total"]
        + obs["bm25_selected_total"]
        + obs["random_fill_selected_total"]
        + obs["fallback_fill_selected_total"]
        == 4000
    )
    assert obs["fallback_fill_selected_total"] == 0

    full = stats["full"]
    assert full["n_pairs"] == stats["counts"]["full_pairs"]
    assert sum(full["label_distribution"].values()) == stats["counts"]["full_pairs"]
    assert full["label_reason_distribution"].get("answer_session_fallback", 0) == 0

    # LongMemEval eligibility: 438 eligible, 62 excluded (21 + 41), exact quotas.
    lme = stats["sampling"]["longmemeval"]["selection"]
    assert lme["n_total_questions"] == 500
    assert lme["n_eligible"] == 438
    assert lme["n_excluded_no_turn_marker"] == 21
    assert lme["n_excluded_unmarked_answer_session"] == 41
    assert lme["n_excluded_total"] == 62
    assert lme["selected_by_type"] == {
        "temporal-reasoning": 27,
        "multi-session": 27,
        "knowledge-update": 15,
        "single-session-user": 14,
        "single-session-assistant": 11,
        "single-session-preference": 6,
    }
    assert lme["available_after_exclusions"] == {
        "temporal-reasoning": 107,
        "multi-session": 111,
        "knowledge-update": 70,
        "single-session-user": 64,
        "single-session-assistant": 56,
        "single-session-preference": 30,
    }

    # PerLTQA: exact quotas, <=2 per character, 30 usable/covered characters.
    perltqa = stats["sampling"]["perltqa"]
    sel = perltqa["selection"]
    assert sel["selected_total"] == 50
    assert sel["selected_by_type"] == {
        "profile": 12,
        "social_relationship": 9,
        "events": 17,
        "dialogues": 12,
    }
    assert sel["unfilled"] == {}
    assert sel["max_per_character"] == 2
    assert sel["usable_characters"] == 30 and sel["covered_characters"] == 30
    assert all(v <= 2 for v in sel["selected_per_character"].values())
    assert sum(sel["selected_per_character"].values()) == 50
    assert perltqa["qa_characters_missing_memory"] == ["dragon beautiful"]

    # LoCoMo: 5 per conversation, 50 total, all pools >= 200.
    locomo = stats["sampling"]["locomo"]
    assert len(locomo["per_conversation"]) == 10
    assert all(len(v) == 5 for v in locomo["selected_qa_indices"].values())
    assert sum(len(v) for v in locomo["selected_qa_indices"].values()) == 50
    assert all(c["pool_size"] >= 200 for c in locomo["per_conversation"])
    assert all(c["chunk_target_tokens"] == 64 for c in locomo["per_conversation"])
    assert stats["sampling"]["longmemeval"]["excluded_from_primary"]["total"] == 62
    assert stats["deviations"]["n_deviations"] == 3

    # PerLTQA empty-speaker data-quality caveat (raw lines beginning with ": ").
    dq = stats["data_quality"]
    unknown = dq["unknown_speaker_artifacts"]
    assert dq["perltqa_empty_speaker_lines"]["total"] == 984
    assert unknown["primary_double_colon_candidates"] == 7
    assert unknown["primary_double_colon_queries"] == ["perltqa_0037", "perltqa_0049"]
    assert unknown["full_double_colon_candidates"] == 224
    assert unknown["full_line_prefix_candidates"] == 251
    assert unknown["full_single_colon_candidates"] == 27
    assert unknown["primary_line_prefix_candidates"] == 7
    assert any("single-colon" in c for c in stats["caveats"])

    # Selected query IDs match the primary file.
    primary_ids = [q["query_id"] for q in _read_jsonl(ARTIFACT_FILES["primary"])]
    flat_selected = [qid for d in ("longmemeval", "locomo", "perltqa") for qid in stats["selected_query_ids"][d]]
    assert primary_ids == flat_selected

    # Raw file SHA-256 recorded in stats and manifest matches disk.
    raw_files = {
        "longmemeval_s_cleaned.json",
        "locomo10.json",
        "perltmem_en_v2.json",
        "perltqa_en_v2.json",
    }
    assert set(stats["raw_files"]) == raw_files
    assert set(manifest["raw_files"]) == raw_files
    for name in sorted(raw_files):
        digest = _sha256(RAW / name)
        assert stats["raw_files"][name]["sha256"] == digest
        assert manifest["raw_files"][name]["sha256"] == digest
        assert stats["raw_files"][name]["size_bytes"] == (RAW / name).stat().st_size

    # Output hashes in build_manifest match the files on disk.
    for rel, info in manifest["outputs"].items():
        path = ROOT / rel
        assert path.exists(), rel
        assert _sha256(path) == info["sha256"], rel
        assert path.stat().st_size == info["size_bytes"], rel
    assert "data/processed/benchmark_primary.jsonl" in manifest["outputs"]
    assert "data/processed/benchmark_full.jsonl" in manifest["outputs"]
    assert "data/labels/annotation_queue.jsonl" in manifest["outputs"]

    # Datasets manifest: verified licenses + provenance + evidence files.
    assert set(datasets["datasets"]) == {"longmemeval", "locomo", "perltqa"}
    assert datasets["datasets"]["locomo"]["license"] == "CC BY-NC 4.0"
    assert datasets["datasets"]["perltqa"]["license"] == "CC BY-NC 4.0"
    assert datasets["datasets"]["longmemeval"]["license"] == "MIT"
    for name, entry in datasets["datasets"].items():
        assert entry["license_verified"] is True
        assert entry["raw_files"] and entry["raw_files"][0]["sha256"]
        assert entry["raw_files"][0]["source_url"].startswith("https://")
        assert entry["selected_query_ids"] == stats["selected_query_ids"][name]
    evidence_files = {Path(e["path"]).name for e in datasets["license_evidence"]}
    assert {"locomo_LICENSE.txt", "perltqa_LICENSE.txt", "longmemeval_LICENSE.txt"} <= evidence_files
    for e in datasets["license_evidence"]:
        assert (ROOT / e["path"]).exists()


def test_annotation_queue_is_blind_and_matches_primary():
    _require_artifacts()
    primary_queries = {q["query_id"]: q for q in _read_jsonl(ARTIFACT_FILES["primary"])}
    queue = list(_read_jsonl(ARTIFACT_FILES["queue"]))
    assert len(queue) == 200
    assert [q["query_id"] for q in queue] == list(primary_queries.keys())

    changed_order = 0
    for record in queue:
        primary = primary_queries[record["query_id"]]
        assert record["blind"] is True
        assert record["annotation_status"] == "unlabeled"
        assert record["candidate_count"] == 20
        assert record["question"] == primary["question"]
        assert record["time_reference"] == primary["time_reference"]
        assert record["dataset"] == primary["dataset"]
        assert "answer" not in record

        # No forbidden key anywhere in the record (labels/evidence/answer/session ids).
        keys = set(_walk_keys(record))
        assert not (keys & FORBIDDEN_QUEUE_KEYS), keys & FORBIDDEN_QUEUE_KEYS
        assert "silver_label" not in keys and "label_reason" not in keys

        queue_ids = [c["candidate_id"] for c in record["candidates"]]
        primary_ids = [c["memory_id"] for c in primary["candidates"]]
        assert sorted(queue_ids) == sorted(primary_ids)
        assert all(c["memory_id"] == c["candidate_id"] for c in record["candidates"])
        assert all(c["text"] and c["token_count"] >= 1 for c in record["candidates"])
        assert all(
            c["created_at"] is None or ISO_UTC_RE.match(c["created_at"])
            for c in record["candidates"]
        )
        assert all(
            c["source"]["dataset"] == record["dataset"]
            and c["source"]["raw_file"]
            and c["source"]["conversation_id"] == record["conversation_id"]
            for c in record["candidates"]
        )
        # Candidate order is shuffled with a fixed seed (not the primary memory_id order).
        if queue_ids != primary_ids:
            changed_order += 1
        # Candidate text must match the primary candidate with the same id.
        primary_map = {c["memory_id"]: c for c in primary["candidates"]}
        for c in record["candidates"]:
            assert c["text"] == primary_map[c["candidate_id"]]["text"]
            assert c["created_at"] == primary_map[c["candidate_id"]]["created_at"]
    assert changed_order >= 190, "annotation queue should be shuffled relative to primary order"


def test_silver_labels_and_template_match_primary():
    _require_artifacts()
    primary = list(_read_jsonl(ARTIFACT_FILES["primary"]))
    primary_by_key = {}
    for query in primary:
        for candidate in query["candidates"]:
            primary_by_key[(query["query_id"], candidate["memory_id"])] = (query, candidate)

    with ARTIFACT_FILES["silver"].open("r", encoding="utf-8", newline="") as fh:
        silver_reader = csv.DictReader(fh)
        assert silver_reader.fieldnames == [
            "query_id",
            "candidate_id",
            "text",
            "created_at",
            "silver_label",
            "label_reason",
            "dataset",
            "question_type",
            "in_primary",
        ]
        silver_rows = list(silver_reader)
    assert len(silver_rows) == 4000
    silver_keys = set()
    for row in silver_rows:
        key = (row["query_id"], row["candidate_id"])
        assert key not in silver_keys
        silver_keys.add(key)
        assert key in primary_by_key
        query, candidate = primary_by_key[key]
        assert row["text"] == candidate["text"]
        assert int(row["silver_label"]) == candidate["label"]
        assert row["label_reason"] == candidate["label_reason"]
        assert row["dataset"] == query["dataset"]
        assert row["question_type"] == query["question_type"]
        assert row["in_primary"] == "1"
        assert (row["created_at"] or None) == (candidate["created_at"] or None)

    with ARTIFACT_FILES["template"].open("r", encoding="utf-8", newline="") as fh:
        template_reader = csv.DictReader(fh)
        assert template_reader.fieldnames == [
            "query_id",
            "candidate_id",
            "text",
            "annotator_a",
            "annotator_b",
            "adjudicated",
            "reason",
        ]
        template_rows = list(template_reader)
    assert len(template_rows) == 4000
    template_keys = set()
    for row in template_rows:
        key = (row["query_id"], row["candidate_id"])
        assert key not in template_keys
        template_keys.add(key)
        assert key in primary_by_key
        assert row["text"] == primary_by_key[key][1]["text"]
        assert row["annotator_a"] == ""
        assert row["annotator_b"] == ""
        assert row["adjudicated"] == ""
        assert row["reason"] == ""
    assert silver_keys == template_keys == set(primary_by_key)


def test_deterministic_rebuild_real_locomo_and_primary():
    if not (RAW / "locomo10.json").exists():
        pytest.skip("locomo10.json not available")
    tc = TokenCounter("tiktoken", "cl100k_base")
    config = B.BuildConfig()
    conversations = B.load_locomo(RAW / "locomo10.json")
    queries_a, meta_a = B.build_locomo_queries(conversations, tc, config)
    queries_b, meta_b = B.build_locomo_queries(
        B.load_locomo(RAW / "locomo10.json"), tc, config
    )
    assert len(queries_a) == 50
    assert json.dumps(queries_a, sort_keys=True) == json.dumps(queries_b, sort_keys=True)
    assert meta_a == meta_b

    # Rebuilding the primary subset and queue order is deterministic too.
    for query in queries_a[:5]:
        p1, m1 = build_primary(query["candidates"], query["question"], query["query_id"], config.seed)
        p2, m2 = build_primary(
            list(reversed(query["candidates"])),
            query["question"],
            query["query_id"],
            config.seed,
        )
        assert [c["memory_id"] for c in p1] == [c["memory_id"] for c in p2]
        assert m1 == m2
        q1 = B.build_queue_record(query, p1, config.seed)
        q2 = B.build_queue_record(query, p2, config.seed)
        assert q1 == q2
        assert q1["blind"] is True

    # The primary records built from this rebuild are byte-identical to the
    # LoCoMo rows already stored on disk (same seed, seed + target tokens).
    if ARTIFACT_FILES["primary"].exists():
        stored = {
            q["query_id"]: q for q in _read_jsonl(ARTIFACT_FILES["primary"])
        }
        rebuilt = {}
        for query in queries_a:
            primary_candidates, selection_meta = build_primary(
                query["candidates"],
                query["question"],
                query["query_id"],
                config.seed,
            )
            row = dict(query)
            row["candidates"] = primary_candidates
            row["num_candidates"] = len(primary_candidates)
            row["selection"] = selection_meta
            rebuilt[query["query_id"]] = row
        for qid, row in rebuilt.items():
            assert json.dumps(row, sort_keys=True, ensure_ascii=False) == json.dumps(
                stored[qid], sort_keys=True, ensure_ascii=False
            ), qid
