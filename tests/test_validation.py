from __future__ import annotations

from datetime import UTC

import pytest

from mia_lite.schema import InputValidationError
from mia_lite.validate import load_inputs, parse_dialog, parse_memory


def minimal_dialog(**overrides):
    obj = {
        "conversation_id": "c1",
        "query_id": "q1",
        "question": "What did Caroline do?",
        "time_reference": "2024-01-01T00:00:00+00:00",
        "messages": [
            {"turn_id": "t1", "speaker": "Caroline", "text": "hello", "timestamp": "2023-12-31T00:00:00+00:00"}
        ],
    }
    obj.update(overrides)
    return obj


def minimal_memory(**overrides):
    obj = {
        "conversation_id": "c1",
        "memories": [
            {"memory_id": "m1", "text": "Caroline went to a support group.", "created_at": "2023-12-01T00:00:00+00:00"}
        ],
    }
    obj.update(overrides)
    return obj


def test_dialog_minimal_and_aliases():
    d, issues = parse_dialog(minimal_dialog())
    assert d.conversation_id == "c1"
    assert d.query_id == "q1"
    assert d.time_reference.tzinfo == UTC
    assert d.message_count == 1
    assert not [i for i in issues if i.level == "error"]

    d2, _ = parse_dialog(
        {
            "session_id": "s1",
            "queryId": "q2",
            "query": "Where?",
            "question_date": "2023/05/30 23:40",
            "conversation": [
                {"id": "a", "role": "user", "content": "hi", "date": "2023-05-01T00:00:00Z"}
            ],
        }
    )
    assert d2.conversation_id == "s1"
    assert d2.query_id == "q2"
    assert d2.turns[0].turn_id == "a"
    assert d2.turns[0].speaker == "user"


def test_dialog_missing_question_is_fatal():
    obj = minimal_dialog()
    obj.pop("question")
    with pytest.raises(InputValidationError) as exc:
        parse_dialog(obj)
    assert any(i.code == "missing_question" for i in exc.value.issues)


def test_dialog_invalid_time_reference_is_fatal():
    with pytest.raises(InputValidationError) as exc:
        parse_dialog(minimal_dialog(time_reference="not-a-date"))
    assert any(i.code == "invalid_time_reference" for i in exc.value.issues)


def test_dialog_duplicate_turn_ids_fatal():
    obj = minimal_dialog()
    obj["messages"].append({"turn_id": "t1", "speaker": "A", "text": "bye"})
    with pytest.raises(InputValidationError) as exc:
        parse_dialog(obj)
    assert any(i.code == "duplicate_turn_id" for i in exc.value.issues)


def test_dialog_warnings_for_missing_ids_and_bad_timestamps():
    d, issues = parse_dialog(
        {
            "question": "hi",
            "time_reference": "2024-01-01",
            "messages": [{"speaker": "A", "text": "", "timestamp": "bad"}],
        }
    )
    codes = {i.code for i in issues}
    assert "missing_conversation_id" in codes
    assert "missing_query_id" in codes
    assert "missing_turn_id" in codes
    assert "empty_turn_text" in codes
    assert "invalid_turn_timestamp" in codes
    assert d.turns[0].timestamp is None


def test_memory_validation_and_warnings():
    mems, issues = parse_memory(
        {
            "memories": [
                {"id": "a", "content": "one", "created_at": "2023-01-01"},
                {"memory_id": "b", "text": "two"},
                {"memory_id": "c", "text": "three", "created_at": "nonsense", "source_id": "s1"},
            ]
        }
    )
    assert [m.memory_id for m in mems] == ["a", "b", "c"]
    assert mems[0].created_at is not None
    assert mems[1].created_at is None
    assert mems[2].created_at is None
    assert mems[2].source_ids == ["s1"]
    assert mems[2].metadata["_time_anomaly"] == "invalid_created_at"
    codes = {i.code for i in issues}
    assert "missing_created_at" in codes
    assert "invalid_created_at" in codes


def test_memory_duplicate_and_empty_fatal():
    with pytest.raises(InputValidationError) as exc:
        parse_memory([{"memory_id": "a", "text": "x"}, {"memory_id": "a", "text": "y"}])
    assert any(i.code == "duplicate_memory_id" for i in exc.value.issues)

    with pytest.raises(InputValidationError) as exc:
        parse_memory([{"memory_id": "a", "text": "   "}])
    assert any(i.code == "empty_memory_text" for i in exc.value.issues)

    with pytest.raises(InputValidationError) as exc:
        parse_memory([{"text": "x"}])
    assert any(i.code == "missing_memory_id" for i in exc.value.issues)


def test_memory_root_array_and_conversation_mismatch():
    mems, issues = parse_memory(
        [{"memory_id": "a", "text": "x", "created_at": "2023-01-01"}],
        conversation_id="c1",
    )
    assert len(mems) == 1
    # mismatch requires object root
    _, issues2 = parse_memory(
        {"conversation_id": "c2", "memories": [{"memory_id": "a", "text": "x"}]},
        conversation_id="c1",
    )
    assert any(i.code == "conversation_id_mismatch" for i in issues2)


def test_load_inputs_files(tmp_path):
    dpath = tmp_path / "dialog.json"
    mpath = tmp_path / "memory.json"
    import json

    dpath.write_text(json.dumps(minimal_dialog()), encoding="utf-8")
    mpath.write_text(json.dumps(minimal_memory()), encoding="utf-8")
    loaded = load_inputs(dpath, mpath)
    assert loaded.dialog.query_id == "q1"
    assert len(loaded.memories) == 1
    assert loaded.meta.dialog_sha256
    assert loaded.meta.memory_sha256
    assert loaded.meta.memory_count == 1


def test_load_inputs_missing_file():
    with pytest.raises(InputValidationError) as exc:
        load_inputs("does-not-exist.json", "also-missing.json")
    assert any(i.code == "file_not_found" for i in exc.value.issues)


def test_load_inputs_invalid_json(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(InputValidationError) as exc:
        load_inputs(bad, bad)
    assert any(i.code == "invalid_json" for i in exc.value.issues)
