"""Tests for dense retrieval (``mia_lite.dense``), the dense CLI and cost aggregation.

The suite uses pure functions for pooling / normalisation / coverage checks, a
deterministic fake encoder for the CLI smoke test, and (when the local snapshot
is present) a minimal real Contriever encode to confirm that identical texts
produce cosine 1.  BGE-M3 is never loaded in unit tests because a CPU encode of
the 568M model takes tens of seconds; its file-size guard is tested with a
temporary file instead.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
CONTRIEVER_DIR = ROOT / "models" / "facebook__contriever"

from mia_lite import dense
from mia_lite.methods import score_dense
from mia_lite.selection import select_greedy


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_dense = _load_script("run_dense")
run_cost = _load_script("run_cost")


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
def _queries() -> list[dict]:
    """Two-query synthetic benchmark; the garden text is shared across queries."""
    return [
        {
            "query_id": "q1",
            "dataset": "synthetic",
            "conversation_id": "c1",
            "question": "What did I buy at the farmers market?",
            "time_reference": "2023-05-30T12:00:00+00:00",
            "candidates": [
                {
                    "memory_id": "m1",
                    "text": "We went to the farmers market and bought apples and bread.",
                    "created_at": "2023-05-20T09:00:00+00:00",
                },
                {
                    "memory_id": "m2",
                    "text": "The weather was rainy all week.",
                    "created_at": "2023-05-01T09:00:00+00:00",
                },
                {
                    "memory_id": "m3",
                    "text": "Shared memory text about a garden.",
                    "created_at": "2023-05-28T09:00:00+00:00",
                },
            ],
        },
        {
            "query_id": "q2",
            "dataset": "synthetic",
            "conversation_id": "c2",
            "question": "Where did we go on Saturday morning?",
            "time_reference": "2023-06-02T12:00:00+00:00",
            "candidates": [
                {
                    "memory_id": "m1",
                    "text": "We went to the farmers market and bought apples and bread.",
                    "created_at": "2023-05-20T09:00:00+00:00",
                },
                {
                    "memory_id": "m4",
                    "text": "Shared memory text about a garden.",
                    "created_at": "2023-05-27T09:00:00+00:00",
                },
                {
                    "memory_id": "m5",
                    "text": "My sister lives in a small apartment downtown.",
                    "created_at": "2022-01-01T09:00:00+00:00",
                },
            ],
        },
    ]


def _write_benchmark(tmp_path: Path) -> Path:
    path = tmp_path / "benchmark_tiny.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in _queries())
    return path


class FakeEncoder:
    """Deterministic hashing encoder (dim=8) used to exercise the CLI cheaply."""

    model = "contriever"
    dim = 8
    pooling = "mean"
    device = "cpu"
    torch_version = torch.__version__
    transformers_version = "fake-transformers"
    threads = 2
    weight_file = "pytorch_model.bin"
    weight_bytes = 1234

    def __init__(self) -> None:
        self.load_seconds = 0.0

    def encode(
        self,
        texts,
        *,
        batch_size=32,
        max_length=512,
        verbose=False,
        label="texts",
    ) -> np.ndarray:
        texts = [str(t) for t in texts]
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = np.frombuffer(digest[: self.dim], dtype=np.uint8).astype(np.float32) + 1.0
            out[i] = vec / np.linalg.norm(vec)
        return out


# ---------------------------------------------------------------------------
# 1. Model specs and file verification
# ---------------------------------------------------------------------------
def test_model_specs_are_pinned() -> None:
    contriever = dense.model_spec("contriever")
    assert contriever["repo"] == "facebook/contriever"
    assert contriever["revision"] == "2bd46a25019aeea091fd42d1f0fd4801675cf699"
    assert contriever["dim"] == 768
    assert contriever["pooling"] == "mean"

    bge = dense.model_spec("bge_m3")
    assert bge["repo"] == "BAAI/bge-m3"
    assert bge["revision"] == "5617a9f61b028005a4858fdac845db406aefb181"
    assert bge["dim"] == 1024
    assert bge["pooling"] == "cls"

    with pytest.raises(ValueError):
        dense.model_spec("not-a-model")


def test_check_model_files_rejects_truncated_bge(tmp_path: Path) -> None:
    def _snapshot(model: str, weight_bytes: int) -> Path:
        directory = tmp_path / model
        directory.mkdir()
        (directory / "config.json").write_text("{}", encoding="utf-8")
        (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
        (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (directory / "pytorch_model.bin").write_bytes(b"x" * weight_bytes)
        return directory

    # Contriever has no exact-size requirement: existence suffices.
    c_dir = _snapshot("contriever_ok", 5)
    info = dense.check_model_files("contriever", model_dir=c_dir)
    assert info["weight_bytes"] == 5

    # BGE-M3 must be exactly 2271145830 bytes; a truncated download is rejected.
    b_dir = _snapshot("bge_m3_bad", 5)
    with pytest.raises(dense.ModelFileError, match="expected 2271145830"):
        dense.check_model_files("bge_m3", model_dir=b_dir)

    # Missing config.json is rejected too.
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(dense.ModelFileError):
        dense.check_model_files("contriever", model_dir=empty)


# ---------------------------------------------------------------------------
# 2. Pooling / normalisation / cosine (pure functions)
# ---------------------------------------------------------------------------
def test_mean_pool_ignores_padding_and_preserves_shape() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[1.0, 1.0], [2.0, 2.0], [0.0, 0.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    pooled = dense.mean_pool(hidden, mask)
    assert pooled.shape == (2, 2)
    # Row 0: real tokens are (1,2) and (3,4) -> (2,3); the padded (5,6) is ignored.
    assert torch.allclose(pooled[0], torch.tensor([2.0, 3.0]))
    # Row 1: (1,1), (2,2), (0,0) -> (1,1).
    assert torch.allclose(pooled[1], torch.tensor([1.0, 1.0]))

    # Changing only padded positions must not change the pooled vector.
    hidden2 = hidden.clone()
    hidden2[0, 2] = torch.tensor([100.0, -100.0])
    assert torch.allclose(dense.mean_pool(hidden2, mask), pooled)

    # Empty mask row is clamped, not NaN.
    empty = dense.mean_pool(hidden, torch.tensor([[1, 1, 0], [0, 0, 0]]))
    assert torch.isfinite(empty).all()

    with pytest.raises(ValueError):
        dense.mean_pool(hidden[0], mask)  # 2-D input
    with pytest.raises(ValueError):
        dense.mean_pool(hidden, torch.ones(2, 2, dtype=torch.long))  # mask mismatch


def test_cls_pool_and_dispatch() -> None:
    hidden = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    mask = torch.ones(2, 3, dtype=torch.long)
    cls = dense.cls_pool(hidden)
    assert cls.shape == (2, 4)
    assert torch.equal(cls, hidden[:, 0, :])

    assert torch.equal(dense.pool_embeddings(hidden, mask, "cls"), cls)
    assert torch.equal(dense.pool_embeddings(hidden, mask, "mean"), dense.mean_pool(hidden, mask))
    with pytest.raises(ValueError):
        dense.pool_embeddings(hidden, mask, "max")
    with pytest.raises(ValueError):
        dense.pool_embeddings(hidden, None, "mean")


def test_l2_normalize_makes_unit_rows_and_keeps_zero_vector() -> None:
    vectors = torch.tensor([[3.0, 4.0], [0.0, 0.0], [-1.0, 0.0]])
    normalized = dense.l2_normalize(vectors)
    norms = normalized.norm(p=2, dim=-1)
    assert torch.allclose(norms[:2], torch.tensor([1.0, 0.0]), atol=1e-6)
    assert torch.allclose(normalized[0], torch.tensor([0.6, 0.8]))
    assert torch.equal(normalized[1], torch.tensor([0.0, 0.0]))  # clamped, no NaN
    assert torch.allclose(normalized[2], torch.tensor([-1.0, 0.0]))
    assert torch.isfinite(normalized).all()

    with pytest.raises(ValueError):
        dense.l2_normalize(torch.tensor([1.0, 2.0]))


def test_cosine_identical_text_and_bounds() -> None:
    v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    v_unit = v / np.linalg.norm(v)
    assert dense.cosine_similarity(v_unit, v_unit) == pytest.approx(1.0, abs=1e-7)
    assert dense.cosine_similarity(v_unit, -v_unit) == pytest.approx(-1.0, abs=1e-7)
    assert dense.cosine_similarity(v_unit, np.array([0.0, 0.0, 0.0])) == 0.0
    # Cosine is scale-invariant even when inputs are not pre-normalised.
    assert dense.cosine_similarity(v, 5.0 * v) == pytest.approx(1.0, abs=1e-7)
    assert -1.0 <= dense.cosine_similarity(v_unit, np.array([1.0, 0.0, 0.0])) <= 1.0

    # Matrix form: normalised rows -> diagonal 1, symmetric for same matrix.
    rng = np.random.default_rng(0)
    mat = rng.normal(size=(4, 8)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    sims = dense.cosine_similarity_matrix(mat, mat)
    assert sims.shape == (4, 4)
    assert np.allclose(np.diag(sims), 1.0, atol=1e-6)
    assert np.all(sims >= -1.000001) and np.all(sims <= 1.000001)
    assert np.allclose(sims, sims.T, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Deduplication and payload / coverage validation
# ---------------------------------------------------------------------------
def test_dedupe_texts_preserves_order_and_maps_inverse() -> None:
    unique, inverse = dense.dedupe_texts(["a", "b", "a", "c", "b"])
    assert unique == ["a", "b", "c"]
    assert inverse == [0, 1, 0, 2, 1]
    unique_empty, inverse_empty = dense.dedupe_texts([])
    assert unique_empty == [] and inverse_empty == []


def test_score_benchmark_dedupes_texts_and_covers_all_pairs() -> None:
    queries = _queries()
    encoder = FakeEncoder()
    result = dense.score_benchmark(encoder, queries, batch_size=2, max_length=32)
    assert result["n_queries"] == 2
    assert result["n_pairs"] == 6
    assert result["total_texts"] == 8  # 2 questions + 6 candidate texts
    assert result["unique_query_texts"] == 2
    # farmers text shared by q1/m1 and q2/m1; garden text shared by q1/m3 and q2/m4.
    assert result["unique_candidate_texts"] == 4
    assert result["unique_texts"] == 6
    assert set(result["scores"]) == {"q1", "q2"}
    assert set(result["scores"]["q1"]) == {"m1", "m2", "m3"}
    assert set(result["scores"]["q2"]) == {"m1", "m4", "m5"}
    for q in queries:
        for c in q["candidates"]:
            value = result["scores"][q["query_id"]][c["memory_id"]]
            assert -1.0 <= value <= 1.0
            assert value == round(value, 8)
    # Same text -> same embedding, so the shared candidate gets the same cosine
    # relative to the same query; self-similarity via identical vectors is 1.
    emb = encoder.encode(["Shared memory text about a garden."])
    assert dense.cosine_similarity(emb[0], emb[0]) == pytest.approx(1.0, abs=1e-6)


def test_build_scores_payload_and_validate_coverage() -> None:
    queries = _queries()
    scores = {
        "q1": {"m1": 0.5, "m2": 0.25, "m3": -0.125},
        "q2": {"m1": 0.75, "m4": 0.0, "m5": 1.0},
    }
    payload = dense.build_scores_payload(
        "contriever",
        queries,
        scores,
        dtype="float32",
        device="cpu",
        max_length=512,
        batch_size=32,
        threads=12,
    )
    assert payload["model"] == "contriever"
    assert payload["repo"] == "facebook/contriever"
    assert payload["revision"] == "2bd46a25019aeea091fd42d1f0fd4801675cf699"
    assert payload["dim"] == 768
    assert payload["pooling"] == "mean"
    assert payload["n_queries"] == 2
    assert payload["n_pairs"] == 6
    # Candidate order follows the benchmark; values are kept exactly as given.
    assert list(payload["scores"]["q1"]) == ["m1", "m2", "m3"]
    assert list(payload["scores"]["q2"]) == ["m1", "m4", "m5"]
    assert payload["scores"]["q2"]["m5"] == 1.0

    coverage = dense.validate_scores_payload(payload, queries)
    assert coverage == {
        "ok": True,
        "n_queries": 2,
        "n_pairs": 6,
        "min_score": -0.125,
        "max_score": 1.0,
    }

    # Missing query.
    bad_missing_q = json.loads(json.dumps(payload))
    del bad_missing_q["scores"]["q2"]
    bad_missing_q["n_queries"] = 1
    bad_missing_q["n_pairs"] = 3
    with pytest.raises(dense.CoverageError, match="missing queries"):
        dense.validate_scores_payload(bad_missing_q, queries)

    # Missing candidate.
    bad_missing_c = json.loads(json.dumps(payload))
    del bad_missing_c["scores"]["q1"]["m2"]
    with pytest.raises(dense.CoverageError, match="missing candidates"):
        dense.validate_scores_payload(bad_missing_c, queries)

    # Extra candidate.
    bad_extra = json.loads(json.dumps(payload))
    bad_extra["scores"]["q1"]["m99"] = 0.1
    with pytest.raises(dense.CoverageError, match="unexpected candidates"):
        dense.validate_scores_payload(bad_extra, queries)

    # Out-of-range score.
    bad_range = json.loads(json.dumps(payload))
    bad_range["scores"]["q1"]["m1"] = 1.5
    with pytest.raises(dense.CoverageError, match="outside"):
        dense.validate_scores_payload(bad_range, queries)

    # Wrong pair counter.
    bad_count = json.loads(json.dumps(payload))
    bad_count["n_pairs"] = 5
    with pytest.raises(dense.CoverageError, match="n_pairs"):
        dense.validate_scores_payload(bad_count, queries)


def test_score_dense_ranking_and_greedy_selection() -> None:
    query = {
        "query_id": "q1",
        "question": "q",
        "candidates": [
            {"memory_id": "m1", "text": "alpha", "token_count": 10},
            {"memory_id": "m2", "text": "beta", "token_count": 10},
            {"memory_id": "m3", "text": "gamma", "token_count": 10},
        ],
    }
    scored = score_dense(
        query,
        {"m1": 0.2, "m2": 0.9, "m3": 0.5},
        model="contriever",
    )
    assert [c.memory_id for c in scored] == ["m1", "m2", "m3"]
    assert [c.score for c in scored] == [0.2, 0.9, 0.5]
    assert all(c.components["model"] == "contriever" for c in scored)
    assert scored[1].components["dense_score"] == 0.9

    result = select_greedy(scored, budget=200, top_k=2)
    assert result.selected_ids == ["m2", "m3"]
    assert result.n_selected == 2
    assert result.total_tokens == 20
    # The lowest-scoring candidate is rejected as relevance-insufficient only if
    # its score <= min_score (0); here all scores are positive, so it is k_cap.
    reasons = {c.memory_id: c.reason for c in scored}
    assert reasons == {"m2": "selected", "m3": "selected", "m1": "k_cap"}

    with pytest.raises(KeyError):
        score_dense(query, {"m1": 0.2, "m2": 0.9}, model="contriever")


# ---------------------------------------------------------------------------
# 4. CLI smoke test (fake encoder, tiny 2-query fixture) + resume + limit guard
# ---------------------------------------------------------------------------
def test_run_dense_cli_smoke_and_resume(tmp_path: Path, monkeypatch) -> None:
    benchmark = _write_benchmark(tmp_path)
    out_dir = tmp_path / "dense_out"
    fake = FakeEncoder()
    load_calls = {"n": 0}

    def fake_load(model, **kwargs):
        load_calls["n"] += 1
        assert model == "contriever"
        assert kwargs.get("device") == "auto"
        return fake

    monkeypatch.setattr(dense, "load_encoder", fake_load)
    rc = run_dense.main(
        [
            "--model",
            "contriever",
            "--benchmark",
            str(benchmark),
            "--out",
            str(out_dir),
            "--batch-size",
            "2",
            "--max-length",
            "32",
            "--limit",
            "2",
            "--quiet",
        ]
    )
    assert rc == 0
    assert load_calls["n"] == 1

    scores_path = out_dir / "scores_contriever.json"
    summary_path = out_dir / "dense_summary.json"
    assert scores_path.is_file() and summary_path.is_file()
    payload = json.loads(scores_path.read_text(encoding="utf-8"))
    assert payload["model"] == "contriever"
    assert payload["n_queries"] == 2 and payload["n_pairs"] == 6
    assert payload["dtype"] == "float32" and payload["device"] == "cpu"
    assert payload["pooling"] == "mean" and payload["dim"] == 768
    assert payload["repo"] == "facebook/contriever"
    assert payload["revision"] == "2bd46a25019aeea091fd42d1f0fd4801675cf699"
    coverage = dense.validate_scores_payload(payload, _queries())
    assert coverage["n_pairs"] == 6 and coverage["ok"] is True

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["n_queries"] == 2 and summary["n_pairs"] == 6
    assert len(summary["benchmark_sha256"]) == 64
    entry = summary["models"]["contriever"]
    assert entry["unique_candidate_texts"] == 4
    assert entry["unique_query_texts"] == 2
    assert entry["unique_texts"] == 6
    assert entry["total_texts"] == 8
    assert entry["peak_memory_mb"] is None
    assert entry["cuda_available"] is False
    assert entry["sha256"] == dense.sha256_file(scores_path)
    assert entry["n_pairs"] == 6
    assert entry["scores_file"] == "scores_contriever.json"
    assert (out_dir / "cache" / "contriever_embeddings.npz").is_file()

    # Second invocation without --force must resume: no encoder load, same file.
    before = scores_path.read_bytes()
    rc2 = run_dense.main(
        [
            "--model",
            "contriever",
            "--benchmark",
            str(benchmark),
            "--out",
            str(out_dir),
            "--limit",
            "2",
            "--quiet",
        ]
    )
    assert rc2 == 0
    assert load_calls["n"] == 1, "resume should not reload the model"
    assert scores_path.read_bytes() == before
    summary2 = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary2["models"]["contriever"]["resumed"] is True

    # --force recomputes.
    rc3 = run_dense.main(
        [
            "--model",
            "contriever",
            "--benchmark",
            str(benchmark),
            "--out",
            str(out_dir),
            "--limit",
            "2",
            "--force",
            "--quiet",
        ]
    )
    assert rc3 == 0
    assert load_calls["n"] == 2
    payload3 = json.loads(scores_path.read_text(encoding="utf-8"))
    assert payload3["scores"] == payload["scores"]  # --force recomputes same scores
    after_force = scores_path.read_bytes()

    # A --limit smoke run must not silently overwrite a larger complete run.
    with pytest.raises(SystemExit):
        run_dense.main(
            [
                "--model",
                "contriever",
                "--benchmark",
                str(benchmark),
                "--out",
                str(out_dir),
                "--limit",
                "1",
                "--quiet",
            ]
        )
    assert scores_path.read_bytes() == after_force


def test_load_benchmark_validates_schema(tmp_path: Path) -> None:
    valid = _write_benchmark(tmp_path)
    queries = run_dense.load_benchmark(valid)
    assert len(queries) == 2

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"query_id": "q1", "question": "x", "candidates": []}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no candidates"):
        run_dense.load_benchmark(bad)

    missing = tmp_path / "missing.jsonl"
    with pytest.raises(SystemExit):
        run_dense.load_benchmark(missing)


# ---------------------------------------------------------------------------
# 5. Cost aggregation (p50/p95/throughput)
# ---------------------------------------------------------------------------
def test_summarize_cost_rows_p50_p95_and_totals() -> None:
    rows = [
        {"method": "m", "query_id": "q1", "repeat": 1, "ms": 1.0},
        {"method": "m", "query_id": "q1", "repeat": 2, "ms": 3.0},
        {"method": "m", "query_id": "q2", "repeat": 1, "ms": 2.0},
        {"method": "m", "query_id": "q2", "repeat": 2, "ms": 4.0},
    ]
    summary = run_cost.summarize_cost_rows(rows, notes={"m": "synthetic"})
    assert len(summary) == 1
    row = summary[0]
    assert row["method"] == "m"
    assert row["mean_ms"] == pytest.approx(2.5)
    assert row["p50_ms"] == pytest.approx(2.5)
    # np.percentile([1, 3, 2, 4], 95) = 3.85 (linear interpolation)
    assert row["p95_ms"] == pytest.approx(3.85)
    # total_ms is the one-pass estimate: (1+3)/2 + (2+4)/2 = 2 + 3 = 5 ms.
    assert row["total_ms"] == pytest.approx(5.0)
    assert row["per_query_ms"] == pytest.approx(2.5)
    assert row["n_queries"] == 2
    assert row["n_calls"] == 4
    assert row["repeats"] == 2
    assert row["notes"] == "synthetic"
    assert row["throughput_per_s"] == pytest.approx(400.0)  # 2 queries / 0.005 s
    assert row["throughput_unit"] == "queries/s"


def test_summarize_cost_rows_units_order_and_percentile_edges() -> None:
    assert run_cost.percentile([], 50) == 0.0
    assert run_cost.percentile([7.0], 95) == pytest.approx(7.0)

    token_rows = [
        {"method": "token", "query_id": "q1", "repeat": 1, "ms": 2.0},
        {"method": "token", "query_id": "q2", "repeat": 1, "ms": 3.0},
    ]
    other_rows = [
        {"method": "other", "query_id": "q1", "repeat": 1, "ms": 10.0},
        {"method": "other", "query_id": "q2", "repeat": 1, "ms": 20.0},
    ]
    summary = run_cost.summarize_cost_rows(
        token_rows + other_rows,
        notes={"token": "token counting", "other": "other"},
        units_by_query={"q1": 20, "q2": 20},
        order=["other", "token"],
    )
    assert [r["method"] for r in summary] == ["other", "token"]
    # When units_by_query is supplied it applies to every method in the call;
    # run_cost only passes it to token-count methods (see test below).
    token = next(r for r in summary if r["method"] == "token")
    # 40 texts over 5 ms -> 8000 texts/s.
    assert token["throughput_per_s"] == pytest.approx(8000.0)
    assert token["throughput_unit"] == "texts/s"
    assert token["total_ms"] == pytest.approx(5.0)
    assert token["p50_ms"] == pytest.approx(2.5)

    # Without units_by_query, throughput is measured in queries/s.
    other_summary = run_cost.summarize_cost_rows(other_rows, order=["other"])
    other = other_summary[0]
    assert other["throughput_unit"] == "queries/s"
    assert other["throughput_per_s"] == pytest.approx(2 / 0.03, abs=1e-2)
    assert other["total_ms"] == pytest.approx(30.0)

    # Methods absent from rows are skipped even if present in `order`.
    summary2 = run_cost.summarize_cost_rows(
        [{"method": "token", "query_id": "q1", "repeat": 1, "ms": 1.0}],
        order=["other", "token"],
    )
    assert [r["method"] for r in summary2] == ["token"]


def test_cost_row_fields_are_serialisable() -> None:
    row = run_cost._row(
        "x",
        "q1",
        1,
        2.34567,
        score_ms=1.23456,
        selection_ms=1.11111,
    )
    assert row["ms"] == 2.3457
    assert row["score_ms"] == 1.2346
    assert row["selection_ms"] == 1.1111
    assert row["encode_ms"] == ""
    assert run_cost.RUN_COLUMNS == [
        "method",
        "query_id",
        "repeat",
        "ms",
        "score_ms",
        "selection_ms",
        "encode_ms",
        "audit_ms",
        "report_write_ms",
        "notes",
    ]
    assert "p50_ms" in run_cost.SUMMARY_COLUMNS and "p95_ms" in run_cost.SUMMARY_COLUMNS


def test_render_cost_notes_includes_procedure_and_results(tmp_path: Path) -> None:
    env = run_cost.collect_environment(
        benchmark_path=tmp_path / "bench.jsonl",
        benchmark_sha="a" * 64,
        n_queries=2,
        n_pairs=4,
        config=run_cost.load_config(),
        threads=12,
        device="auto",
    )
    rows = [
        {
            "method": "bm25",
            "mean_ms": 1.0,
            "p50_ms": 1.0,
            "p95_ms": 1.2,
            "total_ms": 2.0,
            "per_query_ms": 1.0,
            "n_queries": 2,
            "notes": "bm25 score + select",
            "n_calls": 4,
            "repeats": 2,
            "throughput_per_s": 1000.0,
            "throughput_unit": "queries/s",
        }
    ]
    token_info = {
        "n_texts": 4,
        "tiktoken_total": 40,
        "char_total": 50,
        "ratio_tiktoken_over_char": 0.8,
        "tiktoken_mean_per_text": 10.0,
        "tiktoken_min": 5,
        "tiktoken_max": 20,
        "char_mean_per_text": 12.5,
        "char_min": 7,
        "char_max": 25,
        "tiktoken_fallback": False,
    }
    args = run_cost.parse_args(
        ["--benchmark", str(tmp_path / "bench.jsonl"), "--out", str(tmp_path / "cost")]
    )
    md = run_cost.render_cost_notes(
        summary_rows=rows,
        environment=env,
        dense_info={
            "contriever": {
                "weight_bytes": 438007537,
                "load_seconds": 3.0,
                "n_unique_candidates": 4,
                "corpus_encode_seconds": 1.5,
                "corpus_source": "test",
                "device": "cpu",
            }
        },
        token_info=token_info,
        args=args,
        benchmark_path=tmp_path / "bench.jsonl",
        benchmark_sha="a" * 64,
        n_queries=2,
        n_pairs=4,
    )
    assert "# 成本测评说明" in md
    assert "time.perf_counter" in md
    assert "| bm25 | 1.000 | 1.000 | 1.200 |" in md
    assert "0.8" in md  # tiktoken/char ratio
    assert "CPU-only" in md
    assert "run_cost.py" in md
    assert "contriever" in md and "438007537" in md
    assert "1.500" in md  # corpus encode seconds displayed


# ---------------------------------------------------------------------------
# 6. Real Contriever minimal encode (skipped when the snapshot is absent)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (CONTRIEVER_DIR / "pytorch_model.bin").is_file(),
    reason="local Contriever snapshot not present",
)
def test_contriever_identical_texts_cosine_is_one() -> None:
    encoder = dense.load_encoder("contriever", base_dir=ROOT, device="cpu", threads=4)
    try:
        assert encoder.dim == 768
        assert encoder.pooling == "mean"
        assert encoder.device == "cpu"
        identical = "The quick brown fox jumps over the lazy dog near the river bank."
        different = "A completely unrelated sentence about fresh apples and bread."
        emb = encoder.encode([identical, different, identical], batch_size=3, max_length=64)
        emb_single = encoder.encode([identical], batch_size=1, max_length=64)
    finally:
        del encoder

    assert emb.shape == (3, 768)
    assert emb.dtype == np.float32
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    self_sim = dense.cosine_similarity(emb[0], emb[2])
    assert self_sim == pytest.approx(1.0, abs=1e-6)
    other_sim = dense.cosine_similarity(emb[0], emb[1])
    assert -1.0 <= other_sim <= 1.0
    # Batch invariance: the same text encoded alone (batch=1) matches the batch
    # encoding, which confirms padding is excluded by mean pooling.
    assert emb_single.shape == (1, 768)
    assert dense.cosine_similarity(emb[0], emb_single[0]) == pytest.approx(1.0, abs=1e-5)
