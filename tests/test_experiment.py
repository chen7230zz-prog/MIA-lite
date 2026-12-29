from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mia_lite.config import config_from_dict
from mia_lite.experiment import (
    assign_folds,
    evaluate_method,
    run_ablation,
    run_fullpool,
    run_main_experiment,
)
from mia_lite.token_count import TokenCounter


def make_query(i: int) -> dict:
    candidates = []
    for j in range(6):
        label = 2 if j == 0 else (1 if j == 1 else 0)
        candidates.append(
            {
                "memory_id": f"q{i}-m{j}",
                "text": (
                    f"Caroline attended the LGBTQ support group on day {j}."
                    if j < 2
                    else f"Unrelated memory number {j} about weather and tea."
                ),
                "created_at": "2023-05-07T00:00:00+00:00" if j % 2 == 0 else None,
                "source_ids": [f"D1:{j}"],
                "label": label,
                "label_reason": "evidence_turn" if label == 2 else "other",
                "token_count": 10 + j,
            }
        )
    return {
        "query_id": f"q{i:02d}",
        "source_query_id": f"src{i}",
        "dataset": "locomo" if i % 2 == 0 else "longmemeval",
        "dataset_version": "test",
        "question_type": "temporal" if i % 2 == 0 else "multi-session",
        "question": "When did Caroline go to the LGBTQ support group?",
        "answer": "7 May 2023",
        "time_reference": "2023-06-01T00:00:00+00:00",
        "conversation_id": f"c{i}",
        "candidate_pool_size": 6,
        "num_candidates": 6,
        "candidates": candidates,
        "gold_evidence": {"memory_ids": ["q0-m0"]},
        "label_policy": "test",
    }


def write_benchmark(path: Path, n: int = 12) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(make_query(i), ensure_ascii=False) + "\n" for i in range(n))


def test_assign_folds_stratified_and_deterministic():
    queries = [make_query(i) for i in range(20)]
    f1 = assign_folds(queries, n_folds=5, seed=1)
    f2 = assign_folds(queries, n_folds=5, seed=1)
    assert f1 == f2
    assert set(f1) == {q["query_id"] for q in queries}
    assert set(f1.values()) == {0, 1, 2, 3, 4}


def test_evaluate_method_all_baselines():
    q = make_query(0)
    cfg = config_from_dict({"selection": {"budget": 50, "top_k": 3}})
    counter = TokenCounter("tiktoken", "cl100k_base")
    for method in ["random", "recency", "keyword", "bm25", "mia_lite"]:
        m, sel = evaluate_method(method, q, cfg, counter)
        assert 0 <= m["precision"] <= 1
        assert 0 <= m["recall"] <= 1
        assert 0 <= m["ndcg"] <= 1
        assert m["selected_count"] == len(sel)
        assert len(sel) <= 3
    dense = {c["memory_id"]: (1.0 if c["label"] == 2 else 0.1) for c in q["candidates"]}
    m, sel = evaluate_method("dense_contriever", q, cfg, counter, dense_scores=dense)
    assert sel[0] == "q0-m0"
    assert m["ndcg"] > 0.9


def test_main_experiment_smoke(tmp_path):
    bench = tmp_path / "bench.jsonl"
    write_benchmark(bench, n=12)
    out = tmp_path / "main"
    result = run_main_experiment(
        bench, out, dense_dir=tmp_path / "dense", n_folds=2, tuner="fixed", limit=None
    )
    assert result["n_queries"] == 12
    for name in [
        "per_query.csv",
        "main_summary.csv",
        "budget_summary.csv",
        "k_sensitivity.csv",
        "fold_params.csv",
        "dp_reference_per_query.csv",
        "dp_summary.json",
        "random_per_seed.csv",
        "run_manifest.json",
        "folds.json",
    ]:
        assert (out / name).exists(), name
    df = pd.read_csv(out / "per_query.csv")
    assert set(df["method"]) == {"random", "recency", "keyword", "bm25", "mia_lite"}
    assert (df["budget"] == 200).any()
    assert set(df["top_k"]) == {5, 10, 20}
    summary = pd.read_csv(out / "main_summary.csv")
    assert set(summary["dataset"]) == {"ALL", "locomo", "longmemeval"}
    assert summary["mean"].notna().all()
    dp = json.loads((out / "dp_summary.json").read_text(encoding="utf-8"))
    assert dp["same_constraints"]["n"] == 12
    assert dp["same_constraints"]["all_dp_feasible"] is True


def test_ablation_smoke(tmp_path):
    bench = tmp_path / "bench.jsonl"
    write_benchmark(bench, n=6)
    out = tmp_path / "abl"
    result = run_ablation(bench, out, budgets=(200,))
    assert result["best_at_200"]["alpha"] in [0.5, 0.6, 0.7, 0.8, 0.9]
    grid = pd.read_csv(out / "grid_summary.csv")
    assert len(grid) == 25
    assert set(grid["budget"]) == {200}
    controls = pd.read_csv(out / "controls.csv")
    assert len(controls) == 4
    variants = pd.read_csv(out / "keyword_variants.csv")
    assert set(variants["keyword_mode"]) == {"overlap", "idf", "idf_len"}
    summary = json.loads((out / "ablation_summary.json").read_text(encoding="utf-8"))
    assert "range" in summary["diagnostics_at_200"]["ndcg"]


def test_fullpool_smoke(tmp_path):
    bench = tmp_path / "bench.jsonl"
    write_benchmark(bench, n=4)
    out = tmp_path / "full"
    manifest = run_fullpool(bench, out, budgets=(200,))
    assert manifest["n_queries"] == 4
    assert manifest["pool_size_min"] == 6
    summary = pd.read_csv(out / "fullpool_summary.csv")
    assert set(summary["dataset"]) == {"ALL", "locomo", "longmemeval"}
    assert set(summary["method"]) == {"random", "recency", "keyword", "bm25", "mia_lite"}
