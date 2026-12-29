from __future__ import annotations

import math

import pytest

from mia_lite.metrics import (
    aggregate_metrics,
    bootstrap_mean_ci,
    bootstrap_paired_diff_ci,
    dcg_at_k,
    evaluate_query,
    ndcg_at_k,
    summarize_values,
)
from mia_lite.stats import (
    cliffs_delta,
    effect_size_label,
    format_p,
    holm_adjust,
    paired_rank_biserial,
    paired_tests,
)

CANDIDATES = [
    {"memory_id": "a", "label": 2, "token_count": 10},
    {"memory_id": "b", "label": 1, "token_count": 20},
    {"memory_id": "c", "label": 0, "token_count": 30},
    {"memory_id": "d", "label": 0, "token_count": 40},
]


def test_dcg_and_ndcg_hand_computed():
    assert dcg_at_k([2, 1], 2) == pytest.approx(3 + 1 / math.log2(3))
    assert ndcg_at_k([2, 1], [2, 1, 0, 0], 2) == pytest.approx(1.0)
    assert ndcg_at_k([1, 1], [1, 1, 1], 2) == pytest.approx(1.0)
    # ideal has a grade-2 item at top, selected misses it
    assert ndcg_at_k([0, 0], [2, 0, 0], 2) == 0.0
    assert ndcg_at_k([1], [2, 1, 0], 2) == pytest.approx(1 / (3 + 1 / math.log2(3)))


def test_evaluate_query_all_relevant():
    m = evaluate_query(CANDIDATES, ["a", "b"], budget=100, k=2)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["ndcg"] == pytest.approx(1.0)
    assert m["utilization"] == pytest.approx(30 / 100)
    assert m["e_rel"] == pytest.approx(0.0)
    assert m["i_irr"] == pytest.approx(0.0)
    assert m["selected_count"] == 2
    assert m["tokens_used"] == 30


def test_evaluate_query_partial_and_irrelevant():
    m = evaluate_query(CANDIDATES, ["a"], budget=100, k=2)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.5)
    assert m["ndcg"] == pytest.approx(3 / (3 + 1 / math.log2(3)))
    assert m["e_rel"] == pytest.approx(0.5)
    assert m["i_irr"] == pytest.approx(0.0)

    m2 = evaluate_query(CANDIDATES, ["c"], budget=100, k=2)
    assert m2["precision"] == 0.0
    assert m2["recall"] == 0.0
    assert m2["ndcg"] == 0.0
    assert m2["e_rel"] == 1.0
    assert m2["i_irr"] == 1.0
    assert m2["utilization"] == pytest.approx(0.3)


def test_evaluate_query_empty_selection_and_unknown_ids():
    m = evaluate_query(CANDIDATES, [], budget=50, k=2)
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["ndcg"] == 0.0
    assert m["e_rel"] == 1.0
    assert m["i_irr"] == 0.0
    assert m["utilization"] == 0.0
    # unknown IDs are ignored; selected count limited by K
    m2 = evaluate_query(CANDIDATES, ["zzz", "a", "b", "c"], budget=100, k=2)
    assert m2["selected_count"] == 2
    assert m2["tokens_used"] == 30


def test_evaluate_query_zero_budget_and_no_relevant():
    cands = [
        {"memory_id": "x", "label": 0, "token_count": 5},
        {"memory_id": "y", "label": 0, "token_count": 5},
    ]
    m = evaluate_query(cands, ["x"], budget=0, k=5)
    assert m["utilization"] == 0.0
    assert m["e_rel"] == 0.0
    assert m["i_irr"] == 1.0
    assert m["precision"] == 0.0


def test_bootstrap_deterministic_and_ci():
    vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    a = bootstrap_mean_ci(vals, seed=42)
    b = bootstrap_mean_ci(vals, seed=42)
    assert a == b
    assert a[0] <= sum(vals) / len(vals) <= a[1]
    assert bootstrap_mean_ci([0.7, 0.7, 0.7]) == pytest.approx((0.7, 0.7))
    assert math.isnan(bootstrap_mean_ci([])[0])


def test_paired_bootstrap_diff():
    a = [0.6, 0.7, 0.8, 0.9]
    b = [0.5, 0.6, 0.7, 0.8]
    lo, hi = bootstrap_paired_diff_ci(a, b, seed=11)
    assert lo == pytest.approx(0.1, abs=1e-9)
    assert hi == pytest.approx(0.1, abs=1e-9)


def test_summarize_and_aggregate():
    s = summarize_values([1, 2, 3, 4])
    assert s["n"] == 4
    assert s["mean"] == pytest.approx(2.5)
    assert s["median"] == pytest.approx(2.5)
    assert s["min"] == 1 and s["max"] == 4
    assert s["ci_low"] <= 2.5 <= s["ci_high"]
    rows = [
        {"ndcg": 0.5, "recall": 1.0},
        {"ndcg": 0.7, "recall": 0.5},
    ]
    agg = aggregate_metrics(rows, metrics=["ndcg", "recall"])
    by = {a["metric"]: a for a in agg}
    assert by["ndcg"]["mean"] == pytest.approx(0.6)
    assert by["recall"]["mean"] == pytest.approx(0.75)


def test_cliffs_delta_and_rank_biserial():
    assert cliffs_delta([1, 2, 3], [0, 1, 2]) > 0
    assert cliffs_delta([0, 1, 2], [1, 2, 3]) < 0
    assert cliffs_delta([1, 2], [1, 2]) == pytest.approx(0.0)
    assert paired_rank_biserial([1, 1, 1]) == 1.0
    assert paired_rank_biserial([-1, -1]) == -1.0
    assert paired_rank_biserial([0, 0]) == 0.0


def test_holm_adjust_order_and_values():
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    adj2 = holm_adjust([0.5, 0.001])
    assert adj2[0] == pytest.approx(0.5)
    assert adj2[1] == pytest.approx(0.002)
    assert holm_adjust([]) == []


def test_paired_tests_significant_and_equal():
    a = [0.6 + i * 0.01 for i in range(20)]
    b = [0.0 + i * 0.01 for i in range(20)]
    res = paired_tests(a, b, n_boot=200, seed=1)
    assert res["n"] == 20
    assert res["mean_diff"] == pytest.approx(0.6)
    assert res["p_value"] < 0.05
    assert res["cliff_delta"] == pytest.approx(1.0)
    assert res["rank_biserial"] == pytest.approx(1.0)
    assert res["diff_ci_low"] == pytest.approx(0.6, abs=1e-9)
    assert res["diff_ci_high"] == pytest.approx(0.6, abs=1e-9)

    same = paired_tests([1, 1, 1], [1, 1, 1])
    assert same["p_value"] == 1.0
    assert same["cliff_delta"] == 0.0
    assert same["rank_biserial"] == 0.0


def test_effect_labels_and_format():
    assert effect_size_label(0.0) == "negligible"
    assert effect_size_label(0.2) == "small"
    assert effect_size_label(0.4) == "medium"
    assert effect_size_label(0.8) == "large"
    assert effect_size_label(-0.8) == "large"
    assert format_p(0.00001) == "1.00e-05"
    assert format_p(0.1234) == "0.1234"
    assert format_p(float("nan")) == "NA"
