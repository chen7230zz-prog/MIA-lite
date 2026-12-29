from __future__ import annotations

import itertools
import random

import pytest

from mia_lite.schema import ScoredCandidate
from mia_lite.selection import (
    REASON_BUDGET,
    REASON_K_CAP,
    REASON_RELEVANCE,
    REASON_SELECTED,
    REASON_SINGLE_OVER,
    compare_greedy_dp,
    dp_optimize,
    select_greedy,
    summarize_selection,
)


def cand(mid, score, tokens, secondary=0.0):
    return ScoredCandidate(
        memory_id=mid,
        text=f"text {mid}",
        token_count=tokens,
        score=score,
        secondary=secondary,
    )


def test_greedy_reasons_and_order():
    # ranks: a(0.9,4), b(0.8,4), c(0.8,6), d(0.0,2), e(0.5,10), f(0.4,1)
    items = [
        cand("a", 0.9, 4),
        cand("b", 0.8, 4),
        cand("c", 0.8, 6),
        cand("d", 0.0, 2),
        cand("e", 0.5, 10),
        cand("f", 0.4, 1),
    ]
    res = select_greedy(items, budget=10, top_k=3)
    # sorted: a(0.9), b(0.8,id b), c(0.8,id c), e(0.5), f(0.4), d(0.0)
    assert [c.memory_id for c in res.selected] == ["a", "b", "f"]
    assert res.total_tokens == 9
    by_id = {c.memory_id: c for c in items}
    assert by_id["a"].reason == REASON_SELECTED
    assert by_id["a"].cumulative_tokens == 4
    assert by_id["b"].cumulative_tokens == 8
    assert by_id["c"].reason == REASON_BUDGET  # does not fit remaining 2
    assert by_id["e"].reason == REASON_BUDGET
    assert by_id["f"].reason == REASON_SELECTED
    assert by_id["f"].cumulative_tokens == 9
    assert by_id["d"].reason == REASON_RELEVANCE
    assert res.total_score == pytest.approx(0.9 + 0.8 + 0.4)
    assert by_id["c"].reason_detail


def test_greedy_budget_and_single_over():
    items = [cand("a", 0.9, 6), cand("b", 0.8, 7), cand("c", 0.7, 4), cand("d", 0.6, 3)]
    res = select_greedy(items, budget=8, top_k=10)
    # a selected (6); b needs 7 > remaining 2 -> budget; c needs 4 > 2 -> budget; d needs 3 > 2 -> budget
    assert [c.memory_id for c in res.selected] == ["a"]
    assert res.selected[0].cumulative_tokens == 6
    assert {c.memory_id: c.reason for c in items}["b"] == REASON_BUDGET
    assert res.total_tokens == 6
    # single item over total budget
    res2 = select_greedy([cand("big", 0.9, 20), cand("s", 0.8, 5)], budget=10, top_k=10)
    assert {c.memory_id: c.reason for c in res2.rejected}["big"] == REASON_SINGLE_OVER
    assert [c.memory_id for c in res2.selected] == ["s"]


def test_greedy_zero_budget_and_zero_k():
    res = select_greedy([cand("a", 0.5, 3)], budget=0, top_k=10)
    assert res.n_selected == 0
    assert res.rejected[0].reason == REASON_SINGLE_OVER
    res2 = select_greedy([cand("a", 0.5, 3)], budget=10, top_k=0)
    assert res2.n_selected == 0
    assert res2.rejected[0].reason == REASON_K_CAP


def test_greedy_k_cap_with_positive_items():
    items = [cand("a", 0.9, 2), cand("b", 0.8, 2), cand("c", 0.7, 2)]
    res = select_greedy(items, budget=100, top_k=2)
    assert [c.memory_id for c in res.selected] == ["a", "b"]
    assert {c.memory_id: c.reason for c in items}["c"] == REASON_K_CAP
    assert res.total_tokens == 4


def test_greedy_tie_break_score_keyword_id():
    items = [
        cand("b", 0.5, 3, secondary=1.0),
        cand("a", 0.5, 3, secondary=1.0),
        cand("c", 0.5, 3, secondary=2.0),
    ]
    res = select_greedy(items, budget=9, top_k=3)
    assert [c.memory_id for c in res.selected] == ["c", "a", "b"]


def test_greedy_reasonable_but_not_always_optimal():
    # Greedy picks the largest score first, which can block two slightly smaller items.
    items = [cand("big", 0.8, 10), cand("x", 0.7, 5), cand("y", 0.7, 5)]
    res = select_greedy(items, budget=10, top_k=10)
    dp = dp_optimize(items, budget=10, top_k=10)
    assert [c.memory_id for c in res.selected] == ["big"]
    assert set(dp.selected_ids) == {"x", "y"}
    assert dp.total_score == pytest.approx(1.4)
    assert res.total_score == pytest.approx(0.8)
    cmp = compare_greedy_dp(items, budget=10, top_k=10)
    assert cmp["gap_abs"] == pytest.approx(0.6)
    assert cmp["gap_rel"] == pytest.approx(0.6 / 1.4)
    assert cmp["jaccard"] == 0.0


def brute_force(items, budget, top_k=None):
    best = (-1.0, [])
    n = len(items)
    for r in range(n + 1):
        if top_k is not None and r > top_k:
            break
        for combo in itertools.combinations(items, r):
            tokens = sum(c.token_count for c in combo)
            if tokens > budget:
                continue
            score = sum(c.score for c in combo if c.score > 0)
            if score > best[0] + 1e-12:
                best = (score, [c.memory_id for c in combo])
    return best


def test_dp_matches_bruteforce_random_small():
    rng = random.Random(7)
    for trial in range(80):
        n = rng.randint(1, 9)
        items = [
            cand(f"m{i:02d}", round(rng.uniform(0.0, 1.0), 3), rng.randint(1, 8))
            for i in range(n)
        ]
        budget = rng.randint(0, 16)
        top_k = rng.randint(0, 6)
        for enforce_k in [True, False]:
            dp = dp_optimize(items, budget, top_k, enforce_k=enforce_k)
            bf_score, _ = brute_force(items, budget, top_k if enforce_k else None)
            if bf_score < 0:
                bf_score = 0.0
            assert dp.objective == pytest.approx(bf_score, abs=1e-9), (trial, enforce_k, items, budget, top_k)
            assert dp.total_tokens <= budget
            if enforce_k:
                assert dp.n_selected <= top_k


def test_dp_ignores_zero_scores_and_infeasible_items():
    items = [cand("z", 0.0, 1), cand("big", 0.9, 20), cand("ok", 0.4, 4)]
    dp = dp_optimize(items, budget=10, top_k=5)
    assert dp.selected_ids == ["ok"]
    assert dp.total_tokens == 4
    assert dp.total_score == pytest.approx(0.4)


def test_dp_budget_only_can_exceed_topk():
    items = [cand("a", 0.6, 3), cand("b", 0.6, 3), cand("c", 0.6, 3)]
    dp_b = dp_optimize(items, budget=9, top_k=1, enforce_k=False)
    dp_bk = dp_optimize(items, budget=9, top_k=1, enforce_k=True)
    assert dp_b.n_selected == 3
    assert dp_bk.n_selected == 1
    assert dp_b.total_score == pytest.approx(1.8)
    assert dp_bk.total_score == pytest.approx(0.6)


def test_compare_dp_budget_only_and_same_constraints():
    items = [cand("big", 0.8, 10), cand("x", 0.7, 5), cand("y", 0.7, 5)]
    same = compare_greedy_dp(items, budget=10, top_k=10, enforce_k=True)
    bonly = compare_greedy_dp(items, budget=10, top_k=10, enforce_k=False)
    assert same["dp_feasible"] and same["greedy_feasible"]
    # same constraints: dp selects x+y, K=10
    assert same["dp_n"] == 2
    assert bonly["dp_n"] == 2
    assert same["jaccard"] == 0.0


def test_summarize_selection():
    items = [cand("a", 0.9, 4), cand("b", 0.0, 2)]
    items[1].components["time_anomaly"] = "missing_created_at"
    select_greedy(items, budget=10, top_k=5)
    summary = summarize_selection(items, budget=10, top_k=5)
    assert summary["n_candidates"] == 2
    assert summary["n_selected"] == 1
    assert summary["tokens_used"] == 4
    assert summary["tokens_remaining"] == 6
    assert summary["budget_utilization"] == pytest.approx(0.4)
    assert summary["reason_counts"][REASON_SELECTED] == 1
    assert summary["reason_counts"][REASON_RELEVANCE] == 1
    assert summary["n_time_anomalies"] == 1
    assert summary["n_zero_score"] == 1
    assert summary["budget_binding"] and summary["k_binding"]


def test_invalid_budget_or_k_raise():
    with pytest.raises(ValueError):
        select_greedy([cand("a", 0.5, 1)], budget=-1, top_k=5)
    with pytest.raises(ValueError):
        select_greedy([cand("a", 0.5, 1)], budget=1, top_k=-1)
    with pytest.raises(ValueError):
        dp_optimize([cand("a", 0.5, 1)], budget=-1)
