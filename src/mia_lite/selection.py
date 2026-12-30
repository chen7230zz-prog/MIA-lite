"""Budget-constrained selection: deterministic greedy packing and exact 0-1 DP.

Greedy rule (proposal section 3):
1. candidates with score <= min_score are rejected as ``relevance_insufficient``;
2. candidates whose token count exceeds the total budget are rejected as
   ``single_item_over_budget``;
3. remaining candidates are visited in descending score order (ties: keyword
   score, then memory_id); a candidate is selected iff the K cap has not been
   reached and it fits the remaining budget, otherwise the reason is recorded
   as ``k_cap`` or ``budget_exceeded``.

The exact reference solves max sum(s_i) s.t. sum(c_i) <= B and |S| <= K using
0-1 dynamic programming.  A budget-only variant (K unbounded) is also provided
to mirror the proposal's O(nB) formulation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .schema import ScoredCandidate

REASON_SELECTED = "selected"
REASON_RELEVANCE = "relevance_insufficient"
REASON_SINGLE_OVER = "single_item_over_budget"
REASON_K_CAP = "k_cap"
REASON_BUDGET = "budget_exceeded"
REASON_DATA_ANOMALY = "data_anomaly"

REASON_LABELS_ZH = {
    REASON_SELECTED: "入选",
    REASON_RELEVANCE: "相关性不足",
    REASON_SINGLE_OVER: "单条超预算",
    REASON_K_CAP: "条数上限",
    REASON_BUDGET: "预算不足",
    REASON_DATA_ANOMALY: "数据异常",
}

_EPS = 1e-12


def sort_candidates(candidates: list[ScoredCandidate]) -> list[ScoredCandidate]:
    """Deterministic order: score desc, keyword score desc, memory_id asc."""
    ordered = sorted(candidates, key=lambda c: (-c.score, -c.secondary, c.memory_id))
    for rank, item in enumerate(ordered, start=1):
        item.rank = rank
    return ordered


@dataclass
class GreedyResult:
    selected_ids: list[str]
    total_score: float
    total_tokens: int
    n_selected: int
    n_rejected: int
    selected: list[ScoredCandidate] = field(default_factory=list)
    rejected: list[ScoredCandidate] = field(default_factory=list)


def select_greedy(
    candidates: list[ScoredCandidate],
    budget: int,
    top_k: int,
    *,
    min_score: float = 0.0,
    reject_anomalies: bool = False,
) -> GreedyResult:
    """Apply the audit selection rule to already-scored candidates."""
    if budget < 0:
        raise ValueError("budget must be >= 0")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    ordered = sort_candidates(candidates)
    selected: list[ScoredCandidate] = []
    rejected: list[ScoredCandidate] = []
    used = 0
    for item in ordered:
        item.selected = False
        item.selection_order = None
        item.cumulative_tokens = 0
        item.reason = "pending"
        item.reason_detail = ""
        if reject_anomalies and item.components.get("time_anomaly") is not None:
            item.reason = REASON_DATA_ANOMALY
            item.reason_detail = f"time_anomaly={item.components.get('time_anomaly')}"
            rejected.append(item)
            continue
        if item.score <= min_score + _EPS:
            item.reason = REASON_RELEVANCE
            item.reason_detail = f"score={item.score:.6f} <= min_score={min_score:.6f}"
            rejected.append(item)
            continue
        if item.token_count > budget:
            item.reason = REASON_SINGLE_OVER
            item.reason_detail = f"tokens={item.token_count} > budget={budget}"
            rejected.append(item)
            continue
        if len(selected) >= top_k:
            item.reason = REASON_K_CAP
            item.reason_detail = f"top_k={top_k} already reached"
            rejected.append(item)
            continue
        if used + item.token_count > budget:
            item.reason = REASON_BUDGET
            item.reason_detail = (
                f"tokens={item.token_count} > remaining={budget - used} "
                f"(used={used}/{budget})"
            )
            rejected.append(item)
            continue
        item.selected = True
        item.reason = REASON_SELECTED
        item.selection_order = len(selected) + 1
        used += item.token_count
        item.cumulative_tokens = used
        item.reason_detail = f"fits remaining budget; cumulative={used}/{budget}"
        selected.append(item)
    return GreedyResult(
        selected_ids=[c.memory_id for c in selected],
        total_score=round(sum(c.score for c in selected), 12),
        total_tokens=used,
        n_selected=len(selected),
        n_rejected=len(rejected),
        selected=selected,
        rejected=rejected,
    )


def summarize_selection(
    candidates: list[ScoredCandidate],
    budget: int,
    top_k: int,
    *,
    min_score: float = 0.0,
) -> dict:
    """Counts and budget diagnostics for an audited candidate list."""
    total = len(candidates)
    selected = [c for c in candidates if c.selected]
    used = sum(c.token_count for c in selected)
    reasons: dict[str, int] = {}
    for c in candidates:
        reasons[c.reason] = reasons.get(c.reason, 0) + 1
    time_anomalies = sum(
        1 for c in candidates if c.components.get("time_anomaly") is not None
    )
    zero_score = sum(1 for c in candidates if c.score <= min_score + _EPS)
    return {
        "n_candidates": total,
        "n_selected": len(selected),
        "n_rejected": total - len(selected),
        "budget": budget,
        "top_k": top_k,
        "tokens_used": used,
        "tokens_remaining": max(0, budget - used),
        "budget_utilization": round(used / budget, 6) if budget > 0 else 0.0,
        "budget_binding": used <= budget,
        "k_binding": len(selected) <= top_k,
        "selected_score_sum": round(sum(c.score for c in selected), 12),
        "selected_tokens_mean": round(used / len(selected), 3) if selected else 0.0,
        "n_time_anomalies": time_anomalies,
        "n_zero_score": zero_score,
        "reason_counts": {k: reasons.get(k, 0) for k in (
            REASON_SELECTED,
            REASON_RELEVANCE,
            REASON_SINGLE_OVER,
            REASON_K_CAP,
            REASON_BUDGET,
            REASON_DATA_ANOMALY,
        )},
    }


@dataclass
class DPResult:
    selected_ids: list[str]
    total_score: float
    total_tokens: int
    n_selected: int
    objective: float
    budget: int
    top_k: int | None
    enforce_k: bool
    feasible: bool = True


def dp_optimize(
    candidates: list[ScoredCandidate],
    budget: int,
    top_k: int | None = None,
    *,
    min_score: float = 0.0,
    enforce_k: bool = True,
) -> DPResult:
    """Exact 0-1 knapsack over the audit score objective.

    Parameters
    ----------
    budget : int
        Token budget B.
    top_k : int | None
        Maximum number of selected items.  ``None`` means unbounded.
    enforce_k : bool
        When False (or ``top_k is None``), solve the budget-only DP described
        in the proposal (O(nB)); when True, solve the budget+K DP (O(nKB)).
    """
    if budget < 0:
        raise ValueError("budget must be >= 0")
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be >= 0")
    ordered = sort_candidates(candidates)
    items = [
        c
        for c in ordered
        if c.score > min_score + _EPS and 0 < c.token_count <= budget
    ]
    if not items or budget == 0 or (enforce_k and top_k is not None and top_k == 0):
        return DPResult([], 0.0, 0, 0, 0.0, budget, top_k, enforce_k)

    n = len(items)
    if not enforce_k or top_k is None:
        dp = [-1.0] * (budget + 1)
        masks = [0] * (budget + 1)
        dp[0] = 0.0
        for i, item in enumerate(items):
            c = item.token_count
            s = item.score
            for w in range(budget, c - 1, -1):
                prev = dp[w - c]
                if prev < 0:
                    continue
                cand = prev + s
                if cand > dp[w] + _EPS:
                    dp[w] = cand
                    masks[w] = masks[w - c] | (1 << i)
        best_w = 0
        best_v = -1.0
        for w in range(budget + 1):
            if dp[w] > best_v + _EPS:
                best_v = dp[w]
                best_w = w
            elif abs(dp[w] - best_v) <= _EPS and w < best_w:
                best_w = w
        if best_v < 0:
            return DPResult([], 0.0, 0, 0, 0.0, budget, top_k, enforce_k)
        mask = masks[best_w]
        chosen = [items[i] for i in range(n) if (mask >> i) & 1]
        chosen_ids = [c.memory_id for c in chosen]
        total_tokens = sum(c.token_count for c in chosen)
        total_score = round(sum(c.score for c in chosen), 12)
        return DPResult(
            selected_ids=chosen_ids,
            total_score=total_score,
            total_tokens=total_tokens,
            n_selected=len(chosen),
            objective=total_score,
            budget=budget,
            top_k=top_k,
            enforce_k=False,
        )

    k_cap = int(top_k)
    neg = -1.0
    dp = [[neg] * (budget + 1) for _ in range(k_cap + 1)]
    masks = [[0] * (budget + 1) for _ in range(k_cap + 1)]
    dp[0][0] = 0.0
    for i, item in enumerate(items):
        c = item.token_count
        s = item.score
        k_hi = min(k_cap, i + 1)
        for k in range(k_hi, 0, -1):
            row = dp[k]
            prev_row = dp[k - 1]
            prev_mask_row = masks[k - 1]
            mask_row = masks[k]
            for w in range(budget, c - 1, -1):
                prev = prev_row[w - c]
                if prev < 0:
                    continue
                cand = prev + s
                if cand > row[w] + _EPS:
                    row[w] = cand
                    mask_row[w] = prev_mask_row[w - c] | (1 << i)
    best_v = -1.0
    best_k = 0
    best_w = 0
    for k in range(k_cap + 1):
        for w in range(budget + 1):
            v = dp[k][w]
            if v > best_v + _EPS:
                best_v = v
                best_k, best_w = k, w
            elif abs(v - best_v) <= _EPS and v >= 0:
                if w < best_w or (w == best_w and k < best_k):
                    best_k, best_w = k, w
    if best_v < 0:
        return DPResult([], 0.0, 0, 0, 0.0, budget, top_k, True)
    mask = masks[best_k][best_w]
    chosen = [items[i] for i in range(n) if (mask >> i) & 1]
    chosen_ids = [c.memory_id for c in chosen]
    total_tokens = sum(c.token_count for c in chosen)
    total_score = round(sum(c.score for c in chosen), 12)
    return DPResult(
        selected_ids=chosen_ids,
        total_score=total_score,
        total_tokens=total_tokens,
        n_selected=len(chosen),
        objective=total_score,
        budget=budget,
        top_k=top_k,
        enforce_k=True,
    )


def compare_greedy_dp(
    candidates: list[ScoredCandidate],
    budget: int,
    top_k: int,
    *,
    min_score: float = 0.0,
    enforce_k: bool = True,
) -> dict:
    """Compare the greedy selection with the exact DP reference."""
    greedy = select_greedy(candidates, budget, top_k, min_score=min_score)
    dp = dp_optimize(
        candidates,
        budget,
        top_k if enforce_k else None,
        min_score=min_score,
        enforce_k=enforce_k,
    )
    g_set, d_set = set(greedy.selected_ids), set(dp.selected_ids)
    union = g_set | d_set
    jaccard = len(g_set & d_set) / len(union) if union else 1.0
    gap_abs = max(0.0, dp.total_score - greedy.total_score)
    gap_rel = gap_abs / dp.total_score if dp.total_score > _EPS else 0.0
    return {
        "budget": budget,
        "top_k": top_k,
        "enforce_k": enforce_k,
        "greedy_ids": greedy.selected_ids,
        "dp_ids": dp.selected_ids,
        "greedy_score": greedy.total_score,
        "dp_score": dp.total_score,
        "greedy_tokens": greedy.total_tokens,
        "dp_tokens": dp.total_tokens,
        "greedy_n": greedy.n_selected,
        "dp_n": dp.n_selected,
        "gap_abs": round(gap_abs, 12),
        "gap_rel": round(gap_rel, 8),
        "jaccard": round(jaccard, 6),
        "greedy_feasible": greedy.total_tokens <= budget and greedy.n_selected <= top_k,
        "dp_feasible": dp.total_tokens <= budget and dp.n_selected <= top_k,
        "optimal": dp.objective,
    }
