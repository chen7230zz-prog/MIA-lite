"""Annotation workflow utilities: weighted Cohen's kappa and adjudication.

Intended use (see ``docs/03_标注手册.md``):

1. Two annotators independently fill ``annotator_a`` / ``annotator_b`` in
   ``data/labels/annotation_template.csv`` using the blind queue
   (``data/labels/annotation_queue.jsonl``, 0/1/2 rubric).
2. ``python -m mia_lite.data.annotation --annotations <filled.csv>`` computes
   the weighted Cohen's kappa on the double-annotated rows, lists disagreements
   and pending adjudications, and reports whether the pre-registered threshold
   (default 0.70) is met.
3. A third adjudicator fills ``adjudicated`` for every disagreement; the same
   command then reports the adjudicated label distribution and completeness.

No human annotation data exists in this phase.  Every number produced by this
module on the shipped template is therefore *not* a human kappa; the module is
tested only on clearly synthetic labels (see ``tests/test_data_pipeline.py``).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_LABELS = (0, 1, 2)
DEFAULT_THRESHOLD = 0.70
TEMPLATE_COLUMNS = [
    "query_id",
    "candidate_id",
    "text",
    "annotator_a",
    "annotator_b",
    "adjudicated",
    "reason",
]


# ---------------------------------------------------------------------------
# Kappa
# ---------------------------------------------------------------------------
def _weight_matrix(labels: Sequence[int], weights: str) -> list[list[float]]:
    k = len(labels)
    if weights not in {"quadratic", "linear", "identity"}:
        raise ValueError(f"unknown weights: {weights}")
    matrix: list[list[float]] = []
    for i in range(k):
        row: list[float] = []
        for j in range(k):
            if k == 1:
                w = 1.0
            elif weights == "quadratic":
                w = 1.0 - ((i - j) / (k - 1)) ** 2
            elif weights == "linear":
                w = 1.0 - abs(i - j) / (k - 1)
            else:
                w = 1.0 if i == j else 0.0
            row.append(w)
        matrix.append(row)
    return matrix


def kappa_analysis(
    annotator_a: Sequence[int],
    annotator_b: Sequence[int],
    *,
    labels: Sequence[int] = DEFAULT_LABELS,
    weights: str = "quadratic",
) -> dict:
    """Detailed weighted Cohen's kappa analysis on paired ordinal labels.

    Returns a dict with ``kappa`` (float or ``None`` for the degenerate case
    where both raters use one category only), the confusion matrix, observed
    and expected agreement and weighted disagreement terms.

    Weight definition: ``w_ij = 1 - ((i-j)/(k-1))^2`` for quadratic weights,
    ``1 - |i-j|/(k-1)`` for linear, and identity for unweighted.  Then
    ``kappa = 1 - sum(w_ij * O_ij) / sum(w_ij * E_ij)`` where ``O`` is the
    observed confusion matrix and ``E`` the independence-expected matrix.
    """
    a = list(annotator_a)
    b = list(annotator_b)
    if len(a) != len(b):
        raise ValueError("annotator_a and annotator_b must have the same length")
    if not a:
        raise ValueError("at least one double-annotated pair is required")
    labels = list(labels)
    index = {label: i for i, label in enumerate(labels)}
    if len(index) != len(labels):
        raise ValueError("labels must be unique")
    unknown = sorted({v for v in a + b if v not in index})
    if unknown:
        raise ValueError(f"labels not in allowed set {labels}: {unknown}")

    k = len(labels)
    n = len(a)
    observed = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[index[x]][index[y]] += 1
    row_totals = [sum(row) for row in observed]
    col_totals = [sum(observed[i][j] for i in range(k)) for j in range(k)]

    expected = [
        [row_totals[i] * col_totals[j] / n for j in range(k)] for i in range(k)
    ]
    weights_matrix = _weight_matrix(labels, weights)
    # Agreement weights w (1 on the diagonal) are converted to disagreement
    # weights d = 1 - w (0 on the diagonal).  Then
    #   kappa = 1 - sum(d_ij * O_ij) / sum(d_ij * E_ij)
    # which is algebraically identical to (po_w - pe_w) / (1 - pe_w).
    observed_disagreement = 0.0
    expected_disagreement = 0.0
    for i in range(k):
        for j in range(k):
            d = 1.0 - weights_matrix[i][j]
            observed_disagreement += d * observed[i][j]
            expected_disagreement += d * expected[i][j]
    observed_disagreement /= n
    expected_disagreement /= n
    observed_agreement = sum(observed[i][i] for i in range(k)) / n
    expected_agreement = sum(expected[i][i] for i in range(k)) / n
    # Degenerate chance disagreement (e.g. both raters used a single category
    # for every item) makes kappa 0/0; flag it instead of silently reporting 0.
    degenerate = expected_disagreement <= 1e-12
    if degenerate:
        kappa = 1.0 if observed_disagreement <= 1e-12 else 0.0
    else:
        kappa = 1.0 - observed_disagreement / expected_disagreement

    return {
        "n": n,
        "labels": labels,
        "weights": weights,
        "kappa": round(float(kappa), 6),
        "degenerate": bool(degenerate),
        "observed_agreement": round(observed_agreement, 6),
        "expected_agreement": round(expected_agreement, 6),
        "weighted_observed_disagreement": round(observed_disagreement, 6),
        "weighted_expected_disagreement": round(expected_disagreement, 6),
        "confusion_matrix": observed,
        "label_marginals_a": {str(label): int(row_totals[i]) for i, label in enumerate(labels)},
        "label_marginals_b": {str(label): int(col_totals[j]) for j, label in enumerate(labels)},
    }


def cohens_kappa_weighted(
    annotator_a: Sequence[int],
    annotator_b: Sequence[int],
    *,
    labels: Sequence[int] = DEFAULT_LABELS,
    weights: str = "quadratic",
) -> float:
    """Weighted Cohen's kappa (default: quadratic weights for 0/1/2).

    For the degenerate case (both raters use a single category for every
    item) the function returns 1.0 when they agree perfectly and 0.0
    otherwise; inspect ``kappa_analysis(...)["degenerate"]`` if this matters.
    """
    return float(
        kappa_analysis(annotator_a, annotator_b, labels=labels, weights=weights)["kappa"]
    )


# Backwards-friendly alias.
weighted_kappa = cohens_kappa_weighted


# ---------------------------------------------------------------------------
# CSV loading / adjudication
# ---------------------------------------------------------------------------
def parse_label(value: Any, labels: Sequence[int] = DEFAULT_LABELS) -> int | None:
    """Coerce a CSV cell to an allowed integer label or ``None`` if blank."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"invalid label value: {value!r}")
    if isinstance(value, int):
        if value not in labels:
            raise ValueError(f"label {value} not in {list(labels)}")
        return value
    text = str(value).strip()
    if text == "":
        return None
    if text.lower() in {"na", "n/a", "nan", "none", "null"}:
        return None
    try:
        parsed = int(float(text))
    except ValueError as exc:
        raise ValueError(f"invalid label value: {value!r}") from exc
    if str(parsed) != text and float(text) != parsed:
        raise ValueError(f"non-integer label value: {value!r}")
    if parsed not in labels:
        raise ValueError(f"label {parsed} not in {list(labels)}")
    return parsed


def load_annotation_csv(
    path: str | Path, labels: Sequence[int] = DEFAULT_LABELS
) -> list[dict]:
    """Read the annotation template; validates required columns and labels."""
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [col for col in TEMPLATE_COLUMNS if col not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"annotation CSV missing columns: {missing}")
        rows: list[dict] = []
        for line_no, raw in enumerate(reader, start=2):
            try:
                row = {
                    "line": line_no,
                    "query_id": (raw.get("query_id") or "").strip(),
                    "candidate_id": (raw.get("candidate_id") or "").strip(),
                    "text": raw.get("text") or "",
                    "annotator_a": parse_label(raw.get("annotator_a"), labels),
                    "annotator_b": parse_label(raw.get("annotator_b"), labels),
                    "adjudicated": parse_label(raw.get("adjudicated"), labels),
                    "reason": (raw.get("reason") or "").strip(),
                }
            except ValueError as exc:
                raise ValueError(f"{path}: line {line_no}: {exc}") from exc
            if not row["query_id"] or not row["candidate_id"]:
                raise ValueError(f"{path}: line {line_no}: query_id and candidate_id are required")
            rows.append(row)
    return rows


def adjudicate_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    labels: Sequence[int] = DEFAULT_LABELS,
    weights: str = "quadratic",
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """Compute agreement statistics and the adjudication status for one sheet.

    ``rows`` may come from :func:`load_annotation_csv` or be dicts with integer
    or blank ``annotator_a`` / ``annotator_b`` / ``adjudicated`` values.
    Missing (blank) values are allowed while annotation is in progress.
    """
    labels = list(labels)
    double_rows: list[tuple[int, int]] = []
    missing_pairs: list[dict] = []
    disagreements: list[dict] = []
    pending: list[dict] = []
    adjudicated_values: list[int] = []
    final_labels: list[int] = []
    invalid: list[dict] = []

    for position, row in enumerate(rows):
        query_id = str(row.get("query_id") or "")
        candidate_id = str(row.get("candidate_id") or "")
        try:
            a = parse_label(row.get("annotator_a"), labels)
            b = parse_label(row.get("annotator_b"), labels)
            adjudicated = parse_label(row.get("adjudicated"), labels)
        except ValueError as exc:
            invalid.append(
                {"query_id": query_id, "candidate_id": candidate_id, "error": str(exc)}
            )
            continue
        if a is None or b is None:
            missing_pairs.append({"query_id": query_id, "candidate_id": candidate_id})
            if adjudicated is not None:
                adjudicated_values.append(adjudicated)
                final_labels.append(adjudicated)
            continue
        double_rows.append((a, b))
        if a != b:
            disagreements.append(
                {
                    "query_id": query_id,
                    "candidate_id": candidate_id,
                    "annotator_a": a,
                    "annotator_b": b,
                    "adjudicated": adjudicated,
                }
            )
            if adjudicated is None:
                pending.append({"query_id": query_id, "candidate_id": candidate_id})
            else:
                adjudicated_values.append(adjudicated)
                final_labels.append(adjudicated)
        else:
            final_labels.append(a)

    kappa_quadratic = kappa_linear = kappa_unweighted = None
    analysis = None
    if double_rows:
        a_vals = [x for x, _ in double_rows]
        b_vals = [y for _, y in double_rows]
        analysis = kappa_analysis(a_vals, b_vals, labels=labels, weights=weights)
        kappa_quadratic = kappa_analysis(
            a_vals, b_vals, labels=labels, weights="quadratic"
        )["kappa"]
        kappa_linear = kappa_analysis(a_vals, b_vals, labels=labels, weights="linear")["kappa"]
        kappa_unweighted = kappa_analysis(
            a_vals, b_vals, labels=labels, weights="identity"
        )["kappa"]

    meets = None
    if kappa_quadratic is not None:
        meets = bool(kappa_quadratic >= threshold)
    return {
        "n_rows": len(rows),
        "n_double_annotated": len(double_rows),
        "n_missing_pair": len(missing_pairs),
        "n_agree": len(double_rows) - len(disagreements),
        "n_disagree": len(disagreements),
        "observed_agreement_rate": (
            round((len(double_rows) - len(disagreements)) / len(double_rows), 6)
            if double_rows
            else None
        ),
        "kappa_weighted_quadratic": kappa_quadratic,
        "kappa_weighted_linear": kappa_linear,
        "kappa_unweighted": kappa_unweighted,
        "kappa_primary": kappa_quadratic,
        "kappa_weights_primary": "quadratic",
        "threshold": threshold,
        "meets_threshold": meets,
        "degenerate": bool(analysis["degenerate"]) if analysis else False,
        "analysis_primary": analysis,
        "n_disagreements": len(disagreements),
        "n_adjudicated_disagreements": len(disagreements) - len(pending),
        "n_pending_adjudications": len(pending),
        "disagreements": disagreements,
        "pending_adjudications": pending,
        "n_adjudicated_values": len(adjudicated_values),
        "final_label_distribution": {
            str(label): int(Counter(final_labels).get(label, 0)) for label in labels
        },
        "n_final_labels": len(final_labels),
        "invalid_rows": invalid,
        "n_invalid_rows": len(invalid),
        "missing_pairs": missing_pairs,
        "note": (
            "Kappa is computed on rows where BOTH annotator_a and annotator_b are filled. "
            "Rows with a disagreement contribute to the adjudication queue; their "
            "`adjudicated` value is required before they enter the final label set."
        ),
    }


def summarize_annotations(
    source: str | Path | Sequence[Mapping[str, Any]],
    *,
    labels: Sequence[int] = DEFAULT_LABELS,
    weights: str = "quadratic",
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """Load a CSV (or accept rows) and return the adjudication summary."""
    if isinstance(source, (str, Path)):
        rows = load_annotation_csv(source, labels)
        source_label = str(source)
    else:
        rows = list(source)
        source_label = "<in-memory rows>"
    summary = adjudicate_rows(rows, labels=labels, weights=weights, threshold=threshold)
    summary["source"] = source_label
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _synthetic_demo() -> dict:
    """Clearly synthetic labels used only to demonstrate the machinery."""
    rows = [
        {"query_id": "synthetic_01", "candidate_id": "s1_c1", "annotator_a": 2, "annotator_b": 2, "adjudicated": None},
        {"query_id": "synthetic_01", "candidate_id": "s1_c2", "annotator_a": 0, "annotator_b": 0, "adjudicated": None},
        {"query_id": "synthetic_01", "candidate_id": "s1_c3", "annotator_a": 1, "annotator_b": 2, "adjudicated": 2},
        {"query_id": "synthetic_02", "candidate_id": "s2_c1", "annotator_a": 2, "annotator_b": 2, "adjudicated": None},
        {"query_id": "synthetic_02", "candidate_id": "s2_c2", "annotator_a": 0, "annotator_b": 1, "adjudicated": None},
        {"query_id": "synthetic_02", "candidate_id": "s2_c3", "annotator_a": 1, "annotator_b": 1, "adjudicated": None},
        {"query_id": "synthetic_02", "candidate_id": "s2_c4", "annotator_a": 2, "annotator_b": 0, "adjudicated": 0},
    ]
    return summarize_annotations(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Weighted Cohen's kappa and adjudication report for MemAudit-Lite annotations."
    )
    parser.add_argument(
        "--annotations",
        "--template",
        dest="annotations",
        default="data/labels/annotation_template.csv",
        help="filled annotation CSV (default: data/labels/annotation_template.csv)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional path to write the JSON report",
    )
    parser.add_argument("--weights", default="quadratic", choices=["quadratic", "linear", "identity"])
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="run on a tiny clearly synthetic example instead of reading a CSV",
    )
    args = parser.parse_args(argv)

    if args.demo_synthetic:
        summary = _synthetic_demo()
        summary["source"] = "SYNTHETIC DEMO (not human data)"
    else:
        summary = summarize_annotations(
            args.annotations, weights=args.weights, threshold=args.threshold
        )
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())
