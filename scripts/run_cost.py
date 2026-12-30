#!/usr/bin/env python
"""Offline cost measurement for MemAudit-Lite and all baseline methods.

The script measures per-query wall time with ``time.perf_counter`` on the same
machine and writes:

* ``cost_runs.csv``       -- one row per method x query x repeat with components.
* ``cost_summary.csv``    -- mean / p50 / p95 / total / per-query / throughput.
* ``environment.json``    -- OS, CPU, RAM, Python/torch versions, CUDA, threads.
* ``token_count_comparison.json`` -- tiktoken vs character estimator on 4000 texts.
* ``cost_notes.md``       -- exact procedure, what is included/excluded, caveats.

Model download time is never included.  Model load time and dense corpus
encoding are reported separately; the per-query "online" dense rows use cached
corpus embeddings (loaded from ``--dense-dir/cache`` when available, otherwise
encoded once and timed separately).  "cold_amortized" rows add
``corpus_encode_seconds / n_queries`` to every online row.

Run from the project root::

    $env:PYTHONPATH='E:\\毕业论文\\程序\\src'
    .venv\\Scripts\\python.exe scripts\\run_cost.py
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import gc
import json
import os
import platform
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mia_lite import dense
from mia_lite.audit import run_audit, write_audit_outputs
from mia_lite.config import AuditConfig, load_config
from mia_lite.methods import (
    score_bm25,
    score_dense,
    score_keyword,
    score_random,
    score_recency,
)
from mia_lite.schema import Dialog, Memory
from mia_lite.scoring import score_mia
from mia_lite.selection import select_greedy
from mia_lite.timeutil import parse_datetime
from mia_lite.token_count import TokenCounter

# Method execution order in the outputs.  The first block is the required list;
# ``mia_audit_inmemory`` is an extra decomposition row (run_audit without report
# serialisation) that makes the report-writing cost visible.
METHOD_ORDER: list[str] = [
    "mia_score_select",
    "mia_full_audit",
    "mia_audit_inmemory",
    "bm25",
    "keyword",
    "recency",
    "random",
    "dense_contriever_online",
    "dense_bge_m3_online",
    "dense_contriever_cold_amortized",
    "dense_bge_m3_cold_amortized",
    "token_count_tiktoken",
    "token_count_char",
]

RUN_COLUMNS = [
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

SUMMARY_COLUMNS = [
    "method",
    "mean_ms",
    "p50_ms",
    "p95_ms",
    "total_ms",
    "per_query_ms",
    "n_queries",
    "notes",
    "n_calls",
    "repeats",
    "throughput_per_s",
    "throughput_unit",
]

NON_DENSE_METHODS = [
    "mia_score_select",
    "mia_full_audit",
    "mia_audit_inmemory",
    "bm25",
    "keyword",
    "recency",
    "random",
]

DENSE_MODELS = ["contriever", "bge_m3"]

# Per-method notes for cost_summary.csv.
SUMMARY_NOTES: dict[str, str] = {
    "mia_score_select": (
        "score_mia (token counting + keyword + recency + composite) + select_greedy; "
        "Memory objects prebuilt outside timing"
    ),
    "mia_full_audit": (
        "run_audit(include_dp=True) + write_audit_outputs (JSON/CSV/MD/manifest/HTML); "
        "report writing is part of ms; all 200 queries measured"
    ),
    "mia_audit_inmemory": (
        "run_audit(include_dp=True) only: scoring + selection + greedy/DP comparison, "
        "no report serialisation or file I/O"
    ),
    "bm25": "score_bm25 (k1=1.5, b=0.75) + select_greedy; candidate token counts cached",
    "keyword": "score_keyword (overlap, alpha/beta-independent) + select_greedy; token counts cached",
    "recency": "score_recency (H=30d) + select_greedy; token counts cached",
    "random": "score_random (seed=0) + select_greedy; token counts cached",
    "dense_contriever_online": (
        "query encode (batch=1) + cosine vs cached corpus embeddings + score_dense + select_greedy; "
        "corpus encode and model load excluded (reported separately)"
    ),
    "dense_bge_m3_online": (
        "query encode (batch=1) + cosine vs cached corpus embeddings + score_dense + select_greedy; "
        "corpus encode and model load excluded (reported separately)"
    ),
    "dense_contriever_cold_amortized": (
        "online row + corpus_encode_seconds/n_queries (cold-start corpus encoding amortised over all queries)"
    ),
    "dense_bge_m3_cold_amortized": (
        "online row + corpus_encode_seconds/n_queries (cold-start corpus encoding amortised over all queries)"
    ),
    "token_count_tiktoken": (
        "TokenCounter(tiktoken cl100k_base).count_many on 20 candidate texts/query; "
        "4000 texts total; throughput unit is texts/s"
    ),
    "token_count_char": (
        "TokenCounter(char estimate: CJK=1, non-CJK=ceil(n/4)).count_many on 20 candidate texts/query; "
        "4000 texts total; throughput unit is texts/s"
    ),
}


# ---------------------------------------------------------------------------
# Aggregation helpers (pure; unit-tested)
# ---------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (numpy default ``method='linear'``)."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, q, method="linear"))


def summarize_cost_rows(
    rows: Iterable[dict[str, Any]],
    *,
    notes: dict[str, str] | None = None,
    units_by_query: dict[str, int] | None = None,
    order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate per-call rows into one summary row per method.

    Definitions
    -----------
    mean_ms    mean over every timed call (all repeats).
    p50/p95    linear-interpolated percentiles over every timed call.
    total_ms   sum over queries of the per-query mean call time = estimated cost
               of one full pass (repeats averaged out, not multiplied).
    per_query_ms = total_ms / n_queries.
    throughput_per_s = total_units / (total_ms / 1000); ``total_units`` is the
               number of candidate texts for token-count methods, otherwise the
               number of queries.
    """
    notes = notes or {}
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for row in rows:
        groups.setdefault(str(row["method"]), []).append(row)
    keys = list(order) if order is not None else list(groups)
    out: list[dict[str, Any]] = []
    for method in keys:
        group = groups.get(method)
        if not group:
            continue
        ms_values = [float(r["ms"]) for r in group]
        by_query: OrderedDict[str, list[float]] = OrderedDict()
        for row, ms in zip(group, ms_values):
            by_query.setdefault(str(row["query_id"]), []).append(ms)
        query_means = [sum(v) / len(v) for v in by_query.values()]
        total_ms = float(sum(query_means))
        n_queries = len(by_query)
        per_query_ms = total_ms / n_queries if n_queries else 0.0
        if units_by_query is not None:
            total_units = sum(units_by_query.get(qid, 0) for qid in by_query)
            unit = "texts/s"
        else:
            total_units = n_queries
            unit = "queries/s"
        throughput = total_units / (total_ms / 1000.0) if total_ms > 0 else 0.0
        repeats = max(int(r.get("repeat", 1)) for r in group)
        out.append(
            {
                "method": method,
                "mean_ms": round(float(np.mean(ms_values)), 4),
                "p50_ms": round(percentile(ms_values, 50), 4),
                "p95_ms": round(percentile(ms_values, 95), 4),
                "total_ms": round(total_ms, 4),
                "per_query_ms": round(per_query_ms, 4),
                "n_queries": n_queries,
                "notes": notes.get(method, ""),
                "n_calls": len(group),
                "repeats": repeats,
                "throughput_per_s": round(throughput, 3),
                "throughput_unit": unit,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
def _cpu_name() -> str | None:
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor() or None


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _ram_info() -> dict[str, Any]:
    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {
                "total_gb": round(status.ullTotalPhys / (1024.0**3), 2),
                "available_gb": round(status.ullAvailPhys / (1024.0**3), 2),
                "memory_load_pct": int(status.dwMemoryLoad),
            }
    except Exception:
        pass
    return {"total_gb": None, "available_gb": None, "memory_load_pct": None}


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def collect_environment(
    *,
    benchmark_path: Path,
    benchmark_sha: str,
    n_queries: int,
    n_pairs: int,
    config: AuditConfig,
    threads: int,
    device: str,
) -> dict[str, Any]:
    """Collect a reproducible environment snapshot (no GPU => null device fields)."""
    cuda_available = bool(torch.cuda.is_available())
    cuda_devices: list[str] = []
    if cuda_available:
        for i in range(torch.cuda.device_count()):
            try:
                cuda_devices.append(str(torch.cuda.get_device_name(i)))
            except Exception:
                cuda_devices.append(f"cuda:{i}")
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu_name": _cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "ram": _ram_info(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_devices": cuda_devices,
        "torch_num_threads_requested": int(threads),
        "torch_num_threads_effective": int(torch.get_num_threads()),
        "transformers": _pkg_version("transformers"),
        "numpy": _pkg_version("numpy"),
        "tiktoken": _pkg_version("tiktoken"),
        "pandas": _pkg_version("pandas"),
        "device_requested": device,
        "benchmark": str(benchmark_path),
        "benchmark_sha256": benchmark_sha,
        "n_queries": n_queries,
        "n_pairs": n_pairs,
        "config": config.to_dict(),
        "timing_clock": "time.perf_counter (monotonic, ns resolution)",
        "model_download_time_included": False,
        "peak_memory_mb": None if not cuda_available else "see dense online rows",
        "peak_memory_note": (
            "CPU-only environment: torch.cuda.is_available() is False and no CUDA "
            "device memory exists; VRAM is not reported. System RAM was not sampled "
            "as a peak metric; model weight file sizes are recorded instead."
        ),
    }


# ---------------------------------------------------------------------------
# Benchmark / input preparation
# ---------------------------------------------------------------------------
def resolve_input_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or path.exists():
        return path
    candidate = ROOT / raw
    return candidate if candidate.exists() else path


def load_benchmark(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"benchmark not found: {path}")
    queries: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                queries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSON at {path}:{lineno}: {exc}") from exc
    if limit is not None:
        if limit <= 0:
            raise SystemExit("--limit must be positive")
        queries = queries[:limit]
    dense.validate_benchmark_queries(queries)
    for q in queries:
        if parse_datetime(q.get("time_reference")) is None:
            raise SystemExit(
                f"query {q.get('query_id')!r} has no parseable time_reference; cannot run MIA cost"
            )
    return queries


def _memory_from_candidate(c: dict[str, Any]) -> Memory:
    created = c.get("created_at")
    created_dt = parse_datetime(created) if created else None
    metadata = dict(c.get("metadata") or {})
    if created is not None and created_dt is None:
        metadata["_time_anomaly"] = "invalid_created_at"
    return Memory(
        memory_id=str(c["memory_id"]),
        text=str(c["text"]),
        created_at=created_dt,
        source_ids=list(c.get("source_ids") or []),
        metadata=metadata,
    )


def prepare_queries(
    queries: Sequence[dict[str, Any]],
    counter: TokenCounter,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (queries with cached token_count, MIA audit inputs).

    Candidate token counts are computed once with the shared TokenCounter and
    cached on the in-memory copies; this keeps token counting out of the timed
    BM25/keyword/recency/random/dense paths while MIA's own score_mia still
    counts tokens internally (as it does in the real pipeline).  Memory/Dialog
    objects for MIA are also prebuilt outside the timed region.
    """
    queries_cost: list[dict[str, Any]] = []
    mia_inputs: list[dict[str, Any]] = []
    for q in queries:
        qid = str(q["query_id"])
        ref = parse_datetime(q.get("time_reference"))
        if ref is None:
            raise SystemExit(f"query {qid!r} has invalid time_reference")
        cands_cost: list[dict[str, Any]] = []
        memories: list[Memory] = []
        for c in q["candidates"]:
            text = str(c["text"])
            cc = dict(c)
            cc["token_count"] = counter.count(text)
            cands_cost.append(cc)
            memories.append(_memory_from_candidate(c))
        q_cost = dict(q)
        q_cost["candidates"] = cands_cost
        queries_cost.append(q_cost)
        dialog = Dialog(
            conversation_id=str(q.get("conversation_id") or f"conv-{qid}"),
            query_id=qid,
            question=str(q["question"]),
            time_reference=ref,
            turns=[],
            metadata={},
        )
        mia_inputs.append(
            {
                "query_id": qid,
                "question": str(q["question"]),
                "reference": ref,
                "dialog": dialog,
                "memories": memories,
            }
        )
    return queries_cost, mia_inputs


# ---------------------------------------------------------------------------
# Non-dense timing
# ---------------------------------------------------------------------------
def _row(
    method: str,
    query_id: str,
    repeat: int,
    ms: float,
    *,
    score_ms: float | None = None,
    selection_ms: float | None = None,
    encode_ms: float | None = None,
    audit_ms: float | None = None,
    report_write_ms: float | None = None,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "method": method,
        "query_id": query_id,
        "repeat": int(repeat),
        "ms": round(float(ms), 4),
        "score_ms": "" if score_ms is None else round(float(score_ms), 4),
        "selection_ms": "" if selection_ms is None else round(float(selection_ms), 4),
        "encode_ms": "" if encode_ms is None else round(float(encode_ms), 4),
        "audit_ms": "" if audit_ms is None else round(float(audit_ms), 4),
        "report_write_ms": "" if report_write_ms is None else round(float(report_write_ms), 4),
        "notes": notes,
    }


def _select(scored: list[Any], config: AuditConfig) -> Any:
    return select_greedy(
        scored,
        config.selection.budget,
        config.selection.top_k,
        min_score=config.scoring.min_score,
    )


def time_non_dense(
    queries_cost: Sequence[dict[str, Any]],
    mia_inputs: Sequence[dict[str, Any]],
    *,
    config: AuditConfig,
    counter: TokenCounter,
    repeats: int,
    tmp_root: Path,
) -> list[dict[str, Any]]:
    """Time the lexical / rule methods, MIA score-select and full audit."""
    rows: list[dict[str, Any]] = []
    q_by_id = {str(q["query_id"]): q for q in queries_cost}
    mia_by_id = {str(m["query_id"]): m for m in mia_inputs}
    first_two = [str(q["query_id"]) for q in queries_cost[:2]]

    def call_mia_score_select(qid: str) -> tuple[float, float]:
        m = mia_by_id[qid]
        t0 = time.perf_counter()
        scored, _warnings, _ctx = score_mia(
            m["memories"], m["question"], m["reference"], config, counter
        )
        t_score = time.perf_counter()
        _select(scored, config)
        t_end = time.perf_counter()
        return t_score - t0, t_end - t_score

    def call_mia_full_audit(qid: str) -> tuple[float, float]:
        m = mia_by_id[qid]
        out_dir = tmp_root / qid
        t0 = time.perf_counter()
        result = run_audit(
            m["dialog"], m["memories"], config, counter=counter, include_dp=True
        )
        t_audit = time.perf_counter()
        write_audit_outputs(result, out_dir, include_html=True)
        t_end = time.perf_counter()
        return t_audit - t0, t_end - t_audit

    def call_mia_audit_inmemory(qid: str) -> float:
        m = mia_by_id[qid]
        t0 = time.perf_counter()
        run_audit(m["dialog"], m["memories"], config, counter=counter, include_dp=True)
        return time.perf_counter() - t0

    def call_scored(qid: str, method: str) -> tuple[float, float]:
        q = q_by_id[qid]
        t0 = time.perf_counter()
        if method == "bm25":
            scored = score_bm25(q)
        elif method == "keyword":
            scored = score_keyword(q, keyword_mode="overlap")
        elif method == "recency":
            scored = score_recency(q, half_life_days=config.scoring.half_life_days)
        elif method == "random":
            scored = score_random(q, seed=0)
        else:  # pragma: no cover - guarded by caller
            raise ValueError(method)
        t_score = time.perf_counter()
        _select(scored, config)
        t_end = time.perf_counter()
        return t_score - t0, t_end - t_score

    # ---- MIA score + select -------------------------------------------------
    for qid in first_two:  # warm-up (2 iterations, untimed)
        call_mia_score_select(qid)
    for repeat in range(1, repeats + 1):
        for q in queries_cost:
            qid = str(q["query_id"])
            score_s, select_s = call_mia_score_select(qid)
            rows.append(
                _row(
                    "mia_score_select",
                    qid,
                    repeat,
                    (score_s + select_s) * 1000.0,
                    score_ms=score_s * 1000,
                    selection_ms=select_s * 1000,
                    notes="score_mia + select_greedy",
                )
            )

    # ---- MIA full audit (report writing included) ---------------------------
    for qid in first_two:
        call_mia_full_audit(qid)
    for repeat in range(1, repeats + 1):
        for q in queries_cost:
            qid = str(q["query_id"])
            audit_s, write_s = call_mia_full_audit(qid)
            rows.append(
                _row(
                    "mia_full_audit",
                    qid,
                    repeat,
                    (audit_s + write_s) * 1000.0,
                    audit_ms=audit_s * 1000,
                    report_write_ms=write_s * 1000,
                    notes="run_audit(include_dp=True) + write_audit_outputs(JSON/CSV/MD/manifest/HTML)",
                )
            )

    # ---- MIA audit in memory (no files) -------------------------------------
    for qid in first_two:
        call_mia_audit_inmemory(qid)
    for repeat in range(1, repeats + 1):
        for q in queries_cost:
            qid = str(q["query_id"])
            ms = call_mia_audit_inmemory(qid) * 1000.0
            rows.append(
                _row(
                    "mia_audit_inmemory",
                    qid,
                    repeat,
                    ms,
                    audit_ms=ms,
                    notes="run_audit(include_dp=True), no report serialisation/file I/O",
                )
            )

    # ---- lexical / rule baselines ------------------------------------------
    for method in ("bm25", "keyword", "recency", "random"):
        for qid in first_two:
            call_scored(qid, method)
        for repeat in range(1, repeats + 1):
            for q in queries_cost:
                qid = str(q["query_id"])
                score_s, select_s = call_scored(qid, method)
                rows.append(
                    _row(
                        method,
                        qid,
                        repeat,
                        (score_s + select_s) * 1000.0,
                        score_ms=score_s * 1000,
                        selection_ms=select_s * 1000,
                        notes=f"{method} score + select_greedy",
                    )
                )
    return rows


# ---------------------------------------------------------------------------
# Dense timing
# ---------------------------------------------------------------------------
def load_embedding_cache(dense_dir: Path, model: str) -> dict[str, Any] | None:
    """Load ``cache/<model>_embeddings.npz`` written by ``run_dense.py``."""
    path = dense_dir / "cache" / f"{model}_embeddings.npz"
    if not path.is_file():
        return None
    try:
        data = np.load(path, allow_pickle=False)
        query_texts = [str(x) for x in data["query_texts"]]
        candidate_texts = [str(x) for x in data["candidate_texts"]]
        query_emb = np.asarray(data["query_embeddings"], dtype=np.float32)
        candidate_emb = np.asarray(data["candidate_embeddings"], dtype=np.float32)
    except Exception as exc:
        print(f"[{model}] could not read embedding cache {path}: {exc}", flush=True)
        return None
    if query_emb.ndim != 2 or candidate_emb.ndim != 2:
        return None
    if query_emb.shape[0] != len(query_texts) or candidate_emb.shape[0] != len(candidate_texts):
        return None
    if query_emb.shape[1] != candidate_emb.shape[1]:
        return None
    return {
        "path": str(path),
        "query_texts": query_texts,
        "candidate_texts": candidate_texts,
        "query_embeddings": query_emb,
        "candidate_embeddings": candidate_emb,
    }


def load_dense_summary(dense_dir: Path, benchmark_sha: str) -> dict[str, Any] | None:
    path = dense_dir / "dense_summary.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("benchmark_sha256") != benchmark_sha:
        return None
    return data


def prepare_dense_model(
    model: str,
    queries_cost: Sequence[dict[str, Any]],
    *,
    dense_dir: Path,
    dense_summary: dict[str, Any] | None,
    batch_size: int,
    max_length: int,
    threads: int,
    device: str,
    recompute_corpus: bool,
) -> dict[str, Any]:
    """Load model, obtain corpus embeddings (cache or timed encode), build maps."""
    bench_query_texts = list(dict.fromkeys(str(q["question"]) for q in queries_cost))
    bench_cand_texts = list(
        dict.fromkeys(str(c["text"]) for q in queries_cost for c in q["candidates"])
    )
    cache: dict[str, Any] | None = None
    if not recompute_corpus:
        cache = load_embedding_cache(dense_dir, model)
        if cache is not None:
            if set(cache["query_texts"]) != set(bench_query_texts) or set(
                cache["candidate_texts"]
            ) != set(bench_cand_texts):
                print(
                    f"[{model}] embedding cache does not match current benchmark; ignoring it",
                    flush=True,
                )
                cache = None

    print(f"[{model}] loading encoder for online timing...", flush=True)
    encoder = dense.load_encoder(
        model, base_dir=ROOT, device=device, threads=threads
    )
    load_seconds = float(getattr(encoder, "load_seconds", 0.0))
    print(
        f"[{model}] loaded in {load_seconds:.2f}s on {getattr(encoder, 'device', 'cpu')}",
        flush=True,
    )

    corpus_encode_seconds: float | None = None
    corpus_source: str
    if cache is not None:
        cand_texts = cache["candidate_texts"]
        cand_emb = cache["candidate_embeddings"]
        corpus_source = "reused from dense run cache (no re-encode)"
        # Prefer the corpus encode timing measured by run_dense on the same
        # benchmark/machine/config; fall back to measuring it now.
        if dense_summary:
            entry = (dense_summary.get("models") or {}).get(model) or {}
            value = entry.get("corpus_encode_seconds")
            if value is not None:
                corpus_encode_seconds = float(value)
                corpus_source = (
                    "dense_summary.json corpus_encode_seconds from run_dense "
                    "(same benchmark/machine/config)"
                )
        if corpus_encode_seconds is None:
            print(
                f"[{model}] no corpus encode timing in dense_summary.json; "
                "encoding corpus once to measure it (timed separately)...",
                flush=True,
            )
            t0 = time.perf_counter()
            cand_emb = encoder.encode(
                bench_cand_texts,
                batch_size=batch_size,
                max_length=max_length,
                verbose=True,
                label="candidates",
            )
            corpus_encode_seconds = time.perf_counter() - t0
            cand_texts = bench_cand_texts
            corpus_source = "measured in run_cost (cache had no timing)"
    else:
        print(
            f"[{model}] encoding {len(bench_cand_texts)} unique candidate texts "
            f"(corpus encode timed separately, batch_size={batch_size}, "
            f"max_length={max_length})...",
            flush=True,
        )
        t0 = time.perf_counter()
        cand_emb = encoder.encode(
            bench_cand_texts,
            batch_size=batch_size,
            max_length=max_length,
            verbose=True,
            label="candidates",
        )
        corpus_encode_seconds = time.perf_counter() - t0
        cand_texts = bench_cand_texts
        corpus_source = "measured in run_cost (no usable cache)"

    cand_index = {text: i for i, text in enumerate(cand_texts)}
    cand_rows = {
        str(q["query_id"]): [cand_index[str(c["text"])] for c in q["candidates"]]
        for q in queries_cost
    }
    return {
        "model": model,
        "encoder": encoder,
        "load_seconds": load_seconds,
        "candidate_embeddings": np.asarray(cand_emb, dtype=np.float32),
        "candidate_texts": cand_texts,
        "cand_rows": cand_rows,
        "corpus_encode_seconds": float(corpus_encode_seconds),
        "corpus_source": corpus_source,
        "cache_path": cache["path"] if cache is not None else None,
        "device": str(getattr(encoder, "device", "cpu")),
        "dim": int(cand_emb.shape[1]),
        "n_unique_candidates": len(cand_texts),
    }


def time_dense_model(
    prepared: dict[str, Any],
    queries_cost: Sequence[dict[str, Any]],
    *,
    config: AuditConfig,
    repeats: int,
    max_length: int,
    model: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Time 3 full passes of online query encoding + cosine + score + selection."""
    encoder = prepared["encoder"]
    cand_emb = prepared["candidate_embeddings"]
    cand_rows = prepared["cand_rows"]
    n_queries = len(queries_cost)
    corpus_ms = prepared["corpus_encode_seconds"] * 1000.0
    amortized_ms = corpus_ms / n_queries if n_queries else 0.0

    def one_query(q: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        qid = str(q["query_id"])
        rows_idx = cand_rows[qid]
        t0 = time.perf_counter()
        t_enc = time.perf_counter()
        q_emb = encoder.encode(
            [str(q["question"])],
            batch_size=1,
            max_length=max_length,
            verbose=False,
            label="query",
        )
        t_after_enc = time.perf_counter()
        sims = np.clip(cand_emb[rows_idx] @ q_emb[0], -1.0, 1.0)
        scores_by_id = {
            str(c["memory_id"]): round(float(s), 8)
            for c, s in zip(q["candidates"], sims)
        }
        scored = score_dense(q, scores_by_id, model=model)
        t_after_score = time.perf_counter()
        _select(scored, config)
        t_end = time.perf_counter()
        encode_ms = (t_after_enc - t_enc) * 1000.0
        score_ms = (t_after_score - t_after_enc) * 1000.0
        select_ms = (t_end - t_after_score) * 1000.0
        online = {
            "ms": (t_end - t0) * 1000.0,
            "encode_ms": encode_ms,
            "score_ms": score_ms,
            "selection_ms": select_ms,
        }
        cold = {
            "ms": online["ms"] + amortized_ms,
            "encode_ms": encode_ms + amortized_ms,
            "score_ms": score_ms,
            "selection_ms": select_ms,
        }
        return online, cold

    # Warm-up: 2 query iterations (untimed), then 3 full passes.
    for q in queries_cost[: min(2, n_queries)]:
        one_query(q)

    online_rows: list[dict[str, Any]] = []
    cold_rows: list[dict[str, Any]] = []
    for repeat in range(1, repeats + 1):
        for q in queries_cost:
            qid = str(q["query_id"])
            online, cold = one_query(q)
            online_rows.append(
                _row(
                    f"dense_{model}_online",
                    qid,
                    repeat,
                    online["ms"],
                    score_ms=online["score_ms"],
                    selection_ms=online["selection_ms"],
                    encode_ms=online["encode_ms"],
                    notes=(
                        "query encode batch=1 + cosine vs cached corpus + score_dense + "
                        "select_greedy; corpus encode/load excluded"
                    ),
                )
            )
            cold_rows.append(
                _row(
                    f"dense_{model}_cold_amortized",
                    qid,
                    repeat,
                    cold["ms"],
                    score_ms=cold["score_ms"],
                    selection_ms=cold["selection_ms"],
                    encode_ms=cold["encode_ms"],
                    notes=(
                        f"online + corpus_encode/n_queries ({corpus_ms:.3f}/{n_queries} = "
                        f"{amortized_ms:.3f} ms); corpus encode amortised over "
                        f"{n_queries} queries"
                    ),
                )
            )
    return online_rows, cold_rows


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------
def time_token_counters(
    queries_cost: Sequence[dict[str, Any]],
    *,
    repeats: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, int]]:
    """Time tiktoken and char-estimate counting over the 4000 candidate texts."""
    tiktoken_counter = TokenCounter("tiktoken")
    char_counter = TokenCounter("char")
    rows: list[dict[str, Any]] = []
    tk_total = 0
    char_total = 0
    tk_by_dataset: dict[str, int] = {}
    char_by_dataset: dict[str, int] = {}
    tk_counts: list[int] = []
    char_counts: list[int] = []
    dataset_by_qid = {str(q["query_id"]): str(q.get("dataset", "unknown")) for q in queries_cost}

    for q in queries_cost:
        texts = [str(c["text"]) for c in q["candidates"]]
        if not texts:
            continue
        tk = tiktoken_counter.count_many(texts)
        ch = char_counter.count_many(texts)
        tk_total += sum(tk)
        char_total += sum(ch)
        tk_counts.extend(tk)
        char_counts.extend(ch)
        ds = dataset_by_qid[str(q["query_id"])]
        tk_by_dataset[ds] = tk_by_dataset.get(ds, 0) + sum(tk)
        char_by_dataset[ds] = char_by_dataset.get(ds, 0) + sum(ch)

    units_by_query = {
        str(q["query_id"]): len(q["candidates"]) for q in queries_cost
    }
    first_two = [str(q["query_id"]) for q in queries_cost[:2]]
    q_by_id = {str(q["query_id"]): q for q in queries_cost}

    def _texts_for(qid: str) -> list[str]:
        return [str(c["text"]) for c in q_by_id[qid]["candidates"]]

    for label, counter in (
        ("token_count_tiktoken", tiktoken_counter),
        ("token_count_char", char_counter),
    ):
        for qid in first_two:  # warm-up
            counter.count_many(_texts_for(qid))
        for repeat in range(1, repeats + 1):
            for q in queries_cost:
                qid = str(q["query_id"])
                texts = _texts_for(qid)
                t0 = time.perf_counter()
                counter.count_many(texts)
                ms = (time.perf_counter() - t0) * 1000.0
                rows.append(
                    _row(
                        label,
                        qid,
                        repeat,
                        ms,
                        score_ms=ms,
                        notes=f"{len(texts)} candidate texts; mode={counter.mode}",
                    )
                )

    datasets = sorted(set(tk_by_dataset) | set(char_by_dataset))
    per_dataset = {
        ds: {
            "tiktoken_tokens": tk_by_dataset.get(ds, 0),
            "char_tokens": char_by_dataset.get(ds, 0),
            "ratio_tiktoken_over_char": round(
                tk_by_dataset.get(ds, 0) / char_by_dataset[ds], 4
            )
            if char_by_dataset.get(ds)
            else None,
        }
        for ds in datasets
    }
    token_info = {
        "n_texts": len(tk_counts),
        "tiktoken_total": tk_total,
        "char_total": char_total,
        "ratio_tiktoken_over_char": round(tk_total / char_total, 6) if char_total else None,
        "tiktoken_mean_per_text": round(tk_total / len(tk_counts), 4) if tk_counts else None,
        "char_mean_per_text": round(char_total / len(char_counts), 4) if char_counts else None,
        "tiktoken_min": min(tk_counts) if tk_counts else None,
        "tiktoken_max": max(tk_counts) if tk_counts else None,
        "char_min": min(char_counts) if char_counts else None,
        "char_max": max(char_counts) if char_counts else None,
        "tiktoken_mode": tiktoken_counter.mode,
        "tiktoken_fallback": bool(tiktoken_counter.fallback),
        "tiktoken_fallback_reason": tiktoken_counter.fallback_reason,
        "tiktoken_library_version": tiktoken_counter.library_version,
        "tiktoken_encoding": tiktoken_counter.encoding,
        "char_estimator": "cjk_chars + ceil(non_cjk_chars / 4), minimum 1",
        "per_dataset": per_dataset,
    }
    return rows, token_info, units_by_query


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def _write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})
    tmp.replace(path)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_cost_notes(
    *,
    summary_rows: Sequence[dict[str, Any]],
    environment: dict[str, Any],
    dense_info: dict[str, Any],
    token_info: dict[str, Any],
    args: argparse.Namespace,
    benchmark_path: Path,
    benchmark_sha: str,
    n_queries: int,
    n_pairs: int,
) -> str:
    """Render ``results/cost/cost_notes.md`` from measured values."""
    lines: list[str] = []
    lines.append("# 成本测评说明（自动生成）")
    lines.append("")
    lines.append(
        "> 本文件由 `scripts/run_cost.py` 在本次测量结束时自动生成，数字与 "
        "`cost_runs.csv` / `cost_summary.csv` / `environment.json` 一致。"
    )
    lines.append("")
    lines.append("## 1. 测量环境")
    lines.append("")
    lines.append(f"- 运行时间（UTC）：{environment['timestamp']}")
    lines.append(f"- 操作系统：{environment['os']}")
    lines.append(f"- CPU：{environment['cpu_name']}（逻辑核 {environment['cpu_logical_cores']}，torch 线程 {environment['torch_num_threads_effective']}）")
    ram = environment.get("ram") or {}
    lines.append(
        f"- 内存：总计 {ram.get('total_gb')} GB，测量时可用 {ram.get('available_gb')} GB"
        if ram.get("total_gb") is not None
        else "- 内存：未能读取"
    )
    lines.append(
        f"- Python {environment['python']}；torch {environment['torch']}（CUDA build: {environment['torch_cuda_build']}）；"
        f"transformers {environment['transformers']}；tiktoken {environment['tiktoken']}"
    )
    lines.append(
        f"- CUDA 可用：{'是' if environment['cuda_available'] else '否'}"
        + (
            f"（{environment.get('cuda_device_count')} 张：{environment.get('cuda_devices')}）"
            if environment["cuda_available"]
            else "；无 GPU，所有 dense 推理在 CPU 上以 float32 运行；**未测量也未报告显存**（peak_memory_mb=null）"
        )
    )
    lines.append(f"- 基准：`{benchmark_path}`，sha256 `{benchmark_sha}`，{n_queries} 题 / {n_pairs} 候选对")
    lines.append(
        f"- 配置：α={environment['config']['scoring']['alpha']}，H={environment['config']['scoring']['half_life_days']} 天，"
        f"B={environment['config']['selection']['budget']}，K={environment['config']['selection']['top_k']}，"
        f"min_score={environment['config']['scoring']['min_score']}，tokenizer={environment['config']['tokenizer']['mode']}"
    )
    lines.append("- 模型下载时间：**不计入**；模型加载时间单独记录（见 §3），不摊入 per-query 在线耗时。")
    lines.append("")
    lines.append("## 2. 测量流程")
    lines.append("")
    lines.append(
        f"1. **计时器**：全部使用 `time.perf_counter()`（单调时钟），单次调用前后取差，换算为毫秒；"
        f"所有方法均在 `{platform.node()}` 上同一次运行中测完。"
    )
    lines.append(
        f"2. **预热**：每个方法在正式计时前用前 2 题做 2 次不计时的 warm-up；"
        f"随后非 dense 方法与 token 计数各做 {args.repeats} 轮完整 {n_queries} 题 pass，dense 在线部分同样做 {args.repeats} 轮完整 pass"
        f"（即每模型 {args.repeats}×{n_queries} 次单题查询编码，等价于对 {n_queries} 题查询编码重复 {args.repeats} 轮）。"
    )
    lines.append(
        "3. **重复与汇总**：`cost_runs.csv` 每行 = 方法 × 题 × 轮次的一次计时；"
        "`cost_summary.csv` 的 mean/p50/p95 基于全部计时调用；`total_ms` 为“单次完整 200 题扫描”的估计（各题跨轮均值之和，不乘重复轮数）；"
        "`per_query_ms = total_ms / n_queries`。"
    )
    lines.append(
        "4. **统一候选与选择**：所有方法共用同一 `select_greedy`（B=200、K=10、min_score=0）与同一候选文本；"
        "候选 Token 数在计时前用 `TokenCounter(tiktoken)` 预计算并缓存，供 BM25/Keyword/Recency/Random/Dense 的选择阶段使用；"
        "MIA 的 `score_mia` 本身内含 Token 计数，因此其评分耗时包含计数（与真实管线一致）；`token_count_*` 行单独计时，供比较。"
    )
    lines.append(
        "5. **MIA**：`mia_score_select` = `score_mia`（α=0.8、H=30、overlap、tiktoken）+ `select_greedy`；"
        "`mia_audit_inmemory` = `run_audit(include_dp=True)`（含评分、选择、贪心/DP 对照，不含报告序列化与文件 I/O）；"
        "`mia_full_audit` = `run_audit(include_dp=True)` + `write_audit_outputs(include_html=True)`"
        "（JSON/CSV/Markdown/manifest/HTML 五类输出写到临时目录，写完即弃）。200 题全量测，未用子集。"
        "Dialog/Memory 对象在计时前构造，不计入上述行。"
    )
    lines.append(
        "6. **BM25 / Keyword / Recency / Random**：分别调用 `score_bm25`（k1=1.5,b=0.75）、`score_keyword`（overlap）、"
        "`score_recency`（H=30 天）、`score_random`（seed=0），再 `select_greedy`；不含 token 计数。"
    )
    lines.append(
        "7. **Dense**：query 文本 = `query['question']`，候选文本 = `candidate['text']`；"
        "Contriever 采用注意力掩码均值池化，BGE-M3 采用 CLS 池化（`1_Pooling/config.json` 的 `pooling_mode_cls_token=true`），"
        "均 L2 归一化后取余弦相似度；`max_length=512`、`torch.set_num_threads(12)`、float32、`torch.inference_mode()`。"
    )
    lines.append(
        "   - `dense_*_online`：每题只做 1 次 query 编码（batch=1）+ 与已缓存的 20 条候选向量做余弦 + `score_dense` 构造 + `select_greedy`；"
        "语料编码与模型加载不计入本行。"
    )
    lines.append(
        "   - `dense_*_cold_amortized`：在线行 + `corpus_encode_seconds / n_queries`，表示冷启动时把全语料编码成本按 200 题摊销；"
        "语料编码时间来自 `results/dense/dense_summary.json`（同一基准、同一机器、同一 batch/max_length；见 §3），"
        "若缓存或摘要缺失则由本脚本重新计时测量。"
    )
    lines.append(
        "   - 候选向量与文本索引来自 `results/dense/cache/<model>_embeddings.npz`（`run_dense.py` 保存）；"
        "在线阶段仅从磁盘加载一次，加载时间不计入查询耗时。"
    )
    lines.append(
        "8. **Token 计数**：`token_count_tiktoken` 用 `TokenCounter('tiktoken')`（cl100k_base），"
        "`token_count_char` 用 `TokenCounter('char')`（CJK 1 token/字，非 CJK 4 字符/token 向上取整）；"
        "均为 4000 条候选文本、每轮完整计数一次，共 3 轮。"
    )
    lines.append(
        "9. **不计入**：模型下载、数据构建、benchmark 读取/解析、结果文件写盘（除 `mia_full_audit` 明确包含报告写出外）、"
        "环境初始化、jieba/stopwords 首次加载（通过 warm-up 排除）。"
    )
    lines.append("")
    lines.append("## 3. 模型加载与语料编码（单独报告，不摊入在线行）")
    lines.append("")
    if dense_info:
        peak_cell = (
            "见 environment.json（CUDA 可用）"
            if environment["cuda_available"]
            else "null（CPU-only，未测量）"
        )
        lines.append("| 模型 | 权重文件大小 | 本地加载 (s) | 唯一候选数 | 语料编码 (s) | 语料编码来源 | 设备 | 峰值显存 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for model, info in dense_info.items():
            lines.append(
                f"| {model} | {info.get('weight_bytes')} bytes | {_fmt(info.get('load_seconds'))} | "
                f"{info.get('n_unique_candidates')} | {_fmt(info.get('corpus_encode_seconds'))} | "
                f"{info.get('corpus_source', '—')} | {info.get('device', '—')} | {peak_cell} |"
            )
    else:
        lines.append("本次运行未包含 dense 方法（`--only` 过滤），未加载模型。")
    lines.append("")
    lines.append(
        "注：上表 `load_seconds` 为 `scripts/run_cost.py` 内重新加载模型的耗时（与 `run_dense.py` 的加载耗时独立）；"
        "`corpus_encode_seconds` 来自 `results/dense/dense_summary.json` 或本脚本回退测量，均为 batch=32 / max_length=512 / 12 线程 / float32。"
    )
    lines.append("")
    lines.append("## 4. 汇总结果（`cost_summary.csv`）")
    lines.append("")
    lines.append("| 方法 | mean (ms) | p50 (ms) | p95 (ms) | 单轮总耗时 (ms) | 每题 (ms) | 吞吐 | 备注 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {_fmt(row['mean_ms'])} | {_fmt(row['p50_ms'])} | {_fmt(row['p95_ms'])} | "
            f"{_fmt(row['total_ms'], 1)} | {_fmt(row['per_query_ms'])} | "
            f"{_fmt(row['throughput_per_s'], 2)} {row['throughput_unit']} | {row['notes']} |"
        )
    lines.append("")
    lines.append(f"## 5. Token 计数对比（{n_pairs} 条候选文本）")
    lines.append("")
    if token_info.get("n_texts"):
        lines.append(f"- 文本数：{token_info['n_texts']}")
        lines.append(
            f"- tiktoken `cl100k_base` 合计：{token_info['tiktoken_total']} tokens（均值 {token_info['tiktoken_mean_per_text']}/条，"
            f"范围 {token_info['tiktoken_min']}–{token_info['tiktoken_max']}）；回退={token_info['tiktoken_fallback']}"
        )
        lines.append(
            f"- 字符估算合计：{token_info['char_total']} tokens（均值 {token_info['char_mean_per_text']}/条，"
            f"范围 {token_info['char_min']}–{token_info['char_max']}）"
        )
        lines.append(
            f"- 总量比（tiktoken / char）：**{token_info['ratio_tiktoken_over_char']}**；"
            "分数据集见 `token_count_comparison.json`。"
        )
    else:
        lines.append("本次运行未包含 token 计数方法（`--only` 过滤），未测量。")
    lines.append("")
    lines.append("## 6. 解释与注意事项")
    lines.append("")
    lines.append(
        "- **CPU-only 限制**：本机无 CUDA（`torch.cuda.is_available()=False`），稠密模型在 CPU 上以 float32 推理；"
        "GPU 上的耗时与显存会显著不同，本文结果不外推到 GPU。峰值显存为 `null`，不虚构 VRAM 数值。"
    )
    lines.append(
        "- **dense 在线耗时主要取决于单题查询编码（batch=1）**，不是批量吞吐；`run_dense.py` 的 `texts_per_second` 是批量编码吞吐（batch=32），二者口径不同，勿混用。"
    )
    lines.append(
        "- **dense 冷启动摊销**依赖语料规模（此处 200 题 × 20 候选、去重后唯一候选数见 §3）；全池（≥200 条/题）时语料编码会大幅增加，摊销值应重算。"
    )
    lines.append(
        "- **MIA full audit 与 score_select 的差**主要来自 DP 对照 + 报告渲染 + 6 类文件写盘；写盘时间受文件系统/磁盘缓存影响，p95 波动较大，解释时应看 mean/p50 并保留重复测量。"
    )
    lines.append(
        "- **单机单次测量**：未做跨机器/跨进程方差分析；重复轮次仅用于估计调用级波动。所有耗时包含 Python 与 torch 开销，不包含数据构建、模型下载和人工标注。"
    )
    lines.append(
        "- **方法口径**：BM25/Keyword/Recency/Random/Dense 的候选 token 计数被缓存并排除在各自计时外，而 MIA 的 `score_mia` 内含 token 计数；"
        "若需“纯评分”对比，可参考 `token_count_tiktoken` 行做扣除。"
    )
    lines.append(
        "- **dense 语义限制**：BGE-M3 未加指令前缀；候选只编码文本，不编码日期/来源元数据；与主实验的 dense 分数文件一一对应（同一缓存/分数字段）。"
    )
    lines.append("")
    lines.append("## 7. 复现命令")
    lines.append("")
    lines.append("```powershell")
    lines.append("$env:PYTHONPATH='E:\\毕业论文\\程序\\src'")
    lines.append(".venv\\Scripts\\python.exe scripts\\run_dense.py --model all")
    lines.append(".venv\\Scripts\\python.exe scripts\\run_cost.py")
    lines.append("```")
    lines.append("")
    lines.append(
        f"本次运行参数：`--benchmark {args.benchmark}`、`--dense-dir {args.dense_dir}`、"
        f"`--out {args.out}`、`--repeats {args.repeats}`、`--batch-size {args.batch_size}`、"
        f"`--max-length {args.max_length}`、`--threads {args.threads}`、`--device {args.device}`。"
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure offline cost (timing, throughput, token counting) for "
        "MemAudit-Lite and baseline methods.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--benchmark",
        default="data/processed/benchmark_primary.jsonl",
        help="primary benchmark JSONL",
    )
    parser.add_argument(
        "--dense-dir",
        default="results/dense",
        help="directory with run_dense outputs (scores, summary, embedding cache)",
    )
    parser.add_argument("--out", default="results/cost", help="output directory")
    parser.add_argument("--repeats", type=int, default=3, help="timed full passes per method")
    parser.add_argument("--batch-size", type=int, default=dense.DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=dense.DEFAULT_MAX_LENGTH)
    parser.add_argument("--threads", type=int, default=dense.DEFAULT_THREADS)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="first N queries only (smoke tests)"
    )
    parser.add_argument(
        "--recompute-corpus",
        action="store_true",
        help="ignore the embedding cache and re-encode the corpus (timed separately)",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated method subset (debugging); dense cold implies its online rows are computed",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    return parser.parse_args(argv)


def _selected_methods(args: argparse.Namespace) -> list[str]:
    if not args.only:
        return list(METHOD_ORDER)
    requested = [m.strip() for m in args.only.split(",") if m.strip()]
    unknown = [m for m in requested if m not in METHOD_ORDER]
    if unknown:
        raise SystemExit(f"unknown --only methods: {unknown}; valid: {METHOD_ORDER}")
    return [m for m in METHOD_ORDER if m in set(requested)]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")
    benchmark_path = resolve_input_path(args.benchmark)
    if not benchmark_path.is_file():
        raise SystemExit(
            f"benchmark not found: {args.benchmark} (resolved to {benchmark_path})"
        )
    dense_dir = resolve_input_path(args.dense_dir)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = Path.cwd() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    queries = load_benchmark(benchmark_path, limit=args.limit)
    benchmark_sha = dense.sha256_file(benchmark_path)
    n_queries = len(queries)
    n_pairs = sum(len(q["candidates"]) for q in queries)
    selected = _selected_methods(args)
    config = load_config()
    counter = TokenCounter(config.tokenizer.mode, config.tokenizer.encoding)
    if counter.fallback:
        print(
            f"WARNING: tiktoken fell back to char estimate ({counter.fallback_reason})",
            flush=True,
        )
    if args.threads and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    print(
        f"benchmark: {benchmark_path} ({n_queries} queries, {n_pairs} pairs, sha256 {benchmark_sha[:16]}...)",
        flush=True,
    )
    queries_cost, mia_inputs = prepare_queries(queries, counter)
    dense_summary = load_dense_summary(dense_dir, benchmark_sha)
    if dense_summary is not None and dense_summary.get("n_queries") != n_queries:
        print(
            "dense_summary.json covers a different number of queries than this run; "
            "ignoring it",
            flush=True,
        )
        dense_summary = None
    environment = collect_environment(
        benchmark_path=benchmark_path,
        benchmark_sha=benchmark_sha,
        n_queries=n_queries,
        n_pairs=n_pairs,
        config=config,
        threads=args.threads,
        device=args.device,
    )
    environment["dense_dir"] = str(dense_dir)
    environment["dense_summary_used"] = dense_summary is not None
    environment["repeats"] = int(args.repeats)
    environment["limit"] = args.limit
    environment["batch_size"] = int(args.batch_size)
    environment["max_length"] = int(args.max_length)

    all_rows: list[dict[str, Any]] = []
    dense_info: dict[str, Any] = {}
    token_info: dict[str, Any] = {}
    units_by_query: dict[str, int] | None = None

    needs_non_dense = any(m in selected for m in NON_DENSE_METHODS)
    if needs_non_dense:
        print(
            f"timing non-dense methods ({args.repeats} passes x {n_queries} queries, 2 warm-up queries each)...",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="mia_cost_audit_") as tmp:
            rows = time_non_dense(
                queries_cost,
                mia_inputs,
                config=config,
                counter=counter,
                repeats=args.repeats,
                tmp_root=Path(tmp),
            )
        all_rows.extend(rows)
        print(f"  non-dense rows: {len(rows)}", flush=True)

    for model in DENSE_MODELS:
        online_name = f"dense_{model}_online"
        cold_name = f"dense_{model}_cold_amortized"
        if online_name not in selected and cold_name not in selected:
            continue
        print(f"timing dense {model}...", flush=True)
        prepared = prepare_dense_model(
            model,
            queries_cost,
            dense_dir=dense_dir,
            dense_summary=dense_summary,
            batch_size=args.batch_size,
            max_length=args.max_length,
            threads=args.threads,
            device=args.device,
            recompute_corpus=args.recompute_corpus,
        )
        dense_info[model] = {
            "load_seconds": round(float(prepared["load_seconds"]), 3),
            "corpus_encode_seconds": round(float(prepared["corpus_encode_seconds"]), 3),
            "corpus_source": prepared["corpus_source"],
            "cache_path": prepared["cache_path"],
            "device": prepared["device"],
            "dim": prepared["dim"],
            "n_unique_candidates": prepared["n_unique_candidates"],
            "weight_bytes": getattr(prepared["encoder"], "weight_bytes", None),
            "batch_size": int(args.batch_size),
            "max_length": int(args.max_length),
            "threads": int(args.threads),
        }
        online_rows, cold_rows = time_dense_model(
            prepared,
            queries_cost,
            config=config,
            repeats=args.repeats,
            max_length=args.max_length,
            model=model,
        )
        if online_name in selected:
            all_rows.extend(online_rows)
        if cold_name in selected:
            all_rows.extend(cold_rows)
        print(
            f"  dense {model}: online rows {len(online_rows)}, cold rows {len(cold_rows)}, "
            f"corpus {prepared['corpus_encode_seconds']:.1f}s, load {prepared['load_seconds']:.1f}s",
            flush=True,
        )
        # Free the model before loading the next one (CPU RAM is finite).
        del prepared
        gc.collect()
        if torch.cuda.is_available():  # pragma: no cover - no CUDA here
            torch.cuda.empty_cache()

    needs_tokens = any(m in selected for m in ("token_count_tiktoken", "token_count_char"))
    if needs_tokens:
        print("timing token counters...", flush=True)
        token_rows, token_info, units = time_token_counters(
            queries_cost, repeats=args.repeats
        )
        all_rows.extend(
            [r for r in token_rows if r["method"] in set(selected)]
        )
        units_by_query = units
        print(f"  token rows: {len(token_rows)}", flush=True)

    # Keep only the requested methods in the raw CSV as well as the summary.
    selected_set = set(selected)
    all_rows = [r for r in all_rows if r["method"] in selected_set]

    # Order rows by METHOD_ORDER then query order then repeat for stable diffs.
    order_index = {m: i for i, m in enumerate(METHOD_ORDER)}
    all_rows.sort(
        key=lambda r: (
            order_index.get(str(r["method"]), 999),
            str(r["query_id"]),
            int(r.get("repeat", 0)),
        )
    )

    # Units for throughput: token counters count texts, everything else queries.
    token_methods = {"token_count_tiktoken", "token_count_char"}
    summary_rows: list[dict[str, Any]] = []
    for method in selected:
        method_rows = [r for r in all_rows if r["method"] == method]
        if not method_rows:
            continue
        summary_rows.extend(
            summarize_cost_rows(
                method_rows,
                notes=SUMMARY_NOTES,
                units_by_query=units_by_query if method in token_methods else None,
                order=[method],
            )
        )

    _write_csv(out_dir / "cost_runs.csv", all_rows, RUN_COLUMNS)
    _write_csv(out_dir / "cost_summary.csv", summary_rows, SUMMARY_COLUMNS)
    environment["model_load_seconds"] = {
        m: info["load_seconds"] for m, info in dense_info.items()
    }
    environment["dense"] = dense_info
    environment["token_count"] = token_info
    _write_json(out_dir / "environment.json", environment)
    _write_json(out_dir / "token_count_comparison.json", token_info)
    notes_md = render_cost_notes(
        summary_rows=summary_rows,
        environment=environment,
        dense_info=dense_info,
        token_info=token_info,
        args=args,
        benchmark_path=benchmark_path,
        benchmark_sha=benchmark_sha,
        n_queries=n_queries,
        n_pairs=n_pairs,
    )
    (out_dir / "cost_notes.md").write_text(notes_md, encoding="utf-8")

    print(f"wrote {out_dir / 'cost_runs.csv'} ({len(all_rows)} rows)")
    print(f"wrote {out_dir / 'cost_summary.csv'} ({len(summary_rows)} methods)")
    print(f"wrote {out_dir / 'environment.json'}")
    print(f"wrote {out_dir / 'cost_notes.md'}")
    for row in summary_rows:
        print(
            f"  {row['method']}: mean={row['mean_ms']}ms p50={row['p50_ms']}ms "
            f"p95={row['p95_ms']}ms per_query={row['per_query_ms']}ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
