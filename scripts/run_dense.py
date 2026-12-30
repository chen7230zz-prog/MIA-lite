#!/usr/bin/env python
"""Run the local dense-retrieval baselines on the MemAudit-Lite primary benchmark.

Examples
--------
Run both models on the primary benchmark (from the project root)::

    $env:PYTHONPATH='E:\\毕业论文\\程序\\src'
    .venv\\Scripts\\python.exe scripts\\run_dense.py --model all

Smoke test on the first two queries into a throw-away directory::

    .venv\\Scripts\\python.exe scripts\\run_dense.py --model contriever --limit 2 \\
        --benchmark data/processed/benchmark_primary.jsonl --out results/dense_smoke

Outputs (under ``--out``, default ``results/dense``):

* ``scores_contriever.json`` / ``scores_bge_m3.json`` -- coverage-complete
  query -> candidate cosine scores (see ``docs/02_系统设计与契约.md``).
* ``dense_summary.json`` -- provenance, model revisions, devices, timings,
  throughput and SHA-256 of each scores file.
* ``cache/<model>_embeddings.npz`` -- unique query/candidate embeddings used by
  ``scripts/run_cost.py`` so the corpus is not encoded a second time.  Pass
  ``--no-cache`` to skip it.

The run is resumable: a model is skipped when its scores file already covers
the benchmark exactly, unless ``--force`` is given.  Model load time is measured
and reported separately from encoding; nothing is downloaded at run time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mia_lite import dense

SCORES_TEMPLATE = "scores_{model}.json"
CACHE_DIR = "cache"
CACHE_TEMPLATE = "{model}_embeddings.npz"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Encode MemAudit-Lite primary-benchmark queries/candidates with "
        "local Contriever and BGE-M3 snapshots and write cosine score files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        choices=[*dense.MODEL_ORDER, "all"],
        default="all",
        help="model to run (contriever, bge_m3, or all)",
    )
    parser.add_argument(
        "--benchmark",
        default="data/processed/benchmark_primary.jsonl",
        help="primary benchmark JSONL (one query per line)",
    )
    parser.add_argument("--out", default="results/dense", help="output directory")
    parser.add_argument("--batch-size", type=int, default=dense.DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=dense.DEFAULT_MAX_LENGTH)
    parser.add_argument("--threads", type=int, default=dense.DEFAULT_THREADS)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="torch device; 'auto' uses CUDA only when torch.cuda.is_available()",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only the first N queries (smoke tests; use a throw-away --out)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="recompute even when a complete scores file already exists",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="do not write the embedding cache used by scripts/run_cost.py",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress progress lines (final summary is still printed)",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def resolve_input_path(raw: str) -> Path:
    """Resolve a CLI path: as given (relative to cwd), else relative to root."""
    path = Path(raw)
    if path.is_absolute() or path.exists():
        return path
    candidate = ROOT / raw
    return candidate if candidate.exists() else path


def load_benchmark(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read a benchmark JSONL file and validate the fields dense scoring needs."""
    bench_path = Path(path)
    if not bench_path.is_file():
        raise SystemExit(f"benchmark not found: {bench_path}")
    queries: list[dict[str, Any]] = []
    with open(bench_path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSON at {bench_path}:{lineno}: {exc}") from exc
            if not isinstance(record, dict):
                raise SystemExit(f"line {lineno} of {bench_path} is not a JSON object")
            queries.append(record)
    if limit is not None:
        if limit <= 0:
            raise SystemExit("--limit must be a positive integer")
        queries = queries[:limit]
    dense.validate_benchmark_queries(queries)
    return queries


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomic UTF-8 JSON write (indented, stable key order)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _write_embedding_cache(
    out_dir: Path,
    model: str,
    encoder: Any,
    result: dict[str, Any],
) -> Path:
    """Persist unique texts + L2-normalised embeddings for the cost benchmark."""
    cache_dir = out_dir / CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / CACHE_TEMPLATE.format(model=model)

    def _str_array(items: Sequence[str]) -> np.ndarray:
        if not items:
            return np.empty(0, dtype="<U1")
        return np.asarray(list(items), dtype=str)

    tmp = cache_path.with_name(cache_path.name + ".tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez(
            fh,
            model=np.asarray(model),
            dim=np.asarray(int(getattr(encoder, "dim", 0))),
            query_texts=_str_array(result["unique_query_texts_list"]),
            query_embeddings=np.asarray(result["query_embeddings"], dtype=np.float32),
            candidate_texts=_str_array(result["unique_candidate_texts_list"]),
            candidate_embeddings=np.asarray(
                result["candidate_embeddings"], dtype=np.float32
            ),
        )
    tmp.replace(cache_path)
    return cache_path


# ---------------------------------------------------------------------------
# Per-model run
# ---------------------------------------------------------------------------
def _resume_entry(
    model: str,
    scores_path: Path,
    payload: dict[str, Any],
    queries: Sequence[dict[str, Any]],
    benchmark_sha: str,
    existing_entry: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the summary entry for a skipped (already complete) model."""
    spec = dense.model_spec(model)
    n_queries = len(queries)
    n_pairs = sum(len(q["candidates"]) for q in queries)
    sha = dense.sha256_file(scores_path)
    if (
        existing_entry
        and int(existing_entry.get("n_queries", -1)) == n_queries
        and existing_entry.get("sha256") == sha
        and existing_entry.get("benchmark_sha256") == benchmark_sha
    ):
        entry = dict(existing_entry)
        entry["resumed"] = True
        entry["resumed_at"] = dense.utc_now_iso()
        return entry
    return {
        "model": model,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "dim": int(spec["dim"]),
        "pooling": spec["pooling"],
        "dtype": payload.get("dtype", "float32"),
        "device": payload.get("device"),
        "max_length": payload.get("max_length"),
        "batch_size": payload.get("batch_size"),
        "threads": payload.get("threads"),
        "torch_version": torch.__version__,
        "transformers_version": None,
        "n_queries": n_queries,
        "n_pairs": n_pairs,
        "total_texts": None,
        "unique_texts": None,
        "load_seconds": None,
        "corpus_encode_seconds": None,
        "query_encode_seconds": None,
        "total_seconds": None,
        "texts_per_second": None,
        "peak_memory_mb": None,
        "cuda_available": bool(torch.cuda.is_available()),
        "peak_memory_note": "resumed from an existing complete scores file; original timings unavailable",
        "scores_file": scores_path.name,
        "sha256": sha,
        "benchmark_sha256": benchmark_sha,
        "resumed": True,
        "resumed_at": dense.utc_now_iso(),
    }


def run_model(
    model: str,
    queries: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    benchmark_path: Path,
    benchmark_sha: str,
    args: argparse.Namespace,
    existing_entry: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one model, honouring resume semantics; return (entry, payload)."""
    spec = dense.model_spec(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / SCORES_TEMPLATE.format(model=model)
    n_queries = len(queries)
    verbose = not args.quiet

    existing_payload: dict[str, Any] | None = None
    if scores_path.is_file() and not args.force:
        try:
            existing_payload = dense.load_scores_file(scores_path)
        except Exception as exc:  # corrupt/unreadable -> recompute
            print(f"[{model}] existing scores file unreadable ({exc}); recomputing", flush=True)
            existing_payload = None
        if existing_payload is not None:
            prev_n = int(existing_payload.get("n_queries", -1))
            if args.limit is not None and prev_n > n_queries:
                raise SystemExit(
                    f"refusing to overwrite {scores_path} ({prev_n} queries) with a "
                    f"--limit {n_queries} smoke run; choose a different --out or pass --force"
                )
            try:
                coverage = dense.validate_scores_payload(existing_payload, queries)
            except dense.CoverageError as exc:
                print(
                    f"[{model}] existing scores file incomplete ({exc}); recomputing",
                    flush=True,
                )
            else:
                if verbose:
                    print(
                        f"[{model}] complete scores already exist ({coverage['n_pairs']} pairs); "
                        "skipping (use --force to recompute)",
                        flush=True,
                    )
                entry = _resume_entry(
                    model,
                    scores_path,
                    existing_payload,
                    queries,
                    benchmark_sha,
                    existing_entry,
                )
                return entry, existing_payload

    t_start = time.perf_counter()
    if verbose:
        print(
            f"[{model}] loading {spec['repo']} @ {spec['revision'][:12]} "
            f"({spec['local_dir']}, dtype=float32, device={args.device})",
            flush=True,
        )
    encoder = dense.load_encoder(
        model,
        base_dir=ROOT,
        device=args.device,
        threads=args.threads,
    )
    load_seconds = float(getattr(encoder, "load_seconds", 0.0))
    device = str(getattr(encoder, "device", "cpu"))
    if verbose:
        print(
            f"[{model}] loaded in {load_seconds:.2f}s on {device}; encoding unique texts "
            f"(batch_size={args.batch_size}, max_length={args.max_length})",
            flush=True,
        )

    result = dense.score_benchmark(
        encoder,
        queries,
        batch_size=args.batch_size,
        max_length=args.max_length,
        verbose=verbose,
    )
    timestamp = dense.utc_now_iso()
    payload = dense.build_scores_payload(
        model,
        queries,
        result["scores"],
        dtype="float32",
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
        threads=args.threads,
        timestamp=timestamp,
    )
    coverage = dense.validate_scores_payload(payload, queries)
    _write_json(scores_path, payload)
    scores_sha = dense.sha256_file(scores_path)

    cache_rel: str | None = None
    cache_seconds: float | None = None
    if not args.no_cache:
        t_cache = time.perf_counter()
        cache_path = _write_embedding_cache(out_dir, model, encoder, result)
        cache_seconds = time.perf_counter() - t_cache
        cache_rel = str(cache_path.relative_to(out_dir)).replace("\\", "/")

    total_seconds = time.perf_counter() - t_start
    encode_seconds = result["corpus_encode_seconds"] + result["query_encode_seconds"]
    texts_per_second = result["unique_texts"] / encode_seconds if encode_seconds > 0 else 0.0
    cuda_available = bool(torch.cuda.is_available())
    peak_memory_mb: float | None = None
    if device == "cuda":
        peak_memory_mb = round(torch.cuda.max_memory_allocated() / (1024.0**2), 2)
        peak_memory_note = "torch.cuda.max_memory_allocated() after encoding"
    else:
        peak_memory_note = (
            "CPU-only run: torch.cuda.is_available() is False, so no CUDA device "
            "memory was allocated and VRAM is not reported (peak_memory_mb=null)"
        )

    entry = {
        "model": model,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "dim": int(spec["dim"]),
        "pooling": spec["pooling"],
        "dtype": "float32",
        "device": device,
        "max_length": int(args.max_length),
        "batch_size": int(args.batch_size),
        "threads": int(getattr(encoder, "threads", args.threads)),
        "torch_version": getattr(encoder, "torch_version", torch.__version__),
        "transformers_version": getattr(encoder, "transformers_version", None),
        "load_seconds": round(load_seconds, 3),
        "unique_texts": result["unique_texts"],
        "total_texts": result["total_texts"],
        "unique_query_texts": result["unique_query_texts"],
        "unique_candidate_texts": result["unique_candidate_texts"],
        "n_queries": result["n_queries"],
        "n_pairs": result["n_pairs"],
        "corpus_encode_seconds": round(result["corpus_encode_seconds"], 3),
        "query_encode_seconds": round(result["query_encode_seconds"], 3),
        "scoring_seconds": round(result["scoring_seconds"], 3),
        "cache_write_seconds": None if cache_seconds is None else round(cache_seconds, 3),
        "total_seconds": round(total_seconds, 3),
        "texts_per_second": round(texts_per_second, 3),
        "peak_memory_mb": peak_memory_mb,
        "cuda_available": cuda_available,
        "peak_memory_note": peak_memory_note,
        "weight_file": getattr(encoder, "weight_file", spec["weight_file"]),
        "weight_bytes": getattr(encoder, "weight_bytes", None),
        "scores_file": scores_path.name,
        "scores_sha256": scores_sha,
        "sha256": scores_sha,
        "embedding_cache": cache_rel,
        "coverage": coverage,
        "benchmark_sha256": benchmark_sha,
        "benchmark": str(benchmark_path),
        "timestamp": timestamp,
        "resumed": False,
    }
    if verbose:
        print(
            f"[{model}] done: {coverage['n_queries']} queries, {coverage['n_pairs']} pairs, "
            f"corpus {entry['corpus_encode_seconds']}s, queries {entry['query_encode_seconds']}s, "
            f"total {entry['total_seconds']}s, {entry['texts_per_second']} texts/s, "
            f"sha256={scores_sha[:16]}...",
            flush=True,
        )
    return entry, payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    benchmark_path = resolve_input_path(args.benchmark)
    if not benchmark_path.is_file():
        raise SystemExit(
            f"benchmark not found: {args.benchmark} (resolved to {benchmark_path}). "
            "Wait for the data pipeline to write data/processed/benchmark_primary.jsonl."
        )
    queries = load_benchmark(benchmark_path, limit=args.limit)
    benchmark_sha = dense.sha256_file(benchmark_path)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = Path.cwd() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "dense_summary.json"
    existing_summary: dict[str, Any] | None = None
    if summary_path.is_file() and not args.force:
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("benchmark_sha256") == benchmark_sha:
                existing_summary = loaded
            else:
                print(
                    "existing dense_summary.json is for a different benchmark (sha256); "
                    "starting a fresh summary",
                    flush=True,
                )
        except Exception as exc:
            print(f"could not read existing summary ({exc}); starting fresh", flush=True)

    existing_models = dict((existing_summary or {}).get("models") or {})
    models = list(dense.MODEL_ORDER) if args.model == "all" else [args.model]
    entries: dict[str, dict[str, Any]] = {}

    def compose_summary() -> dict[str, Any]:
        # Preserve previously completed models on the same benchmark when only
        # one model was requested (e.g. contriever first, bge_m3 later).
        merged = dict(entries)
        if args.model != "all":
            for other, other_entry in existing_models.items():
                if other not in merged:
                    merged[other] = other_entry
        ordered = {m: merged[m] for m in dense.MODEL_ORDER if m in merged}
        return {
            "benchmark": str(benchmark_path),
            "benchmark_sha256": benchmark_sha,
            "n_queries": len(queries),
            "n_pairs": sum(len(q["candidates"]) for q in queries),
            "limit": args.limit,
            "is_limit_run": args.limit is not None,
            "threads": int(args.threads),
            "requested_device": args.device,
            "cuda_available": bool(torch.cuda.is_available()),
            "peak_memory_note": (
                "CPU-only environment: peak_memory_mb is null for every model because "
                "no CUDA device was used; system RAM was not instrumented as a peak metric"
            ),
            "batch_size": int(args.batch_size),
            "max_length": int(args.max_length),
            "timestamp": dense.utc_now_iso(),
            "torch_version": torch.__version__,
            "models": ordered,
        }

    for model in models:
        entry, _payload = run_model(
            model,
            queries,
            out_dir,
            benchmark_path=benchmark_path,
            benchmark_sha=benchmark_sha,
            args=args,
            existing_entry=existing_models.get(model),
        )
        entries[model] = entry
        # Write after every model so a later failure (e.g. slow BGE-M3) does not
        # lose the timing/provenance of an already completed model.
        _write_json(summary_path, compose_summary())

    summary = compose_summary()
    _write_json(summary_path, summary)
    print(f"wrote {summary_path}", flush=True)
    for model, entry in summary["models"].items():
        print(
            f"  {model}: n_queries={entry.get('n_queries')} n_pairs={entry.get('n_pairs')} "
            f"scores={entry.get('scores_file')} sha256={entry.get('sha256')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
