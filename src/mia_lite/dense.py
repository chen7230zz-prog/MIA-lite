"""Local dense encoders (Contriever, BGE-M3) and cosine scoring for MemAudit-Lite.

The module is deliberately self-contained so that the dense baselines can be
reproduced without any network access once the model snapshots are on disk:

* ``contriever`` -- ``facebook/contriever`` (BERT-base, 110M params, 768-d),
  **mean pooling** over the attention mask, L2 normalisation.
* ``bge_m3`` -- ``BAAI/bge-m3`` (XLM-RoBERTa-large, 568M params, 1024-d),
  **CLS pooling** (``1_Pooling/config.json``: ``pooling_mode_cls_token=true``),
  L2 normalisation.

Both encoders run in ``float32`` with ``torch.inference_mode()``.  Encoding
rule used by the benchmark (see ``docs/02_系统设计与契约.md`` and
``results/dense/README.md``): query text is ``query["question"]`` and candidate
text is ``candidate["text"]``; the score of a pair is the cosine similarity of
the two L2-normalised embeddings.  No instruction prefix is prepended to BGE-M3
queries and no date metadata is encoded into either side; this is documented as
a caveat in the dense README and the cost report.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = [
    "MODEL_ORDER",
    "MODEL_SPECS",
    "CoverageError",
    "DenseEncoder",
    "ModelFileError",
    "build_scores_payload",
    "check_model_files",
    "cls_pool",
    "cosine_similarity",
    "cosine_similarity_matrix",
    "dedupe_texts",
    "encode_texts",
    "l2_normalize",
    "load_encoder",
    "mean_pool",
    "model_spec",
    "pool_embeddings",
    "resolve_model_dir",
    "score_benchmark",
    "sha256_file",
    "utc_now_iso",
    "validate_scores_payload",
]

#: Pinned model snapshots.  Revisions are the Hugging Face commit hashes that
#: were downloaded locally; the pipeline never queries the Hub at run time.
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "contriever": {
        "model": "contriever",
        "repo": "facebook/contriever",
        "revision": "2bd46a25019aeea091fd42d1f0fd4801675cf699",
        "dim": 768,
        "pooling": "mean",
        "local_dir": "models/facebook__contriever",
        "weight_file": "pytorch_model.bin",
        "expected_weight_bytes": None,
        "architecture": "BertModel (Contriever)",
        "params": 109_482_240,
    },
    "bge_m3": {
        "model": "bge_m3",
        "repo": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "dim": 1024,
        "pooling": "cls",
        "local_dir": "models/BAAI__bge-m3",
        "weight_file": "pytorch_model.bin",
        "expected_weight_bytes": 2_271_145_830,
        "architecture": "XLMRobertaModel",
        "params": 567_754_752,
    },
}

MODEL_ORDER = ["contriever", "bge_m3"]

DEFAULT_THREADS = 12
DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_LENGTH = 512

_QUERY_FIELDS = ("query_id", "question")


class ModelFileError(RuntimeError):
    """Raised when a local model snapshot is missing or incomplete."""


class CoverageError(ValueError):
    """Raised when a dense score payload does not cover the benchmark exactly."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string with second precision."""
    from datetime import datetime

    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file (streamed)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def project_root() -> Path:
    """Workspace root (``src/mia_lite/dense.py`` -> project root)."""
    return Path(__file__).resolve().parents[2]


def model_spec(model: str) -> dict[str, Any]:
    """Return a copy of the pinned spec for ``model``."""
    if model not in MODEL_SPECS:
        raise ValueError(
            f"unknown dense model {model!r}; expected one of {sorted(MODEL_SPECS)}"
        )
    return dict(MODEL_SPECS[model])


def resolve_model_dir(
    model: str,
    *,
    model_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> Path:
    """Resolve the local snapshot directory for ``model``."""
    spec = model_spec(model)
    if model_dir is not None:
        return Path(model_dir)
    base = Path(base_dir) if base_dir is not None else project_root()
    return base / spec["local_dir"]


def check_model_files(
    model: str,
    *,
    model_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify that the local snapshot is complete before loading it.

    BGE-M3's weight file must be exactly ``2271145830`` bytes (the size of the
    published ``pytorch_model.bin``); a truncated download would otherwise fail
    deep inside ``from_pretrained`` with an opaque unpickling error.  The check
    is pure filesystem inspection and never downloads anything.
    """
    spec = model_spec(model)
    directory = resolve_model_dir(model, model_dir=model_dir, base_dir=base_dir)
    info: dict[str, Any] = {
        "model": model,
        "directory": str(directory),
        "weight_file": spec["weight_file"],
    }
    if not directory.is_dir():
        raise ModelFileError(f"model directory not found: {directory}")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (directory / name).is_file():
            raise ModelFileError(f"missing model file: {directory / name}")
    weight = directory / spec["weight_file"]
    if not weight.is_file():
        raise ModelFileError(f"missing weight file: {weight}")
    size = weight.stat().st_size
    expected = spec.get("expected_weight_bytes")
    if expected is not None and size != int(expected):
        raise ModelFileError(
            f"weight file {weight} has {size} bytes, expected {expected} bytes; "
            "the download may be incomplete"
        )
    info["weight_bytes"] = size
    info["weight_bytes_expected"] = expected
    return info


# ---------------------------------------------------------------------------
# Pooling and normalisation (pure tensor functions, unit-tested)
# ---------------------------------------------------------------------------
def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token states over the attention mask.

    ``last_hidden_state`` is ``[batch, seq, hidden]`` and ``attention_mask`` is
    ``[batch, seq]`` with 1 for real tokens and 0 for padding.  Padded positions
    contribute nothing, so a batch and a single sequence of the same text give
    the same pooled vector.
    """
    if last_hidden_state.dim() != 3:
        raise ValueError(
            f"last_hidden_state must be 3-D [batch, seq, hidden], got {tuple(last_hidden_state.shape)}"
        )
    if attention_mask.shape != last_hidden_state.shape[:2]:
        raise ValueError(
            "attention_mask shape "
            f"{tuple(attention_mask.shape)} does not match {tuple(last_hidden_state.shape[:2])}"
        )
    mask = attention_mask.to(dtype=last_hidden_state.dtype).unsqueeze(-1)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def cls_pool(last_hidden_state: torch.Tensor) -> torch.Tensor:
    """CLS pooling: the first token state (BGE-M3's ``1_Pooling`` setting)."""
    if last_hidden_state.dim() != 3:
        raise ValueError(
            f"last_hidden_state must be 3-D [batch, seq, hidden], got {tuple(last_hidden_state.shape)}"
        )
    return last_hidden_state[:, 0, :]


def l2_normalize(vectors: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """L2-normalise rows; zero vectors stay zero (norm clamped at ``eps``)."""
    if vectors.dim() != 2:
        raise ValueError(f"vectors must be 2-D [batch, hidden], got {tuple(vectors.shape)}")
    norms = vectors.norm(p=2, dim=-1, keepdim=True).clamp(min=eps)
    return vectors / norms


def pool_embeddings(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor | None,
    pooling: str = "mean",
) -> torch.Tensor:
    """Dispatch to the configured pooling strategy."""
    if pooling == "mean":
        if attention_mask is None:
            raise ValueError("mean pooling requires an attention mask")
        return mean_pool(last_hidden_state, attention_mask)
    if pooling == "cls":
        return cls_pool(last_hidden_state)
    raise ValueError(f"unknown pooling mode: {pooling!r}")


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors (assumed L2-normalised)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"vector shapes differ: {a.shape} vs {b.shape}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def cosine_similarity_matrix(query_emb: np.ndarray, candidate_emb: np.ndarray) -> np.ndarray:
    """Pairwise cosine matrix ``[n_queries, n_candidates]`` for normalised rows."""
    q = np.asarray(query_emb, dtype=np.float32)
    c = np.asarray(candidate_emb, dtype=np.float32)
    if q.ndim != 2 or c.ndim != 2:
        raise ValueError("query and candidate embeddings must be 2-D")
    if q.shape[1] != c.shape[1]:
        raise ValueError(f"embedding dims differ: {q.shape[1]} vs {c.shape[1]}")
    sims = q @ c.T
    return np.clip(sims, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------
@dataclass
class DenseEncoder:
    """Loaded local encoder (tokenizer + transformer body) for one model."""

    model: str
    spec: dict[str, Any]
    tokenizer: Any
    network: Any
    device: str
    load_seconds: float
    torch_version: str = field(default_factory=lambda: torch.__version__)
    transformers_version: str = ""
    threads: int = DEFAULT_THREADS
    weight_file: str = "pytorch_model.bin"
    weight_bytes: int | None = None

    @property
    def dim(self) -> int:
        return int(self.spec["dim"])

    @property
    def pooling(self) -> str:
        return str(self.spec["pooling"])

    @property
    def cuda_available(self) -> bool:
        return torch.cuda.is_available()

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
        verbose: bool = False,
        log_every: int = 10,
        label: str = "texts",
    ) -> np.ndarray:
        """Encode ``texts`` into L2-normalised float32 embeddings ``[n, dim]``.

        Texts are batched in the given order; no deduplication happens here.  The
        attention mask is always passed so mean pooling ignores padding.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        texts = [str(t) for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        was_training = self.network.training
        self.network.eval()
        out_chunks: list[np.ndarray] = []
        n_total = len(texts)
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                for start in range(0, n_total, batch_size):
                    batch = texts[start : start + batch_size]
                    enc = self.tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    )
                    if self.device != "cpu":
                        enc = {k: v.to(self.device) for k, v in enc.items()}
                    outputs = self.network(**enc)
                    hidden = outputs.last_hidden_state
                    mask = enc.get("attention_mask")
                    pooled = pool_embeddings(hidden, mask, self.pooling)
                    pooled = l2_normalize(pooled)
                    arr = pooled.detach().to(torch.float32).cpu().numpy()
                    out_chunks.append(np.asarray(arr, dtype=np.float32))
                    if verbose and ((start // batch_size) + 1) % max(1, log_every) == 0:
                        done = min(start + batch_size, n_total)
                        rate = done / max(time.perf_counter() - t0, 1e-9)
                        print(
                            f"  [{self.model}] {label}: {done}/{n_total} "
                            f"({rate:.1f} texts/s)",
                            flush=True,
                        )
        finally:
            if was_training:
                self.network.train()
        if not out_chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = np.concatenate(out_chunks, axis=0)
        if emb.shape != (n_total, self.dim):
            raise RuntimeError(
                f"unexpected embedding shape {emb.shape}; expected {(n_total, self.dim)}"
            )
        return emb


def _import_transformers():
    try:
        import transformers
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:  # pragma: no cover - dependency error path
        raise RuntimeError(
            "dense models require torch and transformers; install the 'dense' extras"
        ) from exc
    return transformers, AutoModel, AutoTokenizer


def load_encoder(
    model: str,
    *,
    model_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    device: str | None = None,
    threads: int = DEFAULT_THREADS,
    verify_files: bool = True,
) -> DenseEncoder:
    """Load the pinned local snapshot for ``model`` without touching the network.

    ``device`` may be ``None``/``"auto"`` (CUDA when available, else CPU),
    ``"cpu"`` or ``"cuda"``.  ``dtype`` is always float32: no CUDA build is
    installed in the reference environment, and half precision on CPU is not
    supported for these models.
    """
    spec = model_spec(model)
    file_info: dict[str, Any] | None = None
    if verify_files:
        file_info = check_model_files(model, model_dir=model_dir, base_dir=base_dir)
    directory = resolve_model_dir(model, model_dir=model_dir, base_dir=base_dir)

    if threads and threads > 0:
        torch.set_num_threads(int(threads))

    requested = (device or "auto").lower()
    if requested == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    elif requested in {"cpu", "cuda"}:
        resolved_device = requested
    else:
        raise ValueError(f"unsupported device {device!r}; use 'auto', 'cpu' or 'cuda'")
    if resolved_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    transformers, AutoModel, AutoTokenizer = _import_transformers()
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    try:
        network = AutoModel.from_pretrained(
            str(directory), local_files_only=True, dtype=torch.float32
        )
    except TypeError:  # pragma: no cover - older transformers (<4.56) naming
        network = AutoModel.from_pretrained(
            str(directory), local_files_only=True, torch_dtype=torch.float32
        )
    network.to(resolved_device)
    network.eval()
    load_seconds = time.perf_counter() - t0
    return DenseEncoder(
        model=model,
        spec=spec,
        tokenizer=tokenizer,
        network=network,
        device=resolved_device,
        load_seconds=load_seconds,
        torch_version=torch.__version__,
        transformers_version=getattr(transformers, "__version__", ""),
        threads=int(threads) if threads else torch.get_num_threads(),
        weight_file=spec["weight_file"],
        weight_bytes=(file_info or {}).get("weight_bytes"),
    )


def encode_texts(
    encoder: DenseEncoder,
    texts: Sequence[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    verbose: bool = False,
    label: str = "texts",
) -> np.ndarray:
    """Convenience wrapper around :meth:`DenseEncoder.encode`."""
    return encoder.encode(
        texts,
        batch_size=batch_size,
        max_length=max_length,
        verbose=verbose,
        label=label,
    )


# ---------------------------------------------------------------------------
# Benchmark extraction, scoring and payload construction
# ---------------------------------------------------------------------------
def dedupe_texts(texts: Iterable[str]) -> tuple[list[str], list[int]]:
    """Deduplicate texts preserving first-occurrence order.

    Returns ``(unique_texts, inverse)`` where ``inverse[i]`` is the index into
    ``unique_texts`` for the ``i``-th input text.  ``None`` is mapped to ``""``
    so that malformed optional text never crashes the encoder; required fields
    are validated by :func:`validate_benchmark_queries`.
    """
    index: dict[str, int] = {}
    unique: list[str] = []
    inverse: list[int] = []
    for raw in texts:
        text = "" if raw is None else str(raw)
        pos = index.get(text)
        if pos is None:
            pos = len(unique)
            index[text] = pos
            unique.append(text)
        inverse.append(pos)
    return unique, inverse


def validate_benchmark_queries(queries: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Check the minimum schema needed by the dense baselines.

    The primary benchmark contract is richer (time, labels, ...); dense scoring
    only needs ``query_id``, ``question`` and per-candidate ``memory_id``/``text``.
    """
    if not queries:
        raise ValueError("benchmark contains no queries")
    seen_q: set[str] = set()
    n_pairs = 0
    for i, q in enumerate(queries):
        if not isinstance(q, dict):
            raise ValueError(f"query #{i} is not a JSON object")
        for field_name in _QUERY_FIELDS:
            if not isinstance(q.get(field_name), str) or not q[field_name].strip():
                raise ValueError(f"query #{i} is missing a non-empty {field_name!r}")
        qid = q["query_id"]
        if qid in seen_q:
            raise ValueError(f"duplicate query_id in benchmark: {qid!r}")
        seen_q.add(qid)
        cands = q.get("candidates")
        if not isinstance(cands, list) or not cands:
            raise ValueError(f"query {qid!r} has no candidates")
        seen_m: set[str] = set()
        for j, c in enumerate(cands):
            if not isinstance(c, dict):
                raise ValueError(f"query {qid!r} candidate #{j} is not an object")
            mid = c.get("memory_id")
            if not isinstance(mid, str) or not mid:
                raise ValueError(f"query {qid!r} candidate #{j} missing memory_id")
            if not isinstance(c.get("text"), str) or not c["text"].strip():
                raise ValueError(f"query {qid!r} candidate {mid!r} missing text")
            if mid in seen_m:
                raise ValueError(f"query {qid!r} has duplicate memory_id {mid!r}")
            seen_m.add(mid)
        n_pairs += len(cands)
    return {"n_queries": len(queries), "n_pairs": n_pairs}


def score_benchmark(
    encoder: DenseEncoder,
    queries: Sequence[dict[str, Any]],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    verbose: bool = False,
) -> dict[str, Any]:
    """Encode unique texts once and return query -> candidate cosine scores.

    Returns a dict with ``scores`` (``{query_id: {memory_id: score}}``) plus
    timing and deduplication statistics; no file I/O is performed.
    """
    stats = validate_benchmark_queries(queries)
    n_queries, n_pairs = stats["n_queries"], stats["n_pairs"]

    query_texts = [str(q["question"]) for q in queries]
    cand_texts: list[str] = []
    cand_offsets: list[tuple[int, int]] = []
    for q in queries:
        start = len(cand_texts)
        cand_texts.extend(str(c["text"]) for c in q["candidates"])
        cand_offsets.append((start, len(cand_texts)))

    unique_query_texts, query_inverse = dedupe_texts(query_texts)
    unique_cand_texts, cand_inverse = dedupe_texts(cand_texts)

    t0 = time.perf_counter()
    cand_emb = encoder.encode(
        unique_cand_texts,
        batch_size=batch_size,
        max_length=max_length,
        verbose=verbose,
        label="candidates",
    )
    corpus_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    query_emb = encoder.encode(
        unique_query_texts,
        batch_size=batch_size,
        max_length=max_length,
        verbose=verbose,
        label="queries",
    )
    query_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores: dict[str, dict[str, float]] = {}
    for q_index, (q, (start, end)) in enumerate(zip(queries, cand_offsets)):
        qid = str(q["query_id"])
        q_vec = query_emb[query_inverse[q_index]]
        rows = cand_inverse[start:end]
        sims = np.clip(cand_emb[rows] @ q_vec, -1.0, 1.0)
        scores[qid] = {
            str(c["memory_id"]): round(float(s), 8)
            for c, s in zip(q["candidates"], sims)
        }
    scoring_seconds = time.perf_counter() - t0

    return {
        "scores": scores,
        "n_queries": n_queries,
        "n_pairs": n_pairs,
        "unique_query_texts": len(unique_query_texts),
        "unique_candidate_texts": len(unique_cand_texts),
        "unique_texts": len(unique_query_texts) + len(unique_cand_texts),
        "total_texts": len(query_texts) + len(cand_texts),
        "corpus_encode_seconds": round(corpus_seconds, 6),
        "query_encode_seconds": round(query_seconds, 6),
        "scoring_seconds": round(scoring_seconds, 6),
        "query_embeddings": query_emb,
        "candidate_embeddings": cand_emb,
        "unique_query_texts_list": unique_query_texts,
        "unique_candidate_texts_list": unique_cand_texts,
        "query_inverse": query_inverse,
        "candidate_inverse": cand_inverse,
        "candidate_offsets": cand_offsets,
        "query_texts": query_texts,
        "candidate_texts": cand_texts,
    }


def build_scores_payload(
    model: str,
    queries: Sequence[dict[str, Any]],
    scores: dict[str, dict[str, float]],
    *,
    dtype: str = "float32",
    device: str = "cpu",
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    threads: int = DEFAULT_THREADS,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Assemble the contract score payload for one model.

    Output keys match ``results/dense/scores_<model>.json`` in
    ``docs/02_系统设计与契约.md``; ``scores`` is ordered by the benchmark's
    query order and candidate order so the file is diff-friendly.
    """
    spec = model_spec(model)
    n_pairs = sum(len(q["candidates"]) for q in queries)
    ordered_scores: dict[str, dict[str, float]] = {}
    for q in queries:
        qid = str(q["query_id"])
        q_scores = scores.get(qid)
        if q_scores is None:
            raise CoverageError(f"missing scores for query {qid!r}")
        ordered_scores[qid] = {
            str(c["memory_id"]): float(q_scores[str(c["memory_id"])])
            for c in q["candidates"]
        }
    return {
        "model": spec["model"],
        "repo": spec["repo"],
        "revision": spec["revision"],
        "dim": int(spec["dim"]),
        "pooling": spec["pooling"],
        "dtype": dtype,
        "device": device,
        "max_length": int(max_length),
        "batch_size": int(batch_size),
        "threads": int(threads),
        "n_queries": len(queries),
        "n_pairs": n_pairs,
        "timestamp": timestamp or utc_now_iso(),
        "scores": ordered_scores,
    }


def validate_scores_payload(
    payload: dict[str, Any],
    queries: Sequence[dict[str, Any]],
    *,
    require_complete: bool = True,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Validate that a score payload covers every query and candidate exactly.

    Checks, in order: top-level counters, query key set (missing/extra),
    per-query candidate key set (missing/extra), score finiteness and range
    ``[-1, 1]``.  Raises :class:`CoverageError` listing the first problems when
    any check fails; otherwise returns a compact coverage summary.
    """
    errors: list[str] = []
    if not isinstance(payload, dict):
        raise CoverageError("score payload must be a JSON object")
    scores = payload.get("scores")
    if not isinstance(scores, dict):
        raise CoverageError("score payload has no 'scores' object")

    expected_qids = [str(q["query_id"]) for q in queries]
    expected_pairs = sum(len(q["candidates"]) for q in queries)
    if require_complete:
        got_q = len(scores)
        if got_q != len(expected_qids):
            errors.append(f"n_queries mismatch: payload has {got_q}, benchmark has {len(expected_qids)}")
        if payload.get("n_queries") is not None and int(payload["n_queries"]) != len(expected_qids):
            errors.append(
                f"payload n_queries={payload.get('n_queries')} != benchmark {len(expected_qids)}"
            )
        if payload.get("n_pairs") is not None and int(payload["n_pairs"]) != expected_pairs:
            errors.append(
                f"payload n_pairs={payload.get('n_pairs')} != benchmark {expected_pairs}"
            )

    missing_q = [qid for qid in expected_qids if qid not in scores]
    extra_q = [qid for qid in scores if qid not in set(expected_qids)]
    if missing_q:
        errors.append(f"missing queries ({len(missing_q)}): {missing_q[:5]}")
    if extra_q:
        errors.append(f"unexpected queries ({len(extra_q)}): {extra_q[:5]}")

    seen_pairs = 0
    min_score = float("inf")
    max_score = float("-inf")
    for q in queries:
        qid = str(q["query_id"])
        if qid not in scores:
            continue
        got = scores[qid]
        if not isinstance(got, dict):
            errors.append(f"query {qid!r} scores is not an object")
            continue
        exp_ids = [str(c["memory_id"]) for c in q["candidates"]]
        if len(set(exp_ids)) != len(exp_ids):
            errors.append(f"query {qid!r} has duplicate memory_id in benchmark")
        missing = [mid for mid in exp_ids if mid not in got]
        extra = [mid for mid in got if mid not in set(exp_ids)]
        if missing:
            errors.append(f"query {qid!r} missing candidates ({len(missing)}): {missing[:3]}")
        if extra:
            errors.append(f"query {qid!r} unexpected candidates ({len(extra)}): {extra[:3]}")
        for mid in exp_ids:
            if mid not in got:
                continue
            value = got[mid]
            try:
                v = float(value)
            except (TypeError, ValueError):
                errors.append(f"query {qid!r} candidate {mid!r} score is not numeric: {value!r}")
                continue
            if not np.isfinite(v):
                errors.append(f"query {qid!r} candidate {mid!r} score is not finite: {v!r}")
                continue
            if v < -1.0 - tol or v > 1.0 + tol:
                errors.append(f"query {qid!r} candidate {mid!r} score {v} outside [-1, 1]")
            min_score = min(min_score, v)
            max_score = max(max_score, v)
            seen_pairs += 1

    if require_complete and seen_pairs != expected_pairs:
        errors.append(f"covered pairs {seen_pairs} != expected {expected_pairs}")
    if errors:
        more = "" if len(errors) <= 12 else f" ... and {len(errors) - 12} more"
        raise CoverageError("; ".join(errors[:12]) + more)
    return {
        "ok": True,
        "n_queries": len(expected_qids),
        "n_pairs": seen_pairs,
        "min_score": round(min_score, 8) if seen_pairs else None,
        "max_score": round(max_score, 8) if seen_pairs else None,
    }


def load_scores_file(path: str | Path) -> dict[str, Any]:
    """Read a dense scores JSON file (UTF-8)."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
