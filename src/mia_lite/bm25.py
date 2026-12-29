"""A compact, dependency-free Okapi BM25 implementation."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


class BM25Index:
    """Okapi BM25 over a fixed candidate pool.

    ``idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))`` which is always
    positive.  Documents are token lists; term frequencies and document lengths
    are computed once at construction.
    """

    def __init__(
        self,
        documents: Sequence[Sequence[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = float(k1)
        self.b = float(b)
        self.n_docs = len(documents)
        self.doc_tfs: list[Counter[str]] = [Counter(doc) for doc in documents]
        self.doc_lens: list[int] = [len(doc) for doc in documents]
        self.avgdl = (
            sum(self.doc_lens) / self.n_docs if self.n_docs else 0.0
        )
        df: Counter[str] = Counter()
        for doc in documents:
            df.update(set(doc))
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self._default_idf = math.log(1.0 + (self.n_docs + 0.5) / 0.5) if self.n_docs else 0.0

    def score(self, query_tokens: Sequence[str]) -> list[float]:
        """Return one BM25 score per document in the original pool order."""
        terms = list(dict.fromkeys(query_tokens))
        if not terms or not self.n_docs:
            return [0.0] * self.n_docs
        scores = [0.0] * self.n_docs
        k1, b, avgdl = self.k1, self.b, self.avgdl
        for i, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[i]
            denom_base = k1 * (1.0 - b + b * dl / avgdl) if avgdl > 0 else k1
            s = 0.0
            for term in terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self.idf.get(term, self._default_idf)
                s += idf * (f * (k1 + 1.0)) / (f + denom_base)
            scores[i] = s
        return scores
