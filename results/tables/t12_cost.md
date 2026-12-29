| 方法/组件 | mean (ms) | p50 (ms) | p95 (ms) | total (ms) | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| mia_score_select | 0.98 | 0.92 | 1.33 | 196.2 | score_mia (token counting + keyword + recency + composite) + select_gr |
| mia_full_audit | 25.48 | 24.97 | 29.18 | 5095.5 | run_audit(include_dp=True) + write_audit_outputs (JSON/CSV/MD/manifest |
| mia_audit_inmemory | 12.30 | 12.05 | 14.04 | 2459.0 | run_audit(include_dp=True) only: scoring + selection + greedy/DP compa |
| bm25 | 0.82 | 0.79 | 1.14 | 164.8 | score_bm25 (k1=1.5, b=0.75) + select_greedy; candidate token counts ca |
| keyword | 0.67 | 0.62 | 0.98 | 133.3 | score_keyword (overlap, alpha/beta-independent) + select_greedy; token |
| recency | 0.10 | 0.09 | 0.18 | 20.7 | score_recency (H=30d) + select_greedy; token counts cached |
| random | 0.09 | 0.08 | 0.16 | 17.6 | score_random (seed=0) + select_greedy; token counts cached |
| dense_contriever_online | 21.53 | 20.69 | 26.96 | 4306.2 | query encode (batch=1) + cosine vs cached corpus embeddings + score_de |
| dense_bge_m3_online | 69.99 | 66.15 | 91.18 | 13998.6 | query encode (batch=1) + cosine vs cached corpus embeddings + score_de |
| dense_contriever_cold_amortized | 2382.41 | 2381.57 | 2387.84 | 476482.2 | online row + corpus_encode_seconds/n_queries (cold-start corpus encodi |
| dense_bge_m3_cold_amortized | 2487.88 | 2484.04 | 2509.07 | 497576.6 | online row + corpus_encode_seconds/n_queries (cold-start corpus encodi |
| token_count_tiktoken | 0.26 | 0.24 | 0.39 | 51.3 | TokenCounter(tiktoken cl100k_base).count_many on 20 candidate texts/qu |
| token_count_char | 0.02 | 0.02 | 0.02 | 4.0 | TokenCounter(char estimate: CJK=1, non-CJK=ceil(n/4)).count_many on 20 |
