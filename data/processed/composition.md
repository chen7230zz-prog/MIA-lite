# 基准数据组成（自动生成）

> 由 `scripts/build_benchmark.py` 生成；数字来自 `data/processed/benchmark_stats.json`。 标签为**证据可追溯银标准**（evidence_grounded_silver_v1），非人工标注。

## 1. 数据集总览

| 数据集 | 查询数 | 候选池 min / mean / median / max | 主集 20 候选 label 0/1/2 | 全池 label 0/1/2 |
|---|---:|---|---|---|
| LongMemEval-S (`longmemeval`) | 100 | 2091 / 2245.7 / 2247 / 2308 | 1301 / 296 / 403 | 213308 / 10862 / 403 |
| LoCoMo (`locomo`) | 50 | 232 / 376 / 401 / 430 | 743 / 150 / 107 | 17882 / 811 / 107 |
| PerLTQA v2 (`perltqa`) | 50 | 273 / 346.3 / 344 / 462 | 684 / 87 / 229 | 16864 / 224 / 229 |
| **合计** | **200** | 232 / 1303.5 / 1276.5 / 2308 | **2728 / 533 / 739** | **248054 / 11897 / 739** |

## 2. 按数据集 × 题型

### LongMemEval-S

| 题型 | 查询数 | 候选池 min / mean / max | 主集 0/1/2 | 全池 0/1/2 |
|---|---:|---|---|---|
| knowledge-update | 15 | 2217 / 2244.93 / 2291 | 197 / 45 / 58 | 31776 / 1840 / 58 |
| multi-session | 27 | 2091 / 2242.33 / 2308 | 318 / 81 / 141 | 56106 / 4296 / 141 |
| single-session-assistant | 11 | 2201 / 2241 / 2281 | 104 / 29 / 87 | 24336 / 228 / 87 |
| single-session-preference | 6 | 2187 / 2252.33 / 2282 | 89 / 18 / 13 | 13044 / 457 / 13 |
| single-session-user | 14 | 2157 / 2234 / 2294 | 210 / 42 / 28 | 30424 / 824 / 28 |
| temporal-reasoning | 27 | 2203 / 2256.11 / 2304 | 383 / 81 / 76 | 57622 / 3217 / 76 |

### LoCoMo

| 题型 | 查询数 | 候选池 min / mean / max | 主集 0/1/2 | 全池 0/1/2 |
|---|---:|---|---|---|
| category_1 | 7 | 232 / 392.71 / 426 | 85 / 21 / 34 | 2471 / 244 / 34 |
| category_2 | 6 | 232 / 358.33 / 414 | 92 / 18 / 10 | 2060 / 80 / 10 |
| category_3 | 3 | 306 / 380 / 430 | 42 / 9 / 9 | 1082 / 49 / 9 |
| category_4 | 34 | 232 / 375.32 / 430 | 524 / 102 / 54 | 12269 / 438 / 54 |

### PerLTQA v2

| 题型 | 查询数 | 候选池 min / mean / max | 主集 0/1/2 | 全池 0/1/2 |
|---|---:|---|---|---|
| dialogues | 12 | 336 / 363.42 / 462 | 84 / 36 / 120 | 4167 / 74 / 120 |
| events | 17 | 273 / 333.59 / 390 | 201 / 51 / 88 | 5433 / 150 / 88 |
| profile | 12 | 304 / 344.42 / 376 | 228 / 0 / 12 | 4121 / 0 / 12 |
| social_relationship | 9 | 321 / 350.22 / 412 | 171 / 0 / 9 | 3143 / 0 / 9 |

## 3. 抽样配额与覆盖

### LongMemEval-S（按 question_type 精确配额）

| question_type | 配额 | 可用（全部 answer session 均有 has_answer 标记） | 实际选中 |
|---|---:|---:|---:|
| temporal-reasoning | 27 | 107 | 27 |
| multi-session | 27 | 111 | 27 |
| knowledge-update | 15 | 70 | 15 |
| single-session-user | 14 | 64 | 14 |
| single-session-assistant | 11 | 56 | 11 |
| single-session-preference | 6 | 30 | 6 |

- 主集准入规则：`answer_session_ids` 中**每个**会话都必须含至少一个 `has_answer=true` 的 turn。排除无任何标记的题 21 个 + 存在未标记 answer session 的题 41 个 = 共排除 62 个；合格 438 题；排除无合法 `question_date`：0；排除其他题型：0；总题数 500。

  - `answer_session_fallback` 规则仍保留在标签策略中（供全池稳健性与单元测试使用），但不会出现在 200 道入选题中。

### LoCoMo（每段对话 5 题，category 1–4 且有可解析证据）

| 对话 | 可选题数 | 选中题数 | 候选池 | 时间基准（最后会话 + 1 天） |
|---|---:|---:|---:|---|
| conv-26 | 150 | 5 | 306 | 2024-01-05T00:19:00+00:00 |
| conv-30 | 81 | 5 | 232 | 2023-07-24T18:46:00+00:00 |
| conv-41 | 152 | 5 | 430 | 2023-08-17T11:08:00+00:00 |
| conv-42 | 199 | 5 | 396 | 2022-11-12T00:06:00+00:00 |
| conv-43 | 178 | 5 | 426 | 2024-01-13T13:41:00+00:00 |
| conv-44 | 123 | 5 | 423 | 2023-11-23T09:02:00+00:00 |
| conv-47 | 150 | 5 | 398 | 2022-11-08T20:57:00+00:00 |
| conv-48 | 191 | 5 | 404 | 2023-09-21T10:17:00+00:00 |
| conv-49 | 156 | 5 | 331 | 2024-01-12T21:37:00+00:00 |
| conv-50 | 156 | 5 | 414 | 2023-11-18T10:54:00+00:00 |

### PerLTQA v2（memory type 配额 + 每角色最多 2 题）

| memory_type | 配额 | 实际选中 |
|---|---:|---:|
| profile | 12 | 12 |
| social_relationship | 9 | 9 |
| events | 17 | 17 |
| dialogues | 12 | 12 |

- 可抽样角色（候选池 ≥200 且有可解析 QA）：30；覆盖角色：30；未覆盖：[]；每角色最多 2 题。

排除角色：

| 角色 | 原因 | 候选池 | 回退尝试 |
|---|---|---:|---|
| Chen Zhi | candidate_pool_below_min_after_fallback | 46 | 64→35; 48→38; 36→44; 32→46 |
| dragon beautiful | no_memory_record_in_perltmem_en_v2 | 0 | - |

角色候选池（仅列入选中题目的角色）：

| 角色 | 候选池 | 选中题数 | 时间基准 |
|---|---:|---:|---|
| Cao Lili | 351 | 2 | 2023-10-26T10:00:00+00:00 |
| Feng Wei | 360 | 2 | 2023-10-13T10:00:00+00:00 |
| Han Gang | 349 | 2 | 2023-11-12T10:00:00+00:00 |
| Huang Xin | 367 | 2 | 2023-10-15T10:00:00+00:00 |
| Li Hua | 346 | 2 | 2023-10-02T10:00:00+00:00 |
| Lin Wen | 306 | 2 | 2023-10-13T10:00:00+00:00 |
| Liu Liang | 342 | 2 | 2023-06-11T10:00:00+00:00 |
| Peng Jie | 376 | 2 | 2023-10-13T10:00:00+00:00 |
| Qin Meng | 339 | 2 | 2023-05-16T10:00:00+00:00 |
| Sun Xiaoming | 336 | 2 | 2023-10-13T10:00:00+00:00 |
| Tayo | 351 | 2 | 2023-10-16T10:00:00+00:00 |
| Wang Ming | 321 | 2 | 2023-10-16T10:00:00+00:00 |
| Wang Xiaoming | 377 | 2 | 2023-10-15T10:00:00+00:00 |
| Xia Tong | 324 | 2 | 2023-10-22T10:00:00+00:00 |
| Xiao Ming | 304 | 2 | 2023-10-15T10:00:00+00:00 |
| Yang Wei | 339 | 2 | 2023-09-16T10:00:00+00:00 |
| Zhang Xiaohong | 366 | 2 | 2023-10-16T10:00:00+00:00 |
| Zhao Li | 390 | 2 | 2023-10-02T10:00:00+00:00 |
| Zheng Yong | 342 | 2 | 2023-10-15T10:00:00+00:00 |
| Zhou Ting | 322 | 2 | 2023-07-16T10:00:00+00:00 |
| Cai Xiuying | 412 | 1 | 2023-10-08T10:00:00+00:00 |
| He Feng | 358 | 1 | 2023-12-26T10:00:00+00:00 |
| Kong Tingting | 273 | 1 | 2023-10-18T10:00:00+00:00 |
| Liang Xin | 462 | 1 | 2023-10-22T10:00:00+00:00 |
| Lu Yun | 347 | 1 | 2023-10-16T10:00:00+00:00 |
| Madan | 306 | 1 | 2023-05-13T10:00:00+00:00 |
| Xiong Fei | 349 | 1 | 2023-10-16T10:00:00+00:00 |
| Xu Hui | 342 | 1 | 2023-10-10T10:00:00+00:00 |
| Xu Jia | 312 | 1 | 2023-10-16T10:00:00+00:00 |
| Zhu Xiaolong | 340 | 1 | 2023-10-11T10:00:00+00:00 |

## 4. 主集 20 候选构造（实测）

- 总计：rel=2 选中 739，rel=1 选中 533，BM25 硬负例 989，随机补充 1739，回退补充 0；合计 4000（应等于主集配对数）。

- rel=2 截断查询：0 个 ([])；全 rel=2 查询：0 个 ([])。

- `answer_session_fallback`：主集候选 0，全池候选 0，主集查询 []。

- BM25 选入零分负例的查询：2 个 (['lme_0033', 'locomo_0010'])。


## 5. 偏差与提示

- 偏差条数：3

  - perltqa / character `Chen Zhi`：candidate_pool_below_min_at_default_target → rechunked_with_target_32（[{'target_tokens': 64, 'pool_size': 35}, {'target_tokens': 48, 'pool_size': 38}, {'target_tokens': 36, 'pool_size': 44}, {'target_tokens': 32, 'pool_size': 46}]）

  - perltqa / character `Chen Zhi`：candidate_pool_below_min_after_fallback → excluded_from_sampling（{'pool_size': 46, 'attempts': [{'target_tokens': 64, 'pool_size': 35}, {'target_tokens': 48, 'pool_size': 38}, {'target_tokens': 36, 'pool_size': 44}, {'target_tokens': 32, 'pool_size': 46}]}）

  - perltqa / character `dragon beautiful`：no_memory_record_in_perltmem_en_v2 → excluded_from_sampling（{'pool_size': 0, 'attempts': None}）


## 6. 主要提示（caveats）

- All relevance labels are evidence-grounded silver labels (label_policy=evidence_grounded_silver_v1), not human annotations. No human Cohen's kappa is reported or implied; docs/03_标注手册.md defines the double-annotation and adjudication protocol required before any human-kappa claim.

- Primary candidate selection uses BM25 hard negatives (up to 5 of 20 candidates), which may favour lexical methods. benchmark_full.jsonl keeps the unselected full pool as a bias-free robustness check; report both where feasible. Observed primary components: rel=2 739, rel=1 533, BM25 989, random fill 1739, fallback 0. 3 queries (['lme_0046', 'lme_0095', 'perltqa_0004']) have fewer than 5 BM25 hard negatives because rel=2 + up to 3 rel=1 already fill all 20 slots (17 rel=2 + 3 rel=1); this is a consequence of the recipe, not missing data. 2 queries (['lme_0033', 'locomo_0010']) selected at least one zero-score BM25 candidate because fewer than five rel=0 candidates had positive BM25 scores; 0 queries filled all 20 slots with rel=2 (0 expected under the final eligibility rule).

- LongMemEval-S primary eligibility: every session in answer_session_ids must contain at least one has_answer=true turn. Excluded from primary sampling: 21 questions with no marker anywhere + 41 questions with at least one unmarked answer session = 62 excluded; 438 eligible of 500. The answer_session_fallback rule remains implemented in the label policy (for full-pool robustness and unit tests) and is therefore not exercised by the 200 selected queries.

- LongMemEval-S answer_session_fallback occurrences in the selected data: primary candidates=0, full-pool candidates=0, primary queries=[].

- LoCoMo evidence fields in the raw file contain malformed strings (e.g. 'D8:6; D9:17', 'D:11:26', 'D 4'); evidence tokens were normalised and unresolved ids dropped. A question is eligible only if at least one evidence dia_id resolves to an existing turn; two category-3 questions in conv-26 and two in conv-50 have no evidence at all and were ineligible.

- PerLTQA: 1 of 32 QA characters ('dragon beautiful') has no record in perltmem_en_v2.json and cannot be sampled; three characters (Xu Hui, Xia Tong, Qin Meng) store social_relationship as a Python-repr string and were parsed with ast.literal_eval (9 relations each). QA items whose Reference Memory does not map to an existing memory unit were excluded from sampling: 7 events questions for Cao Lili (ref 25_0_2) and 4 social_relationship questions for Yang Wei (ref 8_2).

- PerLTQA coverage: 30 usable characters (pool >= 200 after fallbacks and resolvable QA) and 30 characters covered by the 50 selected queries; excluded characters: [{'character': 'Chen Zhi', 'reason': 'candidate_pool_below_min_after_fallback', 'pool_size': 46}, {'character': 'dragon beautiful', 'reason': 'no_memory_record_in_perltmem_en_v2', 'pool_size': 0}]. Unresolvable QA counts by type: {'events': 7, 'social_relationship': 4}.

- PerLTQA dialogue text quality: 984 raw dialogue turn lines have an empty speaker field (they start with ': '); parse_speaker_line maps these to the literal speaker 'unknown', so candidate text shows 'unknown: : <text>' (or 'unknown: <text>' when a chunk starts mid-turn after sentence splitting). In this build: primary has 7 affected candidates in 2 queries (['perltqa_0037', 'perltqa_0049']); full pool has 224 candidates with the 'unknown: : ' form plus 27 with the single-colon form = 251 affected candidates across 6 queries (['perltqa_0030', 'perltqa_0037', 'perltqa_0047', 'perltqa_0048', 'perltqa_0049', 'perltqa_0050']). The content is retained unchanged and no speaker name is invented; labels are unaffected (label policy uses parent keys, not speaker names). Unrelated: the literal string 'unknown:' also occurs once in full-pool lme_0084 inside turn content ('explore the unknown:') and is not a parsing artefact.

- PerLTQA dates: event Creation Time values with month or year precision are normalised to the first day of that period (precision recorded in candidate metadata); narrative or unparseable values yield created_at=null. Four dialogue timestamps are malformed ('20XX-04-15 10:00', 'YYYY-MM-DD 10:00', '20xx-...') and yield created_at=null. No dates are fabricated for unparseable values.

- Time references: LoCoMo = last session date_time in the conversation (including date-only sessions with no released turns) + 1 day; LongMemEval = question_date; PerLTQA = latest parseable event Creation Time or dialogue timestamp for that character + 1 day. All emitted timestamps are UTC ISO-8601 with +00:00.

- Candidate memory_id values encode session/chunk structure (and for PerLTQA the parent key). Blind annotation queue order is shuffled with a fixed seed, but IDs are retained for joining with the adjudication sheet; annotators must not infer relevance from IDs. A fully opaque re-keying can be added in the human annotation phase (docs/03).

- Labels are assigned at chunk granularity: every chunk containing part of an evidence/answer turn is label=2, and other chunks in the same evidence/answer session are label=1 (LoCoMo/LongMemEval). Long answers split across several chunks therefore give several label=2 candidates.

- PerLTQA event summaries are separate candidates (unit_type=event_summary) and inherit the parent event label; profile_description is not a candidate unit because no QA item references it.

- Recall/precision metrics must use the silver labels as a proxy only; human adjudication is required before treating the benchmark as ground truth.


## 7. 标签原因定义

- `evidence_turn`：chunk contains a LoCoMo evidence turn (label=2)
- `same_session_context`：chunk is in an evidence session but contains no evidence turn (label=1)
- `answer_turn`：chunk contains a turn with has_answer=true (label=2)
- `answer_session_fallback`：chunk is in an answer session that has no has_answer=true turn; the whole session is treated as evidence (label=2); excluded from primary sampling
- `answer_session_context`：chunk is in an answer session that has has_answer turns, but contains none of them (label=1)
- `evidence_profile`：candidate is the referenced profile field (label=2)
- `evidence_social`：candidate is the referenced social relationship (label=2)
- `evidence_event`：candidate is a content chunk or summary of the referenced event (label=2)
- `evidence_dialogue`：candidate is a chunk of the referenced dialogue (label=2)
- `same_event_dialogue_context`：event query: candidate is a dialogue chunk of the same event (label=1)
- `same_event_context`：dialogue query: candidate is an event content chunk or summary of the same event (label=1)
- `sibling_dialogue_context`：dialogue query: candidate is a different dialogue chunk of the same event (label=1)
- `not_relevant`：candidate is not evidence and not same-session/same-event context (label=0)

