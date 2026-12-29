# 成本测评说明（自动生成）

> 本文件由 `scripts/run_cost.py` 在本次测量结束时自动生成，数字与 `cost_runs.csv` / `cost_summary.csv` / `environment.json` 一致。

## 1. 测量环境

- 运行时间（UTC）：2026-12-29T09:57:55+00:00
- 操作系统：Windows-11-10.0.22631-SP0
- CPU：12th Gen Intel(R) Core(TM) i7-12650H（逻辑核 16，torch 线程 12）
- 内存：总计 15.74 GB，测量时可用 7.33 GB
- Python 3.12.14；torch 2.16.0+cpu（CUDA build: None）；transformers 5.27.1；tiktoken 0.14.0
- CUDA 可用：否；无 GPU，所有 dense 推理在 CPU 上以 float32 运行；**未测量也未报告显存**（peak_memory_mb=null）
- 基准：`data\processed\benchmark_primary.jsonl`，sha256 `7d94d9f21a65e79b06518cb576da03569a432911a25983fcf52812cfcb209c61`，200 题 / 4000 候选对
- 配置：α=0.8，H=30.0 天，B=200，K=10，min_score=0.0，tokenizer=tiktoken
- 模型下载时间：**不计入**；模型加载时间单独记录（见 §3），不摊入 per-query 在线耗时。

## 2. 测量流程

1. **计时器**：全部使用 `time.perf_counter()`（单调时钟），单次调用前后取差，换算为毫秒；所有方法均在 `ZC` 上同一次运行中测完。
2. **预热**：每个方法在正式计时前用前 2 题做 2 次不计时的 warm-up；随后非 dense 方法与 token 计数各做 3 轮完整 200 题 pass，dense 在线部分同样做 3 轮完整 pass（即每模型 3×200 次单题查询编码，等价于对 200 题查询编码重复 3 轮）。
3. **重复与汇总**：`cost_runs.csv` 每行 = 方法 × 题 × 轮次的一次计时；`cost_summary.csv` 的 mean/p50/p95 基于全部计时调用；`total_ms` 为“单次完整 200 题扫描”的估计（各题跨轮均值之和，不乘重复轮数）；`per_query_ms = total_ms / n_queries`。
4. **统一候选与选择**：所有方法共用同一 `select_greedy`（B=200、K=10、min_score=0）与同一候选文本；候选 Token 数在计时前用 `TokenCounter(tiktoken)` 预计算并缓存，供 BM25/Keyword/Recency/Random/Dense 的选择阶段使用；MIA 的 `score_mia` 本身内含 Token 计数，因此其评分耗时包含计数（与真实管线一致）；`token_count_*` 行单独计时，供比较。
5. **MIA**：`mia_score_select` = `score_mia`（α=0.8、H=30、overlap、tiktoken）+ `select_greedy`；`mia_audit_inmemory` = `run_audit(include_dp=True)`（含评分、选择、贪心/DP 对照，不含报告序列化与文件 I/O）；`mia_full_audit` = `run_audit(include_dp=True)` + `write_audit_outputs(include_html=True)`（JSON/CSV/Markdown/manifest/HTML 五类输出写到临时目录，写完即弃）。200 题全量测，未用子集。Dialog/Memory 对象在计时前构造，不计入上述行。
6. **BM25 / Keyword / Recency / Random**：分别调用 `score_bm25`（k1=1.5,b=0.75）、`score_keyword`（overlap）、`score_recency`（H=30 天）、`score_random`（seed=0），再 `select_greedy`；不含 token 计数。
7. **Dense**：query 文本 = `query['question']`，候选文本 = `candidate['text']`；Contriever 采用注意力掩码均值池化，BGE-M3 采用 CLS 池化（`1_Pooling/config.json` 的 `pooling_mode_cls_token=true`），均 L2 归一化后取余弦相似度；`max_length=512`、`torch.set_num_threads(12)`、float32、`torch.inference_mode()`。
   - `dense_*_online`：每题只做 1 次 query 编码（batch=1）+ 与已缓存的 20 条候选向量做余弦 + `score_dense` 构造 + `select_greedy`；语料编码与模型加载不计入本行。
   - `dense_*_cold_amortized`：在线行 + `corpus_encode_seconds / n_queries`，表示冷启动时把全语料编码成本按 200 题摊销；语料编码时间来自 `results/dense/dense_summary.json`（同一基准、同一机器、同一 batch/max_length；见 §3），若缓存或摘要缺失则由本脚本重新计时测量。
   - 候选向量与文本索引来自 `results/dense/cache/<model>_embeddings.npz`（`run_dense.py` 保存）；在线阶段仅从磁盘加载一次，加载时间不计入查询耗时。
8. **Token 计数**：`token_count_tiktoken` 用 `TokenCounter('tiktoken')`（cl100k_base），`token_count_char` 用 `TokenCounter('char')`（CJK 1 token/字，非 CJK 4 字符/token 向上取整）；均为 4000 条候选文本、每轮完整计数一次，共 3 轮。
9. **不计入**：模型下载、数据构建、benchmark 读取/解析、结果文件写盘（除 `mia_full_audit` 明确包含报告写出外）、环境初始化、jieba/stopwords 首次加载（通过 warm-up 排除）。

## 3. 模型加载与语料编码（单独报告，不摊入在线行）

| 模型 | 权重文件大小 | 本地加载 (s) | 唯一候选数 | 语料编码 (s) | 语料编码来源 | 设备 | 峰值显存 |
|---|---|---|---|---|---|---|---|
| contriever | 438007537 bytes | 2.359 | 3846 | 472.176 | dense_summary.json corpus_encode_seconds from run_dense (same benchmark/machine/config) | cpu | null（CPU-only，未测量） |
| bge_m3 | 2271145830 bytes | 1.746 | 3846 | 483.578 | dense_summary.json corpus_encode_seconds from run_dense (same benchmark/machine/config) | cpu | null（CPU-only，未测量） |

注：上表 `load_seconds` 为 `scripts/run_cost.py` 内重新加载模型的耗时（与 `run_dense.py` 的加载耗时独立）；`corpus_encode_seconds` 来自 `results/dense/dense_summary.json` 或本脚本回退测量，均为 batch=32 / max_length=512 / 12 线程 / float32。

## 4. 汇总结果（`cost_summary.csv`）

| 方法 | mean (ms) | p50 (ms) | p95 (ms) | 单轮总耗时 (ms) | 每题 (ms) | 吞吐 | 备注 |
|---|---|---|---|---|---|---|---|
| mia_score_select | 0.981 | 0.922 | 1.327 | 196.2 | 0.981 | 1019.24 queries/s | score_mia (token counting + keyword + recency + composite) + select_greedy; Memory objects prebuilt outside timing |
| mia_full_audit | 25.477 | 24.973 | 29.183 | 5095.5 | 25.477 | 39.25 queries/s | run_audit(include_dp=True) + write_audit_outputs (JSON/CSV/MD/manifest/HTML); report writing is part of ms; all 200 queries measured |
| mia_audit_inmemory | 12.295 | 12.046 | 14.042 | 2459.0 | 12.295 | 81.33 queries/s | run_audit(include_dp=True) only: scoring + selection + greedy/DP comparison, no report serialisation or file I/O |
| bm25 | 0.824 | 0.785 | 1.141 | 164.8 | 0.824 | 1213.41 queries/s | score_bm25 (k1=1.5, b=0.75) + select_greedy; candidate token counts cached |
| keyword | 0.667 | 0.619 | 0.977 | 133.3 | 0.667 | 1500.25 queries/s | score_keyword (overlap, alpha/beta-independent) + select_greedy; token counts cached |
| recency | 0.104 | 0.094 | 0.179 | 20.7 | 0.104 | 9640.44 queries/s | score_recency (H=30d) + select_greedy; token counts cached |
| random | 0.088 | 0.077 | 0.159 | 17.6 | 0.088 | 11382.05 queries/s | score_random (seed=0) + select_greedy; token counts cached |
| dense_contriever_online | 21.531 | 20.691 | 26.965 | 4306.2 | 21.531 | 46.44 queries/s | query encode (batch=1) + cosine vs cached corpus embeddings + score_dense + select_greedy; corpus encode and model load excluded (reported separately) |
| dense_bge_m3_online | 69.993 | 66.151 | 91.181 | 13998.6 | 69.993 | 14.29 queries/s | query encode (batch=1) + cosine vs cached corpus embeddings + score_dense + select_greedy; corpus encode and model load excluded (reported separately) |
| dense_contriever_cold_amortized | 2382.411 | 2381.571 | 2387.845 | 476482.2 | 2382.411 | 0.42 queries/s | online row + corpus_encode_seconds/n_queries (cold-start corpus encoding amortised over all queries) |
| dense_bge_m3_cold_amortized | 2487.883 | 2484.041 | 2509.071 | 497576.6 | 2487.883 | 0.40 queries/s | online row + corpus_encode_seconds/n_queries (cold-start corpus encoding amortised over all queries) |
| token_count_tiktoken | 0.257 | 0.235 | 0.387 | 51.3 | 0.257 | 77922.33 texts/s | TokenCounter(tiktoken cl100k_base).count_many on 20 candidate texts/query; 4000 texts total; throughput unit is texts/s |
| token_count_char | 0.020 | 0.019 | 0.021 | 4.0 | 0.020 | 993632.47 texts/s | TokenCounter(char estimate: CJK=1, non-CJK=ceil(n/4)).count_many on 20 candidate texts/query; 4000 texts total; throughput unit is texts/s |

## 5. Token 计数对比（4000 条候选文本）

- 文本数：4000
- tiktoken `cl100k_base` 合计：201964 tokens（均值 50.491/条，范围 2–64）；回退=False
- 字符估算合计：228740 tokens（均值 57.185/条，范围 2–102）
- 总量比（tiktoken / char）：**0.882941**；分数据集见 `token_count_comparison.json`。

## 6. 解释与注意事项

- **CPU-only 限制**：本机无 CUDA（`torch.cuda.is_available()=False`），稠密模型在 CPU 上以 float32 推理；GPU 上的耗时与显存会显著不同，本文结果不外推到 GPU。峰值显存为 `null`，不虚构 VRAM 数值。
- **dense 在线耗时主要取决于单题查询编码（batch=1）**，不是批量吞吐；`run_dense.py` 的 `texts_per_second` 是批量编码吞吐（batch=32），二者口径不同，勿混用。
- **dense 冷启动摊销**依赖语料规模（此处 200 题 × 20 候选、去重后唯一候选数见 §3）；全池（≥200 条/题）时语料编码会大幅增加，摊销值应重算。
- **MIA full audit 与 score_select 的差**主要来自 DP 对照 + 报告渲染 + 6 类文件写盘；写盘时间受文件系统/磁盘缓存影响，p95 波动较大，解释时应看 mean/p50 并保留重复测量。
- **单机单次测量**：未做跨机器/跨进程方差分析；重复轮次仅用于估计调用级波动。所有耗时包含 Python 与 torch 开销，不包含数据构建、模型下载和人工标注。
- **方法口径**：BM25/Keyword/Recency/Random/Dense 的候选 token 计数被缓存并排除在各自计时外，而 MIA 的 `score_mia` 内含 token 计数；若需“纯评分”对比，可参考 `token_count_tiktoken` 行做扣除。
- **dense 语义限制**：BGE-M3 未加指令前缀；候选只编码文本，不编码日期/来源元数据；与主实验的 dense 分数文件一一对应（同一缓存/分数字段）。

## 7. 复现命令

```powershell
$env:PYTHONPATH='E:\毕业论文\程序\src'
.venv\Scripts\python.exe scripts\run_dense.py --model all
.venv\Scripts\python.exe scripts\run_cost.py
```

本次运行参数：`--benchmark data/processed/benchmark_primary.jsonl`、`--dense-dir results/dense`、`--out results/cost`、`--repeats 3`、`--batch-size 32`、`--max-length 512`、`--threads 12`、`--device auto`。
