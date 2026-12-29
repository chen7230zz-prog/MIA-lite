# 稠密检索基线（Contriever / BGE-M3）结果说明

本目录由 `scripts/run_dense.py` 生成：使用本地冻结快照的 **Contriever** 与 **BGE-M3**，对主基准的每一对 (query, candidate) 计算余弦相似度。成本测评见 `results/cost/` 与 `docs/09_成本测评说明.md`。

## 1. 数据与评分口径

- 基准：`data/processed/benchmark_primary.jsonl`（sha256 `7d94d9f21a65e79b06518cb576da03569a432911a25983fcf52812cfcb209c61`，3,073,824 字节），**200 查询 × 20 候选 = 4000 对**；数据集构成为 LongMemEval 100、LoCoMo 50、PerLTQA 50；每查询候选池 ≥232（见 `data/processed/benchmark_stats.json`）。
- 查询文本 = `query["question"]`；候选文本 = `candidate["text"]`。**不编码** `created_at`、来源、标签、题面之外的任何元数据。
- 同一文本只编码一次：**3846 条唯一候选文本 + 200 条唯一查询 = 4046 条唯一文本**；4200 个文本槽位（200 + 4000）。候选文本中有 154 个跨查询重复槽位被去重后复用同一向量。
- 候选由数据管线按“全部 rel=2 → 至多 3 条 rel=1 → BM25 硬负例 → 随机补足”构造（`docs/02_系统设计与契约.md` §4.4）；主集含 BM25 硬负例，可能相对利于词法方法，这一点同样适用于稠密基线的解释。
- 数据质量备注（与成本报告一致）：主基准有 119 条候选（43 题，均为 PerLTQA）缺 `created_at`；有 7 条候选（`perltqa_0037`、`perltqa_0049` 两题）因原始数据缺说话人而保留字面 `unknown:` 前缀。这些是原始数据事实，未修改；稠密方法不使用时间字段，缺失日期不影响编码，`unknown:` 前缀对所有方法（词法与稠密）同等存在。
- **仅主基准**：按契约全池压力测试只跑词法与 MIA；本目录不含全池稠密结果，也不应把这里的耗时外推到 `benchmark_full.jsonl`（每查询 ≥200 候选）。

## 2. 模型、池化与归一化

| key | 仓库 | revision (commit) | 本地快照 | 参数量 | 维度 | 池化 |
|---|---|---|---|---|---|---|
| `contriever` | `facebook/contriever` | `2bd46a25019aeea091fd42d1f0fd4801675cf699` | `models/facebook__contriever/pytorch_model.bin`（438,007,537 B） | 109,482,240 | 768 | **mean**：对 `last_hidden_state` 按 attention mask 求均值（padding 不参与） |
| `bge_m3` | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` | `models/BAAI__bge-m3/pytorch_model.bin`（2,271,145,830 B，加载前校验字节数） | 567,754,752 | 1024 | **CLS**：取首 token 隐状态（对应 `1_Pooling/config.json` 的 `pooling_mode_cls_token=true`） |

- 池化后统一做 **L2 归一化**（零向量按 `eps=1e-12` 截断，不产生 NaN）；分数 = 两个归一化向量的余弦相似度，范围 `[-1, 1]`，四舍五入到 8 位小数。
- **查询不加指令前缀**：BGE-M3 官方检索用法常建议给 query 加指令；本实验为了与 Contriever 对称、保持“纯文本编码器”口径，**没有加任何 instruction prefix**。这会改变 BGE-M3 的绝对分数与相对排序，属于已披露的口径选择。
- 推理设置：`float32`、`torch.inference_mode()`、`model.eval()`、CPU（`cuda_available=false`）、`torch.set_num_threads(12)`、`batch_size=32`、`max_length=512`、padding + truncation；加载使用 `local_files_only=True`，运行时不访问网络、不下载模型。
- 截断：候选文本 tiktoken 长度均值 50.5、p95 64、最大 64；查询最大 63；`max_length=512` 实际未触发截断。
- 环境：torch `2.16.0+cpu`、transformers `5.27.1`、Python 3.12.14；机器为 12th Gen Intel i7-12650H、16 逻辑核、15.74 GB RAM。

## 3. 输出文件

| 文件 | 大小 (bytes) | sha256 | 内容 |
|---|---|---|---|
| `scores_contriever.json` | 194,952 | `9cb905a97d80d2956abd99c14f852e6f582cf5e066545106c1d96c991b1c6fac` | Contriever 的 200×20 余弦分数 |
| `scores_bge_m3.json` | 194,958 | `925b24c66475a5d8d993748276c678fc77a465116e96820d537e30e6cd328c75` | BGE-M3 的 200×20 余弦分数 |
| `dense_summary.json` | 4,262 | `6dcec1de88cac26a7fd5d5a258bf3f52f45af0a64db29b6db7498c253f63a7b7` | 两模型的仓库/revision/维度/池化/设备/精度/加载与编码耗时/吞吐/sha256/覆盖率 |
| `cache/contriever_embeddings.npz` | 18,991,586 | — | 200 条查询 + 3846 条候选的唯一文本与 float32 归一化向量（供 `run_cost.py` 复用） |
| `cache/bge_m3_embeddings.npz` | 23,134,674 | — | 同上（BGE-M3，1024 维） |
| `run_dense_contriever.log` / `run_dense_bge.log` | — | — | Contriever 与 BGE-M3 各自成功运行的进度日志 |

分数文件结构（与契约一致）：

```json
{"model": "contriever", "repo": "facebook/contriever", "revision": "...", "dim": 768, "pooling": "mean",
 "dtype": "float32", "device": "cpu", "max_length": 512, "batch_size": 32, "threads": 12,
 "n_queries": 200, "n_pairs": 4000,
 "scores": {"lme_0001": {"<memory_id>": 0.1234, "...": 0.0}, "...": {}}}
```

- `scores` 按基准顺序排列：每个 `query_id` 恰好一个对象，内含该查询全部 20 个 `memory_id`（与 `candidate["memory_id"]` 一一对应），键顺序与候选顺序一致；无缺失、无多余、无重复。
- `dense_summary.json` 顶层含 `benchmark_sha256`、`n_queries`、`n_pairs`、`timestamp`（UTC）、环境信息；`models.<key>` 含 `repo`、`revision`、`dim`、`pooling`、`dtype`、`device`、`max_length`、`batch_size`、`torch_version`、`transformers_version`、`load_seconds`、`unique_texts`、`total_texts`、`unique_query_texts`、`unique_candidate_texts`、`corpus_encode_seconds`、`query_encode_seconds`、`scoring_seconds`、`cache_write_seconds`、`total_seconds`、`texts_per_second`、`peak_memory_mb`、`cuda_available`、`peak_memory_note`、`weight_file`、`weight_bytes`、`scores_file`、`sha256`、`coverage`、`benchmark_sha256`、`timestamp`。
- 分数范围（一致性检查）：Contriever `[0.09361097, 0.84582162]`，BGE-M3 `[0.14287549, 0.88194644]`；全部有限且在 `[-1, 1]` 内。

### 覆盖率校验

`mia_lite.dense.validate_scores_payload` 检查：顶层 `n_queries`/`n_pairs`、查询键集合（缺失/多余）、每题候选键集合（缺失/多余）、分数有限性与 `[-1,1]` 范围、实际覆盖对数。任一不满足即抛 `CoverageError`。本次两模型均返回：

```json
{"ok": true, "n_queries": 200, "n_pairs": 4000, "min_score": 0.09361097, "max_score": 0.84582162}
```

（BGE-M3 的 min/max 为 `0.14287549 / 0.88194644`。）

## 4. 运行耗时（CPU-only，单独报告）

| 模型 | 权重 (B) | 加载 (s) | 语料编码 (s) | 查询编码 (s) | 余弦/装配 (s) | 缓存写出 (s) | 总计 (s) | 批量吞吐 (texts/s) | 设备 | 峰值显存 |
|---|---|---|---|---|---|---|---|---|---|---|
| Contriever | 438,007,537 | 3.595 | 472.176 | 12.881 | 0.010 | 0.030 | 490.517（8.18 min） | 8.341 | cpu | `null`（未测量） |
| BGE-M3 | 2,271,145,830 | 4.754 | 483.578 | 13.826 | 0.009 | 0.025 | 504.128（8.40 min） | 8.134 | cpu | `null`（未测量） |

口径说明：

- `load_seconds`：tokenizer + 模型权重加载到 CPU；不含模型下载。本次为操作系统页缓存已热时的加载（同一台机器首次冷加载 Contriever 约 20 s、BGE-M3 约 5 s，故加载耗时受页缓存影响）。`run_cost.py` 中再次加载为 2.36 s / 1.75 s（更热），与上表独立报告。
- `corpus_encode_seconds`：3846 条唯一候选文本的批量编码（`batch_size=32`、`max_length=512`、12 线程、float32、`inference_mode`）。
- `query_encode_seconds`：200 条唯一查询的批量编码（同样 batch=32）。
- `texts_per_second = unique_texts / (corpus_encode_seconds + query_encode_seconds)`，即**批量编码吞吐**；不是在线单题查询延迟（后者见 `results/cost/`：Contriever 21.53 ms/题、BGE-M3 69.99 ms/题，batch=1）。
- `total_seconds`：从开始加载模型到分数文件与缓存写完的墙钟时间（含加载、去重、编码、余弦装配、写盘），不含 `dense_summary.json` 写出；`scoring_seconds` 仅余弦与分数装配（约 10 ms，因 20×20 小矩阵乘）。
- **CPU-only**：本机 `torch.cuda.is_available()=False`，无 GPU、无 CUDA 版 torch；**峰值显存 `peak_memory_mb=null`**，只记录权重文件大小，未测量系统 RAM 峰值。GPU 上的耗时与显存会显著不同，本表不外推。
- 测量条件：单机、非隔离（同机还有 web 服务与其他子任务）。Contriever 运行期间其他子任务仍在跑实验，可能抬高了其耗时；BGE-M3 在 full-pool 实验结束后运行。两者最终均为 8.1–8.3 texts/s；**统一、干净的成本对比以 `results/cost/` 为准**（那里两模型使用同一时段的 query 在线计时与同一语料编码时间来源）。

## 5. 复现

从项目根目录运行：

```powershell
cd E:\毕业论文\程序
$env:PYTHONPATH='E:\毕业论文\程序\src'
.venv\Scripts\python.exe scripts\run_dense.py --model all `
    --benchmark data/processed/benchmark_primary.jsonl `
    --out results/dense --batch-size 32 --max-length 512 --threads 12
```

- 只跑一个模型：`--model contriever` 或 `--model bge_m3`；`--model all` 依次跑 Contriever、BGE-M3。
- **断点续跑**：若 `scores_<model>.json` 已完整覆盖当前基准，默认跳过（不重新加载模型）；`--force` 强制重算。重跑 `--model bge_m3` 时会保留 `dense_summary.json` 中已完成的 Contriever 条目。
- **冒烟**：`--limit 2 --out results/dense_smoke`（`--limit` 结果不要写入正式 `results/dense`：若已有更大的完整结果，脚本会拒绝覆盖）。冒烟用合成 2 题夹具即可，无需真实基准。
- `--no-cache` 可跳过 embedding 缓存写出（`run_cost.py` 若找不到缓存会自行重编码并计时）。
- 单元/集成测试：`.venv\Scripts\python.exe -m pytest tests/test_dense.py -q`（17 项，含 2 题合成夹具的 CLI 冒烟、断点续跑、覆盖率校验、池化/归一化/余弦、成本聚合 p50/p95、真实 Contriever 同文本自相似≈1；BGE-M3 不在单测中加载，其权重字节数校验用临时文件测试）。
- 校验示例：

```python
import json
from pathlib import Path
from mia_lite import dense
rows = [json.loads(l) for l in Path("data/processed/benchmark_primary.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
payload = json.loads(Path("results/dense/scores_contriever.json").read_text(encoding="utf-8"))
print(dense.validate_scores_payload(payload, rows))
```

## 6. 注意事项与限制

1. **CPU-only，无 GPU/显存数据**：`cuda_available=false`、`peak_memory_mb=null`；未安装 CUDA 版 torch（不虚构 VRAM）。GPU 上 BGE-M3 的延迟会大幅下降，冷启动摊销结构也会变化。
2. **BGE-M3 未加指令前缀**：与官方推荐检索用法相比，查询侧缺少 instruction；这不影响“同一模型、同一基准”的可比性，但影响与外部论文数字的直接对比。
3. **只编码候选文本**：`created_at`、来源、标签等不进入编码；时间推理只能依赖文本中的时间线索，稠密基线不具备 MIA 的显式时间衰减信号。
4. **仅主基准**：未在 `benchmark_full.jsonl`（每查询 ≥200 候选）上运行稠密模型；冷启动摊销按 3846 条唯一候选 / 200 题计算，全池下语料编码成本会显著更高，不能直接套用。
5. **单次运行**：每组只测了一次（无重复计时），且非隔离环境；耗时用于量级比较，`results/cost/` 提供重复 3 轮、含预热与 p50/p95 的统一对比。
6. **数据口径**：银标准标签（证据可追溯的自动标签）不等同人工标注；BM25 硬负例构造可能利于词法方法；7 条 PerLTQA 候选保留原始 `unknown:` 说话人前缀、119 条 PerLTQA 候选缺 `created_at`（见 §1），均未在本次处理中改动。
7. **分数精度**：分数四舍五入到 8 位小数；余弦计算在 float32 下完成，接近 ±1 的极值可能有 1e-7 量级误差；单条文本完全相同且在同一批次时，自相似为 1（见测试 `test_contriever_identical_texts_cosine_is_one`）。
8. **模型快照固定**：`revision` 固定为下载时的 commit；运行时不访问网络；模型下载时间不计入任何耗时。权重文件仅校验存在性/字节数（BGE-M3 必须恰为 2,271,145,830 字节），未做权重级 sha256。
9. **缓存用途**：`cache/*.npz` 是 `run_dense.py` 的派生缓存（唯一文本 + 归一化 float32 向量），供 `run_cost.py` 复用；正式分数以 `scores_*.json` 为准。
