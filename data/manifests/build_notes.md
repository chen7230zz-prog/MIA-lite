# 基准构建笔记（build notes）

> 文件：`data/manifests/build_notes.md`；对应构建：**2026-12-29**，seed `20261229`，tokenizer `tiktoken/cl100k_base`，chunk `target_tokens=64`。  
> 生成命令：`python scripts/build_benchmark.py`（项目 venv；无需网络，只读 `data/raw/`）。  
> 本文件是人工维护的决策/偏差说明；机器可读的完整统计见 `data/processed/benchmark_stats.json`，输出/原始文件哈希见 `data/manifests/build_manifest.json`，许可/来源见 `data/manifests/datasets.json`。

## 1. 关键结果（已验证）

| 文件 | 规模 | SHA-256 |
|---|---|---|
| `data/processed/benchmark_primary.jsonl` | 200 查询 × 20 候选 = 4000 对 | `7d94d9f21a65e79b06518cb576da03569a432911a25983fcf52812cfcb209c61` |
| `data/processed/benchmark_full.jsonl` | 200 查询，260,690 对（每查询 232–2,308 候选） | `6f5f58807d9b7949b3e0aefa1083b64626ff6df1cc01e652d335a8b19d819bc5` |
| `data/labels/annotation_queue.jsonl` | 200 查询 × 20 候选（盲标、打乱） | `ed424059d266776ad49bdeb4fa6a137748243c43fb6b69236173c65f18367cfa` |
| `data/labels/silver_labels.csv` | 4000 行（银标准对照） | `1b764db6e2c2c3e068c63a7097fa744897d37c16c32f84a2642b6cebfaf1c734` |
| `data/labels/annotation_template.csv` | 4000 行（A/B 录入，空白） | `4e1d6b60bf8afda2866180c30e51b3cc098a2cd210a6f5ff043d85484c17f6c2` |

> `benchmark_stats.json`、`composition.csv/.md`、`datasets.json`、`build_manifest.json` 的 SHA-256 以 `data/manifests/build_manifest.json` 为准（构建后自动计算）。主集/全池/标注队列/CSV 的内容在“补充数据质量说明、重算统计”时保持不变；若重跑后上述哈希变化，以 `build_manifest.json` 为准并同步更新本表。

**组成**：

- 数据集：LongMemEval-S 100 + LoCoMo 50 + PerLTQA v2 50 = 200。
- LongMemEval 配额：temporal-reasoning 27 / multi-session 27 / knowledge-update 15 / single-session-user 14 / single-session-assistant 11 / single-session-preference 6。
- PerLTQA 配额：profile 12 / social_relationship 9 / events 17 / dialogues 12；30 个角色覆盖（每角色 ≤2 题）。
- LoCoMo：10 段对话各 5 题；仅 category 1–4 且有可解析证据题；category 5（adversarial）排除。
- 候选池：总体 min/mean/median/max = 232 / 1303.45 / 1276.5 / 2308；LongMemEval 2091–2308；LoCoMo 232–430；PerLTQA 268–453（入选角色）。**全部 200 查询 ≥ 200**，无池大小偏差。
- 主集标签（银标准）：`0` 2728 / `1` 533 / `2` 739；每查询 ≥1 条 `label=2`；无全 `label=2` 查询（`queries_all_rel2=0`）。
- 全池标签（银标准）：`0` 248,054 / `1` 11,897 / `2` 739。
- 主集构造实测：全部 `rel=2` 739（无截断）、`rel=1` 533、BM25 硬负例 989、随机补充 1739、回退 0；合计 4000。
  - 3 个查询（`lme_0046`、`lme_0095`、`perltqa_0004`）因 `rel=2`（17 条）+ `rel=1`（3 条）已填满 20 槽，没有 BM25/随机负例；这是配方结果，非数据缺失。
  - 2 个查询（`lme_0033`、`locomo_0010`）选入了 BM25 零分候选（正分 `rel=0` 不足 5 条），已在 `benchmark_stats.json` 记录。
  - `answer_session_fallback` 在主集与全池均为 **0**（见下）。

## 2. 关键决策

1. **LongMemEval 主集准入（较契约 4.3 的抽样收紧，已与负责人确认）**  
   - 原始 500 题中，21 题没有任何 `has_answer=true` turn；另有 41 题只有部分 `answer_session_ids` 含标记。  
   - 主集只从“`answer_session_ids` 中每个会话都至少含一个 `has_answer=true` turn”的 **438** 题中按 `question_type` 配额抽取 100 题；排除 62 题（21 + 41）。  
   - 契约中的 `answer_session_fallback` 标签规则**仍保留在代码与测试中**（`label_longmemeval`；用于全池稳健性/未来扩展），但因准入规则，200 道入选题中不出现（主集/全池候选均为 0）。
   - 理由：避免“部分 answer session 无标记 → 整个会话 rel=2”导致的全 rel=2 查询与标签歧义（此前有 5 个此类查询）。
2. **主集 20 候选配方**（与契约 4.4 一致）：全部 `rel=2`（≤20 截断）→ 至多 3 条 `rel=1`（按 `memory_id` 排序后等距取）→ BM25 top-5 `rel=0` 硬负例（`k1=1.5, b=0.75`，`query_keywords(question)` 对 `tokenize(text)`）→ 固定种子随机 `rel=0` 补足。输出按 `memory_id` 升序；选择分量记录在每查询 `selection` 与 `benchmark_stats.json`。
3. **盲标队列**：候选顺序用固定种子打乱；隐藏 `answer`、`label`、`label_reason`、`gold_evidence`、`session_id`、`source_ids`、`evidence_raw`、`reference_memory_raw`。`memory_id` 保留用于与 `silver_labels.csv`/模板对齐；其编码（会话/块）不代表证据，已在手册说明。
4. **PerLTQA**：
   - `profile` / `social_relationship` / `events` 正文块 + `event_summary` / `dialogues` 块；`profile_description` 不作候选（无 QA 引用）。
   - 3 个角色的 `social_relationship` 以 Python-repr 字符串存储（上游序列化问题），用 `ast.literal_eval` 安全解析（各 9 条关系）。
   - `Reference Memory` 无法映射到现有记忆单元的 QA 不进入抽样：Cao Lili 的 7 条 events（`25_0_2` 不存在）、Yang Wei 的 4 条 social（`8_2` 不存在）。
   - 角色排除：`dragon beautiful`（32 个 QA 角色之一，但 `perltmem_en_v2.json` 无记录）；`Chen Zhi`（候选池在 64/48/36/32 下分别为 35/38/44/46，均 <200）。最终 30 个可用角色全部覆盖（50 题，每角色 ≤2）。
   - 时间：事件 `Creation Time` 仅月/年时按期间首日归一化并记录 `creation_time_precision`；叙述性/不可解析值 → `created_at=null`；4 个畸形对话时间戳（`20XX-...`/`YYYY-...`）→ `null`；不推测日期。时间基准 = 该角色所有可解析事件/对话时间最大值 + 1 天。
5. **LoCoMo**：
   - 证据字段含畸形字符串（如 `D8:6; D9:17`、`D:11:26`、`D 4`）；用正则拆分/规范化，丢弃无法解析或不存在的 `dia_id`；仅当 ≥1 个证据 `dia_id` 可解析到实际 turn 时该题可抽样。因此 conv-26 的 2 道 category-3 题与 conv-50 的 2 道 category-3 题（无证据）不参与抽样。
   - 时间基准 = 对话中最后一个 `session_<n>_date_time`（含无已发布 turn 的仅日期会话，如 conv-26 的 session_35）+ 1 天。
   - **不访问/不下载图片**：仅使用文本 turn、`dia_id`、`evidence`、`category`、session 时间。
6. **PerLTQA `unknown:` 说话人（原始数据缺陷，保留原样不重建）**：部分原始对话 turn 的说话人字段为空（行以 `: ` 开头；全库共 984 行，涉及 27 个角色），`parse_speaker_line` 将其映射为字面 `unknown`，候选文本出现 `unknown: : <内容>`；若分块从长 turn 的句中开始（按句切分后），则出现单冒号 `unknown: <内容>`。当前构建：主集 **7** 条（`perltqa_0037` 1 条、`perltqa_0049` 6 条，均为 `unknown: : `）；全池 **251** 条 = 224 条 `unknown: : ` + 27 条单冒号 `unknown: `（涉及 `perltqa_0030/0037/0047/0048/0049/0050`）。内容与标签不受影响（标签按对话/事件父键），未臆造说话人。全池 `lme_0084` 文本中另有 1 处 `explore the unknown:` 属正文，非解析产物（不计入 251）。
7. **统计与可复现**：所有随机性来自 `random.Random("mia-lite:<seed>:<stage>:<id>")`；数据产物不写墙钟时间；同 raw 文件重建应逐字节一致（`tests/test_data_pipeline.py` 对 LoCoMo + 主集/队列做确定性重建校验）。`benchmark_stats.json` 记录 raw 文件 SHA-256、seed、chunk 参数、选择配方、抽样配额、偏差与 caveats。

## 3. 偏差登记（deviations）

`benchmark_stats.json → deviations` 共 3 条，均来自 PerLTQA 角色排除：

1. `perltqa/Chen Zhi`：`candidate_pool_below_min_at_default_target` → 依次尝试 48/36/32（35→38→44→46），仍 <200 → `rechunked_with_target_32`（随后排除）。
2. `perltqa/Chen Zhi`：`candidate_pool_below_min_after_fallback` → `excluded_from_sampling`。
3. `perltqa/dragon beautiful`：`no_memory_record_in_perltmem_en_v2` → `excluded_from_sampling`。

- **切块回退偏差为 0**：所有入选查询/字符在 target=64 时池已 ≥200（LoCoMo 最小 232；LongMemEval 最小 2091；PerLTQA 入选最小 268），无需降到 48/36/32。
- 与契约“50 题跨 32 角色”的偏差：实际覆盖 **30/32** 个 QA 角色（`dragon beautiful` 无记忆；`Chen Zhi` 池 <200），已在 `sampling.perltqa` 与 caveats 中记录；配额（12/9/17/12、每角色 ≤2）精确满足。
- 与契约 4.3 的 LongMemEval 抽样偏差：按负责人确认，主集仅从 438 题中抽取（排除 21 无标记 + 41 部分标记）；`answer_session_fallback` 仍保留在代码/测试中。`n_excluded_no_turn_marker=21`、`n_excluded_unmarked_answer_session=41`、`n_excluded_total=62`、`n_eligible=438` 均写入 stats。
- LoCoMo 4 道无证据 category-3 题未进入抽样（属于契约“无证据题排除”）；malformed evidence 的规范化不改变可解析证据集合。

## 4. 已知限制（caveats，详见 stats）

- 标签为证据可追溯**银标准**，非人工标注；本阶段无人工 κ；`docs/03_标注手册.md` 定义双标/仲裁/加权 κ（二次加权，阈值 0.70）流程；空模板上不得报告 κ。
- 主集含 BM25 硬负例（最多 5/20），可能相对有利于词法方法；全池对照用于稳健性检查。
- `rel=2` 在块粒度上定义：长答案 turn 被切到多块时，每块都含答案片段 → 多条 `rel=2`；同 answer session 的其他块为 `rel=1`（LongMemEval）/同证据 session 为 `rel=1`（LoCoMo）。
- `lme_0033`、`locomo_0010` 含 BM25 零分入选；`lme_0046`、`lme_0095`、`perltqa_0004` 无 BM25 负例（槽位被 rel=2+rel=1 填满）。
- `memory_id` 编码会话/块/父键，可能被标注员用于推断分组（队列已打乱，且答案/证据不可见）；人工阶段可另做不透明重新编号（手册已说明）。
- PerLTQA `unknown:` 说话人文本（见上）。
- LongMemEval 的 `question_date` 与 `haystack_dates` 均为 UTC 朴素时间，本基准按契约统一解释为 UTC；PerLTQA 粗粒度日期归一化可能使时间衰减略有偏差（精度写入 metadata）。
- 许可：LoCoMo / PerLTQA 为 CC BY-NC 4.0（非商业）；LongMemEval 为 MIT（HF 数据卡，经镜像核验）；详见 `docs/07_数据许可与伦理.md` 与 `data/manifests/datasets.json`。

## 5. 验证

```powershell
# 从原始文件重建（约 55 秒，tiktoken 本地编码；不联网）
$env:PYTHONPATH='E:\毕业论文\程序\src'
.\.venv\Scripts\python.exe scripts/build_benchmark.py

# 数据管线测试（无网络；合成夹具 + 构建产物校验）
.\.venv\Scripts\python.exe -m pytest tests/test_data_pipeline.py -q
```

测试覆盖：时间解析（UTC/粗粒度/畸形值）、切块不变量与确定性、三数据集标签规则（含 LongMemEval fallback 合成用例）、主集配方（全部 rel=2 / 等距 rel=1 / BM25 top-5 / 随机补足 / 截断）、加权 Cohen's κ 已知值（二次 0.75、线性 0.625、未加权 0.5）、仲裁与 CSV 录入、盲标队列（无标签/证据/答案；打乱）、主集 200×20、全池 ≥200 且主集为带标签子集、统计/哈希/许可清单一致性、银标准 CSV 与模板对齐、真实 LoCoMo 与主集的确定性重建。

## 6. 复现与核查入口

- 机器可读统计：`data/processed/benchmark_stats.json`（`per_query` 给出 200 题逐题池大小、标签分布、选择分量；`caveats`、`deviations`、`data_quality`）。
- 组成表：`data/processed/composition.csv` / `composition.md`。
- 输出与原始文件哈希：`data/manifests/build_manifest.json`；来源/许可：`data/manifests/datasets.json`；许可证据：`data/manifests/license_evidence/`。
- 契约：`docs/02_系统设计与契约.md` 第 4 节；标注协议：`docs/03_标注手册.md`；许可与伦理：`docs/07_数据许可与伦理.md`。
