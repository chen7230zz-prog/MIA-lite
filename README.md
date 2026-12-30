# MemAudit-Lite：大语言模型对话系统记忆注入审计工具设计与实现

MemAudit-Lite 是一个离线审计与评测工具，用于记录对话记忆候选的评分构成、Token 消耗、排序位置、入选状态与淘汰原因。仓库包含桌面程序、算法库、三数据集评测基准、对照实验、统计结果、论文与复现脚本。

工具使用关键词重叠与时间衰减的复合评分对候选记忆排序，在 Token 预算和条数上限下执行贪心装入，并为每条候选记录评分构成、Token 消耗、排名、入选或淘汰原因。程序为 PySide6 桌面应用，不启动 Web 服务，不调用在线模型。所有审计入口均实时刷新：单题审计在参数或查询变化后立即重算并可暂停/继续自动重算；批量审计逐题流式运行，可随时暂停、继续或停止。

## 1. 运行

Windows 10/11 x64 可从 [Release v1.2.0](https://github.com/chen7230zz-prog/MemAudit-Lite/releases/tag/v1.2.0) 下载 `MemAudit-Lite-1.2.0-Setup.zip`，也可使用本仓库 `release/` 下的同名文件；完整解压后双击 `安装 MemAudit-Lite.bat`，脚本会把程序安装到当前用户目录并创建桌面与开始菜单快捷方式，随后自动启动。便携包 `MemAudit-Lite-1.2.0-win64.zip` 解压后，双击 `启动 MemAudit-Lite.bat` 或 `MemAudit-Lite/MemAudit-Lite.exe` 即可运行，无需安装 Python。程序以目录版分发，`MemAudit-Lite.exe` 依赖同目录下的运行库与数据文件；首次启动若被 SmartScreen 提示，核对文件来源后选择“更多信息 → 仍要运行”。GitHub 上的 [Release v1.1.0](https://github.com/chen7230zz-prog/MemAudit-Lite/releases/tag/v1.1.0) 为上一版本快照。

从源码运行需要 Python 3.11 或更高版本（本机实测 3.12.14）。首次使用先建虚拟环境并安装依赖（`main.py` 默认审计 `data/dialog.json` 与 `data/memory.json`）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py desktop-ai
.\.venv\Scripts\python.exe -m app.main
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\check_repro.py
.\.venv\Scripts\python.exe scripts\build_exe.py --clean
```

依赖与版本见 `requirements.txt` 和 `results/cost/environment.json`。实验环境为 Python 3.12.14、PySide6 6.12.1、PyInstaller 6.22.3、CPU PyTorch 2.16.0。

`main.py` 默认输出 `reports/audit_report.md` 与 `reports/audit_result.json`。加 `--reject-data-anomalies` 可启用严格模式，把时间异常候选记为 `data_anomaly`；主实验默认不启用该选项。`python main.py desktop-ai` 查看当前桌面 AI 检测结果，`python main.py ask "用 BM25，预算 300，审计 lme_0001"` 可用自然语言指令直接执行审计。

## 2. 程序界面

主窗口采用 Qt 标准布局：菜单栏、工具栏、七个页签和状态栏。帮助菜单提供“使用说明与联系方式…”（`F1`）、README、文件说明与关于；关于与使用说明中显示联系方式 `chen7230zz@gmail.com`。

| 页签 | 内容 |
|---|---|
| 审计 | 200 题查询列表与筛选；方法、预算 B、条数 K、α、H 调整后立即重算，并可暂停/继续实时重算；候选表；评分构成、Token、关键词、时间、银标准标签与 DP 参照；导出 Markdown/HTML；打开自定义 `dialog.json` 与 `memory.json` |
| 实时审计 | 全部基准、快速预览或单数据集范围；逐题流式审计；已审计数、均值指标、平均 Token、平均耗时与错误数；累计指标曲线与逐题耗时曲线；暂停/继续/停止/清空；结果表双击跳转审计页；导出 CSV |
| 方法比较 | 7 种方法的 nDCG@10、Recall@10、Precision@10 等指标；预算敏感性曲线；分数据集结果；Wilcoxon 配对检验与 Holm 校正 |
| 参数与成本 | α×H 网格消融、单因素对照、关键词变体；CPU 运行成本表与成本—精度散点 |
| 数据与标注 | 数据集构成、候选池规模、0/1/2 标签分布、查询浏览器 |
| 文档与结果 | 论文与数据文件清单；文件说明与 README；测试与复现状态 |
| AI 联动 | 识别当前桌面 AI 客户端与本地模型服务；用中文指令实时切换页签、选择查询、设置方法/B/K/α/H、开始/暂停/继续/停止实时审计、审计与导出 |

快捷键：`Ctrl+O` 打开输入文件，`Ctrl+E` 导出当前审计，`Ctrl+1`–`Ctrl+7` 切换页签，`F1` 打开使用说明，`Ctrl+Q` 退出。

### 实时审计与暂停

- 单题审计页没有“运行”按钮：调整方法、B、K、α、H 或切换查询后立即重算。点击“暂停实时重算”可冻结自动刷新；暂停期间更改参数或切换查询会被挂起，点击“继续实时重算”后一次性应用。
- “实时审计”页按范围逐题运行并流式更新。点击“开始实时审计”后，每完成一题即写入结果表并刷新汇总指标、累计 nDCG@K / Recall@K / 预算利用率曲线与逐题耗时曲线；通过“节流间隔”可观察过程（默认 150 ms，0 表示连续运行）。
- 点击“暂停”可随时冻结队列：指令立即生效，当前题完成后不再取下一题，进度、指标与已完成结果保持不变；点击“继续”从断点恢复；点击“停止”结束本批次并保留已完成结果；点击“清空”重置当前批次。暂停/停止均为合作式边界，保证已输出结果与断点一致、可复现。
- 实时结果表双击或“查看所选”可跳到审计页查看该题完整候选与淘汰原因；“导出 CSV”保存逐题指标。

## 3. 数据与实验设置

| 数据集 | 文件 | 许可 |
|---|---|---|
| LoCoMo | `locomo10.json` | CC BY-NC 4.0 |
| LongMemEval-S | `longmemeval_s_cleaned.json` | MIT |
| PerLTQA v2 | `perltmem_en_v2.json`、`perltqa_en_v2.json` | CC BY-NC 4.0 |

主基准共 200 题（LoCoMo 50、LongMemEval-S 100、PerLTQA v2 50），每题 20 条候选，共 4,000 对；各题完整候选池为 232–2,308 条，全池共 260,690 对。标签采用证据可追溯的银标准：`evidence_grounded_silver_v1`，0/1/2 的数量为 2,728/533/739。主集 20 条由直接证据、同会话上下文、BM25 高排名负例与随机候选组成。

对照方法为 Random、Recency、Keyword、BM25、Contriever、BGE-M3 与 MemAudit-Lite。主实验使用 5 折交叉验证，MemAudit-Lite 与 BM25 的参数只在训练折选择；评价指标包括 Precision@10、Recall@10、nDCG@10（定义见论文）、预算利用率、相关记忆淘汰率和不相关入选比例。统计检验为双侧 Wilcoxon 符号秩检验、Cliff's δ、1,000 次 bootstrap 95% 置信区间与 Holm 校正。

## 4. 主要结果（B=200，K=10，n=200）

| 方法 | nDCG@10 | Recall@10 | Precision@10 |
|---|---:|---:|---:|
| BGE-M3 | 0.635 ± 0.214 | 0.503 ± 0.242 | 0.661 ± 0.290 |
| Contriever | 0.572 ± 0.222 | 0.483 ± 0.244 | 0.646 ± 0.300 |
| BM25 | 0.441 ± 0.291 | 0.319 ± 0.257 | 0.442 ± 0.297 |
| MemAudit-Lite | 0.437 ± 0.258 | 0.343 ± 0.253 | 0.483 ± 0.307 |
| Keyword | 0.419 ± 0.251 | 0.331 ± 0.260 | 0.471 ± 0.317 |
| Random | 0.226 ± 0.080 | 0.254 ± 0.153 | 0.332 ± 0.164 |
| Recency | 0.169 ± 0.230 | 0.179 ± 0.213 | 0.304 ± 0.349 |

- 稠密检索的 nDCG@10 高于 MemAudit-Lite：BGE-M3 高 0.197，Contriever 高 0.134（Holm p<0.001）。
- MemAudit-Lite 与 BM25 的主集 nDCG@10 差异不显著（Holm p=0.497）。在 LongMemEval-S 上 MemAudit-Lite 为 0.493，高于 BM25 的 0.440；在 PerLTQA（0.322 对 0.431）和千级全池（0.308 对 0.385）上低于 BM25。
- CPU 上 MemAudit-Lite 评分与装入约 0.98 ms/查询；BM25 约 0.82 ms；Contriever 与 BGE-M3 缓存语料在线查询约 21.5 ms 与 70.0 ms，冷启动摊销约 2.38 s 与 2.49 s。完整审计约 25.5 ms。
- 贪心装入相对评分目标的 DP 参照，平均损失 5.63%，中位 0.11%，P95 20.70%，Jaccard 0.649。DP 最优仅针对给定评分。
- α×H 消融中 α=0.9、H=7 的 nDCG@10 为 0.439；IDF 与长度归一变体为 0.447，该变体为探索性结果，未做交叉验证和全池验证。

上述结果来自 `results/` 下的脚本输出。方法、数据构造、统计表、效度威胁与限制见 [reports/论文.pdf](reports/论文.pdf)。

## 5. 复现

```powershell
. .\.venv\Scripts\Activate.ps1
python scripts\download_data.py          # 首次使用：下载并校验原始数据
python scripts\run_all.py --skip-download # 已准备原始数据；未放置稠密模型时加 --skip-dense
python scripts\check_repro.py
```

`run_all.py` 现在会先用 pytest（含覆盖率与 JUnit）运行测试，再生成论文与桌面数据，最后在完整运行（非 `--quick`/`--limit`）时执行 `check_repro.py`；测试失败会使流程返回非零。当前检查结果：pytest 139 项通过，覆盖率 79.7%，`check_repro.py` 31/31。

`run_all.py --skip-download` 依次处理数据构建、稠密分数、主实验、消融、全池、成本、统计、图表、测试、论文和桌面数据。原始数据与模型权重因体积较大未收入仓库：`python scripts/download_data.py` 可获取数据并校验哈希；稠密模型需按 `results/dense/README.md` 放置在 `models/` 下，否则请使用 `--skip-dense`（会跳过稠密编码与成本步骤）。随机种子、文件哈希与运行清单记录在 `data/manifests/` 与 `results/main/`、`results/fullpool/` 的 `run_manifest.json`；其他结果目录见各自摘要文件。

## 6. 目录

```
app/          PySide6 桌面程序（入口、帮助、后台工作器、主题、表格、图表与七个页签）
src/mia_lite/ 算法库：校验、分词、评分、装入、DP、BM25、审计、指标、统计、稠密、实验与数据管线
scripts/      数据构建、实验、绘图、论文、程序打包与一致性检查
tests/        pytest 测试
data/         处理后的基准、标签、清单与样例；raw/ 不入库
results/      main、ablation、fullpool、dense、cost、stats、tables、figures 与 dashboard.json
docs/         范围与需求、系统设计、标注手册、实验方案、可用性方案、质量检查、许可与实现记录
reports/      论文（PDF/DOCX/HTML/MD）、审计报告样例、数据汇总、截图与文档索引
release/      v1.2.0 安装包、目录版程序、便携与源码压缩包
```

逐项说明见 [FILE_INDEX.md](FILE_INDEX.md)。

## 7. 限制

1. 主实验标签是依据证据文本构造的银标准标签；尚未实施双人独立标注、仲裁和加权 κ 检验。人工标注协议见 `docs/03_标注手册.md`，盲标队列与 κ 工具已提供。
2. 未招募可用性研究被试，未采集 SUS、NASA-TLX、完成时间与正确率；研究方案见 `docs/05_可用性研究方案.md`。
3. 实验在单台 CPU 机器上完成，未测量 GPU 显存与 GPU 延迟；稠密方法的成本结论限于缓存语料、20 条候选的场景。
4. 全池实验只运行了词法方法。主集 20 条包含 BM25 高排名负例，可能对词法方法有利。
5. 研究结论与限制的完整讨论见 [reports/论文.pdf](reports/论文.pdf)。

## 8. 帮助与联系方式

程序内“帮助 → 使用说明与联系方式…”（`F1`）提供单题实时审计、批量实时审计与暂停/继续/停止、导出、页签功能、快捷键与反馈方式；帮助菜单已移除论文入口。关于对话框同样显示联系方式，便于离线环境查阅。

使用问题、缺陷反馈、合作或引用交流请联系：**chen7230zz@gmail.com**。反馈时请附操作步骤、页签、输入文件类型以及方法、B、K、α、H 与 Token 计数器设置（无需发送敏感内容）。

## 9. 许可与引用

代码与原创文档采用 MIT 许可，见 `LICENSE`。LoCoMo、LongMemEval、PerLTQA 的归属、许可与再分发条件见 `NOTICE_DATA.md`；使用本仓库的数据或对照结果时，请同时引用相应数据集与检索方法原文。

仓库：https://github.com/chen7230zz-prog/MemAudit-Lite
