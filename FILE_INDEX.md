# 文件说明

版本：1.2.0（2026-12-30）。本文件列出仓库中各类文件的位置与用途；结果目录中的同名中间文件按实验批次组织，未逐一展开。

## 顶层

| 文件 | 用途 |
|---|---|
| `README.md` | 项目说明、运行方式、数据与实验设置、主要结果、复现命令与限制 |
| `main.py` | 命令行入口：默认审计 `data/dialog.json` 与 `data/memory.json`，并转发 `ask`、`desktop-ai` 等子命令 |
| `FILE_INDEX.md` | 本文件 |
| `LICENSE` | 代码与原创文档的 MIT 许可 |
| `NOTICE_DATA.md` | LoCoMo、LongMemEval、PerLTQA 的归属、许可与再分发条件 |
| `requirements.txt` | 运行、实验、打包所需的 Python 依赖 |
| `pyproject.toml` | 包信息、pytest 与 ruff 配置 |
| `.gitignore` | 排除虚拟环境、模型、原始数据、缓存、构建目录与发布文件 |

## `app/` 桌面程序

| 文件 | 用途 |
|---|---|
| `app/main.py` | 程序入口；主窗口、菜单、工具栏、七个页签、状态栏、快捷键、帮助入口、截图与自检模式 |
| `app/help.py` | 使用说明与联系方式对话框（`F1`）及可复制的联系邮箱 |
| `app/workers.py` | 实时批量审计后台工作器：逐题审计、暂停/继续/停止、错误报告与断点一致性 |
| `app/backend.py` | 进程内数据访问：读取基准、稠密分数、论文路径，调用审计接口 |
| `app/theme.py` | 浅色 Qt 调色板、样式表与图表配色 |
| `app/widgets.py` | 查询列表、键值行、指标标签与分隔线 |
| `app/dispatch.py` | 将 AI 指令解析结果分发到页签、查询、参数与导出动作 |
| `app/charts.py` | QPainter 图表：预算折线、α×H 热力图、成本—精度散点 |
| `app/views/audit.py` | 审计页：查询筛选、参数、筛选结果、候选表、详情、自定义 JSON、导出 |
| `app/views/realtime.py` | 实时审计页：范围与方法、逐题流式结果、暂停/继续/停止、实时指标与趋势图、CSV 导出 |
| `app/views/compare.py` | 方法比较页：主表、预算曲线、分数据集表、配对检验、预算明细 |
| `app/views/ablation.py` | 参数与成本页：α×H 消融、单因素、关键词变体、成本表与散点 |
| `app/views/data.py` | 数据与标注页：数据概览、标签分布、数据集表、查询浏览器 |
| `app/views/reports.py` | 文档与结果页：文档清单、README 与文件说明、复现状态 |
| `app/views/ai.py` | AI 联动页：桌面 AI 识别、中文指令输入与执行记录 |
| `app/assets/` | 程序图标资源 |

## `src/mia_lite/` 算法库

| 文件 | 用途 |
|---|---|
| `config.py` | 默认配置、配置校验与覆盖 |
| `schema.py` | 输入、候选与审计结果的 JSON 数据结构 |
| `validate.py` | `dialog.json`、`memory.json` 的解析、别名、错误与警告 |
| `text.py` | 文本归一、分词、停用词、数字处理与关键词权重 |
| `timeutil.py` | 时间解析、天数差、时间衰减与异常判断 |
| `token_count.py` | tiktoken 计数与字符估算回退 |
| `scoring.py` | K、T、S 计算、排序与同分规则 |
| `selection.py` | 贪心装入、淘汰原因、B-only 与 B+K 动态规划、贪心与 DP 比较 |
| `bm25.py` | Okapi BM25 |
| `methods.py` | Random、Recency、Keyword、BM25、稠密与 MemAudit-Lite 的统一接口 |
| `metrics.py` | Precision、Recall、nDCG、U、E_rel、I_irr 与 bootstrap 区间 |
| `stats.py` | Wilcoxon、Cliff's δ、rank-biserial、bootstrap 差与 Holm 校正 |
| `audit.py` | 单次审计流程与文件输出 |
| `report.py` | 审计报告 Markdown 与 HTML 渲染 |
| `experiment.py` | 5 折交叉验证、调参、预算与 K 实验、消融与全池 |
| `analysis.py` | 主实验与消融的配对检验汇总 |
| `dense.py` | Contriever 与 BGE-M3 编码、池化、归一化、余弦与覆盖检查 |
| `workbench.py` | 桌面程序使用的进程内查询与审计接口 |
| `desktop_ai.py` | 识别当前桌面 AI 客户端窗口、进程与本机模型服务端口 |
| `assistant.py` | 将中文/英文指令解析为页签、查询、参数、审计与导出动作 |
| `cli.py`、`__main__.py` | 命令行入口：`audit`、`validate`、`demo`、`version` |
| `resources/` | 中英文停用词表与随包 `tiktoken` `cl100k_base` 编码缓存，保证离线精确计数 |

`src/mia_lite/data/`：

| 文件 | 用途 |
|---|---|
| `loaders.py` | 三数据集的读取与字段适配 |
| `chunking.py` | 会话、记忆单元与时间信息切分 |
| `labeling.py` | 0/1/2 银标准标签规则 |
| `benchmark.py` | 主基准、全池、采样与统计构建 |
| `annotation.py` | 盲标队列、加权 κ 与标注辅助 |
| `timeparse.py` | 数据集时间表达式解析 |

## `scripts/` 脚本

| 文件 | 用途 |
|---|---|
| `download_data.py` | 下载公开数据并校验哈希 |
| `build_benchmark.py` | 构建主基准、全池与统计 |
| `run_dense.py` | 编码候选与查询，生成稠密分数 |
| `run_main_experiments.py` | 主实验与交叉验证 |
| `run_ablation.py` | α×H、单因素与关键词变体 |
| `run_fullpool.py` | 千级候选池实验 |
| `run_cost.py` | CPU 成本与 Token 计数测量 |
| `run_stats.py` | 统计检验与汇总 |
| `make_tables.py`、`make_figures.py` | 生成表与图 |
| `build_audit_sample.py` | 生成真实与边缘情形审计样例 |
| `build_report.py` | 由结果与 `reports/论文.md` 生成 HTML、DOCX、PDF 与数据汇总工作簿 |
| `build_dashboard.py` | 生成桌面程序使用的 `results/dashboard.json` |
| `build_exe.py` | 用 PyInstaller 生成目录版程序 `release/MemAudit-Lite/` 与便携压缩包 |
| `build_setup_zip.py` | 生成 `release/MemAudit-Lite-1.2.0-Setup.zip` 安装包 |
| `build_source_zip.py` | 由 Git 跟踪文件与新增未忽略文件生成 `release/MemAudit-Lite-1.2.0-source.zip` 源码包 |
| `installer/` | 安装包内的安装脚本、快捷方式/卸载脚本与安装说明 |
| `run_all.py` | 按顺序执行数据、实验、图、论文与桌面数据步骤 |
| `check_repro.py` | 检查哈希、数量与关键产物一致性 |
| `pdf_utils.py` | PDF 页数与文本检查辅助 |

## `tests/`

| 文件 | 覆盖内容 |
|---|---|
| `test_validation.py`、`test_text.py`、`test_scoring.py`、`test_selection.py` | 校验、预处理、评分、贪心与 DP、淘汰原因 |
| `test_audit.py`、`test_metrics_stats.py`、`test_analysis.py` | 审计、指标、统计、bootstrap 与 Holm |
| `test_experiment.py`、`test_data_pipeline.py` | 实验流程、数据构建、标签、盲标与 κ |
| `test_dense.py` | 稠密编码、池化、归一化与覆盖 |
| `test_desktop.py` | 桌面程序七页签、审计实时重算与暂停、自定义输入、帮助与联系方式、表格与跨页跳转 |
| `test_realtime.py` | 实时工作器暂停/继续/停止/错误处理；实时页运行、暂停、导出与跨页跳转 |
| `test_assistant.py` | 桌面 AI 识别与中文指令解析（含开始/暂停/继续/停止实时审计） |
| `test_dispatch.py` | AI 指令分发：帮助、切页、参数设置、单题审计、导出、实时审计控制与暂停回退 |
| `test_resources.py` | 停用词、随包 tiktoken 缓存、打包资源与依赖元数据检查 |

## `configs/`、`data/` 与 `results/`

- `configs/default.json`：默认 α=0.8、H=30、B=200、K=10、tiktoken `cl100k_base`。
- `data/raw/`：原始公开数据，不收入版本库；`README.md` 给出下载方式。
- `data/processed/`：`benchmark_primary.jsonl`（200×20）、`benchmark_full.jsonl`（全池，未入库）、`benchmark_stats.json`、`composition.*`。
- `data/labels/`：银标准标签、盲标队列与标注模板。
- `data/manifests/`：数据来源、许可、哈希与构建记录。
- `data/dialog.json`、`data/memory.json`：可直接运行的对话与记忆示例（`python main.py` 默认输入）。
- `data/samples/`：自定义审计输入示例。
- `results/main/`：主实验逐查询结果、汇总、折参数与调参网格。
- `results/ablation/`、`results/sensitivity/`：α×H、单因素、关键词变体、预算与 K 敏感性。
- `results/fullpool/`：全池实验。
- `results/dense/`：稠密分数、摘要与覆盖检查。
- `results/cost/`：成本逐次运行、汇总、环境与 Token 计数比较。
- `results/stats/`：Wilcoxon、bootstrap 区间与 Holm 校正结果。
- `results/tables/`、`results/figures/`：报告表与图。
- `results/benchmark/`：基准构建统计。
- `results/report/`：JUnit、测试摘要、覆盖率与 lint。
- `results/audit_demo/`、`results/audit_demo_edge/`：审计样例输出。
- `results/dashboard.json`：桌面程序数据文件。

## `docs/`

| 文件 | 内容 |
|---|---|
| `00_项目清单.md` | 研究任务与完成情况 |
| `01_范围与需求.md` | 课题范围、需求与边界 |
| `02_系统设计与契约.md` | 系统结构、输入输出契约与模块说明 |
| `03_标注手册.md` | 0/1/2 标签定义、双人标注、仲裁与 κ |
| `04_实验方案.md` | 研究问题、数据、对照、指标、交叉验证与统计方案 |
| `05_可用性研究方案.md` | 可用性任务、SUS/NASA-TLX 与访谈方案（未实施） |
| `06_质量与复现清单.md` | 完成情况、质量检查、成本与限制 |
| `07_数据许可与伦理.md` | 数据许可、归属与使用边界 |
| `08_过程日志.md` | 数据、实现与实验中的决定和偏差记录 |
| `09_成本测评说明.md` | 计时口径、组件与结果解释 |
| `10_桌面应用设计.md` | 桌面程序七个页签、实时审计与暂停语义、帮助与联系方式的说明 |

## `reports/` 与 `release/`

- `reports/论文.*`：论文的 PDF、DOCX、HTML 与 Markdown 源文件。
- `reports/审计报告样例*`：真实查询与边缘情形审计样例。
- `reports/实验数据汇总.xlsx`：多工作表数据汇总。
- `reports/项目清单.md`、`质量与复现清单.md`、`标注手册.md`：与 `docs/` 对应的副本。
- `reports/文档索引.md`：`reports/` 目录说明。
- `reports/figures/`、`reports/screenshots/`：实验图与八张程序界面截图（含实时审计暂停状态）。
- `reports/_reference.docx`：DOCX 转换模板。
- `release/MemAudit-Lite-1.2.0-Setup.zip`：Windows 安装包，安装目录版程序并创建桌面、开始菜单快捷方式。
- `release/MemAudit-Lite/`：目录版程序（`MemAudit-Lite.exe` 与运行库、数据文件）。
- `release/MemAudit-Lite-1.2.0-win64.zip`：便携目录版压缩包，解压后运行 `启动 MemAudit-Lite.bat` 或 `MemAudit-Lite/MemAudit-Lite.exe`。
- `release/MemAudit-Lite-1.2.0-source.zip`：源码包。
