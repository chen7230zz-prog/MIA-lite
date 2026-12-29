# 文件地图（FILE_INDEX）

> 目的：让每个文件“一眼看懂是干什么的”。按目录分类；新增文件请同步更新本表。  
> 版本：1.1.0（桌面应用版）｜ 2026-12-29

## 0. 一分钟导航

| 我想…… | 去看 |
|---|---|
| 直接运行程序 | `release/MIA-lite.exe`（双击；无 HTTP、无浏览器） |
| 看研究结论/过程 | `reports/过程报告.pdf`（27 页）；`reports/交付说明.md` |
| 看审计长什么样 | `reports/审计报告样例.pdf` / `reports/审计报告样例.html` |
| 看界面截图 | `reports/screenshots/`（`01_audit.png` … `05_reports.png`） |
| 跑代码/复现 | `README.md` §6；`scripts/run_all.py`；`scripts/check_repro.py` |
| 看数据怎么构造 | `docs/02_系统设计与契约.md` §4；`data/processed/benchmark_stats.json` |
| 看标注怎么标 | `docs/03_标注手册.md`；`data/labels/` |
| 看设计参考与改动 | `docs/10_桌面应用设计.md` |
| 看每个实验数字 | `results/main/`、`results/ablation/`、`results/fullpool/`、`results/cost/`、`results/stats/` |
| 看文件许可 | `LICENSE`（代码 MIT）；`NOTICE_DATA.md`（数据） |

## 1. 顶层文件

| 文件 | 作用 |
|---|---|
| `README.md` | 项目总览、直接运行方式、关键结果、目录、复现命令、边界声明 |
| `FILE_INDEX.md` | 本文件：逐文件用途索引 |
| `LICENSE` | 代码与原创文档的 MIT 许可（数据另有条款） |
| `NOTICE_DATA.md` | LoCoMo / LongMemEval / PerLTQA 的许可、归属与再分发约束 |
| `requirements.txt` | 运行/复现/打包依赖（含 PySide6、PyInstaller、torch CPU 等） |
| `pyproject.toml` | 包元数据、pytest/ruff 配置 |
| `.gitignore` | 排除 `.venv`、`models`、`data/raw`、缓存、构建产物、exe 等大文件 |
| `release/MIA-lite.exe` | **最终 Windows 单文件桌面程序**（双击使用；GitHub Release 资产） |
| `release/MIA-lite-1.1.0-win64.zip` | exe + 快速开始/README/交付说明打包（GitHub Release 资产） |
| `release/MIA-lite-1.1.0-source.zip` | 全部 tracked 源文件/报告/结果的压缩包（GitHub Release 资产/手动上传备选） |
| `configs/default.json` | 核心默认配置（α=0.8、H=30、B=200、K=10、tiktoken cl100k_base） |

## 2. `app/`：桌面应用（PySide6，无 HTTP）

| 文件 | 作用 |
|---|---|
| `app/__init__.py` | 应用版本常量（1.1.0） |
| `app/main.py` | 应用入口；主窗口、深色侧栏、菜单、5 视图切换、快捷键、`--smoke`/`--screenshot-dir` 模式 |
| `app/backend.py` | 进程内数据访问；读取 dashboard/基准/报告路径；不经过任何网络/HTTP |
| `app/theme.py` | 颜色令牌、QSS、Fusion 主题、图表方法配色（深侧栏/浅工作区/单蓝强调） |
| `app/widgets.py` | 可复用控件：`Metric`、`Pill`、`QueryList` 自定义 Delegate、`KV`、分隔线等 |
| `app/icons.py` | 内联 SVG 线性图标（audit/compare/ablation/data/reports/search/open/export…） |
| `app/charts.py` | QPainter 自绘图表：`LineChart`（预算曲线+CI）、`HeatmapChart`（α×H）、`ScatterChart`（成本—精度，对数 x） |
| `app/assets/mia-lite.ico` | 应用/exe 图标（多尺寸） |
| `app/assets/mia-lite.png` | 应用图标 PNG（侧栏/窗口用） |
| `app/views/__init__.py` | 视图包标记 |
| `app/views/audit.py` | **审计工作台**：200 题查询列表/搜索/数据集筛选；方法、B/K/α/H 实时重算；指标/预算条/5 类原因；候选表；右侧详情（评分拆解、Token、年龄、来源、淘汰理由、DP）；MD/HTML 导出；自定义 JSON 审计 |
| `app/views/compare.py` | **方法对照**：7 方法排行榜；预算曲线（指标可切换）；分数据集表；配对检验（数据集/指标筛选，Holm 校正）；预算明细 |
| `app/views/ablation.py` | **消融与成本**：α×H 热力图 + 最佳/极差/方差 + 单因素对照 + 关键词变体；成本表 + 成本—精度散点 + 环境/Token 口径 |
| `app/views/data.py` | **数据与标注**：200 题/4,000 对/3 数据集/全池指标；数据集表；标签堆叠条与银标准标签披露；查询浏览器（搜索/筛选/跳转审计） |
| `app/views/reports.py` | **报告与交付**：20 个文档存在性检查/打开；文件地图/README 内嵌；测试/覆盖率/数据快照；打开项目目录/README/FILE_INDEX |

## 3. `src/mia_lite/`：核心库

| 文件 | 作用 |
|---|---|
| `__init__.py` | 包版本（1.0.0 核心） |
| `__main__.py` | `python -m mia_lite` 入口 |
| `cli.py` | 命令行：`audit` / `validate` / `demo` / `version` |
| `config.py` | 配置 dataclass、默认值、JSON 加载、CLI override、校验 |
| `schema.py` | 输入/候选/审计结果数据契约、JSON 序列化 |
| `validate.py` | `dialog.json`/`memory.json` 解析、别名、fatal error vs warning、SHA-256 |
| `text.py` | NFKC、中英文分词、停用词、数字归一、K_i/IDF/IDF+长度关键词分 |
| `timeutil.py` | ISO 时间解析、年龄（天）、`T_i=2^{-d/H}`、时间异常 |
| `token_count.py` | tiktoken cl100k_base 与明确标注的字符估算回退 |
| `scoring.py` | 式(1)-(3)：K/T/S、排序、同分规则、空查询/时间异常标记 |
| `selection.py` | 贪心装入、5 类原因、汇总；B-only 与 B+K 精确 0-1 DP；贪心-DP 对比 |
| `bm25.py` | Okapi BM25（正 IDF、k1/b） |
| `methods.py` | 方法注册与评分适配：Random/Recency/Keyword/BM25/Dense/MIA |
| `metrics.py` | Precision@K、Recall@K、nDCG@K、U、E_rel、I_irr；bootstrap CI |
| `stats.py` | 配对 Wilcoxon、Cliff's δ、rank-biserial、bootstrap 差 CI、Holm |
| `audit.py` | 审计管线：校验→评分→装入→DP→报告；输出 JSON/CSV/MD/HTML/manifest |
| `report.py` | 审计报告 Markdown/HTML 渲染（运行信息、概览、入选/淘汰表、规则、DP、异常、复现、边界） |
| `experiment.py` | 5 折主实验、训练折调参、预算/K 敏感性、消融、全池 |
| `analysis.py` | 主/预算/K 配对检验与 Holm 汇总 |
| `dense.py` | Contriever/BGE-M3 本地编码、pooling、L2、余弦、覆盖校验 |
| `workbench.py` | 桌面应用服务层：加载 dashboard/基准/稠密分数，进程内运行审计/自定义审计（无 HTTP） |

### 3.1 `src/mia_lite/data/`：三数据集数据管线

| 文件 | 作用 |
|---|---|
| `__init__.py` | 数据子包导出（加载/切分/标签/标注） |
| `timeparse.py` | LoCoMo/LongMemEval/PerLTQA 日期格式解析，统一 UTC ISO |
| `loaders.py` | 三个原始数据集的加载与规范化（含 LoCoMo evidence 规范化、PerLTQA social repr 解析） |
| `chunking.py` | 64-token 目标切块：turn/句子打包、说话人保留、超长切分 |
| `labeling.py` | 银标准标签 `evidence_grounded_silver_v1`、主集 20 条采样配方 |
| `annotation.py` | 盲标队列/模板、双人录入、仲裁、加权 Cohen's κ 工具 |
| `benchmark.py` | 完整基准构建：采样、候选池≥200、主基准/全池、统计、清单、许可证据 |

## 4. `scripts/`：构建、实验与打包

| 文件 | 作用 |
|---|---|
| `download_data.py` | 下载 LoCoMo/LongMemEval-S/PerLTQA v2 并校验 SHA-256 |
| `build_benchmark.py` | 从 `data/raw` 构建 200×20 主基准、全池、标签、盲标队列、统计/清单 |
| `run_main_experiments.py` | 5 折主实验（7 方法、5 预算、K 敏感性、DP、调参） |
| `run_ablation.py` | 25 组 α×H、4 组单因素、3 组关键词变体 |
| `run_fullpool.py` | 200 题全池（260,690 对）压力测试 |
| `run_dense.py` | Contriever/BGE-M3 编码与分数文件/缓存 |
| `run_cost.py` | 13 组件×200 题×3 轮成本、环境、Token 估算、成本说明 |
| `run_stats.py` | 144 项配对检验、效应量、bootstrap、Holm |
| `make_tables.py` | 生成 `results/tables/*.md` 与 `results/report_digest.json` |
| `make_figures.py` | 10 张出版风格图（架构/预算/误差/DP/效应/热图/成本等） |
| `build_audit_sample.py` | 导出真实 `lme_0001` 审计样例（HTML/PDF/MD）+ 边缘情形样例 |
| `build_report.py` | 生成 XLSX、HTML/PDF/DOCX 过程报告、复制图表/文档、测试摘要 |
| `build_dashboard.py` | 汇总实验产物为 `results/dashboard.json`（桌面应用数据） |
| `build_exe.py` | PyInstaller 打包 `release/MIA-lite.exe` + zip |
| `check_repro.py` | 数据哈希、4000 对、全池、稠密覆盖、结果/报告/图一致性校验 |
| `run_all.py` | 一键复现流水线（可跳过下载/稠密/全池/报告/测试） |
| `pdf_utils.py` | Playwright+Edge 的 HTML→PDF 辅助（报告/样例） |

## 5. `tests/`：自动化测试

| 文件 | 作用 |
|---|---|
| `test_text.py` | 中英文分词、停用词、数字归一、关键词公式、IDF/长度 |
| `test_validation.py` | 输入校验：缺字段、非法时间、重复 ID、警告等 |
| `test_scoring.py` | K/T/S、同分、未来/缺失时间、空查询、关键词模式 |
| `test_selection.py` | 贪心 5 类原因、K/B/单条超预算；DP 与穷举对齐；差距/Jaccard |
| `test_metrics_stats.py` | 指标手算、bootstrap、Cliff/rank-biserial/Holm/配对检验 |
| `test_audit.py` | demo 审计五类原因、输出往返、CLI、validator |
| `test_experiment.py` | 主实验/消融/全池 smoke |
| `test_analysis.py` | 统计汇总输出与显著性 |
| `test_data_pipeline.py` | 时间/切块/三数据集标签/主集配方/κ/盲队列/哈希/许可/重建 |
| `test_dense.py` | 池化/归一化/相同文本自相似/覆盖/CLI/成本聚合 |
| `test_desktop.py` | 桌面应用 8 项：视图、审计初始/方法/参数/查询/自定义、对照/消融/数据/报告表、跨页跳转 |

## 6. `docs/`：需求、设计与过程文档

| 文件 | 作用 |
|---|---|
| `00_项目清单.md` | 20 个工作包、验收口径、完成状态、偏差登记 |
| `01_范围与需求.md` | 课题定位、RQ、功能/非功能需求、验收 |
| `02_系统设计与契约.md` | 输入契约、公式、原因分类、DP、数据/切分/标签/实验/模块边界 |
| `03_标注手册.md` | 0/1/2 rubric、16 条边界、双人盲标/仲裁、加权 κ、工具命令 |
| `04_实验方案.md` | 预注册式设计：数据、基线、指标、CV、统计、消融、成本、效度 |
| `05_可用性研究方案.md` | 10–15 人协议、T1–T3、SUS/NASA-TLX、伦理与数据管理（未实施） |
| `06_质量与复现清单.md` | 交付状态、SCI 二区对标、测试/覆盖率、限制与待办 |
| `07_数据许可与伦理.md` | 许可核验、非商业/署名、伦理边界、证据 |
| `08_过程日志.md` | 时间线、决策、偏差、问题记录 |
| `09_成本测评说明.md` | 成本测量方法、口径、结果、限制 |
| `10_桌面应用设计.md` | 设计调研（Linear/Obsidian/Raycast/Spyder/Logseq/HN）与桌面设计规范 |
| `11_GitHub上传说明.md` | GitHub 仓库创建/推送/Release 上传步骤与凭据说明（当前待凭据） |
| `source/开题报告_张宸20230742146.pdf` | 原始开题报告（需求依据） |

## 7. `data/`：数据与标签

| 路径 | 作用 |
|---|---|
| `data/raw/README.md` | 原始数据下载说明/哈希；原始大文件不入库 |
| `data/processed/benchmark_primary.jsonl` | **主基准**：200 题×20 候选=4,000 对（含银标准标签/证据/时间/来源） |
| `data/processed/benchmark_full.jsonl` | 全池 200 题、260,690 对（约 174MB；不入库，脚本可重建） |
| `data/processed/benchmark_stats.json` | 组成、候选池、标签、采样、排除、偏差、每题目摘要 |
| `data/processed/composition.csv/.md` | 数据集/题型/标签构成表 |
| `data/labels/annotation_queue.jsonl` | 盲标队列（200 题×20，不暴露标签/证据；已打乱） |
| `data/labels/annotation_template.csv` | 双人标注录入模板（A/B/仲裁/理由，空白） |
| `data/labels/silver_labels.csv` | 银标准标签对照（4000 行；非人工标签） |
| `data/manifests/datasets.json` | 来源/版本/许可/SHA-256/证据/入选题目 |
| `data/manifests/build_manifest.json` | 10 个输出文件哈希 + 原始文件哈希 + 计数 |
| `data/manifests/build_notes.md` | 构建决策、偏差、限制、复现说明 |
| `data/manifests/license_evidence/` | 许可/元数据证据副本（LoCoMo/PerLTQA/LongMemEval） |
| `data/samples/demo_dialog.json` | 最小演示对话输入 |
| `data/samples/demo_memory.json` | 最小演示记忆输入（含正常/超预算/未来/缺失时间） |

## 8. `results/`：实验产物（数字来源）

| 路径 | 作用 |
|---|---|
| `results/dashboard.json` | **桌面应用数据**：7 方法排行榜、预算、分数据集、消融、成本、统计、DP、标签、20 文档、查询列表 |
| `results/report_digest.json` | 过程报告用的数字摘要（leaderboard/预算/消融/DP/成本/统计） |
| `results/main/run_manifest.json` | 主实验配置/方法/数据哈希/耗时/环境 |
| `results/main/per_query.csv` | 每查询×方法×条件全部指标（含淘汰原因计数、随机 20 种子均值） |
| `results/main/main_summary.csv` | 方法×数据集×预算×K×指标：mean/std/median/IQR/bootstrap CI |
| `results/main/budget_summary.csv` / `k_sensitivity.csv` | 预算/K 敏感性汇总 |
| `results/main/random_per_seed.csv` / `random_seed_overall.csv` / `random_seed_variability.csv` | Random 20 种子逐题/总体/方差 |
| `results/main/fold_params.csv` / `folds.json` / `tuning/` | 5 折划分、每折选参、完整训练网格 |
| `results/main/dp_reference_per_query.csv` / `dp_summary.json` | 贪心 vs B-only/B+K DP：目标、差距、Token、Jaccard |
| `results/ablation/grid_summary.csv` / `grid_per_query.csv` | 25 组 α×H×5 预算的汇总/逐题 |
| `results/ablation/controls.csv` / `keyword_variants.csv` / `ablation_summary.json` | 单因素、关键词变体、极差/方差/最佳 |
| `results/fullpool/fullpool_summary.csv` / `per_query.csv` / `run_manifest.json` | 全池（260,690 对）结果与清单 |
| `results/dense/scores_contriever.json` / `scores_bge_m3.json` | 200 题×20 候选余弦分数（全覆盖） |
| `results/dense/dense_summary.json` / `README.md` / `run_dense_*.log` | 模型 revision/维度/pooling/耗时/哈希/说明 |
| `results/dense/cache/` | 查询/候选嵌入缓存（不入库，可重建） |
| `results/cost/cost_summary.csv` / `cost_runs.csv` | 13 组件成本：mean/p50/p95/总计；7800 行逐次计时 |
| `results/cost/environment.json` / `token_count_comparison.json` / `cost_notes.md` | 环境、tiktoken vs char、测量说明 |
| `results/stats/wilcoxon_primary.csv` / `wilcoxon_budget.csv` / `wilcoxon_k.csv` | 配对检验/效应量/Holm（总体+分数据集+预算+K） |
| `results/stats/bootstrap_ci_primary.csv` / `stats_summary.json` | 方法均值 95% CI、比较计数/口径/提醒 |
| `results/figures/*.png` + `README.md` | 10 张论文风格图（架构/数据/预算/误差/DP/成本/消融/效应）及来源说明 |
| `results/tables/t01…t14*.md` + `README.md` | 14 张结果表（数据组成→主结果→统计→成本→全池）及来源说明 |
| `results/report/junit.xml` / `test_summary.json` / `coverage.json` / `lint.txt` | 测试/覆盖率/lint 证据 |

## 9. `reports/`：报告与交付

| 文件 | 作用 |
|---|---|
| `过程报告.pdf` / `.docx` / `.html` / `.md` | **研究对照与过程报告**（27 页；方法/数据/结果/统计/成本/效度/复现/参考文献） |
| `审计报告样例.pdf` / `.html` / `.md` | 真实 `lme_0001`（B=200/K=10）审计样例；`审计报告样例/` 含输入 JSON、audit JSON/CSV/manifest |
| `审计报告样例_边缘情形.html` / `.pdf` | 合成五类原因演示（B=150/K=6） |
| `实验数据汇总.xlsx` | 19 个工作表：主结果/逐题/预算/K/消融/统计/DP/成本/全池/测试等 |
| `交付说明.md` | 先看这个：入口、结果、验证、已完成/未完成 |
| `项目清单.md` / `标注手册.md` / `质量与复现清单.md` | `docs/00`、`docs/03`、`docs/06` 的交付副本 |
| `figures/` | 过程报告用图副本 |
| `screenshots/` | **桌面应用最终截图**（01 审计、01b 淘汰详情、02 对照、03 消融成本、04 数据、05 报告）+ `README.md`（说明/限制） |

## 10. 不入库的大文件与获取方式

| 内容 | 大小 | 获取 |
|---|---|---|
| `data/raw/*` | ~290MB | `python scripts/download_data.py`（SHA-256 校验；见 `data/raw/README.md`） |
| `data/processed/benchmark_full.jsonl` | ~174MB | `python scripts/build_benchmark.py` 重建（约 1 分钟） |
| `models/*` | ~2.7GB | 从 Hugging Face 镜像下载 `facebook/contriever`、`BAAI/bge-m3`（见 `results/dense/README.md`） |
| `results/dense/cache/*` | ~42MB | `python scripts/run_dense.py --model all` 重建 |
| `release/MIA-lite.exe` | 约 80–100MB | 本地双击；GitHub Release 资产（不入 git 历史） |
| `.venv/`、`.uv-cache/`、`logs/` | 本地环境 | 按 `requirements.txt` 重建 |
