# MIA-lite

**面向对话记忆筛选过程的轻量级可观测工具** ｜ 兰州工商学院本科毕业论文（设计）程序性交付

MIA-lite 是一个 **Windows 原生桌面程序**：把“候选记忆为什么入选或被淘汰”拆成可逐条复核的评分、Token 成本、排序位置与淘汰原因，并在统一预算/计数/标签口径下比较规则方法与稠密检索。**它不需要启动 HTTP 服务**，所有数据在进程内读取，审计在工作台内即时完成。

> 状态：程序性交付完成；**论文正文未撰写**。标签为证据可追溯的**银标准标签**；真实人工双标/加权 κ 与可用性被试尚未实施（已交付可执行方案与工具），详见 [质量与复现清单](docs/06_质量与复现清单.md)。

## 1. 直接使用（Windows）

下载或构建后双击：

```text
release/MIA-lite.exe
```

- 单文件、免安装、无需 Python；启动即进入 **审计工作台**，不是浏览器页面。
- 5 个工作区：**审计工作台 / 方法对照 / 消融与成本 / 数据与标注 / 报告与交付**。
- `文件 → 打开自定义 JSON`：选择 `dialog.json` 与 `memory.json`，运行离线审计。
- 快捷键：`Ctrl+K` 搜索查询，`Ctrl+O` 打开 JSON，`Ctrl+E` 导出当前审计报告，`Ctrl+1…5` 切换视图，`Ctrl+Q` 退出。
- 首次运行若被 SmartScreen 拦截：核对文件来源后选择“更多信息 → 仍要运行”。这是未签名 exe 的正常提示。

**从源码运行：**

```powershell
cd E:\毕业论文\程序
.\.venv\Scripts\python.exe -m app.main                      # 桌面应用
.\.venv\Scripts\python.exe scripts\build_exe.py --clean     # 重新构建 release/MIA-lite.exe
.\.venv\Scripts\python.exe -m pytest -q                     # 测试
.\.venv\Scripts\python.exe scripts\check_repro.py           # 数据/产物一致性校验
```

## 2. 关键结果（B=200、K=10，n=200）

| 方法 | nDCG@10 | Recall@10 | Precision@10 |
|---|---:|---:|---:|
| BGE-M3 | **0.635 ± 0.214** | **0.503 ± 0.242** | **0.661 ± 0.290** |
| Contriever | 0.572 ± 0.222 | 0.483 ± 0.244 | 0.646 ± 0.300 |
| BM25 | 0.441 ± 0.291 | 0.319 ± 0.257 | 0.442 ± 0.297 |
| MIA-lite | 0.437 ± 0.258 | 0.343 ± 0.253 | 0.483 ± 0.307 |
| Keyword | 0.419 ± 0.251 | 0.331 ± 0.260 | 0.471 ± 0.317 |
| Random | 0.226 ± 0.080 | 0.254 ± 0.153 | 0.332 ± 0.164 |
| Recency | 0.169 ± 0.230 | 0.179 ± 0.213 | 0.304 ± 0.349 |

- 稠密检索精度显著领先：MIA 相对 BGE-M3/Contriever 的 nDCG 差为 −0.197/−0.134（Holm p<0.001，大效应量）。
- MIA 与 BM25 的 nDCG 不显著（Holm p=0.497）；规则方法内部 MIA 的 Recall/Precision 均值略高，但 Holm 校正后不显著；MIA 在 LongMemEval-S 优于词法基线（0.493 vs 0.440/0.450），在 PerLTQA（0.322 vs 0.431）与千级全池（0.308 vs 0.385）上不及 BM25。
- 成本（CPU-only）：MIA 评分+装入 0.98ms/查询；BM25 0.82ms；Contriever/BGE-M3 缓存语料在线 21.5/70.0ms，冷启动摊销约 2.38/2.49s；MIA 完整审计 25.5ms。未测 GPU 显存。
- 贪心相对评分目标 DP：平均损失 5.63%，中位 0.11%，P95 20.70%，Jaccard 0.649；DP 最优仅针对给定评分。
- 消融：α=0.9、H=7 最佳（0.439）；IDF+长度变体 0.447（探索性，未交叉验证/未全池验证）。

**结论：MIA-lite 的定位是低成本、逐条可审计，而非精度最优的检索替代品。** 完整方法与讨论见 [过程报告 PDF](reports/过程报告.pdf)（27 页）/[DOCX](reports/过程报告.docx)。

## 3. 目录与文件

完整逐文件说明见 **[FILE_INDEX.md](FILE_INDEX.md)**；一页交付索引见 [reports/交付说明.md](reports/交付说明.md)。

```
├── app/                     # 桌面应用（PySide6；无 HTTP）
│   ├── main.py              # 入口、窗口、导航、菜单、快捷键、截图模式
│   ├── backend.py           # 进程内数据访问（不经过网络）
│   ├── theme.py             # 颜色、字体、QSS
│   ├── charts.py            # QPainter 折线/热力图/散点图
│   ├── icons.py             # 内联 SVG 线性图标
│   ├── widgets.py           # 指标、状态 Pill、查询列表 Delegate 等
│   ├── views/               # 审计 / 对照 / 消融与成本 / 数据 / 报告
│   └── assets/              # 应用图标（ico/png）
├── src/mia_lite/            # 核心库：校验、评分、Token、贪心/DP、审计报告、实验、统计、稠密、数据管线、workbench
├── scripts/                 # 构建基准、实验、成本、报告、exe 打包、校验
├── tests/                   # pytest（核心 + 数据 + 稠密 + 桌面）
├── data/                    # processed（主基准/统计）、labels（银标准/盲标）、manifests、samples；raw 不入库
├── results/                 # main / ablation / fullpool / dense / cost / stats / figures / tables / dashboard.json
├── docs/                    # 需求、契约、标注、实验、可用性、质量、许可、日志、成本、桌面设计
├── reports/                 # 过程报告 PDF/DOCX/HTML/MD、审计样例、XLSX、截图
├── release/                 # MIA-lite.exe（GitHub Release 资产；本地交付）
├── configs/default.json
├── README.md / FILE_INDEX.md / LICENSE / NOTICE_DATA.md
```

**为什么没有 `web/`、`start_web.py`、`/api/*`**：1.1.0 起界面改为原生桌面；旧 FastAPI/浏览器预览已移除。`src/mia_lite/workbench.py` 是纯本地服务层，桌面进程直接调用，无 HTTP 端口、无 ECharts/CDN 依赖。

## 4. 界面与设计调研

界面不是“AI 网页模板”，而是按成熟开发者工具重做：深色侧栏、浅灰工作区、单一蓝色强调、12–13px 正文、6px 圆角、1px 边线、无渐变/无 hero/无营销文案；启动即审计工作台，三栏（查询列表 / 候选表 / 详情检查器）可拖动。

参考并落实的模式（调研记录见 [桌面应用设计说明](docs/10_桌面应用设计.md)）：

- **Linear**：深色侧栏、单一强调色、紧凑排版、减少装饰；
- **Obsidian**：本地优先、左导航 + 主内容 + 右上下文、可调分隔；
- **Raycast**（含 HN Launch 讨论）：键盘优先、即时响应、组件一致；
- **Spyder**（GitHub 9.4k stars，Qt 科学 IDE）：多窗格、密集表格、状态栏；
- **Logseq**（GitHub 46k stars，local-first）：低装饰、内容优先。

**已知限制**：本会话模型不支持图像输入，设计评审基于公开页面/源码的文本调研、Qt 几何/控件检查与截图像素检查，未做人工“肉眼”审美审查；建议答辩前人工打开 exe 与 6 张主截图复核。截图见 [reports/screenshots/](reports/screenshots/)。

## 5. 数据与基准

| 数据 | 版本 | 许可 |
|---|---|---|
| LoCoMo | `locomo10.json` | CC BY-NC 4.0 |
| LongMemEval-S | `longmemeval_s_cleaned.json` | MIT |
| PerLTQA v2 | `perltmem_en_v2.json` + `perltqa_en_v2.json` | CC BY-NC 4.0 |

- 主基准 200 题 × 20 候选 = **4,000 对**；全池 **260,690 对**；候选池 232–2,308；标签 0/1/2 = 2,728/533/739。SHA-256：`7d94d9f21a65e79b06518cb576da03569a432911a25983fcf52812cfcb209c61`。
- 原始数据（约 290MB）与模型权重（约 2.7GB）不入库：`python scripts/download_data.py`；模型：`python scripts/run_dense.py --model all`（需预置 `models/`，见 [dense README](results/dense/README.md)）。
- 数据构造、排除规则、银标准标签定义与许可证据：`data/manifests/`、`docs/02_系统设计与契约.md`、`docs/03_标注手册.md`、`docs/07_数据许可与伦理.md`。

## 6. 复现

```powershell
. .\.venv\Scripts\Activate.ps1
python scripts\run_all.py --skip-download     # 数据→稠密→主实验→消融→全池→成本→统计→图/表→报告→UI 数据→测试
python scripts\check_repro.py                 # 31 项一致性检查
python scripts\build_exe.py --clean           # 重新打包 exe
python -m app.main --screenshot-dir reports\screenshots
```

- 固定种子：数据 20261229、实验 20260101、Random 0–19；主实验 5 折训练折调参；结果数字由脚本生成。
- 结果与表格：`results/main/`、`results/ablation/`、`results/fullpool/`、`results/cost/`、`results/stats/`、`results/tables/`、`results/figures/`。
- 环境：Python 3.12.14、PySide6 6.12、torch 2.16.0+cpu、transformers 5.27.1、tiktoken 0.14.0；CPU i7-12650H / 15.74GB RAM / 无 CUDA。

## 7. 测试与校验

- `pytest -q`：核心/数据/稠密/桌面测试；桌面 8 项（offscreen 模式）覆盖视图切换、审计参数、方法切换、自定义 JSON、对照/消融/数据/报告表、跨页跳转。
- 截图与布局：`app/main.py --screenshot-dir` 生成 6 张；`reports/screenshots/README.md` 记录视口/截图/布局与限制。
- `check_repro.py` 校验数据哈希、4000 对、全池 ≥200、稠密覆盖、结果/报告/图文件；31/31 通过。
- 设计质量：无外部网络请求、无 HTTP 端口、无浏览器依赖；`ruff` 仅少量非阻断风格告警。

## 8. 边界与后续（必读）

1. **银标准标签，不是人工标注**：未实施双人独立 0/1/2 标注、仲裁与加权 κ≥0.70；工具与协议已交付，论文阶段必须补做并重跑。
2. **可用性未实施**：无 10–15 人被试、SUS/NASA-TLX、完成时间/正确率；`docs/05_可用性研究方案.md` 是可执行方案，不是结果。
3. **CPU-only**：未测 GPU 显存/延迟；稠密成本结论仅适用于本机 CPU、20 候选、缓存语料口径。
4. **主集 20 条**含 BM25 硬负例，可能相对有利于词法方法；全池对照显示 BM25 更强。
5. **论文正文未写**；本仓库是程序性交付 + 过程证据，不是学位论文。
6. 公开数据与派生基准的再分发须遵守 CC BY-NC/MIT；见 [NOTICE_DATA.md](NOTICE_DATA.md)。

## 9. 引用与联系

- 若使用本工具/基准，请引用 LoCoMo、LongMemEval、PerLTQA、BM25、Contriever、BGE-M3 原文（见过程报告参考文献）并遵守各自许可。
- 课题：张宸（20230742146，网络工程2301），兰州工商学院；指导教师：杨永旭、李林娟。本仓库为程序性交付阶段成果。

## 10. GitHub 上传状态

GitHub 仓库：**https://github.com/chen7230zz-prog/MIA-lite**（`main` 分支，默认分支 `main`）；Release：**https://github.com/chen7230zz-prog/MIA-lite/releases/tag/v1.1.0**（`MIA-lite.exe`、win64 zip、source zip 均已上传）。本地 Git 仓库保持同步（`.gitignore` 排除大文件；exe/zip 作为 Release 资产）；上传脚本与说明见 [docs/11_GitHub上传说明.md](docs/11_GitHub上传说明.md)。如需重新发布：

```powershell
$env:GITHUB_TOKEN = "github_pat_..."
python scripts\publish_github.py --repo <owner>/MIA-lite --create --visibility public
```
