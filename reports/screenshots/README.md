# 桌面应用截图（MIA-lite 1.1.0）

> 采集方式：`release\MIA-lite.exe --screenshot-dir reports\screenshots`（打包后的 exe 自验证；源码模式 `python app/main.py --screenshot-dir ...` 等价）  
> 窗口：1480×940 逻辑像素（高 DPI 下截图为 2220×1410）  
> 数据：`results/dashboard.json`（2026-12-29 22:53 导出；7 方法、200 题、4,000 对）  
> 环境：Windows 11，PySide6 6.12，Fusion + 自定义 QSS；无 HTTP、无浏览器、无外部网络。

| 文件 | 内容 |
|---|---|
| `01_audit.png` | 审计工作台默认视图：查询列表（200 题）、`lme_0001` 问题、B/K/α/H 控件、入选/Token/U/DP 指标、候选表、右侧候选详情 |
| `01b_audit_rejected.png` | 选中一条被淘汰候选：右侧展示“预算不足”的决策依据、匹配关键词、Token、来源与 DP 参照 |
| `02_compare.png` | 方法对照：7 方法排行榜（BGE-M3 0.635 / Contriever 0.572 / BM25 0.441 / MIA 0.437…）、预算曲线、分数据集/配对检验/预算明细页签 |
| `03_ablation_cost.png` | 消融与成本：α×H 热力图、最佳/极差/方差、单因素对照、关键词变体、成本表、成本—精度散点与环境/Token 口径 |
| `04_data.png` | 数据与标注：200 题/4,000 对/3 数据集/全池指标、数据集表、银标准标签堆叠条与披露、查询浏览器 |
| `05_reports.png` | 报告与交付：20 个文档（存在性检查）、文件地图/README、测试/覆盖率/数据快照、打开项目目录/报告 |

## 设计取向（与旧 web 版的差异）

- 旧版是 FastAPI + 浏览器、森林绿/陶土编辑风、hero+大卡片+渐变，用户反馈“AI 味重”“不能是 HTTP”。
- 新版是 **PySide6 原生桌面程序**：深色侧栏 `#1f2328`、浅灰工作区 `#f3f5f7`、单一蓝色强调 `#2f6fed`、13px 正文、6px 圆角、1px 边线；没有 hero、没有营销文案、没有渐变、没有“AI”徽章；启动即审计工作台。
- 设计调研（Linear/Obsidian/Raycast/Spyder/Logseq/HN）与具体规则见 `docs/10_桌面应用设计.md`。

## 验证与限制

- `tests/test_desktop.py` 8 项通过：视图切换、审计初始/方法切换/参数/查询、自定义 JSON、对照/消融/数据/报告表、跨数据页跳转。
- `app/main.py --smoke`：窗口创建/销毁正常；`--screenshot-dir`：6 张截图生成，无 Qt 异常。
- **视觉检查限制**：本会话模型不支持图像输入，无法做人工“肉眼”审美审阅；这里仅验证了截图尺寸/非空、Qt 控件几何与程序行为。建议答辩/投稿前人工打开 `release/MIA-lite.exe` 与上述 6 张图确认排版、字号和对比度。
- 截图来自真实 `dashboard.json` 与真实进程内审计，不是 `?preview`/mock；`app/static` 已无 web 预览代码。
