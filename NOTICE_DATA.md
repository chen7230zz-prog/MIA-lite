# 数据许可与归属（Data Notice）

本项目代码与原创文档采用 MIT 许可（见 `LICENSE`）。以下公开数据集的许可与归属优先适用；派生基准（`data/processed/benchmark_primary.jsonl`、`data/labels/` 等）沿用上游条款。

| 数据集 | 来源 | 许可 | 备注 |
|---|---|---|---|
| LoCoMo | snap-research/locomo（`data/locomo10.json`） | CC BY-NC 4.0 | 非商业、署名；本实验排除了 category 5 adversarial 与无证据题 |
| LongMemEval-S | xiaowu0162/longmemeval-cleaned（Hugging Face） | MIT | 使用 `longmemeval_s_cleaned.json`；排除 62 道答案 turn 标记不完整的题 |
| PerLTQA v2 | Elvin-Yiming-Du/PerLTQA（`Dataset/en_v2`） | CC BY-NC 4.0 | 非商业、署名；本实验排除无记忆记录/候选池不足角色的题 |

- 原始数据**不进入本仓库**：`data/raw/` 与 `models/` 由 `.gitignore` 排除，使用 `scripts/download_data.py` 下载并校验 SHA-256；数据来源/版本/哈希/许可证据见 `data/manifests/` 与 `docs/07_数据许可与伦理.md`。
- `benchmark_full.jsonl`（约 174MB）因 GitHub 单文件限制不进入仓库；可用脚本从原始数据重建；主基准（3MB）、标签与统计已随仓库提供。
- 引用：请同时引用 LoCoMo、LongMemEval、PerLTQA 原文（见过程报告参考文献）及本项目的引用说明。
- 非商业研究用途；公开再分发派生数据前请核对上游许可，尤其是 CC BY-NC 条款。联系人/维护者请在论文/项目主页补充。
