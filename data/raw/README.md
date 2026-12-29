# 原始数据（不进入 Git 仓库）

本目录存放公开研究数据集的原始文件。由于体积较大（约 290MB）且部分为 CC BY-NC 4.0，仓库只保留此说明与 `data/manifests/` 中的哈希/许可证据；请用脚本下载：

```powershell
cd E:\毕业论文\程序
.\.venv\Scripts\python.exe scripts\download_data.py
```

脚本会下载并校验以下 4 个文件（SHA-256 见 `scripts/download_data.py` 与 `data/manifests/build_manifest.json`）：

| 文件 | 数据集 | 大小 | 许可 |
|---|---|---:|---|
| `locomo10.json` | LoCoMo | 2.8MB | CC BY-NC 4.0 |
| `longmemeval_s_cleaned.json` | LongMemEval-S | 277MB | MIT |
| `perltmem_en_v2.json` | PerLTQA v2 | 12.9MB | CC BY-NC 4.0 |
| `perltqa_en_v2.json` | PerLTQA v2 | 6.8MB | CC BY-NC 4.0 |

下载后运行 `python scripts/build_benchmark.py` 可重建主基准（200×20）、全池、标签与统计；运行 `python scripts/run_dense.py --model all`（需预置模型）可重建稠密分数。

许可与归属见仓库根目录 `NOTICE_DATA.md` 和 `docs/07_数据许可与伦理.md`。
