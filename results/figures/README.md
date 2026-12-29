# 图目录与数据来源

| 文件 | 内容 | 数据来源 |
|---|---|---|
| `fig_architecture.png` | 系统架构与审计数据流 | 设计（docs/02） |
| `fig_dataset_composition.png` | 数据集题量、银标准标签构成、全池规模 | `benchmark_primary.jsonl`, `benchmark_full.jsonl` |
| `fig_budget_ndcg.png` | nDCG@10 随预算变化（均值与 95% bootstrap CI） | `results/main/main_summary.csv` |
| `fig_budget_multi.png` | nDCG / Recall / U / E_rel 预算敏感性 | `results/main/main_summary.csv` |
| `fig_ablation_heatmap.png` | α×H 消融（B=200, K=10, nDCG@10） | `results/ablation/grid_summary.csv` |
| `fig_ablation_controls.png` | 单因素对照与关键词变体 | `results/ablation/controls.csv`, `keyword_variants.csv` |
| `fig_cost_accuracy.png` | 成本—精度边界（CPU, 缓存语料） | `results/cost/cost_summary.csv`, `results/main/main_summary.csv` |
| `fig_dp_gap.png` | 贪心相对 DP 的评分目标差距 | `results/main/dp_reference_per_query.csv` |
| `fig_stats_effect.png` | MIA 相对基线的配对差与 95% CI | `results/stats/wilcoxon_primary.csv` |
| `fig_error_composition.png` | 候选决策构成（B=200, K=10） | `results/main/per_query.csv` |
| `fig_k_sensitivity.png` | K=5/10/20 敏感性 | `results/main/k_sensitivity.csv` |

图中文字使用英文以避免字体缺失；中文题注见过程报告。所有图由 `scripts/make_figures.py` 从结果文件生成，未手工改数。
