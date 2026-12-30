# MemAudit-Lite 记忆筛选审计报告

> 审计编号：`mia-cfa5c048047c` ｜ 生成时间：2026-12-29T09:12:58+00:00 ｜ 模式：离线、无模型调用

本报告对 **16** 条候选记忆执行了“关键词重叠 + 时间衰减”复合评分，在 Token 预算 **200** 与条数上限 **10** 下选入 **9** 条，使用 **200** Token（利用率 **100.0%**）。每条候选的评分构成、Token 占用、排序位置和淘汰原因均可在下文与 `audit_result.json` 中逐条核对。

## 1 运行信息

| 项目 | 内容 |
| :--- | :--- |
| 审计编号 | `mia-cfa5c048047c` |
| 生成时间 (UTC) | 2026-12-29T09:12:58+00:00 |
| 对话编号 | demo-conv-001 |
| 查询编号 | demo-q-001 |
| 当前问题 | When did Caroline go to the LGBTQ support group, and what did she do there? |
| 时间基准 (UTC) | 2024-01-05T00:00:00+00:00 |
| 对话轮数 | 3 |
| 候选记忆数 | 16 |
| 输入文件 | data/samples/demo_dialog.json / data/samples/demo_memory.json |
| 输入 SHA-256 | dialog=d12828fdb86ea444079641a525ce69369d1f89df579303f82b10c1957313c2b0; memory=cccf9bad1c6c0a07f47231b16b6c895a4781705ec48ec53a93a2f370a6da5b2b |
| Token 计数器 | tiktoken (cl100k_base); tiktoken 0.14.0 |
| 评分参数 | α=0.8, β=0.2, H=30.0 天, keyword_mode=overlap |
| 预算 / 条数上限 | B=200, K=10 |
| 运行耗时 | 342.94 ms |
| 运行环境 | Python 3.12.14; Windows-11-10.0.22631-SP0 |

## 2 筛选概览

| 指标 | 数值 |
| :--- | ---: |
| 候选记忆 | 16 |
| 入选 / 淘汰 | 9 / 7 |
| Token 使用 / 剩余 | 200 / 0 |
| 预算利用率 U | 100.00% |
| 入选平均 Token | 22.22 |
| 得分和（入选） | 5.034399 |
| 时间异常条目 | 2 |
| 零分条目 | 1 |

**淘汰原因分布**

| 原因代码 | 中文说明 | 条目数 |
| :--- | :--- | ---: |
| selected | 入选 | 9 |
| relevance_insufficient | 相关性不足 | 1 |
| single_item_over_budget | 单条超预算 | 0 |
| k_cap | 条数上限 | 0 |
| budget_exceeded | 预算不足 | 6 |

## 3 入选记忆

| 排名 | 记忆编号 | 文本（节选） | K_i | T_i | S_i | Token | 累计 Token | 来源 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `demo-m006` | Caroline shared her story at the LGBTQ support group and met people from the community on 7 May 2023. | 0.8000 | 0.0038 | 0.6408 | 24 | 24 | D1:3 |
| 2 | `demo-m005` | The LGBTQ support group that Caroline attended met on 7 May 2023; she described it as a welcoming space. | 0.8000 | 0.0038 | 0.6408 | 24 | 48 | D1:3 |
| 4 | `demo-m004` | Caroline joined an LGBTQ support group in May 2023. She spoke about her experiences and met other attendees. | 0.8000 | 0.0037 | 0.6407 | 23 | 71 | D1:3 |
| 5 | `demo-m003` | Caroline went to an LGBTQ support group on 7 May 2023 and shared her story there. | 0.8000 | 0.0037 | 0.6407 | 21 | 92 | D1:3 |
| 6 | `demo-m002` | At the LGBTQ support group meeting, Caroline talked about her journey and listened to other people's experien… | 0.8000 | 0.0037 | 0.6407 | 31 | 123 | D1:3 |
| 7 | `demo-m001` | Caroline attended an LGBTQ support group on 7 May 2023. She shared her personal story with the group and met… | 0.8000 | 0.0037 | 0.6407 | 31 | 154 | D1:3 |
| 8 | `demo-m012` | Caroline planned to attend an LGBTQ support group in the future and share her story there. | 0.8000 | 0.0000 | 0.6400 | 18 | 172 | D1:3 |
| 9 | `demo-m009` | Caroline adopted a kitten from a local shelter and named it Pepper. | 0.2000 | 0.6990 | 0.2998 | 14 | 186 | D8:2 |
| 10 | `demo-m014` | Caroline enjoys reading mystery novels and drinking green tea in the evening. | 0.2000 | 0.4506 | 0.2501 | 14 | 200 | D6:2 |

## 4 淘汰记忆

| 排序位置 | 记忆编号 | 文本（节选） | 综合得分 | Token | 淘汰原因 | 说明 |
| ---: | :--- | :--- | ---: | ---: | :--- | :--- |
| 3 | `demo-m011` | Caroline attended an LGBTQ support group on 7 May 2023, shared her story, and m… | 0.6407 | 159 | 预算不足 | tokens=159 > remaining=152 (used=48/200) |
| 11 | `demo-m010` | Caroline went hiking with friends and saw a waterfall near the coast. | 0.2168 | 14 | 预算不足 | tokens=14 > remaining=0 (used=200/200) |
| 12 | `demo-m016` | Caroline and Melanie planned a trip to the mountains for the summer. | 0.1628 | 14 | 预算不足 | tokens=14 > remaining=0 (used=200/200) |
| 13 | `demo-m008` | Melanie's daughter celebrated her birthday with a concert in the park. | 0.0072 | 14 | 预算不足 | tokens=14 > remaining=0 (used=200/200) |
| 14 | `demo-m015` | Melanie's son got a new bicycle for his birthday. | 0.0016 | 12 | 预算不足 | tokens=12 > remaining=0 (used=200/200) |
| 15 | `demo-m007` | Melanie painted a sunrise over the lake during her weekend art class. | 0.0007 | 14 | 预算不足 | tokens=14 > remaining=0 (used=200/200) |
| 16 | `demo-m013` | The weather forecast for next Tuesday predicts light rain in the morning. | 0.0000 | 13 | 相关性不足 | score=0.000000 <= min_score=0.000000 |

## 5 评分与筛选规则

查询关键词集合为 $Q$，第 $i$ 条记忆的关键词集合为 $M_i$，$|\cdot|$ 表示集合基数：

- 关键词分数：$K_i = |Q \cap M_i| / |Q|$；当 $Q$ 为空时 $K_i=0$ 并在报告中标记。
- 时间分数：$T_i = 2^{-d_i/H}$，$d_i$ 为时间基准与记忆创建时间之差（天）；缺失、非法或晚于时间基准时 $T_i=0$ 并标记时间异常。
- 综合分数：$S_i = \alpha K_i + \beta T_i$，$\alpha+\beta=1$。
- 平局规则：$S_i$ 相同按 $K_i$ 降序，再按 `memory_id` 升序，保证同一输入输出唯一。
- 装入规则：零分条目先记为“相关性不足”；单条 Token 超过总预算记为“单条超预算”；其余按分数降序贪心装入，受剩余预算与条数上限共同约束；到达 $K$ 上限记为“条数上限”，装不下记为“预算不足”。

**参数说明**

| 参数 | 取值 |
| :--- | :--- |
| α (关键词权重) | 0.8 |
| β = 1 - α (时间权重) | 0.2 |
| H (半衰期，天) | 30.0 |
| 关键词模式 | overlap |
| 预算 B (Token) | 200 |
| 条数上限 K | 10 |
| 最小分数阈值 | 0.0 |
| Token 计数口径 | tiktoken / cl100k_base；仅统计候选记忆文本 |
| 时间基准 | 2024-01-05T00:00:00+00:00 |

### 动态规划参照（仅针对给定评分目标）

把预算装入视为 0-1 背包：在 Token 总和不超预算（以及条数上限）的约束下最大化入选条目的评分和。下表的“最优”是**相对于本报告评分函数**的最优，不代表真实相关性最优。

| 参照口径 | 贪心得分 | DP 得分 | 相对差距 | Token 使用（贪心 / DP） | Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 同约束 (B 与 K) | 5.034399 | 5.034399 | 0.000% | 200 / 200 | 1.000 |
| 仅预算 (B) | 5.034399 / 200 tok | 5.034399 / 200 tok | 0.000% | 200 / 200 | 1.000 |

同约束下贪心与 DP 的入选集合 Jaccard 为 1.000；贪心相对评分目标的损失为 0.000%。差距为 0 说明在给定评分下贪心恰好达到目标最优，并不说明评分本身有效。

## 6 数据质量与时间异常

校验与时间异常汇总：missing_created_at x2, future_created_at x1。

| 记忆编号 | 异常代码 | created_at | 年龄（天） |
| :--- | :--- | :--- | :--- |
| `demo-m012` | future_created_at | 2024-02-01T12:00:00+00:00 | -27.50 |
| `demo-m013` | missing_created_at | - | - |

## 7 复现方式

```bash
python -m mia_lite audit --dialog data/samples/demo_dialog.json --memory data/samples/demo_memory.json --out reports/audit_demo --budget 200 --top-k 10 --alpha 0.8 --half-life 30.0 --keyword-mode overlap --tokenizer tiktoken
```

同一输入、配置与 Token 计数器会产生相同的候选排序、入选集合与淘汰原因；`audit_result.json`、`candidates.csv` 与 `run_manifest.json` 保存了逐条结果、配置与环境快照。

## 8 解释边界

- 本工具仅做给定候选集合上的离线筛选审计，不调用在线大模型，不替代真实系统的在线注入日志。
- 评分只使用关键词集合重叠与指数时间衰减；不包含语义相似度、事实更新或敏感信息判断。
- DP 的“最优”只针对本报告的评分目标；预算利用率高不等于注入内容更有用。
- 报告中的 Token 数只统计候选记忆文本，不含系统提示词、当前问题与模板。
- 若记忆缺少 `created_at` 或时间晚于时间基准，$T_i=0$；此时排序主要由关键词分数决定，不能据此推断记忆本身失效。

*MemAudit-Lite 1.0.0 · 审计编号 mia-cfa5c048047c*
