# MemAudit-Lite 记忆筛选审计报告

> 审计编号：`mia-116dbd2f7bd9` ｜ 生成时间：2026-12-30T04:03:31+00:00 ｜ 模式：离线、无模型调用 ｜ 排序方法：MemAudit-Lite

本报告对 **20** 条候选记忆执行了“关键词重叠 + 时间衰减”复合评分，在 Token 预算 **200** 与条数上限 **10** 下选入 **4** 条，使用 **200** Token（利用率 **100.0%**）。每条候选的评分构成、Token 占用、排序位置和淘汰原因均可在下文与 `audit_result.json` 中逐条核对。

## 1 运行信息

| 项目 | 内容 |
| :--- | :--- |
| 审计编号 | `mia-116dbd2f7bd9` |
| 生成时间 (UTC) | 2026-12-30T04:03:31+00:00 |
| 对话编号 | lme_c5e8278d |
| 查询编号 | lme_0001 |
| 当前问题 | What was my last name before I changed it? |
| 时间基准 (UTC) | 2023-05-30T22:36:00+00:00 |
| 对话轮数 | 0 |
| 候选记忆数 | 20 |
| 输入文件 | E:\\毕业论文\\程序\\reports\\审计报告样例\\data\\dialog.json / E:\\毕业论文\\程序\\reports\\审计报告样例\\data\\memory.json |
| 输入 SHA-256 | dialog=2dca213c3e318691d1ffdc680a5efbe08e2f71197b8db2222ec7749937e0d7d9; memory=a5255ceaef43fb3d5a4e3583a1946c6c78b89670b0efd2e38173d9e68fe3da1c |
| Token 计数器 | tiktoken (cl100k_base); tiktoken 0.14.0 |
| 评分参数 | α=0.8, β=0.2, H=30.0 天, keyword_mode=overlap |
| 预算 / 条数上限 | B=200, K=10 |
| 运行耗时 | 281.70 ms |
| 运行环境 | Python 3.12.14; Windows-11-10.0.22631-SP0 |

## 2 筛选概览

| 指标 | 数值 |
| :--- | ---: |
| 候选记忆 | 20 |
| 入选 / 淘汰 | 4 / 16 |
| Token 使用 / 剩余 | 200 / 0 |
| 预算利用率 U | 100.00% |
| 入选平均 Token | 50.00 |
| 得分和（入选） | 2.369591 |
| 时间异常条目 | 0 |
| 零分条目 | 0 |

**淘汰原因分布**

| 原因代码 | 中文说明 | 条目数 |
| :--- | :--- | ---: |
| selected | 入选 | 4 |
| relevance_insufficient | 相关性不足 | 0 |
| single_item_over_budget | 单条超预算 | 0 |
| k_cap | 条数上限 | 0 |
| budget_exceeded | 预算不足 | 16 |

## 3 入选记忆

| 排名 | 记忆编号 | 文本（节选） | K_i | T_i | S_i | Token | 累计 Token | 来源 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `lme_c5e8278d_s037_c02` | user: By the way, I just recently changed my last name, and I'm still getting used to it - it's funny, my old… | 0.7500 | 0.9529 | 0.7906 | 49 | 49 | answer_f6168136 |
| 2 | `lme_c5e8278d_s041_c03` | assistant: What a thoughtful gesture to add a personal touch to the kitchen appliance gift! assistant: Here a… | 0.5000 | 0.9711 | 0.5942 | 62 | 111 | aaf71ce2_2 |
| 3 | `lme_c5e8278d_s037_c39` | assistant: **First and Last Name:** Update your first and last name in your LinkedIn profile by clicking on t… | 0.5000 | 0.9529 | 0.5906 | 44 | 155 | answer_f6168136 |
| 5 | `lme_c5e8278d_s041_c12` | assistant: That sounds like an amazing bachelorette party! assistant: A beach weekend getaway with a mix of r… | 0.2500 | 0.9711 | 0.3942 | 45 | 200 | aaf71ce2_2 |

## 4 淘汰记忆

| 排序位置 | 记忆编号 | 文本（节选） | 综合得分 | Token | 淘汰原因 | 说明 |
| ---: | :--- | :--- | ---: | ---: | :--- | :--- |
| 4 | `lme_c5e8278d_s010_c03` | assistant: Here are some tips to help you transition to selling online: 1. assi… | 0.5662 | 52 | 预算不足 | tokens=52 > remaining=45 (used=155/200) |
| 6 | `lme_c5e8278d_s010_c25` | assistant: **Product showcases**: Share individual product photos or create a p… | 0.3662 | 62 | 预算不足 | tokens=62 > remaining=0 (used=200/200) |
| 7 | `lme_c5e8278d_s009_c02` | user: By the way, I took my grandma to her favorite park for a walk last Sunday… | 0.3653 | 43 | 预算不足 | tokens=43 > remaining=0 (used=200/200) |
| 8 | `lme_c5e8278d_s043_c23` | assistant: When tracking your fitness goals, consider the following: * **Set sp… | 0.1964 | 62 | 预算不足 | tokens=62 > remaining=0 (used=200/200) |
| 9 | `lme_c5e8278d_s042_c15` | assistant: As an AI language model, I don't have access to the latest informati… | 0.1953 | 58 | 预算不足 | tokens=58 > remaining=0 (used=200/200) |
| 10 | `lme_c5e8278d_s040_c43` | assistant: Here are some tips to ensure successful propagation and happy, healt… | 0.1928 | 58 | 预算不足 | tokens=58 > remaining=0 (used=200/200) |
| 11 | `lme_c5e8278d_s037_c01` | user: I need to update my address with my health insurance provider. user: Can… | 0.1906 | 32 | 预算不足 | tokens=32 > remaining=0 (used=200/200) |
| 12 | `lme_c5e8278d_s037_c03` | assistant: I'd be happy to help you update your address with your health insura… | 0.1906 | 64 | 预算不足 | tokens=64 > remaining=0 (used=200/200) |
| 13 | `lme_c5e8278d_s037_c74` | assistant: If you have any more questions or concerns, feel free to ask! | 0.1906 | 16 | 预算不足 | tokens=16 > remaining=0 (used=200/200) |
| 14 | `lme_c5e8278d_s030_c08` | assistant: Reishi Mushroom: Reishi has been shown to support the immune system… | 0.1871 | 45 | 预算不足 | tokens=45 > remaining=0 (used=200/200) |
| 15 | `lme_c5e8278d_s025_c38` | assistant: The Berry flavor of Vega Sport Performance Protein is a fruity and s… | 0.1764 | 54 | 预算不足 | tokens=54 > remaining=0 (used=200/200) |
| 16 | `lme_c5e8278d_s025_c62` | assistant: **Keep it flexible**: Don't be too hard on yourself if you miss a me… | 0.1764 | 48 | 预算不足 | tokens=48 > remaining=0 (used=200/200) |
| 17 | `lme_c5e8278d_s019_c09` | assistant: or notes * Desk accessories (paperweights, fun toys, etc.) **Step 4:… | 0.1720 | 52 | 预算不足 | tokens=52 > remaining=0 (used=200/200) |
| 18 | `lme_c5e8278d_s011_c31` | assistant: **Waterproof jacket or coat**: A waterproof and breathable jacket wi… | 0.1662 | 53 | 预算不足 | tokens=53 > remaining=0 (used=200/200) |
| 19 | `lme_c5e8278d_s006_c58` | assistant: 10:30 pm: Begin winding down for the night (e.g., take a warm bath,… | 0.1616 | 62 | 预算不足 | tokens=62 > remaining=0 (used=200/200) |
| 20 | `lme_c5e8278d_s006_c68` | assistant: Let's adjust your bedtime routine to start a bit earlier, aiming to… | 0.1616 | 29 | 预算不足 | tokens=29 > remaining=0 (used=200/200) |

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
| 时间基准 | 2023-05-30T22:36:00+00:00 |

### 动态规划参照（仅针对给定评分目标）

把预算装入视为 0-1 背包：在 Token 总和不超预算（以及条数上限）的约束下最大化入选条目的评分和。下表的“最优”是**相对于本报告评分函数**的最优，不代表真实相关性最优。

| 参照口径 | 贪心得分 | DP 得分 | 相对差距 | Token 使用（贪心 / DP） | Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 同约束 (B 与 K) | 2.369591 | 2.369591 | 0.000% | 200 / 200 | 1.000 |
| 仅预算 (B) | 2.369591 / 200 tok | 2.369591 / 200 tok | 0.000% | 200 / 200 | 1.000 |

同约束下贪心与 DP 的入选集合 Jaccard 为 1.000；贪心相对评分目标的损失为 0.000%。差距为 0 说明在给定评分下贪心恰好达到目标最优，并不说明评分本身有效。

## 6 数据质量与时间异常

校验与时间异常汇总：无。

未发现时间异常。

## 7 复现方式

```bash
python -m mia_lite audit --dialog E:\毕业论文\程序\reports\审计报告样例\data\dialog.json --memory E:\毕业论文\程序\reports\审计报告样例\data\memory.json --out reports/audit_demo --budget 200 --top-k 10 --alpha 0.8 --half-life 30.0 --keyword-mode overlap --tokenizer tiktoken
```

同一输入、配置与 Token 计数器会产生相同的候选排序、入选集合与淘汰原因；`audit_result.json`、`candidates.csv` 与 `run_manifest.json` 保存了逐条结果、配置与环境快照。

## 8 解释边界

- 本工具仅做给定候选集合上的离线筛选审计，不调用在线大模型，不替代真实系统的在线注入日志。
- 评分只使用关键词集合重叠与指数时间衰减；不包含语义相似度、事实更新或敏感信息判断。
- DP 的“最优”只针对本报告的评分目标；预算利用率高不等于注入内容更有用。
- 报告中的 Token 数只统计候选记忆文本，不含系统提示词、当前问题与模板。
- 若记忆缺少 `created_at` 或时间晚于时间基准，$T_i=0$；此时排序主要由关键词分数决定，不能据此推断记忆本身失效。

*MemAudit-Lite 1.0.0 · 审计编号 mia-116dbd2f7bd9*
