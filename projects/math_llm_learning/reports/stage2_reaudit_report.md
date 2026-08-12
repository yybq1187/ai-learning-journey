# 阶段二真实结果的阶段三分层再审计

我把阶段二原先混在一起的字符串失败、数学错误和引用支持情况拆开重新检查。第一遍只运行显式规则；第二遍使用独立保存的逐题复核，冲突没有被覆盖。

- 真实回答：20 条
- 数学正确：19 条
- 数学错误：1 条
- 原判失败中归因于评测器：15 条
- 归因于模型：1 条
- 两遍审计冲突：14 条（全部保留在 JSONL）

| 变体 | 数学状态 | 表面状态 | 失败来源 | 引用支持 |
| --- | --- | --- | --- | --- |
| baseline | `{"correct": 9, "incorrect": 1}` | `{"mismatch": 3, "normalizable": 1, "not_applicable": 5, "symbolically_equivalent": 1}` | `{"evaluator": 7, "model": 1, "none": 2}` | `{"not_reviewed": 10}` |
| retrieval | `{"correct": 10}` | `{"mismatch": 2, "normalizable": 1, "not_applicable": 5, "numerically_equivalent": 1, "symbolically_equivalent": 1}` | `{"evaluator": 8, "none": 2}` | `{"supported": 10}` |

最关键的变化是：旧评测器报告的 10 条精确答案失败中，多数其实是标点、答案前缀或推导文本导致的表面不匹配。真正明确的模型数学错误只有 baseline 硬币题，它把题意额外重复了一次并得到 1/16。

解释题的自动概念覆盖仍不等于证明严谨性。第二遍复核给出的数学状态用于本次小样本审计，不能外推为通用评测能力。
