# 数学任务集 v2 数据说明

我把阶段三任务集固定为 60 条自编中文数学任务，用来校准有限的自动评测规则，并为小规模真实实验提供分层样本。它不是公开考试题库，也不是通用数学能力基准。

## 数据结构

- 五个主题各 12 条：`algebra`、`calculus`、`linear_algebra`、`probability`、`statistics`。
- 题型为 30 条确定性任务、15 条概念任务、15 条解释或短证明任务。
- 固定划分为 `development / calibration / holdout = 30 / 15 / 15`，每个主题对应 `6 / 3 / 3`。
- 一共有 50 个 `family_id`。近义改写和边界对照题使用同一 family，任何 family 都不会跨越划分。
- 难度使用 `basic`、`advanced`、`confusable`，其中 `confusable` 专门记录容易由题意或概念边界造成误判的任务。

## 评分字段

每条任务的 `verification` 都明确保存：

- `method`：`exact`、`numeric`、`symbolic`、`concept` 或 `review`；
- `reference_answer`：人工检查过的短参考结论；
- `allowed_equivalent_forms`：有限的允许表面写法；
- `concept_groups`：概念任务每个必需概念的一组同义表达；
- `allowed_symbols`：符号任务可进入受限解析器的变量白名单；
- `tolerance`：数值比较的明确容差，本数据集当前全部使用 0。

`ambiguity_note` 记录题意边界，`expected_source_ids` 只表示检索时可能相关的固定教材片段。所有题面都是自编内容，并没有复制教材练习题；教材片段本身的许可继续由 `THIRD_PARTY_NOTICES.md` 管理。

## 可自动检查与不可自动检查的边界

- 数值层只解析整数、有限小数和单层分数，不执行任意代码。
- 符号层只支持短表达式、有限函数和声明过的变量；超出范围时进入复核。
- 概念组命中会保存真实命中片段，但关键词齐全不代表推理严谨。
- 所有 `review` 任务无论概念覆盖如何都保持 `needs_review=true`，程序不会声称已经审查了证明或解释质量。

## 生成与校验

```powershell
E:\work\project\.venv\Scripts\python.exe projects\math_llm_learning\src\build_stage3_dataset.py
E:\work\project\.venv\Scripts\python.exe projects\math_llm_learning\src\task_data_v2.py --write-splits
```

生成器用于保留可读的出题规格；公开 JSONL 是固定实验输入。校验器还会检查 60 个唯一 ID、60 个唯一题面、主题/题型/划分计数和 family 泄漏。
