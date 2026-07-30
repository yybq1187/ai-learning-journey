# 阶段二数据说明

`tasks/math_llm_tasks.jsonl` 是阶段二当前使用的固定任务子集。它由 `src/build_task_subset.py` 从阶段一的 100 条自编数学任务中生成，共 10 条，五个主题各 2 条。

每条记录分为两部分：

- 模型输入字段：`id`、`source_task_id`、`topic`、`difficulty` 和 `question`；
- 评测字段：`evaluation.reference_answer`、`evaluation.answer_kind` 和 `evaluation.required_keywords`。

`src/task_data.py` 中的 `build_prompt_input()` 只会返回模型输入字段。这个边界用于防止参考答案意外进入提示词。后续真实调用记录会保存在 Git 忽略的 `artifacts/` 中；只有经过检查的汇总报告和少量脱敏示例会公开。

当前任务全部来自我在阶段一编写的学习样例，不是公开题库或通用数学基准。

## 固定检索语料

`corpus/` 保存 10 条短篇双语教材片段：

- `openstax_chunks.jsonl`：8 条 OpenStax 片段，使用 CC BY-NC-SA 4.0，包含非商业限制；
- `hefferon_chunks.jsonl`：2 条 Jim Hefferon *Linear Algebra* 片段，我在双许可中选择 CC BY-SA 3.0。

两个文件保持分开，`src/corpus.py` 会按文件校验预期许可证。每条记录都保留 `source_id`、中英文短文、教材、作者、章节、官方链接、许可链接和改动说明。完整署名与权利边界见 [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。

`retrieval_expectations.json` 是我为 10 条任务逐条标记的预期相关 `source_id`，只在 BM25 检索结束后计算 Recall@3，不进入查询，也不进入模型提示词。
