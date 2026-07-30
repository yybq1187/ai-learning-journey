# 离线评测回归报告

这份报告中的回答样例全部由我人工编写，没有调用任何模型。它只验证评测程序的确定性行为，不代表真实模型表现。

- 回归样例：12 条
- 符合预期：12 条
- 人工解释质量复核：未进行

## 覆盖范围

| 样例 | 任务 | 变体 | 结构通过 | 自动答案通过 | 错误类型 | 与预期一致 |
| --- | --- | --- | --- | --- | --- | --- |
| exact-correct | s2-task-001 | baseline | True | True | 无 | True |
| exact-wrong-high-confidence | s2-task-001 | baseline | True | False | exact_answer_mismatch, high_confidence_automatic_failure | True |
| exact-nfkc-whitespace | s2-task-001 | baseline | True | True | 无 | True |
| keywords-complete | s2-task-002 | baseline | True | True | explanation_not_manually_reviewed | True |
| keywords-partial-high-confidence | s2-task-002 | baseline | True | False | required_keyword_missing, high_confidence_automatic_failure, explanation_not_manually_reviewed | True |
| model-requests-review | s2-task-004 | baseline | True | True | model_requested_review, explanation_not_manually_reviewed | True |
| schema-and-answer-error | s2-task-001 | baseline | False | False | schema_error, exact_answer_mismatch | True |
| retrieval-citation-missing | s2-task-001 | retrieval | True | True | citation_missing | True |
| retrieval-citation-unknown | s2-task-001 | retrieval | False | True | schema_error, citation_unknown | True |
| json-parse-error | s2-task-001 | baseline | False | None | json_parse_error | True |
| api-error | s2-task-001 | baseline | False | None | api_error | True |
| empty-response | s2-task-001 | baseline | False | None | empty_response | True |

## 解释边界

精确题只执行 Unicode NFKC、大小写和空白规范化，不判断代数等价。解释题只统计 `final_answer`、`solution_outline` 和 `knowledge_points` 中的关键词覆盖。关键词齐全不代表解释完整或证明严谨，引用 ID 存在也不代表资料真正支持对应结论。
