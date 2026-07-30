# 阶段二无检索/有检索配对实验

我对 10 条固定自编数学任务分别运行 baseline 与 retrieval，共 20 个独立实验项。每题固定先运行 baseline，再运行 retrieval；我没有为了提高结果而选择性重跑答案错误或结构错误。

- 实验 ID：`stage2-codex-terra-paired-v1`
- 模型：`gpt-5.6-terra`
- 执行后端：`codex_cli`
- 后端参数：`{"codex_reasoning_effort": "low"}`
- 接口模式：`responses`
- Schema 模式：`codex_output_schema`
- 完整记录：20/20
- 人工解释质量复核：未进行

## 自动指标

| 指标 | baseline | retrieval |
| --- | ---: | ---: |
| 调用成功率 | 10/10 (1.000) | 10/10 (1.000) |
| 结构通过率 | 10/10 (1.000) | 10/10 (1.000) |
| 自动答案通过率 | 2/10 (0.200) | 2/10 (0.200) |
| 精确答案通过率 | 0/5 (0.000) | 0/5 (0.000) |
| 关键词覆盖率 | 7/10 (0.700) | 7/10 (0.700) |
| 引用存在率 | 0/10 (0.000) | 10/10 (1.000) |
| 引用 ID 合法率 | 10/10 (1.000) | 10/10 (1.000) |

## 逐题配对

| 任务 | 主题 | baseline 结构/答案 | retrieval 结构/答案 | retrieval 引用存在/ID 合法 |
| --- | --- | --- | --- | --- |
| s2-task-001 | algebra | True/False | True/False | True/True |
| s2-task-002 | algebra | True/False | True/False | True/True |
| s2-task-003 | calculus | True/False | True/False | True/True |
| s2-task-004 | calculus | True/True | True/True | True/True |
| s2-task-005 | linear_algebra | True/False | True/False | True/True |
| s2-task-006 | linear_algebra | True/False | True/False | True/True |
| s2-task-007 | probability | True/False | True/False | True/True |
| s2-task-008 | probability | True/False | True/False | True/True |
| s2-task-009 | statistics | True/False | True/False | True/True |
| s2-task-010 | statistics | True/True | True/True | True/True |

## 成本、token 与耗时

- `baseline`：输入 189176 tokens，输出 1914 tokens，总耗时 229971 ms；未配置价格或 token 不完整，无法计算完整费用。
- `retrieval`：输入 195669 tokens，输出 2461 tokens，总耗时 232651 ms；未配置价格或 token 不完整，无法计算完整费用。

## 解释边界

- 只有 10 条自编任务，不能作为通用数学能力基准。
- 关键词覆盖不代表解释完整或证明严谨。
- 引用 ID 合法不代表引用内容真正支持结论。
- BM25 只使用词项重合，不理解数学语义。
- 本实验没有人工解释质量复核，因此不比较解释质量提升。
- 若执行后端为 codex_cli，回答会受到 Codex 自身系统指令影响，不能等同于直接 API 请求。
