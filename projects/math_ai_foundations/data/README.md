# 数据说明

## 文件

`sample/math_tasks_sample.jsonl` 是一份 JSON Lines 文件：每一行都是一条独立的数学任务记录。

## 字段

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `id` | 字符串 | 唯一任务编号。 |
| `topic` | 字符串 | 一级主题，例如 `probability` 或 `calculus`。 |
| `subtopic` | 字符串 | 更具体的知识点。 |
| `difficulty` | 字符串 | 当前只允许 `easy`、`medium`、`hard`。 |
| `question_type` | 字符串 | 任务形式，例如 `calculation`、`short_answer`、`proof_outline`、`concept_explanation`。 |
| `question` | 字符串 | 简短的数学任务文本。 |
| `answer_format` | 字符串 | 我期望未来答案呈现的基本形式。 |
| `verifier_type` | 字符串 | 未来可考虑的验证方式；目前只是规划字段。 |
| `source_note` | 字符串 | 题目来源与使用边界说明。 |

## 当前使用边界

- 当前样例全部由我手工编写，用于练习 JSONL、数据校验和统计流程。
- 我不会把来源不明确的题目、教材截图或受版权保护题库直接加入公开数据。
- 后续如果加入公开资料，我会记录来源、许可和必要的改写说明。
