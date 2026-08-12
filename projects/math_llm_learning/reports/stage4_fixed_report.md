# 阶段四短答案、检索与受控工具固定评测实验

我对 15 条固定评测任务运行 35 个独立实验项：确定性题比较 baseline、retrieval 与 retrieval-tool，概念题和解释题比较 baseline 与 retrieval。每个初始实验键最多调用一次。

- 实验 ID：`stage4-codex-terra-fixed-v1`
- 模型：`gpt-5.6-terra`
- 后端：`codex_cli`，reasoning effort：`low`
- 初始矩阵记录：35/35；调用成功：34/35
- explanation 人工数学复核：未进行
- 评测定位：这 15 条任务在阶段四设计期间已经可见，因此称为固定评测集，不作为严格盲测泛化证据。

## 分变体自动指标

| 指标 | baseline_v2 | retrieval_v2 | retrieval_tool_v2 |
| --- | ---: | ---: | ---: |
| 调用成功 | 14/15 (93.3%) | 15/15 (100.0%) | 5/5 (100.0%) |
| 结构通过 | 14/15 (93.3%) | 15/15 (100.0%) | 5/5 (100.0%) |
| 短答案通过 | 2/6 (33.3%) | 5/8 (62.5%) | 1/1 (100.0%) |
| 引用存在 | 0/0 (不适用) | 15/15 (100.0%) | 5/5 (100.0%) |
| 引用已知 | 0/0 (不适用) | 15/15 (100.0%) | 5/5 (100.0%) |
| 引用来自 Top-3 | 0/0 (不适用) | 15/15 (100.0%) | 5/5 (100.0%) |
| 引用命中预登记来源 | 0/0 (不适用) | 15/15 (100.0%) | 5/5 (100.0%) |
| 工具执行成功 | 0/0 (不适用) | 0/0 (不适用) | 5/5 (100.0%) |
| 回答与工具一致 | 0/0 (不适用) | 0/0 (不适用) | 1/5 (20.0%) |

## 逐题对照

| 任务 | 主题/题型 | baseline 答案 | retrieval 答案/引用 | tool 答案/一致性 |
| --- | --- | --- | --- | --- |
| `s3-algebra-10` | algebra / deterministic | None | True / True | True / True |
| `s3-algebra-11` | algebra / concept | True | True / True | 不适用 |
| `s3-algebra-12` | algebra / explanation | None | None / True | 不适用 |
| `s3-calculus-10` | calculus / deterministic | None | None / True | None / False |
| `s3-calculus-11` | calculus / concept | False | False / True | 不适用 |
| `s3-calculus-12` | calculus / explanation | None | None / True | 不适用 |
| `s3-linear-algebra-10` | linear_algebra / deterministic | None | True / True | None / False |
| `s3-linear-algebra-11` | linear_algebra / concept | False | True / True | 不适用 |
| `s3-linear-algebra-12` | linear_algebra / explanation | None | None / True | 不适用 |
| `s3-probability-10` | probability / deterministic | True | True / True | None / False |
| `s3-probability-11` | probability / concept | False | False / True | 不适用 |
| `s3-probability-12` | probability / explanation | None | None / True | 不适用 |
| `s3-statistics-10` | statistics / deterministic | None | None / True | None / False |
| `s3-statistics-11` | statistics / concept | False | False / True | 不适用 |
| `s3-statistics-12` | statistics / explanation | None | None / True | 不适用 |

## Token 与耗时

- `baseline_v2`：总 token 291541，总耗时 314094 ms，高置信度自动失败 4。
- `retrieval_v2`：总 token 321781，总耗时 345753 ms，高置信度自动失败 3。
- `retrieval_tool_v2`：总 token 108102，总耗时 95664 ms，高置信度自动失败 0。

## 限制

- 15 条自编固定评测任务仍是小样本，不能外推为通用数学能力。
- 这些任务在阶段四设计期间已经可见，因此不属于严格盲测集。
- explanation 未经人工数学复核；关键词覆盖不代表解释完整或证明严谨。
- 引用 ID 合法、来自 Top-3 或属于预登记来源，都不等于引用内容必然支持结论。
- 五个白名单工具只覆盖预先编码的确定性问题，不代表通用工具调用能力。
- Codex CLI 带有自身系统上下文，结果不能等同于直接 API 请求。
- 没有选择性重跑结构或答案错误，也没有设置必须达到的准确率。
