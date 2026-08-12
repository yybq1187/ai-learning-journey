# 阶段三 20 题受控真实配对实验

我在离线校准通过后，对 20 条分层任务分别运行 baseline 和 retrieval，共 40 个独立调用。顺序固定为每题先 baseline 后 retrieval，没有为了改善结果选择性重跑。

- 实验 ID：`stage3-codex-terra-paired-v1`
- 模型：`gpt-5.6-terra`
- 后端：`codex_cli`
- 完整记录：40/40
- 人工解释质量复核：未进行

| 指标 | baseline | retrieval |
| --- | ---: | ---: |
| 调用成功 | 20/20 (100.0%) | 20/20 (100.0%) |
| 结构通过 | 20/20 (100.0%) | 20/20 (100.0%) |
| 自动答案通过 | 7/10 (70.0%) | 9/12 (75.0%) |
| 确定性任务通过 | 3/10 (30.0%) | 5/10 (50.0%) |
| 概念任务通过 | 4/5 (80.0%) | 4/5 (80.0%) |
| 需要复核 | 10/20 (50.0%) | 8/20 (40.0%) |
| 引用存在 | 0/20 (0.0%) | 20/20 (100.0%) |
| 引用 ID 合法 | 20/20 (100.0%) | 20/20 (100.0%) |

## 逐题配对

| 任务 | 主题/题型 | baseline | retrieval | retrieval 引用 |
| --- | --- | --- | --- | --- |
| s3-algebra-01 | algebra / deterministic | passed (normalizable) | passed (normalizable) | True / True |
| s3-algebra-03 | algebra / deterministic | failed (mismatch) | failed (mismatch) | True / True |
| s3-algebra-05 | algebra / concept | passed (not_applicable) | passed (not_applicable) | True / True |
| s3-algebra-06 | algebra / explanation | needs_review (not_applicable) | needs_review (not_applicable) | True / True |
| s3-calculus-01 | calculus / deterministic | needs_review (mismatch) | passed (symbolically_equivalent) | True / True |
| s3-calculus-03 | calculus / deterministic | failed (mismatch) | failed (mismatch) | True / True |
| s3-calculus-05 | calculus / concept | passed (not_applicable) | passed (not_applicable) | True / True |
| s3-calculus-06 | calculus / explanation | needs_review (not_applicable) | needs_review (not_applicable) | True / True |
| s3-linear-algebra-01 | linear_algebra / deterministic | passed (numerically_equivalent) | passed (numerically_equivalent) | True / True |
| s3-linear-algebra-03 | linear_algebra / deterministic | passed (numerically_equivalent) | passed (numerically_equivalent) | True / True |
| s3-linear-algebra-05 | linear_algebra / concept | passed (not_applicable) | passed (not_applicable) | True / True |
| s3-linear-algebra-06 | linear_algebra / explanation | needs_review (not_applicable) | needs_review (not_applicable) | True / True |
| s3-probability-01 | probability / deterministic | needs_review (mismatch) | passed (numerically_equivalent) | True / True |
| s3-probability-03 | probability / deterministic | needs_review (mismatch) | needs_review (mismatch) | True / True |
| s3-probability-05 | probability / concept | passed (not_applicable) | passed (not_applicable) | True / True |
| s3-probability-06 | probability / explanation | needs_review (not_applicable) | needs_review (not_applicable) | True / True |
| s3-statistics-01 | statistics / deterministic | needs_review (mismatch) | needs_review (mismatch) | True / True |
| s3-statistics-03 | statistics / deterministic | needs_review (mismatch) | needs_review (mismatch) | True / True |
| s3-statistics-05 | statistics / concept | failed (not_applicable) | failed (not_applicable) | True / True |
| s3-statistics-06 | statistics / explanation | needs_review (not_applicable) | needs_review (not_applicable) | True / True |

## 引用内容支持复核

- 是否逐条复核：True
- 状态计数：`{"supported": 14, "unrelated": 3, "weak": 3}`
- 说明：逐条核对 retrieval 回答中的核心引用 claim 与固定教材片段；未复核 baseline（无引用）。

## 限制

- 20 条分层自编任务仍然是小样本，不能外推为通用数学能力。
- 解释和短证明没有人工质量复核，只报告 needs_review 与概念覆盖。
- 引用 ID 存在或合法不代表引用内容必然支持结论；内容支持需另行复核。
- Codex CLI 带有自身系统上下文，结果不能等同于直接 API 调用。
- 没有选择性重跑错误答案，也没有设置必须达到的准确率。
