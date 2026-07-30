# 阶段三评测器 v2 离线校准

我用人工编写的正例、反例和安全边界样例检查评测器；本次运行没有调用模型，也不代表真实模型表现。

- 样例：20/20 通过
- 一致率：100.0%
- 验收阈值：95%
- 是否达到阈值：是

| 样例 | 方法 | 期望/实际状态 | 期望/实际表面分类 | 结果 |
| --- | --- | --- | --- | --- |
| norm-punctuation | exact | passed / passed | normalizable / normalizable | 通过 |
| norm-fullwidth | exact | passed / passed | normalizable / normalizable | 通过 |
| exact-wrong | exact | failed / failed | mismatch / mismatch | 通过 |
| numeric-fraction-decimal | numeric | passed / passed | numerically_equivalent / numerically_equivalent | 通过 |
| numeric-reduced-fraction | numeric | passed / passed | numerically_equivalent / numerically_equivalent | 通过 |
| numeric-wrong | numeric | failed / failed | mismatch / mismatch | 通过 |
| numeric-divzero | numeric | needs_review / needs_review | mismatch / mismatch | 通过 |
| numeric-code | numeric | needs_review / needs_review | mismatch / mismatch | 通过 |
| symbolic-power-one | symbolic | passed / passed | symbolically_equivalent / symbolically_equivalent | 通过 |
| symbolic-derivative-prefix | symbolic | passed / passed | symbolically_equivalent / symbolically_equivalent | 通过 |
| symbolic-expanded | symbolic | passed / passed | symbolically_equivalent / symbolically_equivalent | 通过 |
| symbolic-wrong | symbolic | failed / failed | mismatch / mismatch | 通过 |
| symbolic-unknown-variable | symbolic | needs_review / needs_review | mismatch / mismatch | 通过 |
| symbolic-attribute | symbolic | needs_review / needs_review | mismatch / mismatch | 通过 |
| concept-synonym | concept | passed / passed | not_applicable / not_applicable | 通过 |
| concept-partial | concept | failed / failed | not_applicable / not_applicable | 通过 |
| concept-false-positive-guard | concept | failed / failed | not_applicable / not_applicable | 通过 |
| review-complete-keywords | review | needs_review / needs_review | not_applicable / not_applicable | 通过 |
| review-missing-keyword | review | needs_review / needs_review | not_applicable / not_applicable | 通过 |
| exact-answer-prefix | exact | passed / passed | normalizable / normalizable | 通过 |

评测器只覆盖有限规则。超出白名单的符号表达式、无法安全解析的数值和所有解释/证明题会进入复核，不自动声称数学正确。
