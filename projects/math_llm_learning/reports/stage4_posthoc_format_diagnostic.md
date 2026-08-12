# 阶段四确定性短答案的结果后格式诊断

我在查看真实响应后发现，冻结解析器无法处理部分带中文前缀、定义域说明、Unicode 根号或附带小数的正确短答案。因此我增加了一个单独的离线诊断，但不修改冻结主指标。

- 是否在查看结果后建立：是
- 是否替换冻结主指标：否
- 范围：只处理 15 个确定性实验项的有限数值、平方根和简单分式格式。

| 变体 | 有响应的确定性项 | 格式提取后等价 | 工具结果等价 |
| --- | ---: | ---: | ---: |
| `baseline_v2` | 4 | 4/4 | 不适用 |
| `retrieval_v2` | 5 | 5/5 | 不适用 |
| `retrieval_tool_v2` | 5 | 5/5 | 5/5 |

## 逐项诊断

| 任务 | 变体 | 原短答案 | 提取候选 | 状态 |
| --- | --- | --- | --- | --- |
| `s3-algebra-10` | `baseline_v2` | — | `—` | call_or_structure_failure |
| `s3-algebra-10` | `retrieval_v2` | x=2。 | `x=2。` | frozen_passed |
| `s3-algebra-10` | `retrieval_tool_v2` | x=2。 | `x=2。` | frozen_passed |
| `s3-calculus-10` | `baseline_v2` | 当 x>0 时，f'(x)=\frac{1}{2\sqrt{x}}。 | `当 x>0 时,f'(x)=(1)/(2sqrt(x))。` | posthoc_equivalent_after_format_extraction |
| `s3-calculus-10` | `retrieval_v2` | 当 x>0 时，f'(x)=1/(2\sqrt{x})。 | `当 x>0 时,f'(x)=1/(2sqrt(x))。` | posthoc_equivalent_after_format_extraction |
| `s3-calculus-10` | `retrieval_tool_v2` | 当 x>0 时，f'(x)=1/(2√x)。 | `当 x>0 时,f'(x)=1/(2sqrt(x))。` | posthoc_equivalent_after_format_extraction |
| `s3-linear-algebra-10` | `baseline_v2` | 内积为 1。 | `1` | posthoc_equivalent_after_format_extraction |
| `s3-linear-algebra-10` | `retrieval_v2` | (1,2)·(3,-1)=1。 | `1` | frozen_passed |
| `s3-linear-algebra-10` | `retrieval_tool_v2` | 内积为 1。 | `1` | posthoc_equivalent_after_format_extraction |
| `s3-probability-10` | `baseline_v2` | 概率为 1/3。 | `1/3` | frozen_passed |
| `s3-probability-10` | `retrieval_v2` | 概率为 1/3。 | `1/3` | frozen_passed |
| `s3-probability-10` | `retrieval_tool_v2` | 点数大于 4 的概率是 1/3。 | `1/3` | posthoc_equivalent_after_format_extraction |
| `s3-statistics-10` | `baseline_v2` | 加权平均数是 3.5。 | `3.5` | posthoc_equivalent_after_format_extraction |
| `s3-statistics-10` | `retrieval_v2` | 加权平均数是 7/2，即 3.5。 | `3.5` | posthoc_equivalent_after_format_extraction |
| `s3-statistics-10` | `retrieval_tool_v2` | 加权平均数为 7/2，即 3.5。 | `3.5` | posthoc_equivalent_after_format_extraction |

## 限制

- 规则是在查看真实回答后增加，不能作为预注册或冻结主评测。
- 只检查结果等价，不审查 explanation 的数学严谨性。
- 没有将概念题同义表达扩展纳入诊断，避免结果后扩大关键词 rubric。
- 这一诊断不改变原始日志、冻结评测值或高置信度失败计数。
