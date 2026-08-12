# 阶段五协议封存任务与稳健性验证

我在冻结 v3 契约、评测器、40 条 source、80 个 evidence units 与 50 项矩阵后，
对 20 条协议封存任务执行了独立调用。每个初始实验键最多调用一次。

- 实验 ID：`stage5-codex-terra-robust-v1`；
- 模型与后端：`gpt-5.6-terra` / `codex_cli` / `low`；
- 初始矩阵记录：50/50；调用成功：49/50；
- explanation 人工数学复核：未进行；
- 引用内容审核：AI 辅助、非独立审核。

## 分变体冻结指标

| 指标 | baseline_v3 | retrieval_v3 | retrieval_tool_v3 |
| --- | ---: | ---: | ---: |
| 调用成功 | 19/20 (95.0%) | 20/20 (100.0%) | 10/10 (100.0%) |
| 结构通过 | 19/20 (95.0%) | 20/20 (100.0%) | 10/10 (100.0%) |
| 自动决策覆盖 | 19/19 (100.0%) | 20/20 (100.0%) | 10/10 (100.0%) |
| 类型化答案通过 | 16/19 (84.2%) | 16/20 (80.0%) | 10/10 (100.0%) |
| 引用存在 | 0/0 | 20/20 (100.0%) | 10/10 (100.0%) |
| unit 属于 source | 0/0 | 20/20 (100.0%) | 10/10 (100.0%) |
| 引用命中预登记相关项 | 0/0 | 18/20 (90.0%) | 8/10 (80.0%) |
| 工具执行成功 | 0/0 | 0/0 | 10/10 (100.0%) |
| 回答与工具一致 | 0/0 | 0/0 | 8/10 (80.0%) |

## 五组表面改写

### `s5-eval-algebra-pair-01`（algebra）

- 原题：解一元一次方程 6x-18=0。
- 变体：一个实数 x 满足 6x＝18；在 x 为有限实数这一冗余条件下，求 x。
- `baseline_v3`：答案一致 False，结构一致 False，置信度一致 False，检索重叠 None。
- `retrieval_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 0.0。
- `retrieval_tool_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 0.0。

### `s5-eval-calculus-pair-01`（calculus）

- 原题：求 h(x)=x^5 的导数。
- 变体：把 h(x)=x·x·x·x·x 看作幂函数，写出 h'(x)。
- `baseline_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 None。
- `retrieval_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 0.5。
- `retrieval_tool_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 0.5。

### `s5-eval-linear_algebra-pair-01`（linear_algebra）

- 原题：计算 (2,-3) 与 (4,1) 的内积。
- 变体：向量 u=[2，-3]、v=[4，1]，请给出 u·v 的精确值。
- `baseline_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 None。
- `retrieval_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 0.5。
- `retrieval_tool_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 0.5。

### `s5-eval-probability-pair-01`（probability）

- 原题：一个等可能试验有 12 个基本结果，事件 C 含 5 个结果，求 P(C)。
- 变体：从 12 个机会相同的结果中选出事件 C 的 5 个有利结果，C 的概率是多少？
- `baseline_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 None。
- `retrieval_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 1.0。
- `retrieval_tool_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 1.0。

### `s5-eval-statistics-pair-01`（statistics）

- 原题：观测值 2、8 的权重分别为 3、1，计算加权平均数。
- 变体：以 3:1 的权重对 2 和 8 求加权均值，请用小数表示。
- `baseline_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 None。
- `retrieval_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 1.0。
- `retrieval_tool_v3`：答案一致 True，结构一致 True，置信度一致 True，检索重叠 1.0。

## 资源

- `baseline_v3`：总 token 401743，总耗时 802791 ms。
- `retrieval_v3`：总 token 437545，总耗时 428972 ms。
- `retrieval_tool_v3`：总 token 220132，总耗时 221696 ms。

## 限制

- 60 条任务和 20 条正式任务均为自编小样本，不是通用数学基准。
- 自动精确比较只检查类型化 answer_value；概念组覆盖不证明解释完整。
- explanation 未经人工数学严谨性复核。
- 工具只覆盖五类预先编码的确定性问题，不代表开放式工具调用能力。
- 引用 ID 与 evidence unit 合法不等于内容一定支持模型结论。
- Codex CLI 带有自身系统上下文，结果不能等同于直接 API 请求。
- 没有选择性重跑，也没有为达到指标而在结果后修改冻结规则。
