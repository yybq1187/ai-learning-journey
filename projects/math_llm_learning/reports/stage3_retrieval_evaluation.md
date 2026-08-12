# 阶段三受控子集 BM25 检索诊断

我只用 20 条题目的题面查询阶段二固定的 10 条教材片段。参考答案、概念组和预期来源都没有进入查询。

- 任务命中：19/20 (95.0%)
- Recall@3：19/20 (95.0%)
- BM25：`k1=1.5`，`b=0.75`

| 任务 | 主题/题型 | 预期来源 | Top-3 | 命中 |
| --- | --- | --- | --- | --- |
| s3-algebra-01 | algebra / deterministic | `openstax-algebra-linear-equation` | `openstax-algebra-linear-equation, openstax-algebra-square-nonnegative, openstax-calculus-power-rule` | True |
| s3-algebra-03 | algebra / deterministic | `openstax-algebra-linear-equation` | `openstax-algebra-square-nonnegative, openstax-algebra-linear-equation, openstax-calculus-power-rule` | True |
| s3-algebra-05 | algebra / concept | `openstax-algebra-linear-equation` | `openstax-algebra-linear-equation, hefferon-linear-algebra-zero-dependent, openstax-probability-independent-product` | True |
| s3-algebra-06 | algebra / explanation | `openstax-algebra-square-nonnegative` | `openstax-algebra-square-nonnegative, openstax-calculus-power-rule, openstax-probability-binomial-coin` | True |
| s3-calculus-01 | calculus / deterministic | `openstax-calculus-power-rule` | `openstax-calculus-power-rule, openstax-algebra-square-nonnegative, openstax-algebra-linear-equation` | True |
| s3-calculus-03 | calculus / deterministic | `openstax-calculus-power-rule` | `openstax-calculus-power-rule, openstax-algebra-square-nonnegative, openstax-calculus-mvt-conditions` | True |
| s3-calculus-05 | calculus / concept | `openstax-calculus-power-rule` | `openstax-calculus-mvt-conditions, openstax-calculus-power-rule, openstax-statistics-type-one-error` | True |
| s3-calculus-06 | calculus / explanation | `openstax-calculus-mvt-conditions` | `openstax-calculus-mvt-conditions, hefferon-linear-algebra-trace, openstax-probability-independent-product` | True |
| s3-linear-algebra-01 | linear_algebra / deterministic | `hefferon-linear-algebra-trace` | `hefferon-linear-algebra-trace, openstax-statistics-arithmetic-mean, openstax-probability-binomial-coin` | True |
| s3-linear-algebra-03 | linear_algebra / deterministic | `hefferon-linear-algebra-zero-dependent` | `hefferon-linear-algebra-trace, openstax-algebra-square-nonnegative, openstax-probability-binomial-coin` | False |
| s3-linear-algebra-05 | linear_algebra / concept | `hefferon-linear-algebra-trace` | `hefferon-linear-algebra-trace, openstax-algebra-linear-equation, hefferon-linear-algebra-zero-dependent` | True |
| s3-linear-algebra-06 | linear_algebra / explanation | `hefferon-linear-algebra-zero-dependent` | `hefferon-linear-algebra-zero-dependent, openstax-algebra-linear-equation, openstax-probability-independent-product` | True |
| s3-probability-01 | probability / deterministic | `openstax-probability-binomial-coin` | `openstax-probability-binomial-coin, openstax-probability-independent-product, openstax-statistics-type-one-error` | True |
| s3-probability-03 | probability / deterministic | `openstax-probability-binomial-coin` | `openstax-probability-binomial-coin, openstax-algebra-linear-equation, openstax-statistics-type-one-error` | True |
| s3-probability-05 | probability / concept | `openstax-probability-independent-product` | `openstax-probability-independent-product, openstax-probability-binomial-coin, openstax-calculus-mvt-conditions` | True |
| s3-probability-06 | probability / explanation | `openstax-probability-binomial-coin` | `openstax-probability-binomial-coin, openstax-probability-independent-product, openstax-algebra-linear-equation` | True |
| s3-statistics-01 | statistics / deterministic | `openstax-statistics-arithmetic-mean` | `openstax-statistics-arithmetic-mean, openstax-algebra-square-nonnegative, openstax-probability-binomial-coin` | True |
| s3-statistics-03 | statistics / deterministic | `openstax-statistics-arithmetic-mean` | `openstax-statistics-arithmetic-mean, openstax-calculus-power-rule, openstax-probability-binomial-coin` | True |
| s3-statistics-05 | statistics / concept | `openstax-statistics-arithmetic-mean` | `openstax-statistics-arithmetic-mean, hefferon-linear-algebra-zero-dependent, openstax-algebra-linear-equation` | True |
| s3-statistics-06 | statistics / explanation | `openstax-statistics-type-one-error` | `openstax-statistics-type-one-error, openstax-algebra-linear-equation, openstax-probability-binomial-coin` | True |

这个诊断不把检索命中包装成回答质量。对于超出固定片段直接范围的边界题，BM25 仍会返回三个结果；低相关结果会真实进入 retrieval 提示词，这正是配对实验需要观察的限制。
