# 阶段四 40 条固定语料 BM25 冻结评估

我先在阶段三开发集与校准集上检查扩展语料，再冻结参数并查看阶段四固定评测集。两部分查询都只使用题面。

- 固定语料：40 条；SHA-256：`3664049fb163a1648c899e5c69e5f69310258ce5689f5411cfd8f2fd10706dfe`
- BM25：`k1=1.5`，`b=0.75`，`top_k=3`
- 开发/校准任务命中：44/45；Recall@3：49/51 (96.1%)
- 固定评测任务命中：15/15；Recall@3：17/18 (94.4%)
- 评测定位：这 15 条任务在阶段四设计期间已经可见，因此称为固定评测集，不作为严格盲测泛化证据。

## 固定评测集逐题 Top-3

| 任务 | 主题/题型 | 预期来源 | Top-3 | 命中 |
| --- | --- | --- | --- | --- |
| `s3-algebra-10` | algebra / deterministic | openstax-algebra-linear-equation, openstax-algebra-equivalent-operations | openstax-algebra-nonzero-division, openstax-algebra-zero-coefficient, openstax-algebra-linear-equation | True |
| `s3-algebra-11` | algebra / concept | openstax-algebra-zero-product | openstax-algebra-zero-coefficient, openstax-algebra-equivalent-operations, openstax-algebra-zero-product | True |
| `s3-algebra-12` | algebra / explanation | openstax-algebra-nonzero-division | openstax-algebra-nonzero-division, openstax-algebra-equivalent-operations, openstax-algebra-zero-coefficient | True |
| `s3-calculus-10` | calculus / deterministic | openstax-calculus-rational-power-rule, openstax-calculus-power-rule | openstax-calculus-rational-power-rule, openstax-calculus-derivative-definition, openstax-calculus-power-rule | True |
| `s3-calculus-11` | calculus / concept | openstax-calculus-critical-points | openstax-calculus-critical-points, openstax-calculus-differentiable-continuous, openstax-calculus-rolle-theorem | True |
| `s3-calculus-12` | calculus / explanation | openstax-calculus-rolle-theorem, openstax-calculus-mvt-conditions | openstax-calculus-rolle-theorem, openstax-calculus-mvt-conditions, openstax-calculus-critical-points | True |
| `s3-linear-algebra-10` | linear_algebra / deterministic | hefferon-linear-algebra-dot-product | hefferon-linear-algebra-dot-product, openstax-statistics-weighted-mean, hefferon-linear-algebra-trace | True |
| `s3-linear-algebra-11` | linear_algebra / concept | hefferon-linear-algebra-rank-nullity | hefferon-linear-algebra-rank-nullity, hefferon-linear-algebra-determinant-two-by-two, hefferon-linear-algebra-zero-dependent | True |
| `s3-linear-algebra-12` | linear_algebra / explanation | hefferon-linear-algebra-invertible-columns | hefferon-linear-algebra-invertible-columns, hefferon-linear-algebra-basis, hefferon-linear-algebra-determinant-two-by-two | True |
| `s3-probability-10` | probability / deterministic | openstax-probability-sample-space | openstax-probability-sample-space, openstax-probability-binomial-coin, openstax-probability-continuous-point | True |
| `s3-probability-11` | probability / concept | openstax-probability-total-probability | openstax-probability-total-probability, openstax-probability-independent-product, openstax-probability-mutually-exclusive-independent | True |
| `s3-probability-12` | probability / explanation | openstax-probability-continuous-point | openstax-probability-continuous-point, openstax-probability-sample-space, openstax-calculus-absolute-value-corner | True |
| `s3-statistics-10` | statistics / deterministic | openstax-statistics-weighted-mean | openstax-statistics-weighted-mean, openstax-statistics-arithmetic-mean, openstax-statistics-median | True |
| `s3-statistics-11` | statistics / concept | openstax-statistics-confidence-coverage | openstax-statistics-confidence-coverage, openstax-statistics-type-one-error, openstax-probability-binomial-coin | True |
| `s3-statistics-12` | statistics / explanation | openstax-statistics-correlation-causation | openstax-statistics-correlation-causation, hefferon-linear-algebra-scalar-multiple-dependent, hefferon-linear-algebra-zero-dependent | True |

## 边界

- 查询只使用 question；reference_answer、concept_groups、工具结果和 expected_source_ids 都不进入检索。
- Recall@3 只衡量预登记 source_id 是否被词项检索命中，不表示资料能证明回答或模型数学正确。
