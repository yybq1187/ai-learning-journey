# 阶段五冻结前 BM25 覆盖检查

我只在 development 与 calibration 上检查 40 条固定语料的 source 级检索覆盖。
查询严格等于题面，程序没有把参考值、概念组、工具结果或预期来源拼入查询。

- 任务数：40；
- Recall@3：37/40（92.5%）；
- 每个 Top-3 source 提供两个 evidence units，因此每次检索最多提供 6 个单元。

## 未命中项

- `s5-dev-algebra-01`：Top-3 为 openstax-algebra-zero-coefficient, openstax-algebra-zero-product, hefferon-linear-algebra-invertible-columns。
- `s5-dev-algebra-02`：Top-3 为 openstax-algebra-zero-coefficient, openstax-algebra-square-nonnegative, openstax-calculus-rolle-theorem。
- `s5-cal-calculus-02`：Top-3 为 openstax-calculus-rational-power-rule, openstax-calculus-absolute-value-corner, openstax-calculus-derivative-definition。

## 边界

Recall@3 只说明预登记来源是否出现在 Top-3，不说明该来源一定支持模型的具体结论，
也不说明数学回答正确。正式 evaluation 运行后不再修改语料、分词或 BM25 参数。
