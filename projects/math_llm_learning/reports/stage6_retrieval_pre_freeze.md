# 阶段六冻结前 BM25 覆盖检查

我复用阶段五固定的 40 个 source 和 80 个 evidence units，只在 development 与 calibration 上检查覆盖。
查询严格等于题面，程序没有把参考值、概念语法、工具参数或预期来源拼入查询。

- 任务数：60；
- Recall@3：54/60（90.0%）；
- BM25 参数保持 k1=1.5、b=0.75、top_k=3；
- 每个 source 继续提供两个 evidence units。

## 未命中项

- `s6-deve-algebra-02`：Top-3 为 openstax-algebra-zero-coefficient, openstax-calculus-rolle-theorem, openstax-algebra-square-nonnegative。
- `s6-deve-algebra-05`：Top-3 为 openstax-algebra-nonzero-division, openstax-calculus-critical-points, hefferon-linear-algebra-zero-dependent。
- `s6-cali-algebra-01`：Top-3 为 openstax-algebra-zero-coefficient, openstax-algebra-zero-product, hefferon-linear-algebra-invertible-columns。
- `s6-cali-algebra-02`：Top-3 为 openstax-algebra-zero-coefficient, openstax-probability-independent-product, openstax-algebra-square-nonnegative。
- `s6-cali-algebra-05`：Top-3 为 openstax-algebra-nonzero-division, openstax-algebra-zero-coefficient, openstax-algebra-square-nonnegative。
- `s6-cali-calculus-01`：Top-3 为 openstax-calculus-rational-power-rule, openstax-calculus-derivative-definition, openstax-calculus-absolute-value-corner。

## 边界

Recall@3 只检查预登记来源是否进入 Top-3，不判断引用内容是否支持模型结论，也不判断数学答案正确。
阶段六正式 evaluation 运行后，不根据结果修改语料、分词、BM25 参数或预期来源。
