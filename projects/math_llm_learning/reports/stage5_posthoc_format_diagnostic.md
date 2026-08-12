# 阶段五工具一致性结果后有限格式诊断

这个诊断在查看正式结果后创建，`created_after_result_inspection=true`，并且
`replaces_frozen_metrics=false`。冻结主指标仍是 8/10。

我只检查两个 `decimal` 任务中“模型十进制 `3.5`”与“工具精确分数 `7/2`”是否可由
`Fraction` 判定为同一个数。有限格式诊断为 10/10。
这说明冻结 8/10 主要暴露了工具参考格式桥梁缺失，不能用结果后诊断覆盖原指标。
