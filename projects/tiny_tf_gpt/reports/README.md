# 公开报告目录

当前报告均由本地脚本生成，并且只保留复现所需的脱敏字段：

- `environment_report.json`：TensorFlow 版本、设备与 CPU/GPU 实算；
- `foundations_report.json`：解析梯度、自动微分和最小线性回归；
- `preparation_summary.json`：准备阶段机器可读摘要；
- `PREPARATION_SUMMARY.md`：准备阶段中文学习总结。

后续模型权重、原始 TensorBoard event 和本地训练状态不会放在这里，它们保留
在 Git 忽略目录；公开报告只保存必要指标和有限生成样例。
