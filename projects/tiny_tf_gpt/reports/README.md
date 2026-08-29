# 公开报告目录

当前报告均由本地脚本生成，并且只保留复现所需的脱敏字段：

- `environment_report.json`：TensorFlow 版本、设备与 CPU/GPU 实算；
- `foundations_report.json`：解析梯度、自动微分和最小线性回归；
- `preparation_summary.json`：准备阶段机器可读摘要；
- `PREPARATION_SUMMARY.md`：准备阶段中文学习总结。
- `stage_b_foundations_report.json`：阶段 B 张量、`tf.data`、两种更新方式和执行模式结果；
- `STAGE_B_SUMMARY.md`：阶段 B 中文学习总结、验收与限制。
- `stage_c_data_report.json`：阶段 C 来源、清洗、连续切分、字符词表和窗口统计；
- `STAGE_C_SUMMARY.md`：阶段 C 中文学习总结、数据边界与下一步。
- `stage_d_bigram_report.json`：阶段 D 冻结配置、训练历史、三种基线、测试指标、生成样例和执行审计；
- `STAGE_D_SUMMARY.md`：阶段 D 中文学习总结、真实失败、结果与边界；
- `figures/stage_d_loss_curve.png`：训练与验证交叉熵曲线；
- `figures/stage_d_baseline_comparison.png`：均匀、计数和可训练 Bigram 对照；
- `figures/stage_d_transition_heatmap.png`：部分字符的已学习转移概率。
- `stage_e_attention_report.json`：阶段 E 配置、公式参考、因果性、梯度、dropout 和 Keras 语义对照；
- `STAGE_E_SUMMARY.md`：阶段 E 第一人称学习总结和实现边界；
- `figures/stage_e_causal_mask.png`：长度 4 的下三角可见规则；
- `figures/stage_e_attention_weights.png`：固定合成输入下第一个 head 的随机初始化注意力概率。
- `stage_f_decoder_report.json`：阶段 F 完整前向结构、参数、因果性、位置表示、梯度、dropout 和序列化证据；
- `STAGE_F_SUMMARY.md`：阶段 F 第一人称学习总结、实际失败与训练边界；
- `figures/stage_f_decoder_architecture.png`：随机初始化 decoder-only 前向数据流；
- `figures/stage_f_parameter_breakdown.png`：824,576 个参数的组件分布。

后续模型权重、原始 TensorBoard event 和本地训练状态不会放在这里，它们保留
在 Git 忽略目录；公开报告只保存必要指标和有限生成样例。
