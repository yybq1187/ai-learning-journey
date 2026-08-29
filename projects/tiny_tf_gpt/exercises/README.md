# 亲手学习检查点

这里保存我需要亲自计算、补全或解释的练习。完整参考实现仍保存在 `src/`，
不会为了练习而故意让主项目代码残缺。

当前检查点建议按以下顺序完成：

- [`01_gradient_check.md`](01_gradient_check.md)：手算 `y=(wx+b)^2` 的梯度，
  再与 `reports/foundations_report.json` 中的 TensorFlow 结果比较。
- [`02_tensor_shapes_and_broadcasting.md`](02_tensor_shapes_and_broadcasting.md)：追踪 rank、shape、广播、矩阵乘法和动态批大小。
- [`03_minibatch_and_tf_data.md`](03_minibatch_and_tf_data.md)：解释一次 mini-batch 更新、`tf.data` 顺序和训练/测试边界。
- [`04_character_data_pipeline.md`](04_character_data_pipeline.md)：手工完成字符词表、连续切分、未知字符和下一字符标签。
- [`05_bigram_cross_entropy.md`](05_bigram_cross_entropy.md)：推导转移表、稀疏交叉熵、困惑度和 Count Bigram。
- [`06_temperature_sampling.md`](06_temperature_sampling.md)：比较 greedy、不同 temperature 和 stateless seed。
- [`07_attention_shape_tracing.md`](07_attention_shape_tracing.md)：追踪 Q/K/V、拆头、scores、context 和拼头形状。
- [`08_causal_mask_and_future_invariance.md`](08_causal_mask_and_future_invariance.md)：解释 softmax 前遮挡、未来信息不变性和可视化边界。
- [`09_pre_ln_residual_tracing.md`](09_pre_ln_residual_tracing.md)：追踪 Pre-LN、两条残差和三类 dropout 的位置。
- [`10_decoder_shape_and_parameter_count.md`](10_decoder_shape_and_parameter_count.md)：从字符 ID 追踪到 logits，并手算 824,576 个参数。

完成练习时，我应当先写自己的推导，再查看报告。是否完成由我实际复述和
理解决定，不能因为参考代码已经存在就自动记为完成。
