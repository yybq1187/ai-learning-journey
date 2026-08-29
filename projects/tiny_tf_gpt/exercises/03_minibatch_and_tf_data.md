# 练习：mini-batch、梯度更新与 `tf.data`

## 我需要独立写出的训练步骤

对于线性模型：

```text
Y_pred = XW + b
L = mean((Y_pred - Y_true)^2)
```

请按顺序写出一个 mini-batch 的五个步骤：

1. 从 Dataset 取出一批 `X` 和 `Y_true`；
2. 在 `GradientTape` 内计算预测与 MSE；
3. 计算 `dL/dW` 和 `dL/db`；
4. 检查梯度不是 `None` 且数值有限；
5. 用 `W <- W - learning_rate * dL/dW` 和同样方式更新 `b`。

然后说明 Keras `SGD.apply_gradients` 替代了上述哪一步，以及它没有替代哪些步骤。

## 数据边界问题

阶段 B 共有 50 条稳定 ID，测试规则为 `ID % 5 == 0`：

1. 训练集和测试集各有多少条？
2. 为什么必须先划分，再 shuffle？
3. 40 条训练数据按 batch size 7 分批时，各 batch 大小是什么？
4. `drop_remainder=True` 会改变什么？
5. 为什么相同 seed 仍不等于“所有机器和所有 TensorFlow 版本都逐位一致”？

## 核对要点

- 训练 40 条、测试 10 条，ID 没有重叠。
- 先划分可以保证 shuffle 只改变训练内部顺序，不会把测试样本混入训练。
- 默认 batch 为 `7/7/7/7/7/5`；最后 5 条仍会参与一次更新。
- `drop_remainder=True` 会丢掉最后不足 7 条的 batch，本例只剩 35 条参与该轮迭代。
- seed 可以固定受控随机源，但硬件、库版本和部分并行算子的实现差异仍可能影响逐位结果。

完整参考实现位于 `src/tiny_tf_gpt/foundations/linear_regression.py` 和 `src/tiny_tf_gpt/data/pipeline.py`。阅读时重点关注集合划分发生在哪里、梯度在哪里产生、变量在哪里更新。
