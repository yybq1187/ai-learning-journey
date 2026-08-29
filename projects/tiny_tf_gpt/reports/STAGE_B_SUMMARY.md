# 阶段 B 总结：张量、自动微分与 `tf.data` 基础

## 我想解决什么问题

阶段 A 证明 TensorFlow 环境、CPU/GPU 实算和最小梯度更新可以运行。阶段 B 进一步把单个标量示例扩展为可解释的张量形状、mini-batch 数据流水线和两种参数更新方式，为后续文本窗口和语言模型训练准备统一基础。

## 我实现了什么

### 张量与形状

我分别记录了标量 `[]`、向量 `[3]`、矩阵 `[2, 3]` 和批量张量 `[2, 3, 4]`，并实现广播加法、二维矩阵乘法、`reshape`、`transpose`、`gather` 和输入签名为 `[None, 3]` 的动态批大小函数。非法广播和非法矩阵内侧维度也有明确测试。

示例中 `[2, 3] + [3]` 得到 `[2, 3]`，因为末尾维度相同，而缺失的前导维度可以按 1 扩展；`[2, 3] @ [3, 2]` 得到 `[2, 2]`，因为内侧的两个 3 相等。

### 可复现的 `tf.data` 流水线

我生成 50 条 `y=3x+2` 无噪声样本，并在构建 Dataset 前按稳定 ID 划分：

| 集合 | 数量 |
| --- | ---: |
| train | 40 |
| test | 10 |

训练流水线固定为 `shuffle → map → batch → prefetch`。batch size 为 7 时，实际 batch 为 `7/7/7/7/7/5`。默认保留最后 5 条；测试同时覆盖 `drop_remainder=True` 时丢弃最后小 batch 的行为。相同 seed 产生相同训练顺序，更换 seed 后顺序变化。训练和测试 ID 无交集。

### 手工参数更新与 Keras 优化器

两条训练路径共享同一初始参数、数据顺序、模型和 MSE：

```text
Y = XW + b
L = mean((Y_pred - Y_true)^2)
```

| 指标 | 手工 `assign_sub` | Keras SGD |
| --- | ---: | ---: |
| 初始训练损失 | 8.76014614 | 8.76014614 |
| 最终训练损失 | 2.3139e-12 | 2.3139e-12 |
| 测试损失 | 2.4670e-12 | 2.4670e-12 |
| 学到的权重 | 2.99999738 | 2.99999738 |
| 学到的偏置 | 2.00000024 | 2.00000024 |

结果说明 Keras 优化器封装了变量更新，但前向、损失、梯度和数据边界仍需要明确。接近零的误差来自无噪声线性教学数据，不应外推到复杂模型。

### Eager 与 `@tf.function`

我用 `f(x)=x²+2x+1` 对比两种执行方式。输入 `[-2, 0, 3]` 时，两者输出均为 `[1, 1, 16]`，梯度均为 `[-2, 2, 8]`。输入签名 `[None]` 允许不同长度的一维输入。

数值一致只说明这个纯 TensorFlow 示例正确；`@tf.function` 仍可能因为 Python 副作用、动态控制流或新输入形状发生不同的追踪行为。

## 验收结果

```text
阶段 A 重新验证：10/10 tests passed
阶段 B 首轮实验检查：11/11 passed
TinyTF-GPT 最终自动化测试：36/36 passed
既有阶段一回归：12/12 passed
既有阶段二至阶段七回归：220/220 passed
本次合计：268/268 passed
训练/测试 ID 隔离：passed
同 seed 数据顺序：passed
最后小 batch 保留：passed
手工与 Keras 更新一致：passed
eager 与 graph 输出/梯度一致：passed
Notebook 已执行：passed
```

机器可读实验结果见 `stage_b_foundations_report.json`。测试总数包含 TinyTF-GPT 36 项和既有项目 232 项；阶段 B 本身新增 26 项测试（相对阶段 A 的 10 项基线）。

## 我应该怎样回看

1. 先完成 `exercises/02_tensor_shapes_and_broadcasting.md`；
2. 再完成 `exercises/03_minibatch_and_tf_data.md`；
3. 打开 `notebooks/01_tensorflow_and_data.ipynb` 核对真实 shape、batch 和 loss；
4. 阅读 `tensor_ops.py`、`pipeline.py`、`linear_regression.py` 和 `execution_modes.py`；
5. 运行 `bash scripts/tf_python.sh scripts/run_stage_b.py`；
6. 尝试不看代码解释一次 mini-batch 从数据到参数更新的完整路径。

## 当前限制与下一步

- 当前只有一维、无噪声线性数据；
- 固定 seed 不能保证跨所有硬件和库版本逐位相同；
- eager 与图模式只比较了一个无 Python 副作用的小函数；
- 尚未下载合法文本、建立字符词表或构造下一词元窗口；
- 尚未实现 Bigram、注意力或 GPT。

下一步进入阶段 C：先固定有许可证的文本快照，再按连续区间划分 train/validation/test，从训练集建立字符词表，并验证 `decode(encode(text)) == text` 与输入—目标错位关系。
