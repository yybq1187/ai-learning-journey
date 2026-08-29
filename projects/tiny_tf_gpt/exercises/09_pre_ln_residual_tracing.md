# 练习 09：Pre-LN 与残差路径追踪

## 我的目标

我需要能够不看源码，独立写出一个阶段 F Transformer Block 的两条 Pre-LN 残差路径，并解释 LayerNorm、注意力、FFN 和 dropout 分别位于哪里。

## 先独立填写

设输入为 $x\in\mathbb{R}^{B\times T\times C}$，请补全：

```text
n1 = ____________________
a  = ____________________
x1 = ____________________
n2 = ____________________
f  = ____________________
x2 = ____________________
```

然后回答：

1. 为什么这个结构叫 Pre-LN，而不是 Post-LN？
2. 如果注意力和 FFN 的输出都严格为 0，Block 输出应该是什么？
3. 为什么残差相加要求子层输出最后一维仍为 `d_model`？
4. attention dropout 与 residual dropout 作用在同一个张量上吗？
5. `training=False` 时为什么仍然保留 LayerNorm 和 Dense，但关闭 dropout？

## 对照要点

```text
n1 = layer_norm_1(x)
a  = attention(n1)
x1 = x + dropout(a)
n2 = layer_norm_2(x1)
f  = dense_2(gelu(dense_1(n2)))
x2 = x1 + dropout(f)
```

阶段 F 的零化子层测试会把注意力和 FFN 的可训练参数设为 0，并检查输出等于输入。这个检查证明残差路径存在，但不代表随机初始化 Block 已经学到语言关系。
