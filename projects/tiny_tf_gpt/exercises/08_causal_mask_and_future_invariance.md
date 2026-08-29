# 练习 08：因果遮挡与未来信息不变性

## 长度 4 的 causal mask

我把行解释为 query 位置，把列解释为 key 位置：

```text
      key 0 1 2 3
q 0       1 0 0 0
q 1       1 1 0 0
q 2       1 1 1 0
q 3       1 1 1 1
```

位置 2 可以看见位置 0、1、2，不能看见位置 3。对角线必须可见，因为 decoder 在位置 $t$ 的隐藏状态使用当前位置 token 来预测位置 $t+1$。

## 为什么要在 softmax 前遮挡

正确做法是先把未来位置的 score 替换为极小值，再进行 softmax。这样未来位置的指数项接近 0，其余可见位置重新归一化为和 1。

如果先做 softmax 再把未来概率乘 0，未来位置已经参与了分母，可见位置的概率和通常小于 1，得到的不是只在合法历史位置上的条件分布。

## future-token invariance 检查

我构造两组输入：前四个位置相同，后四个位置完全不同。正确的 causal attention 应满足：

```text
prefix output A == prefix output B
prefix attention A == prefix attention B
```

这个检查直接验证未来输入没有通过 Q/K/V 或错误广播方向泄漏到前缀。反过来，如果修改位置 0，后面的输出允许变化，因为后续位置本来就能看见历史。

## dropout 的边界

训练时 dropout 作用于用于计算 context 的概率，但不能让被 mask 的未来位置重新出现。为了检查归一化和 mask，层返回 dropout 前的 attention scores，因此返回分数的每一行仍应接近 1。

## 可视化不能证明什么

阶段 E 的 heatmap 使用合成输入和随机初始化参数。它只能帮助我确认矩阵方向、上三角遮挡、不同 query 的可见范围和多个 head 的形状，不能证明某个 head 已经学会语法、人物关系或长距离依赖。attention 权重也不能自动等同于因果解释。
