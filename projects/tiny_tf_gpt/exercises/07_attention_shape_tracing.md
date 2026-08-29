# 练习 07：追踪因果多头自注意力的张量形状

## 我需要回答的问题

主配置为：

```text
B = 2
T = 8
C = d_model = 64
H = num_heads = 4
D = head_dim = 16
```

我需要先不看代码，独立写出输入、Q/K/V、拆头结果、scores、mask、context、拼头和输出的形状。

## 我的参考答案

```text
X:                     [2, 8, 64]
Q/K/V projected:       [2, 8, 64]
Q/K/V split:           [2, 4, 8, 16]
QK^T:                  [2, 4, 8, 8]
causal mask:           [1, 1, 8, 8]
attention probability: [2, 4, 8, 8]
context per head:      [2, 4, 8, 16]
concat:                 [2, 8, 64]
output:                 [2, 8, 64]
```

mask 的前两个维度为 1，是因为同一因果规则可以广播到所有 batch 和 head。

## 为什么必须满足 `d_model % num_heads == 0`

当前实现把最后一维均匀拆成多个 head。若 `d_model=64`、`num_heads=4`，每个 head 得到 16 维。如果不能整除，就无法只用 reshape 得到大小相同的 head，因此配置和层构造都会直接拒绝。

## 参数量检查

主实现关闭 bias，并包含 Q、K、V、O 四个 `64×64` 投影：

$$
4\times64\times64=16{,}384.
$$

这个参数量不包含 token embedding、位置编码、LayerNorm、前馈网络或语言模型输出头。

## 我需要能够口头说明

- `[B,T,C]` 为什么不能直接按注意力公式相乘；
- K 为什么在最后两个维度转置；
- scores 为什么同时包含 query 和 key 位置；
- 多头为什么先拆分特征维，再独立计算 `[T,T]`；
- 多头数增加为什么不等于模型一定学会更多语言规律。
