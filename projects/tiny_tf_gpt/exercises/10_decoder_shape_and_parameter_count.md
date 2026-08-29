# 练习 10：Decoder-only GPT 的形状与参数量

## 我的目标

我需要能够从 `[B,T]` 字符 ID 一直追踪到 `[B,T,V]` logits，并手算阶段 F 的 824,576 个参数来自哪里。

## 形状追踪

使用以下配置：

```text
B = 2
T = 16
V = 66
C = 128
H = 4
D = 32
N = 4
d_ff = 512
```

请先独立填写：

| 张量 | 形状 |
| --- | --- |
| token IDs | |
| token embedding | |
| position embedding | |
| embedding 相加结果 | |
| 单层 Q/K/V 拆头 | |
| 单层 attention scores | |
| 每个 Block 输出 | |
| final LayerNorm 输出 | |
| vocabulary logits | |

## 参数量手算

分别计算：

1. Token embedding：$V\times C$；
2. Position embedding：$128\times C$；
3. 单个 attention：$4C^2$，阶段 F 不使用 projection bias；
4. 两个 LayerNorm：每个都有 gamma 和 beta；
5. FFN：$C\times d_{ff}+d_{ff}+d_{ff}\times C+C$；
6. 四个 Block 的总量；
7. Final LayerNorm；
8. 独立 vocabulary projection：$C\times V$，没有 bias，也不与输入 embedding 共享；
9. 最终合计是否为 824,576。

## 理解问题

1. 为什么参数量与 batch size 和实际 sequence length 无关？
2. 为什么 position embedding 的参数量与最大 `context_length` 有关？
3. 为什么输出为 logits，而不是先手工执行 softmax？
4. 训练时 `[B,T,V]` 为什么可以同时监督 T 个下一字符位置？
5. 当前模型具备 GPT 风格结构，为什么仍不能说已经训练了 GPT？

我的答案应明确区分“模型结构已经实现”和“模型参数已经从文本中学习”这两件事。
