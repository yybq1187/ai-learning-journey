# 练习 05：Bigram、logits 与交叉熵

## 目标

我需要能够不看代码解释 Bigram 的参数、张量形状和一次梯度更新，而不是只会运行训练脚本。

## 练习一：手写转移表

假设词表为：

```text
0: [UNK]
1: a
2: b
```

1. 写出 Bigram 参数矩阵的形状和参数量；
2. 当前字符为 `a` 时，模型读取哪一行；
3. 若该行为 `[0, 2, 1]`，计算 softmax 概率；
4. 真实下一个字符为 `b` 时，写出负对数似然；
5. 解释为什么标签只需要整数 2，而不需要 one-hot `[0,0,1]`。

## 练习二：零初始化

当前项目词表大小为 66。计算：

$$
\operatorname{loss}=\log 66,
\qquad
\operatorname{PPL}=\exp(\log 66).
$$

把结果与 `reports/stage_d_bigram_report.json` 的 `initial_metrics` 比较，并解释微小浮点差异。

## 练习三：张量形状

当 batch size 为 32、context length 为 128、词表大小为 66 时，写出：

- `input_ids`；
- `targets`；
- `transition_logits`；
- 模型输出 logits；
- 每个位置 loss；
- batch 平均 loss。

然后回答：为什么输入有 128 个位置，但 Bigram 的有效上下文仍然只有 1 个字符？

## 练习四：Count Bigram

对序列：

```text
a b a b b
```

统计 `a→a`、`a→b`、`b→a`、`b→b`。加入 `alpha=1` 的 Laplace 平滑后，计算两行概率，并说明验证集字符不能加入计数的原因。

## 练习五：阅读正式结果

回答：

1. 可训练 Bigram 的测试 loss 是否优于均匀基线？
2. Count Bigram 与可训练 Bigram 的测试 loss 为什么接近？
3. token accuracy 约 27% 是否能证明生成文本连贯？
4. 为什么训练 loss 下降后仍然需要 validation loss？
5. 为什么最佳 epoch 是 9，而训练实际运行了 12 个 epoch？
