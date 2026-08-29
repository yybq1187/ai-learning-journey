# 练习：张量形状、广播与矩阵乘法

## 我需要独立回答的问题

给定：

```text
A.shape = [2, 3]
b.shape = [3]
C.shape = [3, 2]
```

1. `A + b` 的输出 shape 是什么？为什么合法？
2. `A @ C` 的输出 shape 是什么？哪两个维度必须相等？
3. `[2, 3] + [2]` 为什么不能广播？
4. `reshape(A, [3, 2])` 与 `transpose(A)` 的 shape 都是 `[3, 2]`，两者数值排列是否一定相同？
5. `tf.function` 输入签名 `[None, 3]` 中的 `None` 表示什么？

## 可以运行的最小检查

```bash
bash scripts/tf_python.sh - <<'PY'
from tiny_tf_gpt.foundations.tensor_ops import tensor_operations_report
report = tensor_operations_report()
print(report["broadcast"])
print(report["matmul"])
print(report["reshape"])
print(report["transpose"])
print(report["dynamic_shape"])
PY
```

## 核对要点

- `A + b` 为 `[2, 3]`。广播从右向左比较，两个末尾维度都是 3；`b` 缺失的前导维度相当于 1，可以扩展为 2。
- `A @ C` 为 `[2, 2]`。矩阵乘法要求 `A` 的列数 3 等于 `C` 的行数 3。
- `[2, 3]` 与 `[2]` 从末尾比较得到 3 和 2；它们既不相等，也没有一个是 1，所以非法。
- reshape 按原有线性顺序重新解释形状，transpose 会交换轴；shape 相同不代表数值位置相同。
- `None` 表示追踪计算图时不固定批大小。运行时仍可通过 `tf.shape` 得到具体批大小。

完成后，我应当能够只看两个 shape，先判断广播或矩阵乘法是否合法，再运行代码确认。
