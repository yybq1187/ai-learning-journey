# 检查点 A：手算梯度

## 题目

给定：

```text
y = (w*x+b)^2
w = 2
b = 1
x = 3
```

在查看自动微分报告之前，我需要完成：

1. 令 `z=w*x+b`，先计算 `z` 和 `y`；
2. 使用链式法则写出 `dy/dw`；
3. 使用链式法则写出 `dy/db`；
4. 代入数值得到两个梯度；
5. 解释 `GradientTape` 为什么会得到相同结果。

## 我的推导

```text
z =
y =
dy/dw =
dy/db =
```

## 自我检查

完成推导后运行：

```bash
bash scripts/tf_python.sh scripts/run_foundations.py
```

程序参考结果保存在 `reports/foundations_report.json`。我需要比较推导过程，
而不是只抄写最终数字。

## 我能否口头说明

- [ ] 我能解释计算图中的中间量 `z`；
- [ ] 我能说明链式法则如何连接两个局部导数；
- [ ] 我能说明自动微分不是有限差分猜测；
- [ ] 我能解释变量没有参与 loss 时为什么梯度可能是 `None`。
