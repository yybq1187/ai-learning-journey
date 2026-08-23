# TinyTF-GPT 学习记录

## 项目起点

我此前已经完成了结构化输出、检索、受控数学工具和评测协议等大模型应用实验，但这些工作主要建立在现成模型之上。为了理解模型训练本身，我把新的学习目标放在 TensorFlow、自动微分、语言建模数据、因果注意力和 decoder-only Transformer 上。

## 环境设计

我没有直接修改根目录已有的 Windows `.venv`。阶段一至阶段七仍然依赖现有 Python 环境，而新版 TensorFlow 的 Windows GPU 路径需要 WSL2。为了降低环境之间的影响，我为 TinyTF-GPT 使用 WSL2、独立 Python 3.13 和项目级 `.venv`。

环境验收不只检查 GPU 列表。我会分别运行矩阵乘法、`GradientTape` 和一个 Keras 参数更新步骤，并记录张量最终所在设备。只有这些检查真实通过后，才把 GPU 状态记为可用。

## 准备阶段的实际结果

我在 WSL2 中建立了 Python 3.13.15 独立环境，并安装 TensorFlow 2.21.0、
Keras 3.15.1 和 KerasHub 0.24.0。依赖一致性检查没有发现损坏关系。

第一次只运行 `.venv/bin/python` 时，TensorFlow 无法发现 GPU。按照官方
虚拟环境配置建立共享库链接后仍不完整；动态链接诊断进一步表明必须在
Python 启动前加入 NVIDIA pip 包的库目录。因此我增加了统一入口
`scripts/tf_python.sh`，而不是在导入 TensorFlow 后修改环境变量。

通过统一入口运行后，CPU 与 RTX 5070 的矩阵乘法、`GradientTape` 和参数
更新都真实通过。TensorFlow 提示 compute capability 12.0a 没有预编译
kernel，需要 PTX JIT；本次 GPU 实算仍成功完成。我会在后续训练冒烟中
继续观察首次编译、显存和吞吐，而不会只根据这次小矩阵检查推断长训练稳定。

解析梯度与自动微分检查通过。最小线性回归从损失约 7.15 降到
0.00003524，学到 `w≈2.989966`、`b≈2.000000`。这只说明基本训练闭环可以
运行，不是语言模型结果。当前 10 项准备阶段测试全部通过。

## 当前尚未开始的内容

- 训练文本下载和许可证快照；
- 字符 tokenizer；
- Bigram 基线；
- 因果自注意力；
- Transformer Block；
- GPT 训练；
- WordPiece；
- 指令微调；
- 生成应用。

我保留这份列表，是为了避免把环境准备描述成已经完成了语言模型训练。
