# TinyTF-GPT 准备阶段总结

## 我完成了什么

我从阶段七最新稳定提交 `bad5233` 创建了独立本地分支
`codex/tiny-tf-gpt-foundations`，并建立 `projects/tiny_tf_gpt`。本阶段只准备
TensorFlow、工程边界和基础训练闭环，没有下载训练语料，也没有训练 GPT。

我完成了：

- 独立 WSL2 Python 3.13 环境；
- TensorFlow 2.21 稳定版与官方 CUDA 依赖；
- Keras、KerasHub、Notebook、Streamlit 和分析依赖；
- 157 个包的 WSL 锁定清单；
- NVIDIA 虚拟环境库链接与统一启动入口；
- CPU/GPU 矩阵乘法、梯度和参数更新实算；
- 解析梯度与 `GradientTape` 对照；
- 最小线性回归训练；
- 配置校验、脱敏报告和 10 项自动化测试；
- 数据、模型权重、日志、缓存和 GitHub 公开边界。

## 环境结果

| 项目 | 结果 |
| --- | --- |
| WSL | Ubuntu 26.04 LTS / WSL2 |
| Python | 3.13.15 |
| TensorFlow | 2.21.0 |
| Keras | 3.15.1 |
| KerasHub | 0.24.0 |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU |
| GPU 显存 | 8151 MiB |
| NVIDIA 驱动 | 610.74 |
| TensorFlow compute capability 记录 | 12.0；运行时警告显示 12.0a |
| `pip check` | 无损坏依赖 |
| CPU 实算 | passed |
| GPU 实算 | passed |
| 环境总状态 | passed |

环境检查不只枚举设备。CPU 和 GPU 都分别完成 256×256 矩阵乘法、
`GradientTape` 梯度计算和 SGD 参数更新，并检查输出张量的实际设备。

## 基础训练闭环

我用函数 `y=(w*x+b)^2` 比较了解析梯度和 TensorFlow 自动微分：

```text
w=2, b=1, x=3
dy/dw=42
dy/db=14
```

两种计算结果完全一致。

最小线性回归目标为 `y=3x+2`：

| 指标 | 结果 |
| --- | ---: |
| 样本数 | 41 |
| 更新步数 | 160 |
| 初始损失 | 7.14999962 |
| 最终损失 | 0.00003524 |
| 学到的权重 | 2.98996568 |
| 学到的偏置 | 1.99999952 |

这个结果验证了数据、前向、损失、梯度和优化器更新的最小闭环，但不代表
语言模型训练已经开始。

## 我遇到并解决的问题

### uv 环境没有 pip

`uv` 创建的虚拟环境默认没有 `pip` 模块，因此第一次运行
`python -m pip check` 失败。我把 pip 明确加入依赖，重新增量安装后完成了
一致性检查。这个错误不是 TensorFlow 依赖冲突。

### GPU 动态库没有自动被发现

`tensorflow[and-cuda]` 已安装全部 NVIDIA 包，但直接启动 Python 时 GPU 列表
仍为空。我先按照 TensorFlow 官方说明建立共享库和 `ptxas` 链接，再通过
动态链接器诊断确认 Python 进程启动前还需要 NVIDIA 库路径。最终增加
`scripts/tf_python.sh` 作为统一入口，GPU 实算通过。

### RTX 5070 需要 PTX JIT

TensorFlow 2.21 提示没有 compute capability 12.0a 的预编译 kernel，可能从
PTX JIT 编译。本次小矩阵 GPU 实算约 3.29 秒完成，但这不能证明后续完整
Transformer 的首次编译和训练吞吐没有额外开销，因此正式训练前仍需单 batch
和 100–200 step 冒烟。

### WSL 缓存与 E 盘虚拟环境跨文件系统

`uv` 不能跨文件系统建立硬链接，因此安装时使用完整复制。最终项目 `.venv`
和用户级 `uv` 缓存各约 7.0 GiB。脚本已经显式设置 copy 模式，避免以后把
该提示误认成安装错误。

## 自动化验收

```text
pip check: PASS
compileall: PASS
environment report: PASS
analytic/autodiff gradient check: PASS
linear regression training: PASS
unittest: 10 passed
existing stage-one regression: 12 passed
existing stage-two-to-seven regression: 220 passed
combined regression: 242 passed
```

测试覆盖：

- 配置正确读取、未知字段和非法学习率；
- 手算梯度与自动微分；
- 训练损失下降与非法步数；
- CPU 实际设备、有限值和参数更新；
- 报告 JSON 往返；
- 报告不包含用户 home 路径、Authorization 或 API key 字段。

既有阶段一 12 项与阶段二至阶段七 220 项测试也全部通过，说明新项目没有
破坏已有学习主线。

## 仍未完成的内容

- 合法文本数据下载与哈希；
- 无泄漏 train/validation/test 切分；
- 字符 tokenizer；
- Bigram 基线；
- causal self-attention；
- Transformer Block 和 decoder-only GPT；
- 正式训练、生成、WordPiece 和最小 SFT；
- Notebook 和 Streamlit 最终界面。

因此，本阶段完成的是“可以开始实现语言模型”的准备，不是“已经完成语言
模型”。下一步应进入文本数据、字符 tokenizer 和滑动窗口，而不是直接启动
长时间 GPT 训练。

## 复现入口

```bash
cd /mnt/e/work/project/projects/tiny_tf_gpt
bash scripts/setup_wsl.sh
bash scripts/run_checks.sh
```

所有准备工作只保存在本地分支和本地提交中，没有执行 GitHub push 或 PR。
