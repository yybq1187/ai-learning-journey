# TinyTF-GPT

我建立这个项目，是为了从 TensorFlow 基础开始理解一个自回归语言模型怎样完成数据编码、因果注意力、下一词元训练和逐词元生成。它与已有数学 AI 项目的定位不同：已有项目主要研究怎样调用、检索、评测和约束现成大模型；这个项目重点研究模型本身的基础实现流程。

## 当前状态

阶段 A“项目边界、环境与复现协议”和阶段 B“张量、自动微分与 `tf.data` 基础”已经完成并验证。我已经建立独立环境、工程骨架、CPU/GPU 实算检查、张量与广播示例、两种梯度更新方式、可复现 mini-batch 流水线、eager/`@tf.function` 对照和已执行 Notebook；还没有下载文本语料，也没有训练 GPT 模型。

我会把后续状态明确区分为：

- `planned`：只有计划，尚未实现；
- `implemented`：代码已经完成；
- `verified`：代码已经在当前环境真实运行并通过验收；
- `experimented`：已经完成明确配置的训练实验并保存脱敏结果。

## 环境边界

- 首选运行环境：WSL2 Ubuntu；
- 项目 Python：独立 Python 3.13 虚拟环境；
- TensorFlow：稳定版 2.21；
- GPU 路径：官方 `tensorflow[and-cuda]`，必须经过真实前向、反向和参数更新验证；
- CPU 回退：若稳定版 GPU 环境不可用，保留失败证据并使用同一代码完成 CPU 冒烟；
- 当前阶段不使用任何大模型 API，也不需要 `.env` 密钥。

新版 TensorFlow 在原生 Windows 上不提供 CUDA GPU 支持，因此我不把现有 Windows `.venv` 改造成 TensorFlow GPU 环境，而是在 WSL2 内建立隔离环境。这样既符合官方安装路径，也不会改变阶段一至阶段七的依赖。

## 快速开始

在 PowerShell 中进入 WSL：

```powershell
wsl.exe -d Ubuntu
```

在 WSL 中执行：

```bash
# 先进入仓库根目录，再进入本项目。
cd projects/tiny_tf_gpt
bash scripts/setup_wsl.sh
bash scripts/tf_python.sh scripts/check_environment.py
bash scripts/tf_python.sh scripts/run_foundations.py
bash scripts/tf_python.sh scripts/run_stage_b.py
bash scripts/tf_python.sh scripts/build_stage_b_notebook.py
bash scripts/tf_python.sh -m unittest discover -s tests -v
```

也可以一次运行全部准备阶段检查：

```bash
bash scripts/run_checks.sh
```

从 PowerShell 直接运行：

```powershell
# 建立或增量更新 WSL 环境
.\scripts\run_wsl_checks.ps1 -Setup

# 运行全部准备阶段检查
.\scripts\run_wsl_checks.ps1
```

环境检查会生成：

```text
reports/environment_report.json
```

自动微分和最小线性回归示例会生成：

```text
reports/foundations_report.json
```

阶段 B 会生成：

```text
reports/stage_b_foundations_report.json
notebooks/01_tensorflow_and_data.ipynb
```

报告只保存复现所需的公开字段，不保存用户名、虚拟环境绝对路径、认证信息或完整本地命令。

`setup_wsl.sh` 会按照 TensorFlow 官方说明，在项目 `.venv` 内配置 NVIDIA
共享库链接；它不会修改系统 CUDA。若环境已经存在，只需重建链接可运行：

```bash
bash scripts/configure_wsl_gpu.sh
```

WSL 中 NVIDIA pip 包的动态库路径必须在 Python 进程启动前设置。项目因此
使用 `scripts/tf_python.sh` 作为统一 Python 入口；直接运行 `.venv/bin/python`
仍可进行 CPU 工作，但不能作为本项目的 GPU 验收命令。

## 当前目录

```text
tiny_tf_gpt/
├── configs/                   # 可复现的环境与实验配置
├── data/                      # 数据边界说明；原始和缓存数据默认忽略
├── docs/                      # 环境和学习说明
├── exercises/                 # 需要我回看、手算和解释的学习检查点
├── notebooks/                 # 保存真实输出的只读学习 Notebook
├── reports/                   # 可公开的脱敏报告
├── scripts/                   # 环境安装、检查和基础示例入口
├── src/tiny_tf_gpt/           # 可复用 Python 包
├── tests/                     # 自动化测试
├── .env.example
├── .gitignore
├── DATA_CARD.md
├── LEARNING_LOG.md
├── MODEL_CARD.md
├── THIRD_PARTY_NOTICES.md
├── pyproject.toml
└── requirements.txt
```

## 当前准备阶段的完成标准

- 独立分支和目录已经建立；
- WSL2 中的 Python 3.13 虚拟环境可以复现；
- TensorFlow 可以导入；
- CPU 前向、反向和参数更新通过；
- 若检测到 GPU，GPU 上的矩阵乘法、梯度和 Keras 更新必须真实通过；
- 自动微分结果与手工解析梯度一致；
- 最小线性回归训练损失明显下降；
- 全部准备阶段测试通过；
- 报告和文档不包含密钥、本地用户目录或模型权重；
- 只创建本地 Git 提交，不自动上传 GitHub。

以上准备项已经在 2026-08-24 完成。实际结果见
[`reports/PREPARATION_SUMMARY.md`](reports/PREPARATION_SUMMARY.md)。

## 阶段 B 的学习闭环

阶段 B 的完整结果见
[`reports/STAGE_B_SUMMARY.md`](reports/STAGE_B_SUMMARY.md)，核心代码分为：

- `foundations/tensor_ops.py`：标量、向量、矩阵、批量张量、广播、矩阵乘法、reshape、transpose、gather 和动态批大小；
- `data/pipeline.py`：先划分训练/测试 ID，再执行 `shuffle → map → batch → prefetch`；
- `foundations/linear_regression.py`：同一数据和初始化下对比手工 `assign_sub` 与 Keras SGD；
- `foundations/execution_modes.py`：对比 eager 与 `@tf.function` 的输出、梯度和动态输入签名。

当前固定配置使用 50 条自生成无噪声样本，其中 40 条训练、10 条测试。两种更新方式都把训练 MSE 从约 8.76 降到约 `2.31e-12`，并学到 `w≈3、b≈2`。这个接近精确解的结果来自非常简单的线性无噪声数据，只证明基础训练程序正确，不代表复杂模型的泛化能力。

## 已知边界

- 设备可用不代表后续长训练一定稳定，因此正式训练前仍需要单 batch 和短步数冒烟；
- TensorFlow 设备识别不是充分证据，项目使用真实张量计算和梯度更新作为验收；
- 当前基础示例不是语言模型训练结果；
- 当前 `tf.data` 示例使用自生成线性数据，还没有涉及文本窗口和 tokenizer；
- 后续字符模型、WordPiece 模型和最小指令微调仍需要按独立阶段实现与验收。
