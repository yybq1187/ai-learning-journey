# TinyTF-GPT

我建立这个项目，是为了从 TensorFlow 基础开始理解一个自回归语言模型怎样完成数据编码、因果注意力、下一词元训练和逐词元生成。它与已有数学 AI 项目的定位不同：已有项目主要研究怎样调用、检索、评测和约束现成大模型；这个项目重点研究模型本身的基础实现流程。

## 当前状态

阶段 A“项目边界、环境与复现协议”、阶段 B“张量、自动微分与 `tf.data` 基础”、阶段 C“字符语料与无泄漏数据管线”、阶段 D“字符级 Bigram 基线”、阶段 E“因果多头自注意力”和阶段 F“Pre-LN Transformer Block 与字符级 Decoder-only GPT”已经完成并验证。我已经把手写注意力与 token/position embedding、LayerNorm、残差、FFN 和词表输出头组合成完整前向模型。阶段 F 只验证随机初始化结构，没有训练新的语言模型。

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
bash scripts/tf_python.sh scripts/download_text_data.py --execute
bash scripts/tf_python.sh scripts/prepare_char_data.py
bash scripts/tf_python.sh scripts/build_stage_c_notebook.py

# 阶段 D：先检查、再冒烟，最后才执行正式训练。
bash scripts/tf_python.sh scripts/run_stage_d_bigram.py --dry-run
bash scripts/tf_python.sh scripts/run_stage_d_smoke.py
bash scripts/tf_python.sh scripts/run_stage_d_bigram.py --execute
bash scripts/tf_python.sh scripts/build_stage_d_notebook.py

# 阶段 E：只验证注意力公式和信息边界，不训练语言模型。
bash scripts/tf_python.sh scripts/run_stage_e_attention.py --dry-run
bash scripts/tf_python.sh scripts/run_stage_e_attention.py --execute
bash scripts/tf_python.sh scripts/build_stage_e_notebook.py

# 阶段 F：只验证完整 decoder-only 前向结构，不读取语料或更新参数。
bash scripts/tf_python.sh scripts/run_stage_f_decoder.py --dry-run
bash scripts/tf_python.sh scripts/run_stage_f_decoder.py --execute
bash scripts/tf_python.sh scripts/build_stage_f_notebook.py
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

阶段 C 会生成：

```text
data/manifests/source_manifest.json
data/manifests/split_manifest.json
data/manifests/char_vocabulary.json
reports/stage_c_data_report.json
notebooks/02_character_data_pipeline.ipynb
```

阶段 D 会公开生成：

```text
reports/stage_d_bigram_report.json
reports/STAGE_D_SUMMARY.md
reports/figures/stage_d_loss_curve.png
reports/figures/stage_d_baseline_comparison.png
reports/figures/stage_d_transition_heatmap.png
notebooks/03_bigram_language_model.ipynb
```

最佳权重、冒烟报告和训练恢复状态写入 `artifacts/stage_d_bigram/`，该目录已由 Git 忽略。正式命令会训练模型和读取测试集；它不是日常检查命令，也不应在只想浏览报告时重复运行。

阶段 E 会公开生成：

```text
reports/stage_e_attention_report.json
reports/STAGE_E_SUMMARY.md
reports/figures/stage_e_causal_mask.png
reports/figures/stage_e_attention_weights.png
notebooks/04_causal_self_attention.ipynb
```

阶段 E 的 `--execute` 只使用固定合成张量完成公式、因果性、梯度、dropout 和 Keras 语义对照，不读取阶段 C 的任何数据切分，也不保存权重。

阶段 F 会公开生成：

```text
reports/stage_f_decoder_report.json
reports/STAGE_F_SUMMARY.md
reports/figures/stage_f_decoder_architecture.png
reports/figures/stage_f_parameter_breakdown.png
notebooks/05_decoder_only_gpt_architecture.ipynb
```

阶段 F 的 `--execute` 只使用合成 token ID 验证 824,576 参数的四层 Pre-LN decoder。梯度检查不创建优化器或更新参数；Keras 文件往返仅使用自动清理的临时目录，不产生持久权重。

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

## 环境准备的完成标准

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

## 阶段 C 的学习闭环

阶段 C 的完整数据边界和真实统计见 [`reports/STAGE_C_SUMMARY.md`](reports/STAGE_C_SUMMARY.md)。运行顺序为：

```bash
# 只检查计划和本地哈希，不联网
bash scripts/tf_python.sh scripts/download_text_data.py --dry-run

# 缺少有效缓存时才从固定 HTTPS 地址下载
bash scripts/tf_python.sh scripts/download_text_data.py --execute

# 后两步完全离线
bash scripts/tf_python.sh scripts/prepare_char_data.py
bash scripts/tf_python.sh scripts/build_stage_c_notebook.py
```

真实语料含 1,115,394 个字符。连续 90%/5%/5% 切分得到 1,003,854 个训练字符、55,769 个验证字符和 55,771 个测试字符。66 项字符词表只从训练区间建立，`[UNK]` 为 0。以长度 128、步长 64 构造 17,424 个下一字符窗口，训练第一批输入和目标形状都是 `[32, 128]`。

原始文本、处理正文和 token ID 都在 Git 忽略目录。公开仓库只保存下载配置、来源与内容哈希、切分清单、词表、脱敏统计和自编测试。阶段 C 没有模型参数、训练损失、困惑度或生成结果。

## 阶段 D 的学习闭环

阶段 D 的完整结果见 [`reports/STAGE_D_SUMMARY.md`](reports/STAGE_D_SUMMARY.md)，机器可读指标见 [`reports/stage_d_bigram_report.json`](reports/stage_d_bigram_report.json)。我实现了三层对照：

- 均匀分布基线：零 logits 下理论交叉熵为 `log(66)`，perplexity 为 66；
- 计数式 Bigram：只统计训练区间的相邻字符，使用 Laplace 平滑；
- 可训练 Bigram：一个 `66×66` 的 logits 表，共 4,356 个参数，通过 `GradientTape` 和 Adam 学习。

正式实验最多训练 12 个 epoch，只根据验证 loss 保存最佳 checkpoint，最终恢复第 9 个 epoch 的权重后评估测试集。最佳模型验证 loss 为 `2.468773`、perplexity 为 `11.807947`；测试 loss 为 `2.490513`、perplexity 为 `12.067465`、token accuracy 为 `0.270869`。计数式 Bigram 的测试 loss 为 `2.489577`，与可训练模型接近，符合两者都只建模一阶字符转移的结构预期。

第一次正式运行已经完成训练、checkpoint 恢复和测试计算，但在写报告时读取 Keras 包装变量的 `.device` 属性失败。修复只改变设备信息的读取方式，没有修改模型、数据或超参数；随后用同一配置确定性重跑。因此公开报告中的成功运行只评估测试集一次，但本地两次运行合计读取测试集两次。这个事实保存在 `execution_audit`，第一次结果没有用于调参或选择模型。

生成样例使用同一最佳 checkpoint、固定 prompt 和 stateless seed，比较 greedy 与温度 `0.5/1.0/1.5`。样例能出现局部英文字符模式和换行，但不能保持人物、句法或长距离语义，这正是 Bigram 只看当前一个字符的预期限制。

## 阶段 E 的学习闭环

阶段 E 的完整结果见 [`reports/STAGE_E_SUMMARY.md`](reports/STAGE_E_SUMMARY.md)，机器可读证据见 [`reports/stage_e_attention_report.json`](reports/stage_e_attention_report.json)。主实现使用 `d_model=64`、4 个 head、每个 head 16 维，Q/K/V/O 四个无 bias 投影共有 16,384 个参数。

我没有把 `keras.layers.MultiHeadAttention` 当作主实现，而是显式完成 `[B,T,C] → [B,H,T,D] → [B,H,T,T] → [B,T,C]` 的形状变化。恒等投影小矩阵与独立 NumPy 公式的输出误差不超过 `1e-6`；改变未来输入后，前缀输出和权重保持不变；所有未来位置权重为 0，未 dropout 的概率行和接近 1。全部投影变量都获得有限梯度，一次 SGD 更新真实改变参数。

Keras 内置 MHA 只用于独立检查相同的形状、causal mask、前缀不变性和推理确定性。两层没有对齐随机投影，因此不比较绝对输出值。阶段 E 的 heatmap 来自固定合成输入和随机初始化权重，只能说明遮挡和形状，不能被解释为已经学到语言关系。

## 已知边界

- 设备可用不代表后续长训练一定稳定，因此正式训练前仍需要单 batch 和短步数冒烟；
- TensorFlow 设备识别不是充分证据，项目使用真实张量计算和梯度更新作为验收；
- 阶段 D 已经有真实语言模型训练结果，但它只是 Bigram 基线；
- 字符数据只来自一份英文戏剧文本，不能代表开放域或中文分布；
- 连续切分避免窗口跨界，但相邻集合仍来自同一作品；
- 长度 128 的训练窗口只提供并行监督位置，Bigram 的有效上下文仍是 1 个字符；
- 阶段 E 的 causal attention 可以建立“只能看当前和历史位置”的信息边界，但尚未加入位置表示，也没有在文本上训练；
- future-token invariance 证明遮挡方向正确，不证明语言理解或长距离依赖已经学会；
- 阶段 F 已有完整 GPT 风格前向结构和位置表示，但参数仍为随机初始化，不能报告有意义的语言 loss、perplexity 或生成质量；
- 阶段 F 的合成交叉熵只用于梯度连通性，不是一次训练实验；
- token accuracy 容易被空格、换行和高频字符影响，不能单独表示文本质量；
- 验证和测试都来自同一作品的连续后段，结果不能外推到其他作者、中文或开放域文本；
- 后续字符 GPT 训练、WordPiece 模型和最小指令微调仍需要按独立阶段实现与验收。

## 阶段 F 的学习闭环

阶段 F 的完整结果见 [`reports/STAGE_F_SUMMARY.md`](reports/STAGE_F_SUMMARY.md)，机器可读证据见 [`reports/stage_f_decoder_report.json`](reports/stage_f_decoder_report.json)。模型使用 66 项字符词表、128 最大上下文、128 维表示、4 个 head、4 个 Pre-LN Block 和 512 维 FFN，共 824,576 个可训练参数。

输入 `[B,T]` 字符 ID 先变为 token embedding 与可学习 position embedding 的和，再经过 embedding dropout、四个 Block、final LayerNorm 和独立词表投影，得到 `[B,T,66]` logits。每个 Block 复用阶段 E 手写因果注意力，并执行 `x + attention(LN(x))` 与 `x + FFN(LN(x))` 两条残差路径。

合成输入下 `[2,16]` 得到 `[2,16,66]`，最大长度 `[1,128]` 得到 `[1,128,66]`。改变未来 token 后，前缀 logits 和四层前缀注意力均保持不变；53 个变量都获得有限且非零梯度，检查前后参数完全不变。embedding、attention 和 residual dropout 的训练路径、推理确定性及 Keras 临时保存/恢复均通过。

第一次执行在 Keras 3 的旧序列化入口处停止；改用当前对象序列化接口后，进一步发现子类化模型缺少显式 `build()`，导致临时文件不能恢复全部权重。我补齐模型和 Block 的构建协议，没有修改配置或容差，最终内存和文件往返的 logits 最大差均为 0。阶段 F 没有读取语料、训练模型或保留权重，下一步阶段 G 才建立真实训练系统。
