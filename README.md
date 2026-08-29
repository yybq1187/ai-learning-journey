# 我的 AI 学习与项目实践记录

我是数学研究生。这个仓库记录我从数学训练出发，逐步学习 Python、数据分析、机器学习、大模型应用与评测的过程。它不是一份“做完即止”的作品展示，而是一条持续更新的学习主线：每学到一个概念，我都会尽量通过可运行的代码、小实验、复现记录或项目迭代把它留下来。

## 我正在探索什么

我目前把学习重心放在以下几个相互连接的方向：

1. **工程基础**：Python、Git、虚拟环境、数据处理、SQLite、测试与可复现环境。
2. **机器学习基础**：PyTorch、训练循环、实验记录、数据与指标分析。
3. **大模型应用**：Prompt、结构化输出、RAG、工具调用与轻量级应用界面。
4. **模型评测与可靠性**：构造任务集、设计评分标准、记录实验元数据、分析失败样本与回归测试。
5. **数学与 AI 的交叉实践**：从中文数学推理任务开始，尝试把符号验证、统计分析与学习辅助工具结合起来。
6. **基础语言模型实现**：使用 TensorFlow 从自动微分、tokenizer 和因果注意力开始，理解 decoder-only 语言模型的训练流程。

## 当前学习主线

我已经把这条学习主线推进到阶段七。项目从结构化数学数据和一个小型 PyTorch 分类器起步，随后逐步加入结构化大模型调用、分层评测、受控数学工具、协议冻结、稳健性分析、外部公开任务、混合检索和可验证事件链。每个阶段都保留了计划、代码、测试、脱敏结果和局限说明。

| 阶段 | 我重点学习和验证的内容 | 主要入口 |
| --- | --- | --- |
| 阶段一 | JSONL、Pandas、SQLite、规则验证和 PyTorch 主题分类 | [`projects/math_ai_foundations/`](projects/math_ai_foundations/) |
| 阶段二 | 结构化 Prompt、兼容式调用、本地 BM25、20 项真实配对实验和 Streamlit 原型 | [`STAGE2_PLAN.md`](projects/math_llm_learning/STAGE2_PLAN.md) |
| 阶段三 | 评测有效性、任务 family 隔离、分层数学评测和引用内容审计 | [`STAGE3_SUMMARY.md`](projects/math_llm_learning/reports/STAGE3_SUMMARY.md) |
| 阶段四 | 短答案契约、五个白名单数学工具、确定性路由和 35 项固定实验 | [`STAGE4_SUMMARY.md`](projects/math_llm_learning/reports/STAGE4_SUMMARY.md) |
| 阶段五 | 预冻结类型化评测器、协议封存任务、evidence unit 和稳健性验证 | [`STAGE5_SUMMARY.md`](projects/math_llm_learning/reports/STAGE5_SUMMARY.md) |
| 阶段六 | 统一数学值、预注册概念语法、分层 CLI 遥测和 50 项新封存实验 | [`STAGE6_SUMMARY.md`](projects/math_llm_learning/reports/STAGE6_SUMMARY.md) |
| 阶段七 | MMLU-Pro 外部任务、BM25/稠密/RRF 对照、claim 引用链和哈希链事件日志 | [`STAGE7_SUMMARY.md`](projects/math_llm_learning/reports/STAGE7_SUMMARY.md) |

这条主线仍然是小规模、受控条件下的学习实验，不是通用数学基准，也不代表我训练或微调了大模型。完整过程索引见 [`LEARNING_LOG.md`](LEARNING_LOG.md)，最初的学习行动计划保存在 PDF 中。

在阶段七之后，我另外建立了 [`projects/tiny_tf_gpt/`](projects/tiny_tf_gpt/)，
补充此前项目中缺少的模型基础实现。当前已经完成阶段 A 的 TensorFlow 环境、
CPU/GPU 实算和复现协议，以及阶段 B 的张量形状、mini-batch、`tf.data`、
手工/Keras 梯度更新和 eager/`@tf.function` 对照；还没有训练语言模型。

## 仓库内容

| 路径 | 内容 |
| --- | --- |
| `output/pdf/2027_math_postgraduate_ai_learning_action_plan.pdf` | 我的 AI 学习与项目实践手册：包含 12 个月学习节奏、主项目蓝图、课程资源与每周行动清单。 |
| `scripts/build_ai_learning_plan_pdf.py` | 生成该 PDF 的 Python 脚本。 |
| `LEARNING_LOG.md` | 我将持续维护的学习记录模板与当前阶段目标。 |
| `CODE_READING_GUIDE.md` | 按数据流、模块责任和证据边界整理的阶段一至阶段七中文代码导览。 |
| `projects/math_ai_foundations/` | 阶段一的数据、SQL、规则验证与 PyTorch 小实验。 |
| `projects/math_llm_learning/` | 阶段二至阶段七的结构化调用、数学评测器、受控工具、协议封存任务、外部任务、混合检索与可审计实验。 |
| `projects/tiny_tf_gpt/` | TensorFlow、自动微分、字符语言模型、因果注意力与小型 decoder-only GPT 的独立学习线。 |

## 生成 PDF

### 环境

- Python 3.12+
- `reportlab`（见 `requirements.txt`）

### 命令

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\build_ai_learning_plan_pdf.py
```

如果网络限制使依赖安装失败，我会先确认能访问 PyPI；也可以在已安装 `reportlab` 的 Python 环境中直接执行生成脚本。

## 我希望怎样维护这些项目

后续每个独立项目都会使用单独仓库，例如 `mathbench-cn`、`math-rag-tutor` 或与我的科研问题相关的 AI for Science 实验。每个仓库至少包含：

- 清晰的 README：说明我在学习和验证什么；
- 可复现的运行命令与环境说明；
- 数据说明、实验记录和失败案例；
- 测试或验证样例；
- 简短演示或项目日志。

我会优先保留过程证据，而不只展示最终结果。这样既方便我回顾自己的学习，也便于其他人理解每一步是如何做出来的。

如果我要从代码层面重新复习数学 AI 主线，会先阅读 [`CODE_READING_GUIDE.md`](CODE_READING_GUIDE.md)，再进入两个项目各自的 `src/README.md`，沿一条任务从数据、Prompt、调用、解析、评测一直追踪到公开报告。TinyTF-GPT 是之后建立的独立学习线，不混入阶段一至阶段七的冻结实验说明。

## 更新原则

本仓库及后续项目的文档默认使用我的第一人称视角编写，重点呈现真实的学习过程、实验假设、实现选择、失败与改进，并以持续学习与知识沉淀为核心。
