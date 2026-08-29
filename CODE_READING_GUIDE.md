# 项目代码阅读导览

这份导览用于帮助我重新阅读阶段一至阶段七的代码。它不替代各阶段总结，也不改变已经冻结的实验源码和结果。我的阅读重点不是记住每个函数，而是理解一条数据从输入到公开报告经历了哪些约束、每一层在防止什么问题，以及哪些结论不能由当前代码推出。

## 1. 先建立整体认识

项目包含两条连续的代码链：

```text
projects/math_ai_foundations
    100 条结构化数学任务
    -> 数据校验与 family-aware 划分
    -> Pandas / SQLite / 规则验证
    -> PyTorch Bag-of-Words 分类器

projects/math_llm_learning
    固定任务与模型可见投影
    -> 版本化 Prompt 与 JSON Schema
    -> Codex CLI 调用与本地日志
    -> 结构解析与分层数学评测
    -> BM25 / dense / RRF 检索
    -> 白名单数学工具
    -> 冻结 manifest 与恢复机制
    -> 脱敏报告 / Notebook / Streamlit
```

阶段一主要让我理解一个小型机器学习实验怎样从数据走到训练结果。阶段二至阶段七主要让我理解已有大模型怎样进入一个可复现、可评测、可审计的应用流程。除阶段一的小型线性分类器外，后续阶段没有训练或微调大模型。

## 2. 阅读时始终区分五种数据

代码中很多安全边界都源于下面五类数据不能混用：

| 数据类型 | 例子 | 是否可以进入 Prompt | 是否公开 |
| --- | --- | ---: | ---: |
| 模型输入 | 题目、选项、允许变量 | 是 | 是 |
| 本地评测契约 | 参考答案、概念组、容差、正确选项 | 否 | 视阶段而定，正式私有字段不进入逐题公开结果 |
| 检索上下文 | source、evidence unit、claim | 仅检索变体可以 | 固定语料可公开 |
| 原始运行证据 | raw response、request ID、CLI 输出 | 否 | 否，保存在 Git 忽略目录 |
| 脱敏结果 | 结构状态、自动指标、token、延迟 | 不再进入模型 | 是 |

看到 `model_projection*`、`render_prompt*` 或检索查询构造函数时，我应重点检查：它们是否只读取模型可见字段。看到报告生成函数时，我应检查：它们是否删除原始响应、请求标识和本地路径。

## 3. 推荐阅读顺序

### 第一遍：只看主干

1. `PROJECT_CLOSEOUT.md`：先知道项目最终边界和结论。
2. `projects/math_ai_foundations/src/README.md`：理解阶段一数据与训练链。
3. `projects/math_llm_learning/src/README.md`：理解阶段二至阶段七调用、检索和评测链。
4. 每个阶段的 `reports/STAGE*_SUMMARY.md`：把代码和真实结果对应起来。

### 第二遍：沿一条任务追踪

先选一道题，然后按下面的顺序追踪：

```text
任务 JSONL
-> task_data_v*.py
-> model_projection_v*()
-> stage*_prompting.py
-> stage*_experiment.py
-> structured_output_v*.py
-> evaluation_v*.py
-> stage*_reporting.py
-> reports/stage*_results.jsonl
```

如果是检索变体，在 Prompt 前插入 `retrieval.py` 或 `stage*_retrieval.py`；如果是工具变体，再插入 `controlled_math_tools.py` 和相应 workflow。

### 第三遍：验证失败与恢复

1. 阅读 `run_logging.py`、`stage4_workflow.py`、`stage5_workflow.py`、`stage6_workflow.py`。
2. 阅读 `stage6_codex_telemetry.py`，理解首事件、空闲和总时长超时的区别。
3. 阅读 `stage7_event_store.py`，理解请求前意图和哈希链。
4. 对照测试中的超时、结构失败、未知引用和 resume 用例。

## 4. 各阶段在代码层面解决的问题

| 阶段 | 代码问题 | 关键入口 |
| --- | --- | --- |
| 阶段一 | 数据如何校验、隔离同 family 样本并训练透明分类器 | `data_io.py`、`split_tasks.py`、`train_topic_classifier.py` |
| 阶段二 | 如何稳定调用已有模型并获得结构化结果 | `run_experiment.py`、`structured_output.py`、`llm_api.py`、`codex_cli.py` |
| 阶段三 | 如何区分字符串误判、自动数学判断和人工核心结论 | `evaluation_v2.py`、`stage3_experiment.py`、`audit_stage3_results.py` |
| 阶段四 | 如何把短答案、检索和一次白名单工具调用放入固定状态机 | `controlled_math_tools.py`、`stage4_workflow.py`、`stage4_experiment.py` |
| 阶段五 | 如何在看结果前冻结类型化评测与证据单元 | `evaluation_v3.py`、`stage5_evidence.py`、`stage5_experiment.py` |
| 阶段六 | 如何统一 Fraction/Decimal 并保守评测概念表达 | `evaluation_v4.py`、`stage6_codex_telemetry.py`、`stage6_experiment.py` |
| 阶段七 | 如何使用外部选择题、混合检索、claim 链和事件哈希 | `task_data_v5.py`、`stage7_retrieval.py`、`evaluation_v5.py`、`stage7_event_store.py` |

## 5. 阅读一个实验入口时要看什么

阶段四以后，实验入口文件都比较长，但职责大致相同：

1. 固定实验 ID、模型、后端和 reasoning effort。
2. 从协议封存任务构造固定顺序的计划项。
3. 为检索变体准备 Top-k 上下文，为工具变体准备一次确定性证据。
4. 渲染 Prompt 并记录版本和指纹。
5. 在请求前检查 manifest。
6. 发起一次模型调用并记录 token、延迟和错误。
7. 解析 JSON，分层评测答案、引用和工具一致性。
8. 把完整记录写入 Git 忽略目录。
9. 从本地记录生成不含敏感字段的公开结果。

我不需要按文件行号背诵这些步骤。更有效的方法是找到 `build_plan`、`prepare_items`、`execute`、`build_public_reports` 和 `main`，再确认它们之间的数据结构怎样传递。

## 6. 冻结源码为什么不直接补写注释

阶段四至阶段七的 manifest 记录了真实实验前的源码 SHA-256。实验结束后直接修改这些文件，即使只增加注释，也会使当前文件不再匹配历史 manifest。为了保留“先冻结、后调用”的证据，本次可读性改进采用两种方式：

1. 未进入冻结证据的维护代码可以直接补充中文注释；
2. 已冻结核心源码通过本导览和两个 `src/README.md` 解释职责、数据流和边界，不回写历史哈希。

这不是技术限制，而是项目审计原则。未来如果需要重构冻结代码，应建立新的版本和新的实验 ID，不能覆盖旧版本。

## 7. 测试应该怎样读

测试目录不是主流程的第二份实现。阅读时可以按验证目标分组：

| 测试组 | 我需要确认的事情 |
| --- | --- |
| `test_task_data*` | 数量、分布、唯一性、模型投影不泄漏 |
| `test_structured_output*` | 字段、类型、变体约束、未知引用被拒绝 |
| `test_evaluation*` | 精确数值、概念覆盖、置信度和错误类型 |
| `test_retrieval*` | 查询只用题面、固定排名、Recall/MRR/nDCG |
| `test_controlled_math_tools.py` | 工具白名单、精确运算、非法输入拒绝 |
| `test_stage*_experiment.py` | 调用数、顺序、无自动重试、resume |
| `test_stage*_artifacts.py` | 报告、图表、Notebook 和敏感字段边界 |

测试通过证明代码符合已写下的契约，不证明题目覆盖真实世界所有数学表达，也不证明模型解释严谨。

## 8. 我复习时最容易混淆的概念

### 结构通过和答案通过

结构通过只表示 JSON 字段、类型和上下文引用满足契约。模型完全可以返回结构正确但数学错误的答案。

### 自动决策覆盖和准确率

评测器可能返回 `needs_review`。automatic decision coverage 的分母是结构成功回答，分子是能够明确判断 passed 或 failed 的回答。它回答“规则能判断多少”，不是“模型答对多少”。

### 工具正确和模型正确

确定性工具可以生成核验值，但模型短答案可能因格式无法与工具结果自动对齐。工具结果也不审查 explanation。

### 引用合法和内容支持

source 已知、unit 被提供、claim 属于 unit 是三层机械关系。它们不能证明证据文本足以支持模型整段解释。

### pair 一致和 pair 正确

原题与表面变体得到相同答案，只能说明稳定；两条也可能稳定地答错。

### frozen metric 和 post-hoc diagnostic

冻结指标来自实验前规则。事后诊断可以解释误判，但不能替换主指标。阶段四的 1/5 与事后 5/5、阶段五的 8/10 与事后 10/10 都必须同时保留。

## 9. 本地复查命令

```powershell
# 阶段一
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_ai_foundations\tests -v

# 阶段二至阶段七
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_llm_learning\tests -v

# 只做语法检查
.\.venv\Scripts\python.exe -m compileall projects\math_ai_foundations projects\math_llm_learning

# 检查 Git 补丁中的空白问题
git diff --check
```

这些命令不应重新发起历史模型实验。公开 Notebook 和图表只读取 `reports/` 下的脱敏结果；若要进行新调用，应使用新的实验 ID 和新的冻结协议。

## 10. 两份更细的源码导览

- `projects/math_ai_foundations/src/README.md`：阶段一的七个脚本怎样连接。
- `projects/math_llm_learning/src/README.md`：阶段二至阶段七各模块的责任、生命周期和边界。

当我需要快速准备口头讲解时，先读本文件；当我需要回到代码定位实现时，再读对应源码目录的导览。
