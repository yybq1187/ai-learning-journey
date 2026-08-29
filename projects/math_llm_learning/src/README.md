# 阶段二至阶段七源码阅读说明

这个目录保存数学大模型学习项目的主要实现。文件数量较多，是因为每一阶段都保留独立的 Prompt、Schema、解析器、评测器和实验入口，避免后期改进覆盖早期真实实验。

## 1. 先理解版本关系

| 版本 | 对应阶段 | 核心回答对象 |
| --- | --- | --- |
| v1 | 阶段二、阶段三 | 最终答案、解释、知识点、置信度、引用 |
| v2 | 阶段四 | 独立 `short_answer` 与工具证据 ID |
| v3 | 阶段五 | 类型化 `answer_value` 与 evidence unit 引用 |
| v4 | 阶段六 | 统一数学值与预注册概念语法 |
| v5 | 阶段七 | 外部选择题标准选项与 claim 引用链 |

版本号不是单纯格式升级。每个版本对应一套已经执行过的实验协议，所以 v1 至 v5 并存是为了复现历史，而不是代码没有清理。

## 2. 一次调用的公共生命周期

```text
task_data*.py
    读取完整任务
    -> model_projection* 只保留模型可见字段

prompting*.py
    读取版本化模板
    -> 注入任务和可选检索上下文
    -> 计算 prompt fingerprint

stage*_experiment.py
    构造固定计划
    -> 检查 manifest
    -> 调用 Codex CLI
    -> 写本地原始日志

structured_output*.py
    JSON 解析
    -> Schema 与跨字段约束

evaluation*.py
    结构、答案、引用、工具、置信度分层评测

stage*_reporting.py
    删除敏感字段
    -> 公开 JSONL / JSON / Markdown / 图表
```

## 3. 基础公共模块

### `task_data.py`、`task_data_v2.py` 至 `task_data_v5.py`

它们负责读取各阶段任务、验证数量和字段，并构造唯一允许进入 Prompt 的投影。越靠后的版本，隐藏字段越多，包括参考值、概念语法、工具参数、正确选项和预期 claim。

复习时应搜索 `MODEL_FIELDS` 或 `model_projection`，确认评测字段没有进入模型输入。

### `prompting.py` 与 `stage*_prompting.py`

它们把任务投影、输出 Schema 和检索上下文填入文本模板，并计算内容指纹。指纹用于证明同一实验项使用了哪一版 Prompt。

baseline 不允许检索上下文；retrieval 必须有上下文；tool 变体必须引用当前工具证据。这些语义约束一部分在渲染时检查，一部分在解析时检查。

### `structured_output.py`、`structured_output_v2.py` 至 `structured_output_v5.py`

解析器分三层工作：

1. 原始文本能否解析成 JSON；
2. 字段集合和类型是否满足对应 Schema；
3. 引用、工具证据和变体之间的关系是否有效。

第三层通常不能只靠 JSON Schema 表达。例如，模型引用的 evidence unit 必须属于本次实际提供的 source，这需要本地上下文参与检查。

### `settings.py`

只从 `.env` 或进程环境读取模型配置。配置检查只报告是否存在，不打印密钥内容、前后缀或长度。`.env.example` 可以提交，真实 `.env` 必须被 Git 忽略。

### `llm_api.py` 与 `codex_cli.py`

`llm_api.py` 定义统一的 `CallRequest` / `CallResult`，让后续评测不依赖具体调用方式。`codex_cli.py` 把 Codex CLI 事件转换成相同的结果对象。

重要边界：不隐式切换接口、不自动重试、不把认证信息放进命令行或公开日志。Codex CLI 的 token 和延迟包含其运行上下文，不能直接等同于普通 API 成本。

### `run_logging.py`

使用追加式 JSONL 保存每个实验项。恢复键由 experiment ID、task ID 和 variant 组成。已记录终态在 `--resume` 时跳过，结构失败和答案错误都不会触发自动重跑。

## 4. 评测器怎样演进

### `evaluation.py`

阶段二的起点：精确文本比较和关键词覆盖。它透明但非常保守，因此会把 `x=3。`、`2x` 与 `2x^1` 等情况判成不一致。

### `evaluation_v2.py`

阶段三把表面等价、自动数学规则和人工核心结论分开，主要目标是识别“模型错了”与“评测器误判”的区别。

### `evaluation_v3.py`

阶段五根据任务预登记的 `answer_type` 选择 Fraction、Decimal、方程解、受限符号表达式、布尔值或概念组评测。模型返回的 answer type 不能改变本地评分方法。

它还把 citation 的 source 已知、source 被检索、unit 已知、unit 被提供、预期相关分别记录，避免合成一个含义模糊的“引用正确率”。

### `evaluation_v4.py`

阶段六引入 `CanonicalMathValue`。统一接口先规范化输入，再在任务指定的 comparison domain 中比较。`exact_rational_bridge` 能把有限小数和分数转换到同一精确 Fraction，例如 `3.5 == 7/2`，但不会容忍 `3.5001`。

概念语法要求 required concepts 命中，同时拒绝 forbidden claim、否定和冲突。证据不足时返回 `needs_review`，不为了提高覆盖率猜测通过。

### `evaluation_v5.py`

阶段七改用外部选择题的标准选项判断核心答案。解释文本不参与选项正确性；置信度另外计算 Brier Score 和 ECE。引用检查继续细化为 source、unit 和 claim 三层。

## 5. 检索模块怎样演进

### `retrieval.py`

阶段二 BM25 基线。中文使用单字和相邻双字，英文和数字使用小写词块。查询只使用题面，固定 `k1=1.5`、`b=0.75`。

### `stage4_retrieval.py`、`stage5_retrieval.py`、`stage5_evidence.py`

阶段四把语料扩展到 40 个 source；阶段五在 source 下增加两个 evidence units。BM25 仍在 source 层排序，然后把对应 unit 提供给模型。

### `stage7_retrieval.py`

阶段七使用独立的 60 条项目事实卡，不把历史 OpenStax 片段放入新请求。它维护三条路径：

1. BM25 稀疏词项排名；
2. 固定 revision 的多语种 MiniLM 稠密向量排名；
3. 等权 RRF 融合两个名次。

RRF 使用 `1 / (k + rank)`，避免直接比较量纲不同的 BM25 分数和余弦相似度。混合检索在当前受控语料上没有超过 BM25，这个结果不能外推为开放域结论。

## 6. 受控工具与符号安全

### `controlled_math_tools.py`

提供五个白名单工具：线性方程、基本求导、向量内积、有限等可能概率和加权平均。工具名称和参数由冻结任务契约确定，不由模型选择。

### `symbolic_verification.py`

使用受限 SymPy 检查符号等价。它限制变量、函数、表达式长度和复杂度，并拒绝属性访问、未知函数、非有限数和其他危险输入。它只覆盖编码过的表达式范围，不是通用证明器。

## 7. 实验协议与恢复

### `run_experiment.py`

阶段二入口，最适合先理解 dry-run、execute、paired 顺序和 JSONL resume。

### `stage3_experiment.py` 至 `stage6_experiment.py`

后续入口逐步增加 family 隔离、工具准备、冻结 manifest、公开报告和 CLI 遥测。共同原则是每个初始计划项最多调用一次，失败如实记录。

### `stage6_codex_telemetry.py`

把超时分为进程启动、首事件、空闲输出、总执行和未知层。读取线程持续消费 stdout/stderr，避免子进程管道阻塞。公开报告只保留事件数、字节数和分层耗时，不保留原始输出。

### `stage7_event_store.py`

阶段七在每次状态转换时追加事件。当前事件哈希包含前驱哈希，因此历史事件被删除、插入或修改时，链验证会失败。

请求前先写 `request_intent_recorded`。如果进程崩溃后无法确认请求结果，记录 `request_outcome_unknown` 并停止，不自动补调。这个设计实现的是 at-most-one automatic attempt，不是跨进程 exactly-once。

## 8. 报告、Notebook 和界面

### `experiment_reporting.py` 与 `stage*_reporting.py`

报告层从本地日志提取公开字段，汇总调用、结构、答案、引用、工具、token 和延迟。任何 post-hoc 诊断都必须标记为结果后分析，不能覆盖冻结主指标。

### `build_stage*_notebook.py`、`make_stage*_figures.py`

Notebook 和图表只读取 `reports/` 中的脱敏结果，不导入真实调用入口。这样重新打开或执行分析不会意外产生新的模型调用。

### `app.py`、`app_stage4.py` 至 `app_stage7.py`

Streamlit 默认是离线浏览器。实时模式每次只允许一个探索性调用，并要求显式确认。正式验收不会点击实时按钮，探索性结果也不属于历史冻结实验。

## 9. 为什么不直接改写已冻结源码

阶段四以后，manifest 保存了实验前源码的 SHA-256。事后在这些文件中添加注释会让哈希校验失效，也会模糊真实实验使用的代码版本。因此本次可读性维护把详细中文解释放在这个紧邻源码的文件和根目录 `CODE_READING_GUIDE.md` 中，不修改冻结证据本身。

如果以后确实要重构某个冻结模块，正确做法是建立新版本、新 manifest 和新实验 ID，而不是更新旧哈希。

## 10. 建议跟读的三条具体路径

### 路径 A：阶段二 baseline

```text
task_data.py
-> prompting.py
-> run_experiment.py
-> codex_cli.py
-> structured_output.py
-> evaluation.py
-> experiment_reporting.py
```

### 路径 B：阶段五 retrieval-tool

```text
task_data_v3.py
-> stage5_workflow.py
-> stage5_retrieval.py / stage5_evidence.py
-> controlled_math_tools.py
-> stage5_prompting.py
-> stage5_experiment.py
-> structured_output_v3.py
-> evaluation_v3.py
```

### 路径 C：阶段七 hybrid

```text
task_data_v5.py
-> stage7_retrieval.py
-> stage7_prompting.py
-> stage7_experiment.py
-> stage6_codex_telemetry.py
-> structured_output_v5.py
-> evaluation_v5.py
-> stage7_event_store.py
-> stage7_reporting.py
```

完成这三条跟读后，我就能解释项目最核心的输入边界、检索差异、结构约束、自动评测、恢复机制和公开结果边界。
