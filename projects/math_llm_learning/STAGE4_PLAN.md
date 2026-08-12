# 阶段四实施记录：短答案契约、受控数学工具与学习助手 v2

## 我想解决的问题

阶段三让我看到，完整句子中的正确结果很容易被保守解析器拒绝；同时，合法的引用 ID 也不能说明资料真正支持回答。阶段四因此没有继续堆叠开放式 Agent，而是把问题收窄为三个可检查的部分：独立短答案、本地教材检索，以及只覆盖五类确定性题的白名单数学工具。

我把阶段三原 holdout 的 15 条题改称“阶段四固定评测集”。这些题在设计工具契约、语料和评测规则时已经被查看，所以结果不属于严格盲测泛化证据。

## 已冻结的实验边界

- 模型：`gpt-5.6-terra`；
- 执行后端：Codex CLI；
- reasoning effort：`low`；
- 任务：15 条，五个主题各 3 条，包含 5 条确定性题、5 条概念题和 5 条解释题；
- 变体：15 个 `baseline_v2`、15 个 `retrieval_v2`、5 个 `retrieval_tool_v2`；
- 调用：35 个初始实验项，每项最多一次，不自动重试；
- 检索：40 条固定双语教材片段，BM25 `k1=1.5`、`b=0.75`、`top_k=3`；
- 工具：确定性路由，每个适用任务恰好调用一个白名单工具，模型不能选择工具或发起循环；
- 解释：不做人工严谨性复核，统一记录为 `not_manually_reviewed`。

冻结清单保存在 [`data/stage4_freeze_manifest.json`](data/stage4_freeze_manifest.json)。它记录了任务、语料、工具契约、Schema、提示词、BM25 参数、模型配置和 35 项顺序的内容指纹。

## 回答与工具契约

我新增了 `math_answer_v2`，把 `short_answer` 与 `explanation` 分开。短答案用于自动检查，解释用于阅读，但两者不会互相替代。Schema 仍要求任务 ID、知识点、置信度、复核标记、引用 ID 与工具证据 ID；v1 与 v2 使用独立解析入口，旧实验不会被覆盖。

工具契约与阶段三任务文件分开保存。五个工具分别处理：

| 工具 | 受控问题 | 结果表示 |
| --- | --- | --- |
| `solve_linear_equation` | 一元一次方程 | 精确符号结果 |
| `differentiate_expression` | 基本函数求导 | 受限 SymPy 表达式 |
| `dot_product` | 有限维向量内积 | 精确数值 |
| `finite_uniform_probability` | 有限等可能概率 | 约分分数 |
| `weighted_mean` | 加权平均数 | 精确分数与小数 |

所有参数先检查类型、长度、有限性和允许符号。工具层不接受任意 Python，不使用 `eval`，未知工具、未知字段、非法表达式、除零、非有限值和过大输入都会被拒绝。工具失败不会静默改成无工具请求。

## 确定性运行流程

每个实验项按固定状态推进：

```text
planned
  -> context_ready
  -> tool_ready（只用于 retrieval_tool_v2）
  -> request_sent
  -> response_received
  -> parsed
  -> evaluated
  -> logged
```

baseline 不检索也不调用工具；retrieval 只做 BM25 Top-3；retrieval-tool 先做相同检索，再按公开契约调用恰好一个工具。模型不能自主决定工具、连续调用、反思重试或共享上一题会话。

## 语料与许可

我把固定语料从 10 条扩展到 40 条，每个主题 8 条。OpenStax 内容与 Hefferon 内容继续分文件保存，逐条记录教材、作者、章节、官方 URL、许可和翻译/压缩说明。OpenStax 片段使用 CC BY-NC-SA 4.0；Hefferon 片段在作者提供的许可中选择 CC BY-SA 3.0。具体署名和改写边界见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

运行时不抓网页。BM25 查询只使用题目文本，参考答案、概念 rubric、工具结果和预期来源都不进入查询。语料、分词、参数和预期来源在固定评测前冻结，运行后没有为了分数修改。

## 实验执行结果

35 个初始实验项都产生了记录。第一项 baseline 使用带 `uniqueItems` 的旧版输出 Schema 时失败，我保留了失败，不重试；确认是输出 Schema 兼容边界后，我修正契约、重新冻结剩余配置，并完成其余项目。因此最终是 34/35 调用成功、34/35 结构通过，而不是把失败删除后声称全部成功。

固定评测集 BM25 source-level Recall@3 为 17/18（94.4%）；开发/校准集为 49/51（96.1%）。20 个带检索上下文的成功回答都给出了引用，引用 ID 均存在、来自本次 Top-3，并命中至少一个预登记相关来源。这里只能说明来源 ID 行为符合契约，不能证明引用内容支持模型的每个结论。

冻结短答案规则只在能作出确定判断的项目上计算，因此分母并不都是任务总数：baseline 为 2/6，retrieval 为 5/8，retrieval-tool 为 1/1。工具执行为 5/5，但冻结工具一致性只有 1/5；查看回答后，我发现另外四条主要是“内积为 1”“概率是 1/3”等自然语言格式超出保守解析范围。结果后有限格式诊断得到 5/5 工具一致，但它不是预注册指标，不替换冻结结果。

35 项共记录 721,424 tokens，累计约 12.6 分钟。没有配置价格，所以只报告 token 与耗时，不估算费用。Codex CLI 自带系统上下文，这些数值也不能直接当作普通 API 的成本和延迟。

## 产物与复现

主要公开产物包括：

- [`reports/stage4_fixed_results.jsonl`](reports/stage4_fixed_results.jsonl)：脱敏逐项结果；
- [`reports/stage4_fixed_summary.json`](reports/stage4_fixed_summary.json)：机器可读汇总；
- [`reports/stage4_fixed_report.md`](reports/stage4_fixed_report.md)：冻结实验报告；
- [`reports/stage4_posthoc_format_diagnostic.md`](reports/stage4_posthoc_format_diagnostic.md)：结果后格式诊断；
- [`reports/stage4_retrieval_evaluation.md`](reports/stage4_retrieval_evaluation.md)：40 条语料检索评估；
- [`notebooks/stage4_controlled_tool_workflow.ipynb`](notebooks/stage4_controlled_tool_workflow.ipynb)：只读公开报告的已执行 Notebook；
- [`app_stage4.py`](app_stage4.py)：离线浏览和受确认保护的单题实时界面。

从仓库根目录运行离线检查：

```powershell
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage4_retrieval.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage4_experiment.py --dry-run
.\.venv\Scripts\python.exe projects\math_llm_learning\src\make_stage4_figures.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_stage4_notebook.py
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_llm_learning\tests -v
.\.venv\Scripts\python.exe -m streamlit run projects\math_llm_learning\app_stage4.py
```

这里不把 `--execute` 放进普通复现顺序，因为 35 次初始实验已经完成。任何新的真实调用都属于新的实验，需要重新确认次数和边界。

## 我保留的限制与下一步

- 固定集已经可见，不能代表严格盲测性能；
- 自动短答案比较只覆盖有限规范化，关键词覆盖不能证明解释完整；
- 五个工具只处理已经编码的确定性问题，不能泛化到开放数学任务；
- 工具证据与模型答案一致也不等于 explanation 严谨；
- 引用 ID 合法、被检索或预登记相关，都不能替代内容支持性复核；
- 本阶段是推理调用和评测流程，不是训练或微调。

下一阶段如果继续，我会先建立新的、未参与设计的小型固定集，并优先改进预先定义的短答案规范化与引用内容支持审查。只有真实失败显示确定性状态机不足时，我才会考虑更复杂的检索或工具编排，而不是先加入开放式 Agent。
