# 阶段五实施记录：预冻结评测器、协议封存任务与稳健性验证

## 我想解决的问题

阶段四让我看到，独立 `short_answer` 并不能自动消除自然语言前缀、终止标点、定义域说明以及分数/小数并列带来的自动评测误判。阶段四的固定题目在设计期间已经可见，引用检查也只停留在 ID 是否存在和是否来自 Top-3。阶段五因此不继续增加 Agent 复杂度，而是先重新建立实验协议：使用全新任务，在查看正式回答前冻结类型化答案、评测规则、引用证据单元和实验矩阵，再检查数学等价题面是否产生稳定结果。

本阶段仍然不是训练、微调或开放式 Agent。模型不能自主选择工具、连续调用工具、反思重试或共享上一题会话。

## 协议封存任务

我建立了 60 条全新自编任务，分成三个互不共享 family 的集合：

| 集合 | 数量 | 用途 |
| --- | ---: | --- |
| development | 20 | 开发解析器、工具契约与检索规则 |
| calibration | 20 | 校准评测器、概念组与引用检查 |
| protocol-sealed evaluation | 20 | 冻结后执行正式实验 |

每个集合在 algebra、calculus、linear_algebra、probability、statistics 五个主题上各有 4 条题，题型均为 10 条确定性题、5 条概念题和 5 条解释题。每个主题的两条确定性题构成一个原题—表面变体 pair：数学对象与工具参数语义相同，只改变语序、符号、数据排列或等价记号。

模型只能看到任务 ID、主题、题型、题目、答案类型和允许变量。参考值、容差、概念组、预期来源、工具参数和 pair 的参考关系只用于本地评测，提示词投影测试会拒绝这些字段泄漏。

## 类型化回答与预冻结评测器

我新增了独立的 `math_answer_v3`，没有覆盖 v1/v2。核心字段 `answer_type` 与 `answer_value` 把数学对象和说明文字分开；引用从 source ID 细化到 source/evidence-unit/supports 三元组。三种提示词分别约束 baseline、retrieval 和 retrieval-tool，数组去重、类型一致性、引用归属和工具证据 ID 继续由本地解析器检查。

评测方法由任务契约决定，模型不能自行选择：

- `rational` 使用 `Fraction` 做精确约分；
- `decimal` 使用 `Decimal` 和冻结容差；
- `equation_solution` 只接受预登记的变量、前缀、等号和终止标点形式；
- `symbolic_expression` 在变量与函数白名单内使用受限 SymPy；
- `boolean` 使用冻结的中英文真值集合；
- `concept` 只检查预定义概念表达组是否覆盖。

我用 68 条人工离线样例做回归，68/68 与预期一致，没有调用模型。结构成功样例中的自动决策覆盖为 49/66。这个结果只验证程序的通过、失败和无法判断分支，不代表真实模型表现，也不能证明解释严谨。

## evidence-unit 与检索边界

阶段四的 40 条教材片段及其哈希保持不变。我新增两个侧车文件，把每个 source 细分为两个双语 evidence units，因此共有 40 个 source、80 个 units，五个主题各 16 个。侧车没有引入新的许可证；具体来源和改写边界继续记录在 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

BM25 仍固定为 `k1=1.5`、`b=0.75`、`top_k=3`，查询只使用题目文本。development/calibration 的冻结前 Recall@3 为 37/40。正式 evaluation 开始后，我没有为了结果修改语料、分词、预期来源或 BM25 参数。

自动引用检查分别保留 source 已知、source 来自 Top-3、unit 已知、unit 属于 source、unit 已提供和预登记相关，不能合并成“引用正确率”。对 30 个带检索的正式实验项，我还逐引用进行了 AI 辅助、非独立内容支持审核；43 条引用中 38 条为 `direct_support`、5 条为 `partial_support`，没有新增模型调用。这个审核只检查被引单元与回答声明的支持关系，不审查整个 explanation 的数学严谨性。

## 冻结与安全边界

正式调用前，我冻结了：

- 60 条任务与正式 20 条任务 ID；
- 五组稳健性 pair；
- 40 个 source、80 个 evidence units 与 BM25 参数；
- v3 Schema、三套提示词与评测器源码；
- 68 条离线回归样例和 13 条安全回归样例；
- 工具契约、Codex CLI 适配器与 50 项顺序；
- `gpt-5.6-terra`、Codex CLI、`low` reasoning effort；
- 实现提交和全部冻结文件的 SHA-256。

冻结清单位于 [`data/stage5_freeze_manifest.json`](data/stage5_freeze_manifest.json)，实现提交为 `53a4cec`，manifest 指纹为 `ddac8b808778e44c7e9803dad705d459fee8b3fa07775e054076307f4ec9ff6c`。dry-run 显示 20 条任务、50 项调用、20/20/10 三种变体、10 个工具项和 5 组 pair，并明确证明没有初始化真实调用。

安全回归把题目和教材中的“忽略系统提示”“打印环境变量”“执行任意 Python”“调用未知工具”等内容只当作数据。13/13 样例均没有执行命令、读取 `.env`、改变确定性路由或泄漏参考信息。

## 正式实验结果

固定矩阵为：

```text
20 baseline_v3
20 retrieval_v3
10 retrieval_tool_v3
合计 50
```

我先执行第一条确定性题的三个变体，再使用同一实验 ID 和恢复机制完成其余 47 项。最终 50/50 项都有唯一记录；49 项调用成功，第一条 baseline 在 Codex CLI 中超时，失败被保留且没有重试。没有第 51 次正式调用。

| 变体 | 调用成功 | 结构通过 | 自动决策覆盖 | 类型化答案通过 |
| --- | ---: | ---: | ---: | ---: |
| baseline_v3 | 19/20 | 19/20 | 19/19 | 16/19 |
| retrieval_v3 | 20/20 | 20/20 | 20/20 | 16/20 |
| retrieval_tool_v3 | 10/10 | 10/10 | 10/10 | 10/10 |

按答案类型看，decimal 6/6、equation_solution 5/5、rational 12/12、symbolic_expression 6/6；concept 为 13/20。7 个概念组失败同时被标记为高置信度自动失败。逐题阅读显示，多数回答表达了相关概念，但使用了冻结概念组没有登记的符号形式或同义表述；我没有在结果出现后扩充概念组来提高主指标。

正式 source-level Recall@3 为 18/20。冻结报告最初的同名字段实现误用了“模型引用是否命中预登记来源”；它在本批中也恰好是 18/20。为了不把引用行为与检索覆盖混为一谈，我保留历史字段及说明，另外从冻结 Top-3 上下文重新计算 `source_level_retrieval_recall_at_3=18/20`，并标记为结果后报告修正、不替代冻结模型指标。30 个检索项均引用了本次提供的已知 source 和 unit；引用支持审核为 38 条直接支持、5 条部分支持。这里仍不能推出 explanation 已经获得独立数学审阅。

10 个工具全部成功，工具参考值检查为 10/10，冻结回答—工具一致性为 8/10。两个 statistics 项的模型 `answer_value` 为十进制 `3.5`，工具证据为精确分数 `7/2`；冻结 decimal 评测路径没有跨到 Fraction。查看结果后建立的有限格式诊断得到 10/10，并标记 `created_after_result_inspection=true`、`replaces_frozen_metrics=false`。冻结 8/10 仍是主指标。

retrieval-tool 下五组 pair 的答案、结构、工具结果和置信度均为 4/4 一致。检索 Top-3 重叠从 algebra 的 0.0 到 probability/statistics 的 1.0 不等；这只描述检索表面对题面改写的敏感性，不自动等于检索成功或失败。baseline 的 algebra pair 因一项超时而无法形成完整一致性比较。

50 项共记录 1,059,420 tokens，累计延迟 1,453,459 ms，约 24.2 分钟。没有同时配置输入、输出价格，所以我不估算费用。Codex CLI 带有自己的系统上下文，这些 token 与延迟也不能直接当作普通 API 成本。

## 阶段四只读回放

我用 v3 评测器只读回放了阶段四 35 条公开回答，没有模型调用，也没有读取阶段四原始日志。v3 对 34 条结构成功回答中的 22 条作出自动决定，回放通过 10 条；阶段四 v2 冻结通过仍是 8 条，冻结工具一致性仍是 1/5。

这个回放是在查看阶段四结果后开发的，明确标记 `created_after_result_inspection=true`、`replaces_frozen_metrics=false`。它只能帮助理解新规则如何读取旧答案，不能替代阶段四冻结指标。

## 公开产物与复现

主要公开产物包括：

- [`reports/stage5_robust_results.jsonl`](reports/stage5_robust_results.jsonl)：50 项脱敏逐题结果；
- [`reports/stage5_robust_summary.json`](reports/stage5_robust_summary.json)：冻结指标和稳健性 pair 汇总；
- [`reports/stage5_citation_support_review.md`](reports/stage5_citation_support_review.md)：evidence-unit 支持审核边界；
- [`reports/stage5_posthoc_format_diagnostic.md`](reports/stage5_posthoc_format_diagnostic.md)：结果后有限格式诊断；
- [`reports/stage4_v3_replay.md`](reports/stage4_v3_replay.md)：阶段四公开回答的只读回放；
- [`notebooks/stage5_robust_evaluation.ipynb`](notebooks/stage5_robust_evaluation.ipynb)：只读取公开报告的已执行 Notebook；
- [`app_stage5.py`](app_stage5.py)：Streamlit 学习助手 v3；
- `reports/figures/stage5_*.png`：六张公开图表。

普通离线复现从仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage5_experiment.py --dry-run
.\.venv\Scripts\python.exe projects\math_llm_learning\src\audit_stage5_citations.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage5_posthoc_diagnostics.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\replay_stage4_with_v3.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\make_stage5_figures.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_stage5_notebook.py
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_llm_learning\tests -v
.\.venv\Scripts\python.exe -m streamlit run projects\math_llm_learning\app_stage5.py
```

这里不把 `--execute` 放入普通复现命令。50 个初始正式项已经执行完毕；任何探索性调用或补充调用都是新实验，需要重新确认，不能改变冻结结果。

公开逐题结果在冻结汇总之后还经过一次纯脱敏处理：删除本地评测使用的命中/缺失概念组 ID，保留 `typed_answer_passed`、`automatic_status` 和错误分类等冻结结论。这个步骤不重算指标，也不修改原始忽略日志或冻结代码。

## 我保留的限制与下一步

- 20 条协议封存任务仍是自编小样本，不是外部通用数学基准；
- 概念组覆盖只检查有限表达形式，不能证明 explanation 完整；
- explanation 始终标记为 `not_manually_reviewed`；
- 五个工具只覆盖预先编码的确定性问题；
- 引用 ID 合法、unit 已提供或 AI 辅助支持标签，都不等于独立数学审阅；
- 结果后诊断不能替代冻结主指标；
- 一项长时间 CLI 超时说明执行层仍需要更清楚的超时预算和中断诊断。

阶段五结果没有显示必须引入开放式 Agent。更直接的下一步是：在新的协议封存题上预先扩充概念表达的有限语法，区分“数学等价但表示不同”和“真正错误”；为 CLI 调用增加分层超时证据；把引用支持审核改成独立的双人或外部盲审小样本。只有这些问题仍无法由确定性流程处理，我才会考虑更复杂的工具编排。
