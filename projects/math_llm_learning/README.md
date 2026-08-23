# 数学大模型学习原型：阶段二至阶段七

这是我在阶段一数据与模型基础之上继续推进的学习项目。我从 10 条固定自编数学任务开始，练习提示词、结构化输出、真实调用、实验记录、本地检索和轻量界面；随后逐步研究评测有效性、短答案契约、受控数学工具、协议冻结、跨表示数学值、概念语法、外部公开任务、混合检索和可验证事件链。

> **当前状态：阶段二至阶段七已经完成，项目进入维护模式。** 我保留各阶段冻结结果和失败记录，后续不再为了改善指标重跑历史实验。完整结项边界见仓库根目录 [`PROJECT_CLOSEOUT.md`](../../PROJECT_CLOSEOUT.md)。

我不按固定周次组织项目，而按可以运行和检查的成果模块推进。各阶段的实施边界见 [`STAGE2_PLAN.md`](STAGE2_PLAN.md)、[`STAGE3_PLAN.md`](STAGE3_PLAN.md)、[`STAGE4_PLAN.md`](STAGE4_PLAN.md)、[`STAGE5_PLAN.md`](STAGE5_PLAN.md)、[`STAGE6_PLAN.md`](STAGE6_PLAN.md) 和 [`STAGE7_PLAN.md`](STAGE7_PLAN.md)；真实结果和限制集中保存在 `reports/` 中。

## 当前已经完成

- 固定任务子集及确定性生成脚本；
- 模型输入与参考答案的隔离边界；
- 数据校验、分布报告和自动测试；
- `math_answer_v1` 提示词、JSON Schema、结构化解析和离线回归样例；
- 不含参考答案的提示词预览，以及明确标注“未调用模型”的离线检查报告。
- 兼容 Responses 与 Chat Completions 的统一调用层；
- 不泄露密钥的配置检查、逐条本地 JSONL 日志、dry-run 与恢复机制。
- 精确答案与关键词 rubric 的自动评测、固定错误分类和人工离线回归报告。
- 10 条许可边界清楚的固定双语教材片段与本地 BM25，当前 Recall@3 为 10/10；
- `math_answer_rag_v1` 检索提示词、10×2 配对实验编排和假客户端 20 项集成测试；
- 可在没有 `.env` 时启动的 Streamlit 离线界面，以及受费用确认保护的单题实时模式；
- 以 `gpt-5.6-terra`、Codex CLI 和 `low` 推理强度完成 20 项真实配对实验；
- 两个不发起 API 请求的只读 notebook，已保存正式配对报告、表格和图表输出。
- 60 条数学任务集 v2、30/15/15 固定划分和 family 泄漏检查；
- 规范化、安全数值、受限 SymPy、概念组和复核边界组成的评测器 v2；
- 20/20 离线校准、阶段二 20 条回答的分层再审计和 20 题检索诊断；
- 使用 `gpt-5.6-terra`、Codex CLI、`low` 完成阶段三 40 项真实配对实验；
- 核心数学结论与引用内容支持复核，以及四张图表和一个只读已执行 Notebook。
- 独立的 `math_answer_v2` 短答案契约、五个受限数学工具和确定性状态机；
- 40 条固定双语教材语料、15 条可见固定评测任务和 35 项冻结实验矩阵；
- 使用 `gpt-5.6-terra`、Codex CLI、`low` 完成阶段四 35 个初始实验项，保留 1 项 Schema 失败且不重试；
- 阶段四脱敏结果、冻结/事后格式诊断、四张图、只读已执行 Notebook 和 Streamlit 学习助手 v2。
- 60 条全新任务的 development/calibration/protocol-sealed evaluation 划分，以及五组数学等价题面；
- 独立 `math_answer_v3`、六类类型化评测、68 条人工回归样例和 13 条安全回归样例；
- 在原 40 条语料上建立 80 个 evidence units，并完成 30 个检索项的非独立支持审核；
- 冻结 20 条正式任务和 50 项矩阵，使用 `gpt-5.6-terra`、Codex CLI、`low` 完成全部初始项记录；
- 阶段五脱敏结果、五组稳健性分析、阶段四 v3 回放、六张图、已执行 Notebook 和 Streamlit 学习助手 v3。
- 80 条全新阶段六任务、统一数学值接口、预注册概念语法和 120 条人工离线回归样例；
- 阶段六 50/50 项调用与结构成功，自动决策覆盖为 38/50，十个受控工具项的回答一致性为 10/10；
- 固定 MMLU-Pro revision 的 60 条外部数学任务，以及不含标准答案和上游推理文本的公开输入快照；
- 60 张项目自编数学事实卡、120 个 evidence units、多语种稠密检索和等权 RRF 混合检索；
- 阶段七 60/60 项调用与结构成功，选项通过为 baseline 16/20、BM25 20/20、hybrid 19/20；
- 600 条状态转换事件的 SHA-256 哈希链、脱敏结果、七张图、已执行 Notebook 和 Streamlit 离线界面。

## 当前目录

| 路径 | 作用 |
| --- | --- |
| `STAGE2_PLAN.md` | 阶段二六个成果模块、验收条件和公开边界。|
| `data/README.md` | 任务字段以及模型输入/评测信息的边界。|
| `data/tasks/math_llm_tasks.jsonl` | 10 条固定的自编数学学习任务。|
| `data/fixtures/structured_output_cases.jsonl` | 人工编写的结构成功/失败回归样例，不是真实模型输出。|
| `data/fixtures/evaluation_cases.jsonl` | 人工编写的答案、置信度和引用错误回归样例。|
| `data/corpus/` | 按许可证分开的 40 条固定双语教材片段，五主题各 8 条。|
| `data/retrieval_expectations.json` | 逐题预期相关来源，只用于检索后的 Recall 计算。|
| `prompts/` | 版本化系统提示词和用户模板。|
| `schemas/` | 数学回答的 JSON Schema。|
| `.env.example` | 可以公开的配置变量示例，不含任何真实凭据。|
| `requirements.txt` | 阶段二接口、界面和图表所需的独立依赖。|
| `src/build_task_subset.py` | 从阶段一源数据确定性生成任务子集。|
| `src/task_data.py` | 校验任务并构造不含参考答案的提示词输入。|
| `src/prompting.py` | 读取提示词版本、渲染任务并计算内容指纹。|
| `src/structured_output.py` | 解析 JSON、检查字段并阻止引用不存在的资料。|
| `src/run_offline_structure_check.py` | 用离线样例运行端到端结构检查。|
| `src/settings.py` | 读取并校验本地配置，只生成脱敏摘要。|
| `src/llm_api.py` | 把两类兼容接口转换成统一调用结果。|
| `src/codex_cli.py` | 通过隔离的 Codex 官方 CLI 执行单题，并拒绝工具使用和隐式重试。|
| `src/run_logging.py` | 逐条追加本地实验日志并提供恢复索引。|
| `src/run_experiment.py` | 明确区分 dry-run 与真实执行的实验入口。|
| `src/evaluation.py` | 分别检查结构、精确答案、关键词、置信度和引用 ID。|
| `src/run_offline_evaluation.py` | 生成明确标注为人工样例的离线评测报告。|
| `src/corpus.py` | 校验语料字段与分文件许可证边界。|
| `src/retrieval.py` | 中文单字/双字与英文词块 BM25，以及 Recall@3 报告。|
| `src/experiment_reporting.py` | 从本地原始日志生成脱敏 JSONL、JSON 与 Markdown 报告。|
| `src/generate_visuals.py` | 从正式公开报告生成三张对照图。|
| `app.py` | Streamlit 离线浏览与可选单题实时调用界面。|
| `notebooks/` | 离线流程检查和正式配对实验分析。|
| `tests/` | 当前数据契约的回归测试。|
| `reports/` | 可以公开复查的汇总结果。|
| `reports/STAGE2_SUMMARY.md` | 阶段二数据、调用、检索、实验结果与限制的集中总结。|
| `STAGE3_PLAN.md` | 阶段三评测有效性、任务集 v2 与受控实验边界。|
| `data/math_tasks_v2.jsonl` | 60 条自编任务及分层评分契约。|
| `data/splits/` | development/calibration/holdout 固定划分。|
| `src/evaluation_v2.py` | 分层规范化、数值、符号、概念与复核结果。|
| `src/symbolic_verification.py` | 变量/函数白名单内的受限 SymPy 等价检查。|
| `src/stage3_experiment.py` | 阶段三 dry-run、真实调用、恢复与脱敏报告。|
| `data/audits/stage3_experiment_audit.jsonl` | 40 条核心结论和引用支持的逐条复核。|
| `reports/STAGE3_SUMMARY.md` | 阶段三数据、评测、真实实验与限制总结。|
| `STAGE4_PLAN.md` | 阶段四短答案、受控工具、冻结实验与验收边界。|
| `data/stage4_tool_contracts.json` | 15 条固定任务的工具适用性和五个确定性工具参数。|
| `data/stage4_freeze_manifest.json` | 语料、契约、提示词、矩阵、模型与代码的冻结指纹。|
| `schemas/math_answer_v2.schema.json` | 阶段四短答案优先的独立回答契约。|
| `src/controlled_math_tools.py` | 精确分数与受限 SymPy 白名单工具。|
| `src/stage4_workflow.py` | 15 题、35 项顺序与确定性状态机。|
| `src/stage4_experiment.py` | 阶段四冻结、dry-run、执行、恢复和报告入口。|
| `src/stage4_evaluation.py` | 短答案、引用和工具一致性的分层自动评测。|
| `app_stage4.py` | Streamlit 学习助手 v2：历史浏览、三变体对照和单题确认调用。|
| `notebooks/stage4_controlled_tool_workflow.ipynb` | 只读取公开报告的阶段四已执行 Notebook。|
| `reports/STAGE4_SUMMARY.md` | 阶段四真实结果、格式诊断和限制总结。|
| `STAGE5_PLAN.md` | 阶段五协议封存、v3 评测器、50 项冻结实验与实施记录。|
| `data/math_tasks_v3.jsonl` | 60 条全新自编任务及模型输入/本地评测边界。|
| `data/stage5_freeze_manifest.json` | 任务、语料、证据单元、提示词、评测器、模型和 50 项顺序的冻结指纹。|
| `data/corpus/evidence_units/` | 对既有 40 条教材片段的 80 个双语证据单元侧车。|
| `schemas/math_answer_v3.schema.json` | 类型化 `answer_value` 与细粒度 citation 的回答契约。|
| `src/evaluation_v3.py` | Fraction、Decimal、方程、受限符号、布尔和概念组的预冻结评测。|
| `src/stage5_experiment.py` | 阶段五冻结校验、dry-run、50 项执行、恢复和脱敏报告入口。|
| `app_stage5.py` | Streamlit 学习助手 v3：正式结果、稳健性、证据审核与单题探索模式。|
| `notebooks/stage5_robust_evaluation.ipynb` | 只读取公开报告的阶段五已执行 Notebook。|
| `reports/STAGE5_SUMMARY.md` | 阶段五真实结果、失败、资源、诊断和限制总结。|
| `STAGE6_PLAN.md` | 阶段六统一数学值、概念语法、分层遥测和 50 项封存实验边界。|
| `data/math_tasks_v4.jsonl` | 阶段六 80 条新任务及模型输入与本地评测字段。|
| `data/stage6_freeze_manifest.json` | 阶段六任务、评测器、提示词、工具、模型和 50 项顺序的冻结指纹。|
| `src/evaluation_v4.py` | Fraction、Decimal、方程解、受限符号表达式与概念语法的 v4 评测器。|
| `data/concept_grammars_v4.json` | required、forbidden、否定和冲突组成的预注册概念语法。|
| `src/stage6_experiment.py` | 阶段六 dry-run、真实调用、恢复、分层遥测和脱敏报告入口。|
| `reports/STAGE6_SUMMARY.md` | 阶段六真实结果、自动 abstention、工具、检索和限制总结。|
| `STAGE7_PLAN.md` | 阶段七外部任务、混合检索、claim 引用链与事件溯源边界。|
| `data/stage7_external_snapshot.json` | 固定 revision 的外部任务来源、许可、选择规则和文件哈希。|
| `data/stage7_claim_sources.jsonl` | 60 张项目自编数学事实卡。|
| `data/stage7_evidence_units.jsonl` | 与事实卡对应的 120 个双语 evidence units。|
| `data/stage7_task_claim_contracts.json` | 不进入模型输入的 task—claim 预注册对齐契约。|
| `schemas/math_answer_v5.schema.json` | 选项答案、百分比置信度和 claim 级引用的回答契约。|
| `src/stage7_retrieval.py` | BM25、多语种稠密检索和固定参数 RRF。|
| `src/stage7_event_store.py` | 请求意图和状态转换的追加式哈希链事件日志。|
| `src/stage7_experiment.py` | 阶段七 60 项矩阵、dry-run、真实执行、恢复和公开结果入口。|
| `reports/STAGE7_SUMMARY.md` | 阶段七外部任务实验、检索对照、资源、失败和限制总结。|

## 运行当前内容

在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r projects\math_llm_learning\requirements.txt
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_task_subset.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\task_data.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_offline_structure_check.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_offline_evaluation.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\retrieval.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_experiment.py --dry-run --variant paired
.\.venv\Scripts\python.exe projects\math_llm_learning\src\execute_notebooks.py
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_llm_learning\tests -v
```

阶段三离线复现与公开报告生成：

```powershell
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_stage3_dataset.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\task_data_v2.py --write-splits
.\.venv\Scripts\python.exe projects\math_llm_learning\src\calibrate_evaluation_v2.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\reaudit_stage2_results.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage3_retrieval_evaluation.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage3_experiment.py --dry-run
.\.venv\Scripts\python.exe projects\math_llm_learning\src\audit_stage3_results.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\make_stage3_figures.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_stage3_notebook.py
```

已经存在真实日志时，`--dry-run` 和报告脚本都不会重新调用模型。完整阶段三结果见 [`reports/STAGE3_SUMMARY.md`](reports/STAGE3_SUMMARY.md)。阶段三保留的 15 条 holdout 已在阶段四规划和工具设计中被查看，所以现在称为“阶段四固定评测集”，不再作为严格盲测证据。

阶段四离线复现与公开产物生成：

```powershell
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage4_retrieval.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage4_experiment.py --dry-run
.\.venv\Scripts\python.exe projects\math_llm_learning\src\make_stage4_figures.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_stage4_notebook.py
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_llm_learning\tests -v
```

阶段四 dry-run 固定输出 15 条任务、35 个实验项、15/15/5 三种变体、5 条工具适用题、`gpt-5.6-terra` 和 `low`，但不会初始化真实调用。35 个初始项已经执行并写入报告，因此普通复现不运行 `--execute`；任何补充调用都需要重新确认。完整结果见 [`reports/STAGE4_SUMMARY.md`](reports/STAGE4_SUMMARY.md)。

阶段五离线复现与公开产物生成：

```powershell
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage5_experiment.py --dry-run
.\.venv\Scripts\python.exe projects\math_llm_learning\src\audit_stage5_citations.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage5_posthoc_diagnostics.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\replay_stage4_with_v3.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\make_stage5_figures.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_stage5_notebook.py
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_llm_learning\tests -v
```

阶段五 dry-run 校验 20 条协议封存任务和 50 项冻结矩阵，但不会初始化 Codex CLI 调用。50/50 个初始项已经产生唯一记录，其中 49 项成功、1 项超时且没有重试；普通复现不运行 `--execute`。冻结类型化答案通过为 baseline 16/19、retrieval 16/20、retrieval-tool 10/10，正式 source-level BM25 Recall@3 为 18/20。原汇总中的同名历史字段误用了引用命中行为，数值在本批中恰好相同；新字段明确从冻结 Top-3 上下文计算。完整边界见 [`reports/STAGE5_SUMMARY.md`](reports/STAGE5_SUMMARY.md)。

`--dry-run` 会校验任务、渲染提示词并显示脱敏配置摘要，但不会初始化 API 客户端。真实执行必须改用 `--execute`，并先在 `projects/math_llm_learning/.env` 中填写接口信息。调用层不会在 Responses 与 Chat Completions 之间自动切换，SDK 的默认网络重试也已关闭；如果服务失败，我会先保留失败记录，再明确决定是否重试。

`reports/prompt_preview.md` 可以帮助我逐行检查最终提示词，`reports/offline_structure_check.json` 只说明本地解析器的成功与失败分支符合预期，不能解释为模型准确率。真实响应、错误全文和恢复状态会逐条写入 `artifacts/runs/`，该目录不会进入 Git。

自动评测不会把一个总分包装成“数学正确性”。精确题只做 NFKC、大小写和空白规范化；解释题只检查 `final_answer`、`solution_outline` 与 `knowledge_points` 的关键词覆盖。所有解释题都会标记 `explanation_not_manually_reviewed`。因此结构通过不代表答案通过，关键词齐全也不代表解释完整或证明严谨。

## 真实配对实验检查点

所有离线代码完成后，我才在本地创建 `.env`。可以先复制变量名，再由我自己填写真实值：

```powershell
Copy-Item projects\math_llm_learning\.env.example projects\math_llm_learning\.env
```

`.env` 至少需要 `MATH_LLM_API_KEY` 和 `MATH_LLM_MODEL`。使用兼容服务时再填写 `MATH_LLM_BASE_URL`，并根据服务能力显式选择 `responses` 或 `chat_completions`。Schema 默认使用兼容性更高的 `prompt`；只有服务明确支持原生 JSON Schema 时才改为 `native`。

填好后按固定顺序执行：

```powershell
# 只确认模型、接口模式、Schema 模式、价格状态和 20 个计划项
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_experiment.py --dry-run --variant paired --experiment-id stage2-paired-v1

# 首个任务的 baseline/retrieval 正好是计划中的前两项，不是额外请求
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_experiment.py --execute --variant paired --experiment-id stage2-paired-v1 --limit 2

# 两项正常写入后，跳过成功项并完成其余 18 项
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_experiment.py --execute --variant paired --experiment-id stage2-paired-v1 --resume

# 只有 20 项都有记录时，才能生成正式公开报告、图表和最终 notebook 输出
.\.venv\Scripts\python.exe projects\math_llm_learning\src\experiment_reporting.py --experiment-id stage2-paired-v1
.\.venv\Scripts\python.exe projects\math_llm_learning\src\generate_visuals.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\execute_notebooks.py
```

API 错误会立即写入本地日志并暂停当前进程。`--resume` 不会自动重试失败项；只有我明确检查错误并决定增加请求时，才同时使用 `--resume --retry-failed`。结构解析失败和答案规则失败是实验结果，不重跑。

### 仅允许 Codex 官方客户端时的显式后端

我实际检查凭据后发现，兼容服务会拒绝普通 OpenAI SDK 请求，并返回“只允许 Codex 官方客户端”。我保留了这条本地失败记录，没有伪造 User-Agent、请求头或客户端身份。为继续验证同一学习流程，我增加了一个必须显式选择的 `codex_cli` 后端；它不会由 `openai_sdk` 自动降级而来。

这个后端具有以下边界：

- 复用本机已经登录的 Codex，密钥不进入命令行，项目 `.env` 变量也不会传给 Codex 子进程；
- 每项在独立临时目录和只读沙箱中执行，提示词禁止读取文件、运行命令或使用工具；日志会拒绝出现工具项目的结果；
- 使用 `--ephemeral`，不为每道题保留独立 Codex 会话；
- 把普通请求重试和流式重试都设为 0，避免静默增加调用；
- 用 Codex 的 `--output-schema` 约束最终 JSON，并在日志中标记 `schema_mode=codex_output_schema`；
- Codex 自身仍有隐藏的系统上下文，因此它不是直接 API 调用，token、延迟和回答行为不能与 SDK 路径等同。

我用当前 VS Code 扩展自带的官方 Codex 0.145、`gpt-5.6-terra` 和 `low` 推理强度完成了前两项冒烟调用。两项接口与结构都成功，retrieval 的引用 ID 也合法；两项最终答案都是 `x=3。`，由于精确评测不会删除句号，因此都被如实记录为高置信度自动失败。baseline 使用 19,015 tokens、耗时 41,341 ms；retrieval 使用 19,697 tokens、耗时 21,351 ms。这个结果同时暴露了精确规则的边界和 Codex 隐藏上下文带来的较大 token 开销。

正式实验已经完成 20/20。若要从头复现同一设置，我会固定相同模型、客户端版本和推理强度；若已有局部日志，则使用 `--resume` 跳过成功项：

```powershell
# 当前 PowerShell 会话内覆盖模型，不改写保存密钥的 .env
$env:MATH_LLM_MODEL = 'gpt-5.6-terra'
$codexBin = 'C:\path\to\current\codex.exe'

# 预览 20 项，不调用模型
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_experiment.py --dry-run --backend codex_cli --variant paired --experiment-id stage2-codex-terra-paired-v1

# 明确执行；已有成功项会被跳过
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_experiment.py --execute --backend codex_cli --codex-executable $codexBin --codex-reasoning-effort low --variant paired --experiment-id stage2-codex-terra-paired-v1 --resume
```

正式结果中，20/20 调用成功、20/20 结构通过。baseline 与 retrieval 的自动答案通过率都为 2/10，精确答案通过率均为 0/5，关键词覆盖率均为 7/10；retrieval 的引用存在率和引用 ID 合法率均为 10/10。两组自动答案指标没有差异，因此我不会声称检索提高了数学回答质量。完整结果见 [`reports/paired_experiment_report.md`](reports/paired_experiment_report.md)，阶段总结见 [`reports/STAGE2_SUMMARY.md`](reports/STAGE2_SUMMARY.md)。

## Streamlit

离线模式不需要 `.env`：

```powershell
.\.venv\Scripts\python.exe -m streamlit run projects\math_llm_learning\app.py
```

界面不会显示参考答案、required keywords、API key 或完整 base URL。实时模式只能选择现有 10 条任务，每次最多调用一条，必须先勾选费用确认，并显式选择 Codex CLI 或 OpenAI 兼容 SDK。

阶段四学习助手 v2 同样支持无凭据离线浏览，并新增短答案/解释分离、三变体对照、BM25 Top-3、引用检查和工具证据：

```powershell
.\.venv\Scripts\python.exe -m streamlit run projects\math_llm_learning\app_stage4.py
```

实时模式只允许阶段四已有任务和有效变体，每次最多发起一次 Codex CLI 调用；按钮必须先勾选确认。调用前不会显示参考答案、概念 rubric 或工具结果，完整实时日志仍只保存在 Git 忽略目录。

阶段五学习助手 v3 读取 50 项公开结果，并增加答案类型筛选、五组表面改写、evidence-unit 支持审核、冻结/事后指标区分和阶段四 v3 回放：

```powershell
.\.venv\Scripts\python.exe -m streamlit run projects\math_llm_learning\app_stage5.py
```

离线模式不需要 `.env`。探索性模式一次最多调用一个任务和一个变体，必须先勾选确认，并明确标记为“不属于冻结的 50 项实验”；正式验收不会点击实时按钮。

阶段六学习助手 v4 读取统一数学值、概念语法、50 项封存实验、十组表面变体、BM25 上下文、工具证据和分层遥测：

```powershell
.\.venv\Scripts\python.exe -m streamlit run projects\math_llm_learning\app_stage6.py
```

离线浏览不需要 `.env`，也不会读取本地原始日志。探索性模式每次最多调用一个任务和一个变体，必须先勾选确认，并使用独立 experiment ID；它不会补写或覆盖冻结的 50 项实验。阶段六 50/50 调用和结构成功，自动决策覆盖为 38/50，已自动决定项通过为 38/38，正式 BM25 Recall@3 为 17/20，工具执行与回答一致均为 10/10。概念语法对 20 个概念回答中的 8 个自动通过，对 12 个保守 abstain；这不代表 explanation 经过人工数学审阅。

## 数据与公开边界

任务来自我编写的学习样例，不代表真实题库或通用数学基准。阶段四固定集在设计时已经可见；阶段五和阶段六正式任务虽在冻结后才调用，仍是自编协议封存小样本。参考答案只用于回答生成后的评测。教材片段的署名、许可和改动说明见 `THIRD_PARTY_NOTICES.md`，其中 OpenStax 内容包含非商业限制。真实 API 密钥、完整原始运行日志、浏览器验收截图和缓存只保存在 Git 忽略目录。公开内容只保留源码、自编任务、许可边界清楚的固定语料与 evidence units、脱敏结果、图表、notebook 和学习记录。所有 explanation 均未进行人工数学严谨性复核；引用 ID 和 evidence-unit 机械检查也不等于内容支持。

## 阶段七：外部任务、混合检索与事件链

我在阶段七停止使用新自编题作为正式评测集，转而固定 MMLU-Pro math 的完整 data revision，再按答案无关规则选择 60 道题。development、calibration 和 evaluation 各 20 条；每个集合五主题各 4 条、确定性题和概念题各 10 条。正式 20 条外部题对 baseline、BM25 和 hybrid 各运行一次，共 60 个初始调用。

核心答案由外部标准选项直接判断。`math_answer_v5` 同时保留 `answer_value`、简短解释、0—100 置信度和 source→evidence unit→claim 引用，但 explanation 不参与核心选项正确性。阶段七不使用数学工具，也不修改 v1—v4 历史契约。

检索固定为 BM25 Top-5、多语种 MiniLM 稠密 Top-5，以及等权 RRF Top-5。事实卡与任务一一关联，目的是建立可审计的受控引用链；因此 Recall 较高不能外推为开放域检索能力。历史 OpenStax 片段不会进入阶段七请求，加载器只接受 `project_authored_math_fact`。

冻结的 60/60 调用全部成功并通过 v5 结构检查。标准选项通过为 baseline 16/20、BM25 20/20、hybrid 19/20；BM25 与 hybrid Recall@5 都是 1.000，dense 为 0.983。baseline→BM25 的差异为 +0.20，McNemar exact `p=0.125`；baseline→hybrid 为 +0.15，`p=0.25`。这些统计只作小样本描述。40 个带检索回答在自动 source/unit/claim 链路检查中均为 40/40，但这仍不是独立人工数学审阅。

60 个计划项各有一次 request intent 和一次 process start，最终均为 `logged`；共保存 600 条事件，SHA-256 前驱链完整。该机制证明本地追加日志没有静默改写，但 Codex CLI 没有项目可控幂等键，所以我只声明 at-most-one automatic attempt，不声称跨崩溃 exactly-once。

离线复现与界面：

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\.venv\Scripts\python.exe projects\math_llm_learning\src\stage7_experiment.py --dry-run
.\.venv\Scripts\python.exe projects\math_llm_learning\src\make_stage7_figures.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_stage7_notebook.py
.\.venv\Scripts\python.exe -m streamlit run projects\math_llm_learning\app_stage7.py
```

普通复现不执行 `--execute`。60 个初始项已经完成，任何额外探索性调用都不是冻结实验的一部分。完整结果见 [`reports/STAGE7_SUMMARY.md`](reports/STAGE7_SUMMARY.md)，检索延迟与 expected-claim coverage 的结果后资源测量见 [`reports/stage7_retrieval_resource_report.json`](reports/stage7_retrieval_resource_report.json)，冻结协议见 [`STAGE7_PLAN.md`](STAGE7_PLAN.md)。
