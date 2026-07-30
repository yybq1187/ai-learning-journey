# 数学大模型学习原型：阶段二

这是我在阶段一数据与模型基础之上继续推进的学习项目。我会从 10 条固定自编数学任务开始，逐步练习提示词版本、结构化输出、真实 API 调用、实验记录、回答评测、本地资料检索和轻量界面。

我不按固定周次组织阶段二，而按可以运行和检查的成果模块推进。完整路线见 [`STAGE2_PLAN.md`](STAGE2_PLAN.md)。

## 当前已经完成

- 固定任务子集及确定性生成脚本；
- 模型输入与参考答案的隔离边界；
- 数据校验、分布报告和自动测试；
- `math_answer_v1` 提示词、JSON Schema、结构化解析和离线回归样例；
- 不含参考答案的提示词预览，以及明确标注“未调用模型”的离线检查报告。
- 兼容 Responses 与 Chat Completions 的统一调用层；
- 不泄露密钥的配置检查、逐条本地 JSONL 日志、dry-run 与恢复机制。
- 精确答案与关键词 rubric 的自动评测、固定错误分类和人工离线回归报告。

## 当前目录

| 路径 | 作用 |
| --- | --- |
| `STAGE2_PLAN.md` | 阶段二六个成果模块、验收条件和公开边界。|
| `data/README.md` | 任务字段以及模型输入/评测信息的边界。|
| `data/tasks/math_llm_tasks.jsonl` | 10 条固定的自编数学学习任务。|
| `data/fixtures/structured_output_cases.jsonl` | 人工编写的结构成功/失败回归样例，不是真实模型输出。|
| `data/fixtures/evaluation_cases.jsonl` | 人工编写的答案、置信度和引用错误回归样例。|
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
| `src/run_logging.py` | 逐条追加本地实验日志并提供恢复索引。|
| `src/run_experiment.py` | 明确区分 dry-run 与真实执行的实验入口。|
| `src/evaluation.py` | 分别检查结构、精确答案、关键词、置信度和引用 ID。|
| `src/run_offline_evaluation.py` | 生成明确标注为人工样例的离线评测报告。|
| `tests/` | 当前数据契约的回归测试。|
| `reports/` | 可以公开复查的汇总结果。|

## 运行当前内容

在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r projects\math_llm_learning\requirements.txt
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_task_subset.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\task_data.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_offline_structure_check.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_offline_evaluation.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\run_experiment.py --dry-run --variant baseline
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_llm_learning\tests -v
```

`--dry-run` 会校验任务、渲染提示词并显示脱敏配置摘要，但不会初始化 API 客户端。真实执行必须改用 `--execute`，并先在 `projects/math_llm_learning/.env` 中填写接口信息。调用层不会在 Responses 与 Chat Completions 之间自动切换，SDK 的默认网络重试也已关闭；如果服务失败，我会先保留失败记录，再明确决定是否重试。

`reports/prompt_preview.md` 可以帮助我逐行检查最终提示词，`reports/offline_structure_check.json` 只说明本地解析器的成功与失败分支符合预期，不能解释为模型准确率。真实响应、错误全文和恢复状态会逐条写入 `artifacts/runs/`，该目录不会进入 Git。

自动评测不会把一个总分包装成“数学正确性”。精确题只做 NFKC、大小写和空白规范化；解释题只检查 `final_answer`、`solution_outline` 与 `knowledge_points` 的关键词覆盖。所有解释题都会标记 `explanation_not_manually_reviewed`。因此结构通过不代表答案通过，关键词齐全也不代表解释完整或证明严谨。

## 数据与公开边界

任务来自我在阶段一编写的学习样例，不代表真实题库或通用数学基准。参考答案只用于回答生成后的评测。后续真实 API 密钥、完整原始运行日志和缓存只保存在 Git 忽略目录；阶段二全部完成后，我再统一选择适合公开的内容上传 GitHub。
