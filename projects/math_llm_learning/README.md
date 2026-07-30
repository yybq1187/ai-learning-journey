# 数学大模型学习原型：阶段二

这是我在阶段一数据与模型基础之上继续推进的学习项目。我会从 10 条固定自编数学任务开始，逐步练习提示词版本、结构化输出、真实 API 调用、实验记录、回答评测、本地资料检索和轻量界面。

我不按固定周次组织阶段二，而按可以运行和检查的成果模块推进。完整路线见 [`STAGE2_PLAN.md`](STAGE2_PLAN.md)。

## 当前已经完成

- 固定任务子集及确定性生成脚本；
- 模型输入与参考答案的隔离边界；
- 数据校验、分布报告和自动测试。

## 当前目录

| 路径 | 作用 |
| --- | --- |
| `STAGE2_PLAN.md` | 阶段二六个成果模块、验收条件和公开边界。|
| `data/README.md` | 任务字段以及模型输入/评测信息的边界。|
| `data/tasks/math_llm_tasks.jsonl` | 10 条固定的自编数学学习任务。|
| `src/build_task_subset.py` | 从阶段一源数据确定性生成任务子集。|
| `src/task_data.py` | 校验任务并构造不含参考答案的提示词输入。|
| `tests/` | 当前数据契约的回归测试。|
| `reports/` | 可以公开复查的汇总结果。|

## 运行当前内容

在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe projects\math_llm_learning\src\build_task_subset.py
.\.venv\Scripts\python.exe projects\math_llm_learning\src\task_data.py
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_llm_learning\tests -v
```

当前模块只使用 Python 标准库，不需要 API 密钥，也不会发起网络请求。

## 数据与公开边界

任务来自我在阶段一编写的学习样例，不代表真实题库或通用数学基准。参考答案只用于回答生成后的评测。后续真实 API 密钥、完整原始运行日志和缓存只保存在 Git 忽略目录；阶段二全部完成后，我再统一选择适合公开的内容上传 GitHub。

