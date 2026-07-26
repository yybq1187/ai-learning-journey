# 数学任务数据集：前两周学习原型

这是我在 AI 学习阶段 1 中完成的第一个小型实践。我的目标不是立刻训练复杂模型，而是先学习如何把一个模糊的数学任务整理成结构化数据，并为后续的数据分析、模型评测和学习辅助功能建立可验证的输入格式。

## 我在这一周想弄清什么

- JSONL 是否适合逐条记录数学任务？
- 一条任务至少需要哪些字段，才能在以后支持统计、筛选和评测？
- 我怎样在读入数据时尽早发现字段缺失、重复 ID 或格式错误？
- 我怎样把数据概况变成可复现的命令行输出？

## 当前内容

| 路径 | 说明 |
| --- | --- |
| `data/sample/math_tasks_sample.jsonl` | 我手工编写的 20 条数学任务样例。 |
| `data/README.md` | 字段、取值和使用边界说明。 |
| `src/data_io.py` | JSONL 读取、校验与统计脚本。 |
| `tests/test_data_io.py` | 对读取、统计和错误处理的基础测试。 |
| `reports/week01_data_summary.md` | 本周数据概况和我的观察。 |
| `LEARNING_LOG.md` | 本周学习过程、困难和下一步。 |

## 运行方式

本项目第一周只依赖 Python 标准库。进入工作区根目录后运行：

```powershell
python projects\math_ai_foundations\src\data_io.py
```

输出 JSON 格式摘要：

```powershell
python projects\math_ai_foundations\src\data_io.py --format json
```

运行测试：

```powershell
python -m unittest discover -s projects\math_ai_foundations\tests -v
```

## 当前限制

- 这 20 条任务只用于学习数据结构、校验和统计流程，不能代表真实数学题分布。
- 所有题目均为我为本学习原型手工编写的简短样例；这里不收录受版权保护的教材、试卷或题库内容。
- 目前没有保存标准答案或调用任何模型。后续我会先确定标注规则和使用边界，再逐步增加答案、验证方式和评测功能。

## 我下一步准备验证什么

我会用 Pandas 读取同一份数据，检查主题、难度和题型分布，并尝试把数据质量检查和可视化结果记录下来。

## 第二周：Pandas 分析与可视化

我在第二周把第一周通过校验的 JSONL 样例读入 Pandas，并把数据质量检查、分类统计和图表输出整理为可重复运行的内容。

| 路径 | 说明 |
| --- | --- |
| `src/analyze_tasks.py` | 用 Pandas 检查缺失值和重复 ID，统计分类分布，并生成结果文件。|
| `notebooks/02_task_dataset_analysis.ipynb` | 我逐格练习读取、检查和可视化的 notebook。|
| `tests/test_analysis.py` | 对统计结果及 JSON、图表产物的测试。|
| `reports/week02_data_analysis.md` | 第二周的结果、边界和反思。|
| `reports/week02_data_analysis.json` | 可由脚本重新生成的机器可读统计结果。|
| `reports/figures/` | 主题与难度分布图。|

在工作区根目录运行第二周分析：

```powershell
python projects\math_ai_foundations\src\analyze_tasks.py
```

打开第二周的 notebook：

```powershell
python -m jupyter notebook projects\math_ai_foundations\notebooks\02_task_dataset_analysis.ipynb
```

这些图表只描述我手工编写的 20 条学习样例。主题数量与难度比例带有练习时的刻意设置，不能作为真实数学题目、课程或基准数据集分布的结论。
