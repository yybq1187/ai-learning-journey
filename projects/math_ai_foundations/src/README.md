# 阶段一源码阅读说明

这个目录包含阶段一从 JSONL 数据到 PyTorch 分类结果的完整代码。七个脚本按照“生成、校验、划分、分析、入库、核验、训练”的顺序连接，彼此通过文件而不是隐藏的进程状态通信。

## 1. 数据怎样流动

```text
build_learning_dataset.py
    -> data/sample/math_tasks_sample.jsonl
    -> data_io.py 校验
    -> split_tasks.py 生成 train/validation/test
    -> analyze_tasks.py 生成统计和图表
    -> build_task_database.py 生成本地 SQLite
    -> answer_verifier.py 核验示例回答
    -> train_topic_classifier.py 训练并生成指标
```

SQLite 数据库、模型权重和临时缓存可以由代码重新生成，因此不进入 Git。JSONL、固定划分、配置、脱敏指标和图表可以公开复现。

## 2. 每个文件负责什么

### `build_learning_dataset.py`

生成 100 条自编中文数学任务。五个主题各 20 条，每个主题包含五个 family，每个 family 有四个表面变体。脚本把重复的数据模板集中管理，避免手工编辑 JSONL 时漏字段或重复 ID。

阅读重点：

- `template_family` 用于后续 family-aware 划分；
- `answer_kind` 决定精确比较还是关键词覆盖；
- 所有题目都是学习样例，不是外部数学基准。

### `data_io.py`

这是阶段一的数据契约入口。它逐行解析 JSONL，并累计缺字段、空值、非法枚举、关键词规则和重复 ID 等问题。

关键设计：坏行不会立刻终止整次检查，便于一次看到全部数据问题；只有通过校验的记录才占用 ID，避免坏行掩盖后续有效记录。

### `split_tasks.py`

按主题和 family 进行固定划分。训练集、验证集、测试集为 60/20/20，每个主题为 12/4/4。同一个 family 不跨集合，减少模板近似题同时进入训练和测试造成的泄漏。

这里的“固定随机种子”保证可复现，但不会让小样本自动变得有代表性。

### `analyze_tasks.py`

使用 Pandas 汇总主题、难度、题型和验证方式，并输出 JSON/Markdown 报告与图表。它解决的是“数据分布是否符合设计”，不评判题目质量或数学难度是否客观。

### `build_task_database.py`

把任务与关键词拆成 SQLite 的两张表，练习一对多关系和参数化查询。数据库文件留在本地，查询结果以公开报告保存。

参数化查询的重点是让筛选值作为参数传入，避免把外部文本直接拼接为 SQL。

### `answer_verifier.py`

包含两条有限验证路径：

1. 精确答案经过 Unicode、空白和大小写规范化后比较；
2. 解释题只统计预定义关键词是否覆盖。

关键词齐全不能证明解释完整，字符串相等也不能覆盖所有数学等价形式。这一限制正是后续阶段不断改进评测器的起点。

### `train_topic_classifier.py`

使用训练集题目构建词表，将文本转换为字符/词块 Bag-of-Words 计数向量，再训练单层线性分类器。

关键边界：

- 词表只从训练集构建，验证和测试中的新 token 映射到 `<UNK>`；
- 验证集选择最佳轮次，测试集只在最终报告中使用；
- 模型表达的是表面词项与主题标签的关系，不是数学推理能力；
- 训练准确率接近 1.00 而测试准确率 0.60，说明小数据上存在明显过拟合。

## 3. 我可以怎样跟着代码复习

1. 先运行 `data_io.py`，故意复制一个 ID，观察错误如何包含行号。
2. 查看划分文件，手工确认同一个 `template_family` 没有跨集合。
3. 打开 SQLite 查询报告，把一个参数化查询改成新的主题筛选。
4. 用验证器比较 `2x` 和 `2x。`，理解规范化规则的有限性。
5. 在训练脚本中打印词表大小和一个题目的非零特征。
6. 对照混淆矩阵解释为什么字符计数会混淆特征值题和代数题。

## 4. 测试与边界

`tests/` 主要验证：100 条数据、字段规则、family-aware 划分、SQLite 计数、验证器边界、训练冒烟和产物结构。测试不会证明模型可以泛化到外部数学题。

复查命令：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_ai_foundations\tests -v
```
