# 数学任务学习原型：阶段一

这是我围绕中文数学任务完成的阶段一学习项目。我从结构化 JSONL 数据开始，依次练习了数据校验、Pandas 分析、SQLite 查询、规则验证、固定数据划分和 PyTorch 文本分类训练。这里保留的是我理解流程、观察失败和继续迭代的证据，而不是一个通用数学基准。

## 我建议怎样阅读这份项目

我会按下面的顺序回顾代码和结果，每一步都以前一步的输出为输入：

1. 先看 `data/README.md` 和 `data_io.py`，理解一条任务为什么需要参考答案、验证方式和模板家族；
2. 再运行 `analyze_tasks.py` 与 `build_task_database.py`，分别观察表格统计和 SQL 查询怎样描述同一份数据；
3. 然后阅读 `answer_verifier.py` 与 `split_tasks.py`，区分答案检查、数据泄漏防护和模型训练各自负责什么；
4. 最后看 `train_topic_classifier.py`、`reports/topic_classifier/` 和阶段一 notebook，连接训练曲线、混淆矩阵与错误样例。

代码中的注释重点解释了这些步骤背后的取舍，例如为什么词表只从训练集建立、为什么同一模板家族不能跨数据集、以及为什么关键词检查不能代替数学证明审阅。

## 我现在在研究什么

我用 100 条自编中文数学学习样例，尝试根据题目文本预测五个主题：`algebra`、`calculus`、`linear_algebra`、`probability` 和 `statistics`。任务规模很小，重点是让我看清数据、训练、验证和误差分析怎样连接起来。

## 内容与边界

| 内容 | 作用 |
| --- | --- |
| `data/sample/math_tasks_sample.jsonl` | 100 条带参考答案和验证规则的自编学习样例。|
| `data/derived/topic_classification_splits.jsonl` | 用固定种子生成的 family-aware 训练/验证/测试划分。|
| `src/data_io.py` | JSONL 模式校验与统计。|
| `src/build_task_database.py` | 将 JSONL 重建为本地 SQLite 数据库并导出 SQL 查询结果。|
| `src/answer_verifier.py` | 精确答案与关键词 rubric 的透明小型验证器。|
| `src/train_topic_classifier.py` | 字符级 Bag-of-Words + 单层线性 PyTorch 分类器。|
| `notebooks/03_stage_one_experiment.ipynb` | 数据、划分、结果和误差样例的可执行阅读记录。|
| `reports/` | 数据分析、SQL 观察、训练曲线、混淆矩阵和阶段总结。|
| `tests/` | 数据、划分、数据库、验证器和训练冒烟测试。|

我公开数据、代码、测试、notebook、图表和报告，便于未来复现；不公开虚拟环境、缓存、模型权重、令牌或本地 SQLite 数据库。这些都应由脚本在本地生成。

## 从头运行

在仓库根目录 `E:\work\project` 中执行。以下命令使用项目虚拟环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu

.\.venv\Scripts\python.exe projects\math_ai_foundations\src\build_learning_dataset.py
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\data_io.py --format json
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\analyze_tasks.py
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\split_tasks.py
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\build_task_database.py
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\train_topic_classifier.py
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_ai_foundations\tests -v
```

查看一个确定性答案检查的例子：

```powershell
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\answer_verifier.py math-001 "(x-2)(x+2)"
```

## 我目前观察到什么

固定的 60/20/20 family-aware 划分上，这个字符 Bag-of-Words 线性模型的最佳验证准确率为 **0.70**，测试准确率为 **0.65**。训练集很快达到 1.00，而独立测试集只达到 0.65，说明这个小模型已经明显依赖有限模板和表面词汇。线性代数中的特征值题被预测为 algebra，部分硬币概率题被预测为 statistics，是我下一轮最具体的误差入口。

## 已知限制

- 100 条样例由有限模板构成，不能代表真实课程、题库或中文数学推理能力；
- `keyword_rubric` 只能检查关键词是否出现，不能判断证明是否严格或解释是否完整；
- 训练只使用题目文本，不使用数学符号解析、检索、预训练语言模型或外部知识；
- 当前分数是一次固定划分上的实验记录，而不是模型排名。

下一阶段我准备从一个最小的大模型应用开始：先练习提示词、结构化输出和可追溯的资料引用，再考虑 RAG 或更复杂的工作流。
