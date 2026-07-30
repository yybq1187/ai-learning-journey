# 数学任务学习原型：阶段一

这是我围绕中文数学任务完成的阶段一学习项目。我从结构化 JSONL 数据开始，依次练习了数据校验、Pandas 分析、SQLite 查询、规则验证、固定数据划分和 PyTorch 文本分类训练。这里保留的是我理解流程、观察失败和继续迭代的证据，而不是一个通用数学基准。

## 我建议怎样阅读这份项目

如果我要系统回学，我会先打开 [`STUDY_GUIDE.md`](STUDY_GUIDE.md)。它把阶段一拆成七个学习单元，并为每一步列出目标、代码入口、运行命令、自检问题和可动手的小练习。

项目主线可以概括为下面的顺序，每一步都以前一步的输出为输入：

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
| `STUDY_GUIDE.md` | 按七个单元回学本项目的中文路线、检查点与练习。|
| `requirements.txt` | 阶段一的数据处理与绘图依赖；CPU 版 PyTorch 单独安装。|
| `data/sample/math_tasks_sample.jsonl` | 100 条带参考答案和验证规则的自编学习样例。|
| `data/derived/topic_classification_splits.jsonl` | 用固定种子生成的 family-aware 训练/验证/测试划分。|
| `src/build_learning_dataset.py` | 从透明模板生成源数据，并用分数文本保存精确有理数答案。|
| `src/data_io.py` | JSONL 模式校验与统计。|
| `src/build_task_database.py` | 将 JSONL 重建为本地 SQLite 数据库并导出 SQL 查询结果。|
| `src/answer_verifier.py` | 精确答案与关键词 rubric 的透明小型验证器。|
| `src/train_topic_classifier.py` | 字符级 Bag-of-Words + 单层线性 PyTorch 分类器。|
| `notebooks/03_stage_one_experiment.ipynb` | 数据、划分、结果和误差样例的可执行阅读记录。|
| `reports/` | 数据分析、SQL 观察、训练曲线、混淆矩阵和阶段总结。|
| `tests/` | 数据、划分、数据库、验证器和训练冒烟测试。|

我公开数据、代码、测试、notebook、图表和报告，便于未来复现；不公开虚拟环境、缓存、模型权重、令牌或本地 SQLite 数据库。这些都应由脚本在本地生成。

## 从头运行

在克隆后的仓库根目录中执行。以下命令统一使用项目虚拟环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r projects\math_ai_foundations\requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu

.\.venv\Scripts\python.exe projects\math_ai_foundations\src\build_learning_dataset.py
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\data_io.py --format json
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\analyze_tasks.py
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\split_tasks.py
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\build_task_database.py
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\train_topic_classifier.py
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_ai_foundations\tests -v
```

基础依赖和 PyTorch 分两步安装是有意的：项目内的 `requirements.txt` 只负责 Pandas、Matplotlib 等通用依赖，第二条命令明确选择 CPU 版 PyTorch，避免第一步先从默认源安装另一个构建版本。阶段一使用自己的依赖清单，也避免为了运行这个子项目而安装仓库中其他文档工具需要的包。

查看一个确定性答案检查的例子：

```powershell
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\answer_verifier.py math-001 "(x-2)(x+2)"
```

## 我目前观察到什么

固定的 60/20/20 family-aware 划分上，这个字符 Bag-of-Words 线性模型在第 1 个 epoch 得到最佳验证准确率 **0.95**，到第 80 个 epoch 时验证准确率降为 **0.50**，使用最佳验证轮次参数得到的测试准确率为 **0.60**。训练准确率很快达到 1.00，但验证结果随训练明显下降，而且最佳验证结果也没有转化为同等测试表现。这说明 20 条验证样例过小、不同家族难度不同，单次高验证分数很不稳定，不能单独用来说明泛化能力。

当前八个测试错误来自两个完整家族：四个线性代数特征值题被预测为 algebra；四个硬币概率题中，三个被预测为 linear_algebra，一个被预测为 statistics。这两个家族都没有同家族训练样例，正好暴露了字符计数模型面对新题型表述时的局限。

## 已知限制

- 100 条样例由有限模板构成，不能代表真实课程、题库或中文数学推理能力；
- `keyword_rubric` 只能检查关键词是否出现，不能判断证明是否严格或解释是否完整；
- 训练只使用题目文本，不使用数学符号解析、检索、预训练语言模型或外部知识；
- 当前分数是一次固定划分上的实验记录，而不是模型排名。

下一阶段我准备从一个最小的大模型应用开始：先练习提示词、结构化输出和可追溯的资料引用，再考虑 RAG 或更复杂的工作流。
