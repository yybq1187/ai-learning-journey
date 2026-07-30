# 阶段一回学指南

这份指南用于我以后重新打开项目时，能够按依赖关系理解每一层，而不是直接从训练脚本中间开始读。完整走一遍大约需要 6～10 小时；如果时间有限，也可以一次只完成一个学习单元。

## 开始前：先确认运行入口

我在仓库根目录使用项目虚拟环境。先运行：

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m unittest discover -s projects\math_ai_foundations\tests -v
```

第一条确认 Python 入口，第二条给出当前项目的“已知正确状态”。如果后续练习改坏了某处，我可以再次运行测试来缩小问题范围。

## 单元一：理解一条 JSONL 数据

目标：弄清题目文本、标签、参考答案和验证规则为什么要分开保存。

阅读顺序：

1. `data/README.md`：先看字段表；
2. `data/sample/math_tasks_sample.jsonl`：只读前五行，不需要一次看完；
3. `src/build_learning_dataset.py`：重点看 `_exact()`、`_rubric()` 和 `build_records()`。

运行：

```powershell
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\build_learning_dataset.py
```

我需要能回答：为什么精确答案的 `required_keywords` 必须为空？为什么有理数答案保存为 `10/3` 而不是浮点近似？`template_family` 和 `topic` 分别描述什么？

动手练习：在一个现有家族中改写一道题的表述，重新生成数据并运行测试。改写后仍应保持 100 条题目文本互不重复。

## 单元二：学习“先校验，再分析”

目标：理解程序为什么不应默认输入数据永远正确。

阅读 `src/data_io.py`，重点跟踪 `load_and_validate_jsonl()` 如何逐行解析，以及 `_validate_record()` 为什么先检查缺失字段再读取字段值。

运行：

```powershell
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\data_io.py --format json
```

然后阅读 `tests/test_data_io.py`。测试中的重复 ID、缺失答案、非法答案类型不是多余样例，而是在写清楚数据必须满足的约定。

我需要能回答：为什么校验器要尽量一次收集多条错误？坏记录为什么不能占用一个已经见过的 ID？模式校验与数学答案正确性有什么区别？

动手练习：复制一条记录到临时 JSONL 文件，删掉 `reference_answer`，用 `--data` 指向该文件并观察行号错误信息。

## 单元三：用 Pandas 和 SQL 从两个角度观察数据

目标：区分内存中的表格分析与数据库查询，并确认二者描述的是同一份源数据。

先读 `src/analyze_tasks.py`，再读 `src/build_task_database.py`。运行：

```powershell
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\analyze_tasks.py
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\build_task_database.py
```

对照查看 `reports/week02_data_analysis.json` 和 `reports/week03_sql_results.json`。SQLite 文件只是可重建的本地视图，因此放在 `artifacts/` 并由 Git 忽略；JSON 报告则保留可公开检查的查询结果。

我需要能回答：`duplicate_id_count` 和 `duplicate_question_count` 为什么是两个不同检查？SQL 中为什么把关键词拆到单独的表？参数化查询解决了什么问题？

动手练习：在 `query_observations()` 中增加一个只统计 `hard` 题目的参数化查询，并为预期数量补一条测试。

## 单元四：理解验证器的能力边界

目标：知道“程序返回通过”具体意味着什么，不把有限规则误当成数学审阅。

阅读 `src/answer_verifier.py`，分别跟踪 `exact` 和 `keyword_rubric` 两条分支。运行一个精确答案示例：

```powershell
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\answer_verifier.py math-001 "(x-2)(x+2)"
```

再从 JSONL 中找一条解释题，尝试只提供一个关键词和提供全部关键词，比较 `matched_keywords`、`missing_keywords` 与 `passed`。

我需要能回答：NFKC 规范化处理了哪些表面差异？为什么 `1/2` 和 `0.5` 当前不一定被视为相同？关键词全部出现为什么仍不能证明解释正确？

动手练习：为答案两端出现全角字符或多余空格的情况补充一个单元测试。

## 单元五：先划分数据，再建立词表

目标：理解可复现划分与数据泄漏防护。

先读 `src/split_tasks.py`，再读 `train_topic_classifier.py` 中的 `tokenize()`、`build_vocabulary()` 和 `vectorize()`。运行：

```powershell
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\split_tasks.py
```

划分单位是模板家族，不是单条题目。每主题的五个家族被分为训练 3 个、验证 1 个、测试 1 个，因此得到每主题 12/4/4、总计 60/20/20。词表只从训练题目建立；验证或测试中的新 token 统一映射到 `<UNK>`。

我需要能回答：固定随机种子保证了什么、又没有保证什么？如果同一家族的改写题跨集合出现，测试分数为什么可能虚高？为什么最低词频配置必须在建立词表时生效？

动手练习：把配置中的 `minimum_character_frequency` 临时改为 2，运行训练并比较词表大小；完成后改回 1。

## 单元六：逐段理解 PyTorch 训练循环

目标：把特征、参数、损失、梯度、优化器和验证集选择串成一条完整链路。

阅读 `src/train_topic_classifier.py` 的 `train()`，建议按下面顺序定位：

1. `nn.Linear`：输入维度是词表大小，输出维度是五个主题；
2. `CrossEntropyLoss`：比较五类 logits 与真实标签；
3. `zero_grad → forward → backward → step`：一次参数更新；
4. `evaluate()`：关闭梯度后计算训练集和验证集指标；
5. `best_state`：保留最佳验证结果对应的参数副本；
6. 最后一次测试：测试集不参与选轮次。

运行：

```powershell
.\.venv\Scripts\python.exe projects\math_ai_foundations\src\train_topic_classifier.py
```

我需要能回答：为什么不能用测试集选择最佳 epoch？为什么保存 `state_dict` 时要复制张量？模型权重为什么留在本地，而配置和结果可以公开？

动手练习：用 `--epochs 2` 做一次快速运行，把它与 80 个 epoch 的曲线比较，但不要用冒烟结果覆盖对完整实验的结论。

## 单元七：从指标回到错误样例

目标：不只报告一个准确率，而是定位模型具体在哪里失效。

依次查看：

- `reports/topic_classifier/results.json`：配置、每轮指标、混淆矩阵和逐题预测；
- `reports/topic_classifier/learning_curve.png`：训练与验证损失的变化；
- `reports/topic_classifier/test_confusion_matrix.png`：主题之间的混淆；
- `reports/topic_classifier/error_analysis.md`：当前错误题目的简表；
- `notebooks/03_stage_one_experiment.ipynb`：把数据、划分和结果放在一起回顾。

我需要能回答：训练准确率很高而测试准确率较低说明什么？置信度是否等于预测正确的概率保证？一个固定小样本上的结果为什么不能成为通用模型结论？

动手练习：任选一个错误家族，写下三个可能原因，并设计一项一次只改变一个因素的小实验。可以从“增加更多不同表述”“改用字符 n-gram”或“调整标签边界”中选一个，但必须保留原结果作对照。

## 每次改动后的收尾检查

我会按下面的最小清单收尾：

1. 重新生成受影响的派生数据或报告；
2. 运行全部 `unittest`；
3. 检查图表和 notebook 是否仍与 JSON 结果一致；
4. 用 `git diff` 确认没有混入模型权重、SQLite、虚拟环境或令牌；
5. 在学习记录中写明“改了什么、观察到什么、还有什么不确定”。

阶段一最重要的结果不是某个固定分数，而是我已经能从源数据一路追踪到测试错误，并解释每一层的输入、输出和限制。
