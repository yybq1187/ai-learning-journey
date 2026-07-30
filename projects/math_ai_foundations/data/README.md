# 阶段一数据说明

`sample/math_tasks_sample.jsonl` 是本项目的 JSON Lines 源数据。每行是一条独立任务，共 100 条，五个主题各 20 条。`derived/topic_classification_splits.jsonl` 由 `src/split_tasks.py` 用固定种子生成，不需要手工编辑。

源数据由 `src/build_learning_dataset.py` 中可以直接检查的模板生成。当前 100 条题目文本彼此不同；涉及有理数的精确答案使用约分后的整数或分数文本，而不是浮点数近似。这样既方便我重新生成数据，也能避免 `3.333333...` 一类表示误差混入精确答案检查。

## 字段

| 字段 | 含义 |
| --- | --- |
| `id` | 稳定且唯一的任务编号。|
| `topic` / `subtopic` | 五类主题和更具体的知识点。|
| `template_family` | 同一类表述变体的家族编号；划分时整个家族进入同一个集合。|
| `difficulty` / `question_type` | 当前学习用的难度和任务形式标签。|
| `question` / `answer_format` | 题目文本与预期答案呈现方式。|
| `verifier_type` | 后续应采用的验证思路。|
| `reference_answer` | 精确检查或解释题参考的答案文本。|
| `answer_kind` | `exact` 或 `keyword_rubric`。|
| `required_keywords` | rubric 需要出现的最小关键词集合；精确答案为 `[]`。|
| `source_note` | 来源与使用边界。|

## 使用边界

- 数据只服务于本项目的数据处理、验证器和小型训练循环练习；
- 我不将它作为真实题库、课程统计或模型基准；
- 我不收录来源不明确、受版权保护的教材截图、试卷或题库内容；
- 若以后加入公开资料，我会同时记录来源、许可证和必要的改写说明。
