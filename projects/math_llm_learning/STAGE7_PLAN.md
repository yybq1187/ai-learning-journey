# 阶段七计划：外部任务、混合检索与可验证引用链

## 我想解决的问题

阶段六仍使用自编任务，概念语法会参与核心答案判断，运行日志也只保留终态。我在阶段七把核心评测迁移到外部公开选择题，用标准选项直接判断答案；同时比较词项检索与多语种稠密检索，并把运行过程保存为可验证的追加式事件链。

## 冻结范围

- 外部数据：`TIGER-Lab/MMLU-Pro` math，revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`；
- 任务：60 条，development/calibration/evaluation 各 20 条；每个集合五主题各 4 条、确定性/概念各 10 条；
- 语料：60 张项目自编任务关联事实卡、120 个 evidence units；
- 回答契约：`math_answer_v5`，核心字段为 `selected_option`；
- 检索：BM25、固定多语种 MiniLM 和等权 RRF，Top-5；
- 正式矩阵：20 条 evaluation 任务 × baseline/BM25/hybrid，共 60 项；
- 模型：`gpt-5.6-terra`，Codex CLI，`low`；自动重试为 0；
- 日志：请求前写 intent，每次状态转换加入 SHA-256 前驱哈希；只声明 at-most-one automatic attempt；
- 公开边界：不公开 `.env`、原始响应、请求/会话 ID、stdout/stderr、模型权重、缓存和本地绝对路径。

## 完成标准

我不以准确率或 hybrid 必须优于 BM25 作为完成门槛。完成标准是：外部 revision 和实验协议先冻结，60 个初始项各最多调用一次，失败诚实保留，标准选项、引用层级和解释审阅边界分开报告，事件链可以验证，公开文件通过敏感信息检查。

独立人工盲审不属于本阶段完成条件；我只生成匿名包和空白模板，状态固定写为 `not_performed`。
