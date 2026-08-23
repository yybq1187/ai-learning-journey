# 阶段七总结：外部任务、混合检索与可验证引用链

我把正式评测从自编题迁移到固定 revision 的 MMLU-Pro math 题，并把核心答案判断改为标准选项比较。阶段七仍然是推理、检索与评测工作流，不是训练、微调或开放式 Agent。

## 数据与冻结协议

- MMLU-Pro revision：`b189ec765aa7ed75c8acfea42df31fdae71f97be`；
- 上游 parquet SHA-256：`0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`；
- 外部任务：60，development/calibration/evaluation 各 20；每个集合五主题各 4 条、确定性/概念各 10 条；
- 阶段七事实卡：60 sources、120 evidence units；
- 稠密编码器：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`，固定 revision；
- 正式模型：`gpt-5.6-terra`，Codex CLI，`low`；
- 正式矩阵：20 条 evaluation 题 × baseline/BM25/hybrid，共 60 项；自动重试为 0。

我在前三项真实调用前提交了冻结 manifest。manifest 记录任务、事实卡、Schema、三个 Prompt、评测器、BM25/RRF、编码模型 revision、本地缓存文件哈希、事件存储、60 项顺序和实现提交。

## 真实实验结果

| 变体 | 调用成功 | 结构通过 | 标准选项通过 | 高置信度失败 | needs_review | Brier | ECE | token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_v5 | 20/20 | 20/20 | 16/20 | 4 | 2 | 0.20002 | 0.190 | 627,008 |
| bm25_v5 | 20/20 | 20/20 | 20/20 | 0 | 2 | 0.00188 | 0.014 | 665,672 |
| hybrid_v5 | 20/20 | 20/20 | 19/20 | 1 | 0 | 0.04921 | 0.0445 | 664,564 |

60 项共记录 1,957,244 tokens，累计调用延迟 1,272,929 ms，约 21.22 分钟。没有同时配置输入和输出价格，因此我不估算费用。

baseline→BM25 的选项正确率差异是 +0.20，固定种子 paired bootstrap 95% 区间为 `[0.05, 0.40]`，McNemar exact `p=0.125`。baseline→hybrid 的差异是 +0.15，区间为 `[0.00, 0.30]`，`p=0.25`。正式样本只有 20 条，因此这些统计只作描述，我不据此宣称显著提升。

## BM25、dense 与 RRF

| 检索器 | Recall@5 | MRR@5 | nDCG@5 |
| --- | ---: | ---: | ---: |
| BM25 | 1.000 | 1.000 | 1.000 |
| dense | 0.983 | 0.956 | 0.963 |
| hybrid RRF | 1.000 | 0.979 | 0.984 |

真实 CPU 稠密索引包含 60 个 384 维向量，建索引约 0.59 秒。结果后资源测量中，BM25、dense、hybrid 的平均单查询延迟分别约为 0.44、15.44、15.25 ms，P95 分别约为 0.65、18.97、19.30 ms；该测量标记为 `replaces_frozen_retrieval_metrics=false`。BM25 在这批任务关联事实卡上已经达到完全命中，hybrid 没有在排名指标上超过 BM25。事实卡与题目一一关联，所以这个结果说明受控语料链路工作正常，不能外推为开放域检索能力。

## source → evidence unit → claim

40 个带检索回答均包含引用。source 已知、source 来自实际 Top-5、unit 已知、unit 实际提供、claim 已知、claim 属于 unit、claim 符合任务预注册契约，七个自动维度均为 40/40。

这些检查证明 ID 和预注册关系一致，但不证明 evidence 文本对整段 explanation 构成充分数学支持。本阶段没有独立人工盲审，状态固定为 `not_performed`；我只生成了 20 条匿名包和空白模板。

## 事件链

60 个计划项各记录一次 `request_intent_recorded` 和一次 `process_started`，最终全部进入 `logged`。事件总数为 600，SHA-256 前驱哈希链验证无错误，没有 uncertain outcome 或自动重试。

事件链可以发现本地事件被删除、插入或改写，但 Codex CLI 没有由项目控制的幂等键，因此我只声明 `at-most-one-automatic-attempt`，不声称跨崩溃 exactly-once。

## 保留的限制

- 外部题目是公开数据，不能声称 contamination-free；
- 五主题和题型来自固定规则归类，不等于 MMLU-Pro 官方细分类；
- 任务关联事实卡使检索实验偏向受控场景；
- 标准选项正确不代表 explanation 严谨；
- claim 机械对齐不等于独立人工数学审阅；
- 20 条正式题的置信区间和检验只用于描述；
- Codex CLI token 与延迟不能直接等同于普通 API；
- 价格未配置，因此只报告 token 和耗时。
