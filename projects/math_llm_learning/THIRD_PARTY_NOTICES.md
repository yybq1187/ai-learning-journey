# 第三方教材片段说明

我在阶段四把语料扩展为 40 条经过检查的短篇双语片段，每个主题 8 条。程序运行时读取这些固定文件，不再访问教材网页。下面的许可只覆盖对应第三方内容，不改变我编写的应用代码和任务数据的权利边界。

## 权利边界

- `data/corpus/openstax_chunks.jsonl` 是基于三本 OpenStax 教材制作的英文短摘、压缩转写和中文翻译，统一遵循 **CC BY-NC-SA 4.0**。该许可包含非商业限制；再分发改编内容时还需要署名并以相同方式共享。
- `data/corpus/hefferon_chunks.jsonl` 来自 Jim Hefferon 的 *Linear Algebra*。原作者允许在 GNU FDL 与 CC BY-SA 3.0 之间选择，我在本项目中统一选择 **CC BY-SA 3.0 United States**。
- `data/tasks/math_llm_tasks.jsonl` 是我从阶段一自编学习样例中固定选出的任务，不是教材原题。
- `src/`、`tests/`、提示词和项目文档属于本学习项目自身内容，不因引用教材片段而自动改用第三方教材许可。
- OpenStax 名称、标识和封面不属于上述 Creative Commons 授权范围；本项目没有复制这些商标或封面。

## OpenStax College Algebra 2e

- 作者：Jay Abramson（Lead Author）及 OpenStax contributors
- 片段：一元一次方程、平方非负、零乘积、除法的非零限制、判别式、恒等/矛盾方程、等价运算、根式与有理指数，共 8 条。
- 章节：[1.1 Real Numbers](https://openstax.org/books/college-algebra-2e/pages/1-1-real-numbers-algebra-essentials)、[1.3 Radicals and Rational Exponents](https://openstax.org/books/college-algebra-2e/pages/1-3-radicals-and-rational-exponents)、[1.5 Factoring Polynomials](https://openstax.org/books/college-algebra-2e/pages/1-5-factoring-polynomials)、[1.6 Rational Expressions](https://openstax.org/books/college-algebra-2e/pages/1-6-rational-expressions)、[2.2 Linear Equations](https://openstax.org/books/college-algebra-2e/pages/2-2-linear-equations-in-one-variable)、[2.5 Quadratic Equations](https://openstax.org/books/college-algebra-2e/pages/2-5-quadratic-equations)
- 许可：[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- 许可出处：[College Algebra 2e Preface](https://openstax.org/books/college-algebra-2e/pages/preface)
- 改动：短篇英文转写或摘录、中文翻译、压缩，并在中文片段中加入与学习任务同概念的最小示例。

## OpenStax Calculus Volume 1

- 作者：Gilbert Strang、Edwin “Jed” Herman 及 OpenStax contributors
- 片段：导数定义、幂法则、绝对值尖点、可导与连续、临界点、罗尔定理、中值定理、有理幂求导，共 8 条。
- 章节：[3.1 Defining the Derivative](https://openstax.org/books/calculus-volume-1/pages/3-1-defining-the-derivative)、[3.2 The Derivative as a Function](https://openstax.org/books/calculus-volume-1/pages/3-2-the-derivative-as-a-function)、[3.3 Differentiation Rules](https://openstax.org/books/calculus-volume-1/pages/3-3-differentiation-rules)、[4.3 Maxima and Minima](https://openstax.org/books/calculus-volume-1/pages/4-3-maxima-and-minima)、[4.4 The Mean Value Theorem](https://openstax.org/books/calculus-volume-1/pages/4-4-the-mean-value-theorem)
- 许可：[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- 许可出处：[Calculus Volume 1 Preface](https://openstax.org/books/calculus-volume-1/pages/preface)
- 改动：定理或规则的短篇英文摘录、中文翻译、压缩，并加入一个直接应用。

## OpenStax Introductory Statistics 2e

- 作者：Barbara Illowsky、Susan Dean 及 OpenStax contributors
- 概率片段：有限样本空间、必然事件、条件概率、独立事件、互斥与独立、全概率、二项试验、连续分布单点概率，共 8 条。
- 统计片段：算术平均数、中位数、加权平均数、p 值、第一类错误、第二类错误、置信区间覆盖、相关与因果，共 8 条。
- 章节：[2.5 Measures of the Center](https://openstax.org/books/introductory-statistics-2e/pages/2-5-measures-of-the-center-of-the-data)、[3.1 Terminology](https://openstax.org/books/introductory-statistics-2e/pages/3-1-terminology)、[3.2 Independent and Mutually Exclusive Events](https://openstax.org/books/introductory-statistics-2e/pages/3-2-independent-and-mutually-exclusive-events)、[3.3 Two Basic Rules](https://openstax.org/books/introductory-statistics-2e/pages/3-3-two-basic-rules-of-probability)、[3.5 Tree and Venn Diagrams](https://openstax.org/books/introductory-statistics-2e/pages/3-5-tree-and-venn-diagrams)、[4.3 Binomial Distribution](https://openstax.org/books/introductory-statistics-2e/pages/4-3-binomial-distribution)、[5.1 Continuous Probability Functions](https://openstax.org/books/introductory-statistics-2e/pages/5-1-continuous-probability-functions)、[8.1 Confidence Intervals](https://openstax.org/books/introductory-statistics-2e/pages/8-1-a-single-population-mean-using-the-normal-distribution)、[9.2 Type I and Type II Errors](https://openstax.org/books/introductory-statistics-2e/pages/9-2-outcomes-and-the-type-i-and-type-ii-errors)、[9.4 Rare Events and Decisions](https://openstax.org/books/introductory-statistics-2e/pages/9-4-rare-events-the-sample-decision-and-conclusion)、[12.2 Scatter Plots](https://openstax.org/books/introductory-statistics-2e/pages/12-2-scatter-plots)
- 许可：[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- 许可出处：[Introductory Statistics 2e Preface](https://openstax.org/books/introductory-statistics-2e/pages/preface)
- 改动：短篇英文摘录或忠实压缩、中文翻译，并加入与当前任务直接相关的最小公式或示例。

## Jim Hefferon, Linear Algebra

- 作者：Jim Hefferon
- 片段：矩阵的迹、含零向量的线性相关、二阶行列式、基、标量倍数、标准内积、秩-零化度、可逆矩阵列向量，共 8 条。
- 教材与源码入口：[Linear Algebra](https://hefferon.net/linearalgebra/)、[trace definition](https://gitlab.com/jim.hefferon/linear-algebra/-/blob/master/src/map/magicsqs.tex)、[set containing zero vector](https://gitlab.com/jim.hefferon/linear-algebra/-/blob/master/src/vs/vs2.tex)
- 选择的许可：[CC BY-SA 3.0 United States](https://creativecommons.org/licenses/by-sa/3.0/us/)
- 许可出处：[Free Math Texts: license and source](https://hefferon.net/source.html)
- 改动：英文短摘、中文翻译、压缩，并加入与当前任务直接相关的最小示例或理由。

## 阶段五 evidence-unit 侧车说明

在阶段五中，我没有改写或替换前述 40 条固定教材片段。我为每个 `source_id` 建立了
两个双语 `evidence_unit_id`，每个单元都是对应 `text_zh` 与 `text_en` 的连续子串，
用途是把“引用了哪个来源”进一步细化为“引用了来源中的哪一小段”。OpenStax 与
Hefferon 的侧车数据仍分文件保存，并分别继承原片段的许可证；这种细分不改变版权、
作者、官方链接、章节定位或改写说明。运行时不会重新抓取网页。

## 阶段七外部任务与本地编码模型

- `data/math_tasks_v5.jsonl` 来自 `TIGER-Lab/MMLU-Pro` 的 math 类别。我固定 revision `b189ec765aa7ed75c8acfea42df31fdae71f97be` 和上游 parquet SHA-256，只做 NFKC、统一换行和首尾空白清理，不复制 `cot_content`，也不改变选项顺序。MMLU-Pro 数据集声明为 MIT 许可证。
- `data/stage7_claim_sources.jsonl` 与 `data/stage7_evidence_units.jsonl` 是我为本项目整理的任务关联事实卡。它们根据公开题面和标准选项编写，不包含上游 cot；用途是受控检索和 claim 引用链实验，不代表独立人工证明审阅。
- 稠密检索使用 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`，revision `a21e66302fef369bf6ef050b5dcd6936d18b681f`，模型卡声明 Apache-2.0。模型权重只保存在本地 Git 忽略缓存中，不随项目提交。
- 阶段七请求不加载本文件前述 OpenStax/Hefferon 历史片段。代码会拒绝 `source_kind` 不是 `project_authored_math_fact` 的阶段七语料，避免混淆历史许可和当前实验边界。
