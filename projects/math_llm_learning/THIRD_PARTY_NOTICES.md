# 第三方教材片段说明

我在阶段二只保存 10 条经过人工检查的短篇双语片段。程序运行时读取这些固定文件，不再访问教材网页。下面的许可只覆盖对应第三方内容，不改变我编写的应用代码和任务数据的权利边界。

## 权利边界

- `data/corpus/openstax_chunks.jsonl` 是基于三本 OpenStax 教材制作的英文短摘、压缩转写和中文翻译，统一遵循 **CC BY-NC-SA 4.0**。该许可包含非商业限制；再分发改编内容时还需要署名并以相同方式共享。
- `data/corpus/hefferon_chunks.jsonl` 来自 Jim Hefferon 的 *Linear Algebra*。原作者允许在 GNU FDL 与 CC BY-SA 3.0 之间选择，我在本项目中统一选择 **CC BY-SA 3.0 United States**。
- `data/tasks/math_llm_tasks.jsonl` 是我从阶段一自编学习样例中固定选出的任务，不是教材原题。
- `src/`、`tests/`、提示词和项目文档属于本学习项目自身内容，不因引用教材片段而自动改用第三方教材许可。
- OpenStax 名称、标识和封面不属于上述 Creative Commons 授权范围；本项目没有复制这些商标或封面。

## OpenStax College Algebra 2e

- 作者：Jay Abramson（Lead Author）及 OpenStax contributors
- 片段：一元一次方程；实数平方的非负性
- 章节：[2.2 Linear Equations in One Variable](https://openstax.org/books/college-algebra-2e/pages/2-2-linear-equations-in-one-variable)、[1.1 Real Numbers: Algebra Essentials](https://openstax.org/books/college-algebra-2e/pages/1-1-real-numbers-algebra-essentials)
- 许可：[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- 许可出处：[College Algebra 2e Preface](https://openstax.org/books/college-algebra-2e/pages/preface)
- 改动：短篇英文转写或摘录、中文翻译、压缩，并在中文片段中加入与学习任务同概念的最小示例。

## OpenStax Calculus Volume 1

- 作者：Gilbert Strang、Edwin “Jed” Herman 及 OpenStax contributors
- 片段：幂函数求导；拉格朗日中值定理条件
- 章节：[3.3 Differentiation Rules](https://openstax.org/books/calculus-volume-1/pages/3-3-differentiation-rules)、[4.4 The Mean Value Theorem](https://openstax.org/books/calculus-volume-1/pages/4-4-the-mean-value-theorem)
- 许可：[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- 许可出处：[Calculus Volume 1 Preface](https://openstax.org/books/calculus-volume-1/pages/preface)
- 改动：定理或规则的短篇英文摘录、中文翻译、压缩，并加入一个直接应用。

## OpenStax Introductory Statistics 2e

- 作者：Barbara Illowsky、Susan Dean 及 OpenStax contributors
- 片段：公平硬币与二项试验；独立事件乘法公式；算术平均数；显著性水平与第一类错误
- 章节：[4.3 Binomial Distribution](https://openstax.org/books/introductory-statistics-2e/pages/4-3-binomial-distribution)、[3.2 Independent and Mutually Exclusive Events](https://openstax.org/books/introductory-statistics-2e/pages/3-2-independent-and-mutually-exclusive-events)、[2.5 Measures of the Center of the Data](https://openstax.org/books/introductory-statistics-2e/pages/2-5-measures-of-the-center-of-the-data)、[9.2 Outcomes and the Type I and Type II Errors](https://openstax.org/books/introductory-statistics-2e/pages/9-2-outcomes-and-the-type-i-and-type-ii-errors)
- 许可：[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- 许可出处：[Introductory Statistics 2e Preface](https://openstax.org/books/introductory-statistics-2e/pages/preface)
- 改动：短篇英文摘录或忠实压缩、中文翻译，并加入与当前任务直接相关的最小公式或示例。

## Jim Hefferon, Linear Algebra

- 作者：Jim Hefferon
- 片段：矩阵的迹；含零向量的向量组线性相关
- 源码位置：[trace definition](https://gitlab.com/jim.hefferon/linear-algebra/-/blob/master/src/map/magicsqs.tex)、[set containing zero vector](https://gitlab.com/jim.hefferon/linear-algebra/-/blob/master/src/vs/vs2.tex)
- 选择的许可：[CC BY-SA 3.0 United States](https://creativecommons.org/licenses/by-sa/3.0/us/)
- 许可出处：[Free Math Texts: license and source](https://hefferon.net/source.html)
- 改动：英文短摘、中文翻译、压缩，并加入与当前任务直接相关的最小示例或理由。
