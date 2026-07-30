# 本地 BM25 检索评估

我只使用题目文本作为查询。预期来源在检索完成后才参与 Recall 计算，不进入查询或模型提示词。BM25 得分只表示词项相关性，不表示数学正确性。

- 固定语料：10 条
- 固定任务：10 条
- 参数：`k1=1.5`，`b=0.75`，`top_k=3`
- Recall@3：10/10 = 1.000

## 逐题结果

### s2-task-001

题目：解方程 2x=6。

预期来源：`openstax-algebra-linear-equation`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `openstax-algebra-linear-equation` | 一元一次方程的等价变形 | 13.409074 | 一元一次方程可以通过在等号两边执行相同的等价运算，把未知量单独留下来求解。例如 2x=6 的两边同除以 2，得到 x=3。 |
| 2 | `openstax-algebra-square-nonnegative` | 实数平方的非负性 | 5.196019 | 实数的平方来自这个数与自身相乘，因此平方项总是非负。于是 x²≥0，而 x²+4≥4>0。 |
| 3 | `openstax-calculus-power-rule` | 幂函数求导法则 | 3.223764 | 幂函数求导时，原指数成为系数，指数减 1。即正整数 n 下，(xⁿ)'=n·xⁿ⁻¹，所以 (x²)'=2x。 |

### s2-task-002

题目：为什么 x^2+4 不可能等于或小于 0？

预期来源：`openstax-algebra-square-nonnegative`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `openstax-algebra-square-nonnegative` | 实数平方的非负性 | 9.407561 | 实数的平方来自这个数与自身相乘，因此平方项总是非负。于是 x²≥0，而 x²+4≥4>0。 |
| 2 | `hefferon-linear-algebra-trace` | 矩阵的迹与对角线 | 7.156732 | 矩阵的迹等于从左上到右下主对角线元素的和。因此 diag(2,3,-1) 的迹为 2+3-1=4。 |
| 3 | `openstax-statistics-arithmetic-mean` | 算术平均数 | 5.142060 | 算术平均数等于所有数据值之和除以数据个数。例如 2、3、5 的平均数是 (2+3+5)/3=10/3。 |

### s2-task-003

题目：求 f(x)=x^2 的导数。

预期来源：`openstax-calculus-power-rule`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `openstax-calculus-power-rule` | 幂函数求导法则 | 13.192818 | 幂函数求导时，原指数成为系数，指数减 1。即正整数 n 下，(xⁿ)'=n·xⁿ⁻¹，所以 (x²)'=2x。 |
| 2 | `openstax-algebra-square-nonnegative` | 实数平方的非负性 | 5.498683 | 实数的平方来自这个数与自身相乘，因此平方项总是非负。于是 x²≥0，而 x²+4≥4>0。 |
| 3 | `openstax-algebra-linear-equation` | 一元一次方程的等价变形 | 5.127479 | 一元一次方程可以通过在等号两边执行相同的等价运算，把未知量单独留下来求解。例如 2x=6 的两边同除以 2，得到 x=3。 |

### s2-task-004

题目：使用拉格朗日中值定理前，需要检查函数满足哪些条件？

预期来源：`openstax-calculus-mvt-conditions`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `openstax-calculus-mvt-conditions` | 拉格朗日中值定理的条件 | 57.574088 | 拉格朗日中值定理要求函数在闭区间 [a,b] 上连续，并在开区间 (a,b) 内可导。满足这些条件后，区间内存在点的切线斜率等于端点割线斜率。 |
| 2 | `openstax-probability-independent-product` | 独立事件的乘法公式 | 7.566165 | 若事件 A 与 B 独立，一个事件发生不会改变另一个事件的概率，此时交事件概率满足 P(A∩B)=P(A)P(B)。 |
| 3 | `openstax-calculus-power-rule` | 幂函数求导法则 | 5.769773 | 幂函数求导时，原指数成为系数，指数减 1。即正整数 n 下，(xⁿ)'=n·xⁿ⁻¹，所以 (x²)'=2x。 |

### s2-task-005

题目：对角矩阵 diag(2, 3, -1) 的迹是多少？

预期来源：`hefferon-linear-algebra-trace`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `hefferon-linear-algebra-trace` | 矩阵的迹与对角线 | 32.417989 | 矩阵的迹等于从左上到右下主对角线元素的和。因此 diag(2,3,-1) 的迹为 2+3-1=4。 |
| 2 | `openstax-statistics-arithmetic-mean` | 算术平均数 | 4.191015 | 算术平均数等于所有数据值之和除以数据个数。例如 2、3、5 的平均数是 (2+3+5)/3=10/3。 |
| 3 | `openstax-probability-binomial-coin` | 公平硬币与二项试验 | 3.601188 | 二项试验有固定次数的独立重复试验，每次只有成功或失败两种结果。公平硬币每次正面概率为 1/2，连续两次都为正面的概率是 (1/2)²=1/4。 |

### s2-task-006

题目：一个向量组含有零向量时，为什么它不可能线性无关？

预期来源：`hefferon-linear-algebra-zero-dependent`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `hefferon-linear-algebra-zero-dependent` | 含零向量的向量组线性相关 | 52.426597 | 任何含零向量的向量组都线性相关：给零向量取一个非零系数，其余向量系数取零，就得到一个系数不全为零但线性组合仍为零的关系。 |
| 2 | `openstax-probability-independent-product` | 独立事件的乘法公式 | 7.292696 | 若事件 A 与 B 独立，一个事件发生不会改变另一个事件的概率，此时交事件概率满足 P(A∩B)=P(A)P(B)。 |
| 3 | `openstax-algebra-linear-equation` | 一元一次方程的等价变形 | 5.717140 | 一元一次方程可以通过在等号两边执行相同的等价运算，把未知量单独留下来求解。例如 2x=6 的两边同除以 2，得到 x=3。 |

### s2-task-007

题目：连续抛掷 2 枚公平硬币，全部为正面的概率是多少？

预期来源：`openstax-probability-binomial-coin`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `openstax-probability-binomial-coin` | 公平硬币与二项试验 | 40.654844 | 二项试验有固定次数的独立重复试验，每次只有成功或失败两种结果。公平硬币每次正面概率为 1/2，连续两次都为正面的概率是 (1/2)²=1/4。 |
| 2 | `openstax-statistics-type-one-error` | 显著性水平与第一类错误 | 8.334954 | 第一类错误是在原假设为真时错误地拒绝原假设。α 表示第一类错误的概率，检验的显著性水平用来限制这个概率。 |
| 3 | `openstax-probability-independent-product` | 独立事件的乘法公式 | 7.680177 | 若事件 A 与 B 独立，一个事件发生不会改变另一个事件的概率，此时交事件概率满足 P(A∩B)=P(A)P(B)。 |

### s2-task-008

题目：为什么独立事件的交事件概率可以写成两个概率的乘积？

预期来源：`openstax-probability-independent-product`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `openstax-probability-independent-product` | 独立事件的乘法公式 | 53.312287 | 若事件 A 与 B 独立，一个事件发生不会改变另一个事件的概率，此时交事件概率满足 P(A∩B)=P(A)P(B)。 |
| 2 | `openstax-probability-binomial-coin` | 公平硬币与二项试验 | 16.611709 | 二项试验有固定次数的独立重复试验，每次只有成功或失败两种结果。公平硬币每次正面概率为 1/2，连续两次都为正面的概率是 (1/2)²=1/4。 |
| 3 | `openstax-statistics-type-one-error` | 显著性水平与第一类错误 | 12.269956 | 第一类错误是在原假设为真时错误地拒绝原假设。α 表示第一类错误的概率，检验的显著性水平用来限制这个概率。 |

### s2-task-009

题目：样本 2、3、5 的算术平均数是多少？

预期来源：`openstax-statistics-arithmetic-mean`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `openstax-statistics-arithmetic-mean` | 算术平均数 | 34.477836 | 算术平均数等于所有数据值之和除以数据个数。例如 2、3、5 的平均数是 (2+3+5)/3=10/3。 |
| 2 | `openstax-algebra-square-nonnegative` | 实数平方的非负性 | 4.925503 | 实数的平方来自这个数与自身相乘，因此平方项总是非负。于是 x²≥0，而 x²+4≥4>0。 |
| 3 | `openstax-probability-binomial-coin` | 公平硬币与二项试验 | 3.457596 | 二项试验有固定次数的独立重复试验，每次只有成功或失败两种结果。公平硬币每次正面概率为 1/2，连续两次都为正面的概率是 (1/2)²=1/4。 |

### s2-task-010

题目：为什么显著性水平可以理解为第一类错误概率的控制界限？

预期来源：`openstax-statistics-type-one-error`；Top-3 命中：True

| 排名 | source_id | 标题 | BM25 | 命中文本片段 |
| --- | --- | --- | ---: | --- |
| 1 | `openstax-statistics-type-one-error` | 显著性水平与第一类错误 | 59.446483 | 第一类错误是在原假设为真时错误地拒绝原假设。α 表示第一类错误的概率，检验的显著性水平用来限制这个概率。 |
| 2 | `openstax-algebra-linear-equation` | 一元一次方程的等价变形 | 8.459746 | 一元一次方程可以通过在等号两边执行相同的等价运算，把未知量单独留下来求解。例如 2x=6 的两边同除以 2，得到 x=3。 |
| 3 | `openstax-probability-binomial-coin` | 公平硬币与二项试验 | 7.380305 | 二项试验有固定次数的独立重复试验，每次只有成功或失败两种结果。公平硬币每次正面概率为 1/2，连续两次都为正面的概率是 (1/2)²=1/4。 |
