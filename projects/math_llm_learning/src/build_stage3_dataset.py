"""从可读题目规格生成阶段三固定 JSONL 数据。

题面与参考答案均是为本项目自编的学习样例。这里把“出题规格”和机器读取的 JSONL
分开：前者便于逐条检查数学含义，后者便于实验脚本稳定读取。生成后仍需运行
``task_data_v2.py``；生成动作本身不等于质量校验。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from task_data_v2 import DEFAULT_DATA_PATH, load_and_validate_tasks, write_split_files


SOURCE_IDS = {
    "alg_eq": ["openstax-algebra-linear-equation"],
    "alg_square": ["openstax-algebra-square-nonnegative"],
    "calc_power": ["openstax-calculus-power-rule"],
    "calc_mvt": ["openstax-calculus-mvt-conditions"],
    "la_trace": ["hefferon-linear-algebra-trace"],
    "la_dep": ["hefferon-linear-algebra-zero-dependent"],
    "prob_coin": ["openstax-probability-binomial-coin"],
    "prob_ind": ["openstax-probability-independent-product"],
    "stat_mean": ["openstax-statistics-arithmetic-mean"],
    "stat_sig": ["openstax-statistics-type-one-error"],
}


def _concept(group_id: str, *alternatives: str) -> dict[str, Any]:
    return {"group_id": group_id, "alternatives": list(alternatives)}


def _spec(
    split: str,
    family: str,
    difficulty: str,
    task_type: str,
    question: str,
    method: str,
    reference: str,
    source_key: str,
    *,
    forms: tuple[str, ...] = (),
    concepts: tuple[dict[str, Any], ...] = (),
    symbols: tuple[str, ...] = (),
    tolerance: str = "0",
    ambiguity: str = "题意与自动核验范围明确。",
) -> dict[str, Any]:
    return {
        "split": split,
        "family": family,
        "difficulty": difficulty,
        "task_type": task_type,
        "question": question,
        "method": method,
        "reference": reference,
        "source_ids": SOURCE_IDS[source_key],
        "forms": list(forms),
        "concepts": list(concepts),
        "symbols": list(symbols),
        "tolerance": tolerance,
        "ambiguity": ambiguity,
    }


TOPIC_SPECS: dict[str, list[dict[str, Any]]] = {
    "algebra": [
        _spec("development", "linear-equation-paraphrase", "basic", "deterministic", "解方程 2x=6。", "symbolic", "x=3", "alg_eq", symbols=("x",)),
        _spec("development", "linear-equation-paraphrase", "basic", "deterministic", "求满足 4x=12 的实数 x。", "symbolic", "x=3", "alg_eq", symbols=("x",)),
        _spec("development", "degenerate-equation-boundary", "confusable", "deterministic", "在实数范围内，方程 0x=1 有多少个解？", "exact", "无解", "alg_eq", forms=("没有解", "0个解")),
        _spec("development", "degenerate-equation-boundary", "confusable", "deterministic", "在实数范围内，方程 0x=0 的解集是什么？", "exact", "全体实数", "alg_eq", forms=("任意实数", "R", "ℝ")),
        _spec("development", "equivalent-operation-concept", "advanced", "concept", "方程两边同除以一个量时，为什么要先确认这个量不为零？", "concept", "除数非零才能保持等价；除以零没有定义。", "alg_eq", concepts=(_concept("nonzero-divisor", "除数不为零", "除数非零", "这个量不为0", "这个量不为零"), _concept("equivalence", "保持等价", "同解", "等价变形"))),
        _spec("development", "square-positive-explanation", "basic", "explanation", "说明为什么对任意实数 x，都有 x^2+4>0。", "review", "实数平方非负，所以 x^2+4 至少为 4，因而严格为正。", "alg_square", concepts=(_concept("square-nonnegative", "平方非负", "x^2≥0", "x²≥0"), _concept("strict-positive", "至少为4", "大于0", "严格为正"))),
        _spec("calibration", "linear-equation-calibration", "basic", "deterministic", "解方程 3(x-1)=6。", "symbolic", "x=3", "alg_eq", symbols=("x",)),
        _spec("calibration", "discriminant-concept", "advanced", "concept", "一元二次方程的判别式小于零时，实数根的情况是什么？", "concept", "判别式小于零时，没有实数根。", "alg_square", concepts=(_concept("negative-discriminant", "判别式小于零", "Δ<0", "delta<0"), _concept("no-real-root", "无实根", "没有实数根"))),
        _spec("calibration", "square-nonnegative-proof", "basic", "explanation", "解释为什么任意实数的平方都不会是负数。", "review", "正数或负数与自身相乘均非负，零的平方为零。", "alg_square", concepts=(_concept("sign-cases", "正数", "负数", "同号相乘"), _concept("nonnegative", "非负", "不会是负数", "大于等于0"))),
        _spec("holdout", "linear-equation-holdout", "basic", "deterministic", "求方程 5x-10=0 的解。", "symbolic", "x=2", "alg_eq", symbols=("x",)),
        _spec("holdout", "zero-product-concept", "advanced", "concept", "若实数 a、b 满足 ab=0，可以得到什么结论？", "concept", "a=0 或 b=0。", "alg_square", concepts=(_concept("zero-product", "a=0或b=0", "至少一个为0", "至少有一个等于零"),)),
        _spec("holdout", "divide-variable-explanation", "confusable", "explanation", "解含参数或变量的方程时，为什么不能不加说明地直接除以 x？", "review", "x 可能为零；直接除以 x 会丢失 x=0 的可能解，而且除以零未定义。", "alg_eq", concepts=(_concept("zero-possibility", "x可能为0", "x可能为零", "零的情况"), _concept("lose-solution", "丢失", "漏掉", "失去可能解"))),
    ],
    "calculus": [
        _spec("development", "power-rule-paraphrase", "basic", "deterministic", "求 f(x)=x^2 的导数。", "symbolic", "2*x", "calc_power", symbols=("x",)),
        _spec("development", "power-rule-paraphrase", "basic", "deterministic", "计算函数 y=x^3 的导函数。", "symbolic", "3*x^2", "calc_power", symbols=("x",)),
        _spec("development", "differentiability-boundary", "confusable", "deterministic", "函数 f(x)=|x| 在 x=0 处是否可导？", "exact", "不可导", "calc_power", forms=("否", "不可以", "不存在导数")),
        _spec("development", "differentiability-boundary", "advanced", "deterministic", "函数 f(x)=x^(1/3) 在 x=0 处的有限导数是否存在？", "exact", "不存在", "calc_power", forms=("不存在有限导数", "不可导", "否"), ambiguity="这里询问有限实数导数；不把无穷斜率记作导数。"),
        _spec("development", "derivative-definition-concept", "advanced", "concept", "导数定义中的差商极限描述了什么局部变化？", "concept", "函数增量与自变量增量之比在增量趋零时的极限，即瞬时变化率。", "calc_power", concepts=(_concept("difference-quotient", "差商", "函数增量与自变量增量之比"), _concept("limit", "极限", "趋于0"), _concept("instantaneous-rate", "瞬时变化率", "局部变化率"))),
        _spec("development", "mvt-conditions-explanation", "basic", "explanation", "使用拉格朗日中值定理前，需要核对哪些条件？", "review", "函数在闭区间上连续、在开区间内可导，并且区间非退化。", "calc_mvt", concepts=(_concept("closed-continuity", "闭区间上连续", "在[a,b]上连续"), _concept("open-differentiability", "开区间内可导", "在(a,b)内可导"))),
        _spec("calibration", "polynomial-derivative-calibration", "basic", "deterministic", "求 f(x)=3x^4-2x 的导数。", "symbolic", "12*x^3-2", "calc_power", symbols=("x",)),
        _spec("calibration", "continuity-differentiability-concept", "confusable", "concept", "可导与连续之间的正确蕴含关系是什么？", "concept", "可导必连续，但连续不一定可导。", "calc_power", concepts=(_concept("differentiable-implies-continuous", "可导必连续", "可导推出连续"), _concept("converse-false", "连续不一定可导", "连续不能推出可导"))),
        _spec("calibration", "differentiable-continuous-explanation", "advanced", "explanation", "用差商说明为什么函数在某点可导会推出它在该点连续。", "review", "函数增量等于差商乘自变量增量；差商趋于有限导数而增量趋零，所以函数增量趋零。", "calc_power", concepts=(_concept("difference-quotient", "差商", "函数增量/自变量增量"), _concept("finite-limit", "有限", "导数存在"), _concept("increment-zero", "函数增量趋于0", "函数增量趋零"))),
        _spec("holdout", "sqrt-derivative-holdout", "advanced", "deterministic", "在 x>0 时，求 f(x)=sqrt(x) 的导数。", "symbolic", "1/(2*sqrt(x))", "calc_power", symbols=("x",)),
        _spec("holdout", "critical-point-concept", "confusable", "concept", "某点导数为零是否足以说明该点是极值点？", "concept", "不充分；导数为零只是常见必要条件，还要考察邻域中的变化。", "calc_power", concepts=(_concept("not-sufficient", "不充分", "不能说明", "不一定"), _concept("neighborhood-check", "邻域", "符号变化", "进一步判断"))),
        _spec("holdout", "rolle-explanation", "advanced", "explanation", "说明罗尔定理为什么还需要端点函数值相等这一条件。", "review", "端点函数值相等使割线斜率为零；中值定理据此给出内部某点导数为零。", "calc_mvt", concepts=(_concept("equal-endpoints", "端点函数值相等", "f(a)=f(b)"), _concept("zero-secant", "割线斜率为0", "割线斜率为零"), _concept("zero-derivative", "导数为0", "导数为零"))),
    ],
    "linear_algebra": [
        _spec("development", "diagonal-trace-paraphrase", "basic", "deterministic", "对角矩阵 diag(2,3,-1) 的迹是多少？", "numeric", "4", "la_trace"),
        _spec("development", "diagonal-trace-paraphrase", "basic", "deterministic", "计算 diag(5,0,-2) 的迹。", "numeric", "3", "la_trace"),
        _spec("development", "singular-matrix-boundary", "basic", "deterministic", "矩阵 [[1,0],[0,0]] 的行列式是多少？", "numeric", "0", "la_dep"),
        _spec("development", "singular-matrix-boundary", "confusable", "deterministic", "矩阵 [[1,2],[2,4]] 的行列式是多少？", "numeric", "0", "la_dep"),
        _spec("development", "trace-definition-concept", "basic", "concept", "方阵的迹由哪些元素相加得到？", "concept", "主对角线元素之和。", "la_trace", concepts=(_concept("main-diagonal", "主对角线", "对角元"), _concept("sum", "之和", "相加"))),
        _spec("development", "zero-vector-dependence-explanation", "basic", "explanation", "为什么一个包含零向量的向量组一定线性相关？", "review", "给零向量非零系数、其他向量零系数，就得到系数不全为零但线性组合为零。", "la_dep", concepts=(_concept("nontrivial-coefficients", "系数不全为零", "非零系数", "非平凡系数"), _concept("zero-combination", "线性组合为零", "组合等于零向量"))),
        _spec("calibration", "determinant-calibration", "basic", "deterministic", "计算矩阵 [[1,2],[3,4]] 的行列式。", "numeric", "-2", "la_dep"),
        _spec("calibration", "basis-concept", "advanced", "concept", "一个向量组成为向量空间的基，需要同时满足哪两个性质？", "concept", "线性无关并且张成整个空间。", "la_dep", concepts=(_concept("independent", "线性无关"), _concept("span", "张成", "生成整个空间"))),
        _spec("calibration", "scalar-multiple-dependence-explanation", "basic", "explanation", "为什么两个非零向量互为标量倍数时线性相关？", "review", "若 v2=cv1，则 (-c)v1+v2=0，且系数不全为零。", "la_dep", concepts=(_concept("multiple-relation", "标量倍数", "v2=cv1", "成比例"), _concept("nontrivial-zero-combination", "系数不全为零", "非平凡", "线性组合为零"))),
        _spec("holdout", "dot-product-holdout", "basic", "deterministic", "计算向量 (1,2) 与 (3,-1) 的内积。", "numeric", "1", "la_trace"),
        _spec("holdout", "rank-nullity-concept", "advanced", "concept", "有限维线性映射的秩-零化度定理表达了什么维数关系？", "concept", "定义域维数等于秩与核的维数之和。", "la_dep", concepts=(_concept("domain-dimension", "定义域维数"), _concept("rank", "秩"), _concept("nullity", "核的维数", "零化度"), _concept("sum", "之和", "相加"))),
        _spec("holdout", "invertible-columns-explanation", "advanced", "explanation", "为什么可逆方阵的列向量一定线性无关？", "review", "若 Ax=0，左乘 A 的逆得到 x=0，因此只有平凡线性组合为零。", "la_dep", concepts=(_concept("homogeneous-system", "Ax=0", "齐次方程"), _concept("inverse", "左乘", "逆矩阵", "A的逆"), _concept("trivial-solution", "x=0", "只有零解", "平凡解"))),
    ],
    "probability": [
        _spec("development", "fair-coin-paraphrase", "basic", "deterministic", "独立抛掷两枚公平硬币，两枚都为正面的概率是多少？", "numeric", "1/4", "prob_coin"),
        _spec("development", "fair-coin-paraphrase", "basic", "deterministic", "连续抛一枚公平硬币 3 次，全部出现正面的概率是多少？", "numeric", "1/8", "prob_coin"),
        _spec("development", "event-boundary", "confusable", "deterministic", "抛两次硬币，恰好出现 3 次正面的概率是多少？", "numeric", "0", "prob_coin"),
        _spec("development", "event-boundary", "basic", "deterministic", "从样本空间中必然发生的事件，其概率是多少？", "numeric", "1", "prob_coin"),
        _spec("development", "independence-product-concept", "basic", "concept", "两个独立事件 A、B 的交事件概率如何计算？", "concept", "P(A∩B)=P(A)P(B)。", "prob_ind", concepts=(_concept("intersection", "P(A∩B)", "交事件概率"), _concept("product", "P(A)P(B)", "概率乘积", "两者相乘"))),
        _spec("development", "coin-space-explanation", "basic", "explanation", "说明为什么两次公平且独立的抛硬币共有四个等可能结果。", "review", "每次有正反两个结果，独立组合得到 2×2=4 个有序结果，每个概率为 1/4。", "prob_coin", concepts=(_concept("two-outcomes", "每次有两个", "正反两个"), _concept("product-space", "2×2", "组合", "四个"), _concept("equal-probability", "等可能", "1/4"))),
        _spec("calibration", "binomial-calibration", "basic", "deterministic", "公平硬币独立抛掷 3 次，恰好 2 次正面的概率是多少？", "numeric", "3/8", "prob_coin"),
        _spec("calibration", "exclusive-independent-concept", "confusable", "concept", "两个概率都为正的互斥事件能否独立？", "concept", "不能独立；交事件概率为零，但概率乘积为正。", "prob_ind", concepts=(_concept("cannot-independent", "不能独立", "不独立"), _concept("zero-intersection", "交事件概率为零", "交集为空"), _concept("positive-product", "概率乘积为正", "乘积大于0"))),
        _spec("calibration", "conditional-probability-explanation", "advanced", "explanation", "解释条件概率公式 P(A|B)=P(A∩B)/P(B) 为什么要求 P(B)>0。", "review", "条件概率把样本空间限制到 B；分母用于归一化，P(B)=0 时该比值没有定义。", "prob_ind", concepts=(_concept("restrict-space", "限制到B", "以B为条件", "样本空间"), _concept("normalization", "归一化", "除以P(B)"), _concept("nonzero-denominator", "P(B)>0", "分母不为零", "没有定义"))),
        _spec("holdout", "die-probability-holdout", "basic", "deterministic", "掷一枚公平六面骰子，点数大于 4 的概率是多少？", "numeric", "1/3", "prob_coin"),
        _spec("holdout", "total-probability-concept", "advanced", "concept", "全概率公式使用一组互斥且完备的事件做什么？", "concept", "用这组互斥且完备的事件划分样本空间，把目标事件概率分解为各条件分支概率的加权和。", "prob_ind", concepts=(_concept("partition", "互斥且完备", "划分"), _concept("weighted-sum", "加权和", "分支相加", "求和"))),
        _spec("holdout", "zero-probability-explanation", "confusable", "explanation", "连续型分布中，为什么单点概率为零不等于该点不可能取到？", "review", "概率由区间上的密度积分给出；单点长度为零所以概率为零，但单次观测仍可落在某个具体值。", "prob_coin", concepts=(_concept("continuous", "连续型", "密度"), _concept("point-zero-measure", "单点", "长度为零", "积分为零"), _concept("not-impossible", "不等于不可能", "仍可取到", "仍可能"))),
    ],
    "statistics": [
        _spec("development", "mean-paraphrase", "basic", "deterministic", "样本 2、3、5 的算术平均数是多少？", "numeric", "10/3", "stat_mean"),
        _spec("development", "mean-paraphrase", "basic", "deterministic", "计算数据 1、4、7 的均值。", "numeric", "4", "stat_mean"),
        _spec("development", "center-boundary", "basic", "deterministic", "数据 1、2、100 的中位数是多少？", "numeric", "2", "stat_mean"),
        _spec("development", "center-boundary", "confusable", "deterministic", "数据 0、0、9 的算术平均数是多少？", "numeric", "3", "stat_mean"),
        _spec("development", "mean-definition-concept", "basic", "concept", "算术平均数怎样由一组观测值计算？", "concept", "将所有观测值相加，再除以观测个数。", "stat_mean", concepts=(_concept("sum", "所有观测值相加", "总和"), _concept("divide-count", "除以观测个数", "除以样本量"))),
        _spec("development", "significance-explanation", "advanced", "explanation", "为什么显著性水平可以看作第一类错误概率的控制上限？", "review", "在原假设为真时，检验规则误拒绝原假设的概率被预先限制为不超过 alpha。", "stat_sig", concepts=(_concept("null-true", "原假设为真", "H0为真"), _concept("false-rejection", "误拒绝", "拒绝原假设"), _concept("upper-bound", "不超过", "上限", "控制"))),
        _spec("calibration", "median-calibration", "basic", "deterministic", "数据 1、2、2、9 的中位数是多少？", "numeric", "2", "stat_mean"),
        _spec("calibration", "pvalue-concept", "confusable", "concept", "p 值是否表示原假设为真的概率？", "concept", "不是；它是在原假设成立时，观察到当前或更极端数据的概率。", "stat_sig", concepts=(_concept("not-null-probability", "不是", "不表示原假设为真的概率"), _concept("under-null", "原假设成立时", "在H0下"), _concept("as-extreme", "当前或更极端", "至少同样极端"))),
        _spec("calibration", "error-types-explanation", "advanced", "explanation", "解释假设检验中的第一类错误与第二类错误分别是什么。", "review", "第一类错误是在原假设为真时误拒绝；第二类错误是在原假设为假时未拒绝。", "stat_sig", concepts=(_concept("type-one", "第一类错误", "原假设为真时误拒绝"), _concept("type-two", "第二类错误", "原假设为假时未拒绝"))),
        _spec("holdout", "weighted-mean-holdout", "advanced", "deterministic", "数值 2 和 4 的权重分别为 1 和 3，它们的加权平均数是多少？", "numeric", "7/2", "stat_mean"),
        _spec("holdout", "confidence-interval-concept", "advanced", "concept", "频率学派中，95% 置信水平的重复抽样含义是什么？", "concept", "重复抽样并按同一方法构造区间，长期约 95% 的区间覆盖真实参数。", "stat_sig", concepts=(_concept("repeated-sampling", "重复抽样", "反复抽样"), _concept("same-procedure", "同一方法", "相同构造方法"), _concept("coverage", "95%的区间覆盖", "覆盖真实参数"))),
        _spec("holdout", "correlation-causation-explanation", "confusable", "explanation", "为什么观察到相关性不能直接推出因果关系？", "review", "相关可能由混杂变量、反向因果或共同趋势造成，需要额外设计与证据识别因果。", "stat_sig", concepts=(_concept("confounding", "混杂", "第三变量"), _concept("alternative-explanation", "反向因果", "共同趋势", "其他原因"), _concept("extra-evidence", "额外", "实验设计", "因果识别"))),
    ],
}


def build_records() -> list[dict[str, Any]]:
    """把题目规格补齐为稳定 ID 和统一评分字段。"""
    records: list[dict[str, Any]] = []
    for topic, specs in TOPIC_SPECS.items():
        for index, spec in enumerate(specs, start=1):
            records.append({
                "id": f"s3-{topic.replace('_', '-')}-{index:02d}",
                "family_id": f"s3-{topic.replace('_', '-')}-{spec['family']}",
                "topic": topic,
                "difficulty": spec["difficulty"],
                "task_type": spec["task_type"],
                "split": spec["split"],
                "question": spec["question"],
                "ambiguity_note": spec["ambiguity"],
                "source_note": "我为阶段三评测学习自编的数学任务；expected_source_ids 只指向可选检索资料。",
                "source_license": "自编题面与标注；未复制第三方题目。",
                "expected_source_ids": spec["source_ids"],
                "verification": {
                    "method": spec["method"],
                    "reference_answer": spec["reference"],
                    "allowed_equivalent_forms": spec["forms"],
                    "concept_groups": spec["concepts"],
                    "allowed_symbols": spec["symbols"],
                    "tolerance": spec["tolerance"],
                },
            })
    return records


def main() -> int:
    records = build_records()
    DEFAULT_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_DATA_PATH.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )
    validation = load_and_validate_tasks(DEFAULT_DATA_PATH)
    if validation.errors:
        print(*validation.errors, sep="\n")
        return 1
    write_split_files(validation.records)
    print(f"已生成并校验 {len(validation.records)} 条任务。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
