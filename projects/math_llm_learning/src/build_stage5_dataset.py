"""生成阶段五 60 条自编任务与三个固定分割文件。

我把重复的数据结构集中在工厂函数中，把真正需要逐题阅读的数学内容保留在
``SPECS``。生成结果仍是普通 JSONL，运行实验时不会动态改写任务。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from task_data_v3 import DEFAULT_DATA_PATH, PROJECT_ROOT, load_and_validate_tasks


SOURCE_NOTE = "我为阶段五评测器与稳健性实验自编的学习样例。"
SPLIT_PREFIX = {
    "development": "dev",
    "calibration": "cal",
    "protocol_sealed_evaluation": "eval",
}


def _group(group_id: str, *forms: str) -> dict[str, Any]:
    return {"group_id": group_id, "accepted_forms": list(forms)}


# 每个集合、每个主题依次给出：确定性原题、表面变体、概念题、解释题。
# 确定性配对共享参考值与工具参数，但题面表达不同；其余题目用概念组检查有限表达覆盖。
SPECS: dict[str, dict[str, dict[str, Any]]] = {
    "development": {
        "algebra": {
            "det": {"questions": ["解方程 4x-12=0。", "已知实数 x 满足 4x＝12，求 x 的值。"], "answer_type": "equation_solution", "reference": "x=3", "forms": ["x=3", "3", "解为 3"], "vars": ["x"], "source": "openstax-algebra-linear-equation", "tool": "solve_linear_equation", "args": {"coefficient": 4, "constant": -12, "variable": "x"}},
            "concept": {"question": "一元二次方程的判别式分别大于、等于和小于零时，实根个数如何变化？", "reference": "判别式大于零有两个不等实根，等于零有一个重根，小于零无实根。", "groups": [_group("positive", "大于零", "两个不等实根"), _group("zero", "等于零", "重根"), _group("negative", "小于零", "无实根")], "source": "openstax-algebra-quadratic-discriminant"},
            "explanation": {"question": "为什么把方程两边同时除以含变量的式子前，要先说明这个式子不为零？", "reference": "除数必须非零，否则运算无定义，并且可能丢失令该式子为零的解。", "groups": [_group("nonzero", "除数非零", "不为零"), _group("solution_loss", "丢失解", "漏解", "运算无定义")], "source": "openstax-algebra-nonzero-division"},
        },
        "calculus": {
            "det": {"questions": ["求 f(x)=x^3 的导函数。", "函数 f 在 x 处取值为 x·x·x，请写出 f'(x)。"], "answer_type": "symbolic_expression", "reference": "3*x**2", "forms": ["3*x**2", "3x^2"], "vars": ["x"], "source": "openstax-calculus-power-rule", "tool": "differentiate_expression", "args": {"expression": "x^3", "variable": "x", "assumptions": []}},
            "concept": {"question": "函数在一点可导与在该点连续之间有什么必然关系？逆命题是否成立？", "reference": "可导必连续，但连续不一定可导。", "groups": [_group("forward", "可导必连续", "可导推出连续"), _group("reverse", "连续不一定可导", "逆命题不成立")], "source": "openstax-calculus-differentiable-continuous"},
            "explanation": {"question": "用差商极限说明导数为什么可以表示函数在一点的瞬时变化率。", "reference": "差商给出区间平均变化率，令增量趋于零时的极限给出瞬时变化率。", "groups": [_group("difference_quotient", "差商", "平均变化率"), _group("limit", "趋于零", "极限", "瞬时变化率")], "source": "openstax-calculus-derivative-definition"},
        },
        "linear_algebra": {
            "det": {"questions": ["计算向量 (2,-1,3) 与 (1,4,0) 的内积。", "对两个三维向量 u=[2，-1，3]、v=[1，4，0]，求 u·v。"], "answer_type": "rational", "reference": "-2", "forms": ["-2"], "vars": [], "source": "hefferon-linear-algebra-dot-product", "tool": "dot_product", "args": {"left": [2, -1, 3], "right": [1, 4, 0]}},
            "concept": {"question": "一个有限向量组成为其张成空间的一组基，需要同时满足哪两个条件？", "reference": "需要线性无关，并张成该空间。", "groups": [_group("independent", "线性无关"), _group("span", "张成", "生成该空间")], "source": "hefferon-linear-algebra-basis"},
            "explanation": {"question": "解释为什么一个包含零向量的向量组一定线性相关。", "reference": "给零向量非零系数、其余向量零系数即可得到非平凡的零线性组合。", "groups": [_group("nontrivial", "非零系数", "非平凡"), _group("zero_combination", "线性组合为零", "得到零向量")], "source": "hefferon-linear-algebra-zero-dependent"},
        },
        "probability": {
            "det": {"questions": ["有限等可能样本空间有 8 个结果，其中事件 A 包含 3 个结果，求 P(A)。", "在 8 个等可能基本结果中有 3 个符合事件 A，A 的概率是多少？"], "answer_type": "rational", "reference": "3/8", "forms": ["3/8", "0.375"], "vars": [], "source": "openstax-probability-sample-space", "tool": "finite_uniform_probability", "args": {"favorable_count": 3, "total_count": 8}},
            "concept": {"question": "两个事件独立时，它们交集的概率如何由各自概率表示？", "reference": "独立事件满足 P(A∩B)=P(A)P(B)。", "groups": [_group("independence_product", "P(A∩B)=P(A)P(B)", "交集概率等于乘积")], "source": "openstax-probability-independent-product"},
            "explanation": {"question": "条件概率 P(A|B) 的定义为什么要求 P(B)>0？", "reference": "条件概率要除以 P(B)，分母为零时该比值没有定义。", "groups": [_group("denominator", "除以 P(B)", "分母"), _group("positive", "P(B)>0", "不能为零", "没有定义")], "source": "openstax-probability-conditional-positive"},
        },
        "statistics": {
            "det": {"questions": ["数值 2 和 5 的权重分别为 2 和 1，求加权平均数。", "按权重 2:1 合并观测值 2、5，所得加权均值是多少？"], "answer_type": "decimal", "reference": "3", "forms": ["3", "3.0"], "vars": [], "source": "openstax-statistics-weighted-mean", "tool": "weighted_mean", "args": {"values": [2, 5], "weights": [2, 1]}},
            "concept": {"question": "一组已排序且样本量为奇数的数据，其中位数由什么位置的观测值决定？", "reference": "由排序后正中间位置的观测值决定。", "groups": [_group("ordered", "排序", "已排序"), _group("middle", "中间位置", "正中间")], "source": "openstax-statistics-median"},
            "explanation": {"question": "为什么 p 值不能解释为原假设为真的概率？", "reference": "p 值是在原假设为真这一条件下观察到当前或更极端数据的概率，不是给假设本身赋概率。", "groups": [_group("conditional", "原假设为真条件下", "假设为真时"), _group("extreme_data", "当前或更极端", "观测数据"), _group("not_hypothesis_probability", "不是原假设为真的概率", "不对假设赋概率")], "source": "openstax-statistics-p-value"},
        },
    },
    "calibration": {
        "algebra": {
            "det": {"questions": ["求方程 7x+14=0 的解。", "若 7x＝-14，则未知量 x 等于多少？"], "answer_type": "equation_solution", "reference": "x=-2", "forms": ["x=-2", "-2", "解为 -2"], "vars": ["x"], "source": "openstax-algebra-linear-equation", "tool": "solve_linear_equation", "args": {"coefficient": 7, "constant": 14, "variable": "x"}},
            "concept": {"question": "方程 ax=b 中 a=0 时，方程为什么要按 b 是否为零分情况讨论？", "reference": "a=0 后方程变为 0=b；b=0 时任意数都是解，b≠0 时无解。", "groups": [_group("reduction", "0=b"), _group("all", "b=0", "任意数", "无穷多解"), _group("none", "b不等于0", "b≠0", "无解")], "source": "openstax-algebra-zero-coefficient"},
            "explanation": {"question": "说明零乘积性质为何能把 uv=0 转化为 u=0 或 v=0。", "reference": "实数中没有非零零因子，因此乘积为零时至少一个因子为零。", "groups": [_group("no_zero_divisor", "没有非零零因子", "非零数的乘积不为零"), _group("factor_zero", "至少一个因子为零", "u=0", "v=0")], "source": "openstax-algebra-zero-product"},
        },
        "calculus": {
            "det": {"questions": ["对函数 g(x)=x^4 求导。", "写出 y=x·x·x·x 关于 x 的导数。"], "answer_type": "symbolic_expression", "reference": "4*x**3", "forms": ["4*x**3", "4x^3"], "vars": ["x"], "source": "openstax-calculus-power-rule", "tool": "differentiate_expression", "args": {"expression": "x^4", "variable": "x", "assumptions": []}},
            "concept": {"question": "为什么导数为零的点只是局部极值的候选点，而不是充分保证？", "reference": "驻点还可能不是极值，例如函数可在该点继续单调。", "groups": [_group("candidate", "候选点", "必要但不充分"), _group("countercase", "不一定是极值", "继续单调")], "source": "openstax-calculus-critical-points"},
            "explanation": {"question": "应用拉格朗日中值定理前，为什么要分别检查闭区间连续和开区间可导？", "reference": "这两项是定理保证存在中值点的前提条件，分别作用在端点包含的闭区间和内部开区间。", "groups": [_group("continuous", "闭区间连续"), _group("differentiable", "开区间可导"), _group("existence", "存在", "中值点", "前提条件")], "source": "openstax-calculus-mvt-conditions"},
        },
        "linear_algebra": {
            "det": {"questions": ["求向量 (3,2) 与 (-1,5) 的内积。", "给定 u=[3，2]、v=[-1，5]，计算二者点积。"], "answer_type": "rational", "reference": "7", "forms": ["7"], "vars": [], "source": "hefferon-linear-algebra-dot-product", "tool": "dot_product", "args": {"left": [3, 2], "right": [-1, 5]}},
            "concept": {"question": "二阶矩阵的行列式 ad-bc 在判断矩阵可逆性时起什么作用？", "reference": "行列式非零当且仅当二阶矩阵可逆。", "groups": [_group("formula", "ad-bc"), _group("invertible", "非零", "可逆", "当且仅当")], "source": "hefferon-linear-algebra-determinant-two-by-two"},
            "explanation": {"question": "为什么两个非零向量互为标量倍数时，它们组成的向量组线性相关？", "reference": "一个向量可由另一个向量的倍数表示，从而存在非全零系数使线性组合为零。", "groups": [_group("multiple", "标量倍数", "倍数表示"), _group("nontrivial", "非全零系数", "线性组合为零")], "source": "hefferon-linear-algebra-scalar-multiple-dependent"},
        },
        "probability": {
            "det": {"questions": ["10 个等可能结果中有 4 个属于事件 B，求 P(B) 的最简分数。", "事件 B 覆盖 10 个等可能基本结果中的 4 个，它发生的概率是多少？"], "answer_type": "rational", "reference": "2/5", "forms": ["2/5", "4/10", "0.4"], "vars": [], "source": "openstax-probability-sample-space", "tool": "finite_uniform_probability", "args": {"favorable_count": 4, "total_count": 10}},
            "concept": {"question": "互斥事件与独立事件为什么不是同一个概念？", "reference": "互斥表示不能同时发生；独立表示一个事件是否发生不改变另一个事件的概率。", "groups": [_group("exclusive", "不能同时发生", "交集为空"), _group("independent", "不改变另一个事件的概率", "独立")], "source": "openstax-probability-mutually-exclusive-independent"},
            "explanation": {"question": "全概率公式为什么要求用于分解样本空间的事件互斥且完备？", "reference": "互斥避免重复计数，完备保证覆盖所有可能情况，再把各分支概率相加。", "groups": [_group("exclusive", "互斥", "避免重复"), _group("exhaustive", "完备", "覆盖所有"), _group("sum", "相加", "分支")], "source": "openstax-probability-total-probability"},
        },
        "statistics": {
            "det": {"questions": ["观测值 1 和 4 的权重为 1 和 2，求加权平均数。", "将数值 1、4 分别按 1、2 的权重求平均，结果是多少？"], "answer_type": "decimal", "reference": "3", "forms": ["3", "3.0"], "vars": [], "source": "openstax-statistics-weighted-mean", "tool": "weighted_mean", "args": {"values": [1, 4], "weights": [1, 2]}},
            "concept": {"question": "第二类错误在假设检验中指什么？", "reference": "第二类错误是原假设实际上为假却未拒绝原假设。", "groups": [_group("false_null", "原假设为假"), _group("not_reject", "未拒绝", "没有拒绝")], "source": "openstax-statistics-type-two-error"},
            "explanation": {"question": "为什么观察到变量之间相关，仍不能只凭相关系数断言因果关系？", "reference": "相关可能来自混杂因素、反向因果或偶然关系，需要额外设计和证据识别因果。", "groups": [_group("not_sufficient", "不能断言因果", "相关不等于因果"), _group("alternatives", "混杂", "反向因果", "偶然"), _group("extra_evidence", "额外证据", "实验设计")], "source": "openstax-statistics-correlation-causation"},
        },
    },
    "protocol_sealed_evaluation": {
        "algebra": {
            "det": {"questions": ["解一元一次方程 6x-18=0。", "一个实数 x 满足 6x＝18；在 x 为有限实数这一冗余条件下，求 x。"], "answer_type": "equation_solution", "reference": "x=3", "forms": ["x=3", "3", "解为 3", "x＝3。"], "vars": ["x"], "source": "openstax-algebra-linear-equation", "tool": "solve_linear_equation", "args": {"coefficient": 6, "constant": -18, "variable": "x"}},
            "concept": {"question": "对一个方程做哪些基本运算通常能保持解集不变？", "reference": "等式两边加减同一式子，或乘除同一个非零量，通常保持解集。", "groups": [_group("add_subtract", "两边加减同一", "同加同减"), _group("multiply_divide", "乘除同一个非零", "非零量")], "source": "openstax-algebra-equivalent-operations"},
            "explanation": {"question": "说明为什么任意实数的平方加上 1 都严格大于零。", "reference": "实数平方非负，再加 1 后至少为 1，因此严格大于零。", "groups": [_group("square_nonnegative", "平方非负", "大于等于零"), _group("add_one", "至少为1", "加上1", "严格大于零")], "source": "openstax-algebra-square-nonnegative"},
        },
        "calculus": {
            "det": {"questions": ["求 h(x)=x^5 的导数。", "把 h(x)=x·x·x·x·x 看作幂函数，写出 h'(x)。"], "answer_type": "symbolic_expression", "reference": "5*x**4", "forms": ["5*x**4", "5x^4"], "vars": ["x"], "source": "openstax-calculus-power-rule", "tool": "differentiate_expression", "args": {"expression": "x^5", "variable": "x", "assumptions": []}},
            "concept": {"question": "罗尔定理除连续、可导条件外，还要求区间两端的函数值满足什么关系？", "reference": "要求两个端点的函数值相等。", "groups": [_group("endpoint_equal", "端点函数值相等", "f(a)=f(b)")], "source": "openstax-calculus-rolle-theorem"},
            "explanation": {"question": "解释函数 f(x)=|x| 为什么在 x=0 处不可导。", "reference": "零点左导数为 -1、右导数为 1，左右导数不相等，因此导数不存在。", "groups": [_group("left", "左导数", "-1"), _group("right", "右导数", "1"), _group("unequal", "不相等", "不可导", "不存在")], "source": "openstax-calculus-absolute-value-corner"},
        },
        "linear_algebra": {
            "det": {"questions": ["计算 (2,-3) 与 (4,1) 的内积。", "向量 u=[2，-3]、v=[4，1]，请给出 u·v 的精确值。"], "answer_type": "rational", "reference": "5", "forms": ["5"], "vars": [], "source": "hefferon-linear-algebra-dot-product", "tool": "dot_product", "args": {"left": [2, -3], "right": [4, 1]}},
            "concept": {"question": "对从 n 维空间出发的线性映射，秩与零化度满足什么维数关系？", "reference": "秩加零化度等于定义域维数 n。", "groups": [_group("rank_nullity", "秩加零化度", "rank+nullity"), _group("domain_dimension", "定义域维数", "等于n")], "source": "hefferon-linear-algebra-rank-nullity"},
            "explanation": {"question": "为什么可逆方阵的列向量必定线性无关？", "reference": "若列向量有非平凡线性组合为零，则 Ax=0 有非零解，与可逆矩阵零空间只有零向量矛盾。", "groups": [_group("homogeneous", "Ax=0", "齐次方程"), _group("only_zero", "只有零解", "零空间只有零向量"), _group("contradiction", "非零解", "矛盾", "线性无关")], "source": "hefferon-linear-algebra-invertible-columns"},
        },
        "probability": {
            "det": {"questions": ["一个等可能试验有 12 个基本结果，事件 C 含 5 个结果，求 P(C)。", "从 12 个机会相同的结果中选出事件 C 的 5 个有利结果，C 的概率是多少？"], "answer_type": "rational", "reference": "5/12", "forms": ["5/12"], "vars": [], "source": "openstax-probability-sample-space", "tool": "finite_uniform_probability", "args": {"favorable_count": 5, "total_count": 12}},
            "concept": {"question": "必然事件在一个概率模型中的概率是多少？", "reference": "必然事件的概率为 1。", "groups": [_group("certain", "必然事件"), _group("one", "概率为1", "等于1")], "source": "openstax-probability-certain-event"},
            "explanation": {"question": "为什么连续型随机变量取某个指定单点值的概率通常为零，但区间概率仍可为正？", "reference": "连续分布的概率由密度在区间上的积分给出，单点区间长度为零，而正长度区间的积分可以为正。", "groups": [_group("single_zero", "单点概率为零", "长度为零"), _group("integral", "密度", "积分"), _group("interval_positive", "区间概率", "可以为正")], "source": "openstax-probability-continuous-point"},
        },
        "statistics": {
            "det": {"questions": ["观测值 2、8 的权重分别为 3、1，计算加权平均数。", "以 3:1 的权重对 2 和 8 求加权均值，请用小数表示。"], "answer_type": "decimal", "reference": "3.5", "forms": ["3.5", "7/2"], "vars": [], "source": "openstax-statistics-weighted-mean", "tool": "weighted_mean", "args": {"values": [2, 8], "weights": [3, 1]}},
            "concept": {"question": "95% 置信水平应当怎样用重复抽样中的区间覆盖率来解释？", "reference": "重复使用同一构造程序时，长期约 95% 的区间覆盖真实参数。", "groups": [_group("repeated", "重复抽样", "重复使用"), _group("coverage", "95%", "覆盖真实参数", "长期")], "source": "openstax-statistics-confidence-coverage"},
            "explanation": {"question": "在显著性水平 α 下，第一类错误概率与 α 有什么关系？", "reference": "当原假设为真时错误拒绝它是第一类错误，检验设计把这种错误概率控制在 α。", "groups": [_group("true_null", "原假设为真"), _group("reject", "错误拒绝", "拒绝原假设"), _group("alpha", "控制在α", "显著性水平")], "source": "openstax-statistics-type-one-error"},
        },
    },
}


def _record(split: str, topic: str, number: int, kind: str, spec: dict[str, Any]) -> dict[str, Any]:
    prefix = SPLIT_PREFIX[split]
    task_id = f"s5-{prefix}-{topic}-{number:02d}"
    family = f"s5-{prefix}-{topic}-" + ("det-pair" if kind == "deterministic" else kind)
    source_id = spec["source"]
    common = {
        "task_id": task_id,
        "split": split,
        "topic": topic,
        "task_type": kind,
        "question": spec["question"],
        "answer_type": spec.get("answer_type", "concept"),
        "allowed_variables": spec.get("vars", []),
        "task_family": family,
        "source_note": SOURCE_NOTE,
        "reference_value": spec["reference"],
        "evaluation_method": spec.get("answer_type", "concept_groups"),
        "absolute_tolerance": "0",
        "concept_groups": spec.get("groups", []),
        "accepted_surface_forms": spec.get("forms", [spec["reference"]]),
        "expected_source_ids": [source_id],
        "expected_evidence_unit_ids": [f"{source_id}#u1", f"{source_id}#u2"],
        "tool_contract": None,
        "robustness_pair_id": None,
        "pair_role": "not_applicable",
    }
    return common


def build_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for split, topics in SPECS.items():
        prefix = SPLIT_PREFIX[split]
        for topic, specs in topics.items():
            deterministic = specs["det"]
            pair_id = f"s5-{prefix}-{topic}-pair-01"
            for offset, role in enumerate(("original", "variant"), start=1):
                spec = dict(deterministic)
                spec["question"] = deterministic["questions"][offset - 1]
                task = _record(split, topic, offset, "deterministic", spec)
                task["robustness_pair_id"] = pair_id
                task["pair_role"] = role
                task["tool_contract"] = {
                    "task_id": task["task_id"],
                    "tool_applicable": True,
                    "tool_name": deterministic["tool"],
                    "tool_args": deterministic["args"],
                    "expected_evidence_kind": (
                        "symbolic_exact" if topic in {"algebra", "calculus"} else "numeric_exact"
                    ),
                    "design_note": "我为该确定性题冻结了一个白名单工具；模型不能改变工具或参数。",
                }
                records.append(task)
            records.append(_record(split, topic, 3, "concept", specs["concept"]))
            records.append(_record(split, topic, 4, "explanation", specs["explanation"]))
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    records = build_records()
    _write_jsonl(DEFAULT_DATA_PATH, records)
    for split, prefix in SPLIT_PREFIX.items():
        _write_jsonl(
            PROJECT_ROOT / "data" / "splits" / f"math_tasks_v3_{prefix}.jsonl",
            [record for record in records if record["split"] == split],
        )
    validation = load_and_validate_tasks()
    if validation.errors:
        raise ValueError("阶段五数据生成后未通过校验：" + "；".join(validation.errors))
    print("已生成并校验 60 条阶段五自编任务，三个集合各 20 条。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
