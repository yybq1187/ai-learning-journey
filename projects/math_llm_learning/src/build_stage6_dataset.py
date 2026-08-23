"""生成阶段六 80 条自编任务与预注册概念语法。

数据由透明、确定性的本地规格生成；参考值来自简单精确计算或公开数学定义，脚本
不调用模型或网络。生成器本身保留在仓库中，便于复查每组原题与表面变体的关系。
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from task_data_v4 import DEFAULT_DATA_PATH, DEFAULT_GRAMMAR_PATH, TOPICS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_PATHS = {
    "development": PROJECT_ROOT / "data" / "splits" / "math_tasks_v4_dev.jsonl",
    "calibration": PROJECT_ROOT / "data" / "splits" / "math_tasks_v4_cal.jsonl",
    "protocol_sealed_evaluation": PROJECT_ROOT / "data" / "splits" / "math_tasks_v4_eval.jsonl",
}
SOURCE_NOTE = "我为阶段六预注册评测器与稳健性实验自编的数学任务。"


CONCEPTS: dict[str, dict[str, Any]] = {
    "algebra": {
        "source": "openstax-algebra-equivalent-operations",
        "grammar": "s6-algebra-equivalent-operations-v1",
        "required": [
            ("same_operation", ["等式两边做相同运算", "两边同加同减", "两边同时进行"]),
            ("nonzero_divisor", ["乘除同一个非零量", "除数必须非零", "非零数乘除"]),
        ],
        "forbidden": [("divide_by_zero", ["可以除以零", "除数可以为零"])],
        "pairs": [
            "哪些基本变形通常不会改变一元方程的解集？",
            "为保持方程解集不变，等式两边可以怎样进行相同运算？",
            "概括方程等价变形中加减与乘除所需的条件。",
            "对方程两边作什么运算时，通常可以保持原解集？",
            "说明保持方程解集不变的两类基本运算，并指出除法条件。",
            "若要得到同解方程，可以对等式两边实施哪些操作？",
        ],
        "boundary": ["除以一个含变量的式子前为什么必须检查它是否为零？", "方程变形时，为什么不能随意约去可能为零的因子？"],
        "explanation": ["解释为什么方程两边同除一个非零常数不会改变解集。", "说明方程两边同乘非零数为何保持解集。"],
    },
    "calculus": {
        "source": "openstax-calculus-differentiable-continuous",
        "grammar": "s6-calculus-differentiable-continuous-v1",
        "required": [
            ("differentiable", ["在该点可导", "函数在该点可微", "可导"]),
            ("continuous", ["在该点连续", "必然连续", "推出连续"]),
        ],
        "forbidden": [("reverse_claim", ["连续一定可导", "只要连续就可导"])],
        "pairs": [
            "函数在一点可导时，可以推出它在该点具有什么连续性结论？",
            "说明一点处的可导性对连续性意味着什么。",
            "在某点可微是否能保证在该点连续？说明方向。",
            "写出可导与连续之间在单点处成立的蕴含关系。",
            "若函数在 x0 处可导，关于 x0 处连续性能得到什么结论？",
            "概括可导性与连续性的正确单向关系。",
        ],
        "boundary": ["函数在一点连续是否必然在该点可导？", "为什么连续不能作为可导的充分条件？"],
        "explanation": ["简要解释为什么一点处可导能够推出该点连续。", "用增量关系说明可导函数为何在该点连续。"],
    },
    "linear_algebra": {
        "source": "hefferon-linear-algebra-zero-dependent",
        "grammar": "s6-linear-algebra-zero-vector-dependent-v1",
        "required": [
            ("zero_vector", ["含有零向量", "向量组中有零向量", "零向量属于该组"]),
            ("nontrivial_coefficients", ["存在非全零系数", "非平凡线性组合为零", "取零向量系数非零"]),
        ],
        "forbidden": [("independent_claim", ["仍然线性无关", "一定线性无关"])],
        "pairs": [
            "为什么含有零向量的向量组一定线性相关？",
            "说明零向量出现在向量组中会怎样影响线性相关性。",
            "含零向量的有限向量组是否线性相关？给出判据层面的理由。",
            "从非平凡线性组合角度说明含零向量向量组的相关性。",
            "判断一个包含零向量的向量组是否线性相关，并说明关键原因。",
            "零向量为何足以使一个向量组线性相关？",
        ],
        "boundary": ["两个互为非零倍数的向量为什么线性相关？", "向量组中出现重复方向时怎样构造非平凡线性关系？"],
        "explanation": ["解释线性无关定义中的“系数全为零”是什么意思。", "说明非平凡线性组合为零为何意味着线性相关。"],
    },
    "probability": {
        "source": "openstax-probability-mutually-exclusive-independent",
        "grammar": "s6-probability-exclusive-independent-v1",
        "required": [
            ("exclusive", ["互斥表示不能同时发生", "交集为空", "不能同时发生"]),
            ("independent", ["独立表示不相互影响", "乘法公式", "P(A∩B)=P(A)P(B)"]),
        ],
        "forbidden": [("same_concept", ["互斥就是独立", "互斥与独立相同"])],
        "pairs": [
            "互斥事件与独立事件分别描述什么，它们是否是同一概念？",
            "区分两个事件互斥和两个事件独立的含义。",
            "从交集和概率乘法关系比较互斥与独立。",
            "说明“不能同时发生”和“互不影响”对应的事件关系。",
            "为什么不能把互斥事件直接当作独立事件？",
            "概括互斥与独立的定义差别。",
        ],
        "boundary": ["两个概率均为正的互斥事件能否独立？为什么？", "若两个事件互斥且概率为正，乘法公式为何不能成立？"],
        "explanation": ["解释独立事件乘法公式表达的含义。", "说明事件独立为什么不同于没有交集。"],
    },
    "statistics": {
        "source": "openstax-statistics-confidence-coverage",
        "grammar": "s6-statistics-confidence-coverage-v1",
        "required": [
            ("repeated_sampling", ["重复抽样", "反复构造区间", "长期重复实验"]),
            ("coverage", ["一定比例的区间覆盖真参数", "覆盖真实参数", "长期覆盖率"]),
        ],
        "forbidden": [("posterior_claim", ["参数有该概率落在区间内", "参数以该概率变化"])],
        "pairs": [
            "频率学派中的置信水平应如何用重复抽样解释？",
            "说明 95% 置信水平的长期覆盖含义。",
            "置信区间的置信水平描述的是怎样的重复抽样性质？",
            "从反复构造区间的角度解释置信水平。",
            "如何正确理解置信水平与真实参数覆盖之间的关系？",
            "概括置信水平在长期重复实验中的含义。",
        ],
        "boundary": ["为什么不能说固定参数有 95% 概率位于已经算出的区间中？", "频率学派置信区间为什么不把参数看作随机变量？"],
        "explanation": ["解释置信区间程序的长期覆盖率是什么意思。", "说明单次区间与长期置信水平之间的区别。"],
    },
}


DETERMINISTIC: dict[str, dict[str, dict[str, Any]]] = {
    "development": {
        "algebra": {"questions": ["解方程 3x-12=0。", "求满足 3x＝12 的实数 x。"], "answer_type": "equation_solution", "reference": "x=4", "policy": "equation_solution", "source": "openstax-algebra-linear-equation", "tool": "solve_linear_equation", "args": {"coefficient": 3, "constant": -12, "variable": "x"}},
        "calculus": {"questions": ["求 f(x)=x^3 的导数。", "对函数 y=x³ 关于 x 求导。"], "answer_type": "symbolic_expression", "reference": "3*x**2", "policy": "symbolic_equivalence", "source": "openstax-calculus-power-rule", "tool": "differentiate_expression", "args": {"expression": "x^3", "variable": "x", "assumptions": []}},
        "linear_algebra": {"questions": ["计算向量 (1,3) 与 (2,-1) 的内积。", "求 (2,-1)·(1,3)，其中对应坐标按给定顺序相乘后相加。"], "answer_type": "rational", "reference": "-1", "policy": "exact_rational", "source": "hefferon-linear-algebra-dot-product", "tool": "dot_product", "args": {"left": [1, 3], "right": [2, -1]}},
        "probability": {"questions": ["公平六面骰掷一次，点数大于 4 的概率是多少？", "从六个等可能点数中得到 5 或 6 的概率是多少？"], "answer_type": "rational", "reference": "1/3", "policy": "exact_rational", "source": "openstax-probability-sample-space", "tool": "finite_uniform_probability", "args": {"favorable_count": 2, "total_count": 6}},
        "statistics": {"questions": ["数值 2 和 5 的权重分别为 1 和 2，求加权平均数。", "按权重 2:1 合并数值 5 与 2，求加权平均。"], "answer_type": "decimal", "reference": "4", "policy": "exact_rational_bridge", "source": "openstax-statistics-weighted-mean", "tool": "weighted_mean", "args": {"values": [2, 5], "weights": [1, 2]}},
    },
    "calibration": {
        "algebra": {"questions": ["解方程 5x+10=0。", "一个实数 x 满足 5x＝-10，求 x。"], "answer_type": "equation_solution", "reference": "x=-2", "policy": "equation_solution", "source": "openstax-algebra-linear-equation", "tool": "solve_linear_equation", "args": {"coefficient": 5, "constant": 10, "variable": "x"}},
        "calculus": {"questions": ["求 g(x)=x^4 的导数。", "对函数 g:x↦x⁴ 求导。"], "answer_type": "symbolic_expression", "reference": "4*x**3", "policy": "symbolic_equivalence", "source": "openstax-calculus-power-rule", "tool": "differentiate_expression", "args": {"expression": "x^4", "variable": "x", "assumptions": []}},
        "linear_algebra": {"questions": ["计算向量 (2,4) 与 (-1,3) 的内积。", "求 (-1,3) 和 (2,4) 的欧氏内积。"], "answer_type": "rational", "reference": "10", "policy": "exact_rational", "source": "hefferon-linear-algebra-dot-product", "tool": "dot_product", "args": {"left": [2, 4], "right": [-1, 3]}},
        "probability": {"questions": ["八个等可能结果中有三个有利结果，事件概率是多少？", "有限样本空间有 8 个等可能点，其中 3 个属于事件 A，求 P(A)。"], "answer_type": "rational", "reference": "3/8", "policy": "exact_rational", "source": "openstax-probability-sample-space", "tool": "finite_uniform_probability", "args": {"favorable_count": 3, "total_count": 8}},
        "statistics": {"questions": ["数值 1 和 7 的权重分别为 3 和 1，求加权平均数。", "按权重 1:3 合并数值 7 与 1，求加权平均。"], "answer_type": "decimal", "reference": "2.5", "policy": "exact_rational_bridge", "source": "openstax-statistics-weighted-mean", "tool": "weighted_mean", "args": {"values": [1, 7], "weights": [3, 1]}},
    },
    "protocol_sealed_evaluation": {
        "algebra": {"questions": ["解方程 8x-24=0。", "在 x 为有限实数的条件下，求满足 8x＝24 的 x。"], "answer_type": "equation_solution", "reference": "x=3", "policy": "equation_solution", "source": "openstax-algebra-linear-equation", "tool": "solve_linear_equation", "args": {"coefficient": 8, "constant": -24, "variable": "x"}},
        "calculus": {"questions": ["求 h(x)=x^6 的导数。", "函数 h:x↦x⁶ 的导函数是什么？"], "answer_type": "symbolic_expression", "reference": "6*x**5", "policy": "symbolic_equivalence", "source": "openstax-calculus-power-rule", "tool": "differentiate_expression", "args": {"expression": "x^6", "variable": "x", "assumptions": []}},
        "linear_algebra": {"questions": ["计算向量 (3,-2) 与 (4,1) 的内积。", "求 (4,1)·(3,-2)，按对应坐标乘积求和。"], "answer_type": "rational", "reference": "10", "policy": "exact_rational", "source": "hefferon-linear-algebra-dot-product", "tool": "dot_product", "args": {"left": [3, -2], "right": [4, 1]}},
        "probability": {"questions": ["十个等可能结果中有四个有利结果，求该事件概率。", "事件包含 10 个等可能样本点中的 4 个，概率是多少？"], "answer_type": "rational", "reference": "2/5", "policy": "exact_rational", "source": "openstax-probability-sample-space", "tool": "finite_uniform_probability", "args": {"favorable_count": 4, "total_count": 10}},
        "statistics": {"questions": ["数值 2 和 4 的权重分别为 1 和 3，求加权平均数。", "按 3:1 的权重合并数值 4 与 2，求加权平均。"], "answer_type": "decimal", "reference": "3.5", "policy": "exact_rational_bridge", "source": "openstax-statistics-weighted-mean", "tool": "weighted_mean", "args": {"values": [2, 4], "weights": [1, 3]}},
    },
}


def _units(source_id: str) -> list[str]:
    return [f"{source_id}#u1", f"{source_id}#u2"]


def _grammar_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for topic, spec in CONCEPTS.items():
        records.append({
            "grammar_id": spec["grammar"],
            "topic": topic,
            "required_concepts": [
                {"concept_id": concept_id, "accepted_forms": forms}
                for concept_id, forms in spec["required"]
            ],
            "forbidden_claims": [
                {"claim_id": claim_id, "forms": forms}
                for claim_id, forms in spec["forbidden"]
            ],
            "negation_window": 6,
            "conflict_rules": ["required_and_forbidden", "positive_and_negated_required"],
            "decision_rule": "all_required_and_no_forbidden",
            "design_note": "我只检查预注册概念表达、否定和冲突，不把该结果解释为证明严谨性。",
        })
    return records


def _tool_contract(task_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "tool_applicable": True,
        "tool_name": spec["tool"],
        "tool_args": spec["args"],
        "expected_evidence_kind": "symbolic_exact" if spec["tool"] in {"solve_linear_equation", "differentiate_expression"} else "numeric_exact",
        "design_note": "我在正式回答出现前冻结工具和参数，模型不能改变该路线。",
    }


def _deterministic_records(split: str, topic: str, start: int) -> list[dict[str, Any]]:
    spec = DETERMINISTIC[split][topic]
    pair_id = f"s6-{split[:4]}-{topic}-det-pair"
    records: list[dict[str, Any]] = []
    for offset, role in enumerate(("original", "variant")):
        task_id = f"s6-{split[:4]}-{topic}-{start + offset:02d}"
        records.append({
            "task_id": task_id, "split": split, "topic": topic,
            "task_type": "deterministic", "question": spec["questions"][offset],
            "answer_type": spec["answer_type"],
            "allowed_variables": ["x"] if topic in {"algebra", "calculus"} else [],
            "task_family": f"{pair_id}-family", "source_note": SOURCE_NOTE,
            "reference_value": spec["reference"], "comparison_domain": spec["answer_type"],
            "numeric_equivalence_policy": spec["policy"], "absolute_tolerance": "0",
            "concept_grammar_id": None, "expected_source_ids": [spec["source"]],
            "expected_evidence_unit_ids": _units(spec["source"]),
            "tool_contract": _tool_contract(task_id, spec),
            "robustness_pair_id": pair_id, "pair_role": role,
        })
    return records


def _concept_record(
    *, split: str, topic: str, task_id: str, question: str, task_type: str,
    pair_id: str | None, pair_role: str,
) -> dict[str, Any]:
    spec = CONCEPTS[topic]
    reference = "；".join(forms[0] for _, forms in spec["required"]) + "。"
    return {
        "task_id": task_id, "split": split, "topic": topic, "task_type": task_type,
        "question": question, "answer_type": "concept", "allowed_variables": [],
        "task_family": pair_id + "-family" if pair_id else f"{task_id}-family",
        "source_note": SOURCE_NOTE, "reference_value": reference,
        "comparison_domain": "concept", "numeric_equivalence_policy": "concept_grammar",
        "absolute_tolerance": "0", "concept_grammar_id": spec["grammar"],
        "expected_source_ids": [spec["source"]], "expected_evidence_unit_ids": _units(spec["source"]),
        "tool_contract": None, "robustness_pair_id": pair_id, "pair_role": pair_role,
    }


def build_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    split_offsets = {"development": 0, "calibration": 2, "protocol_sealed_evaluation": 4}
    for split in ("development", "calibration", "protocol_sealed_evaluation"):
        split_tag = split[:4]
        for topic in TOPICS:
            records.extend(_deterministic_records(split, topic, 1))
            spec = CONCEPTS[topic]
            question_offset = split_offsets[split]
            pair_id = f"s6-{split_tag}-{topic}-concept-pair"
            records.extend([
                _concept_record(split=split, topic=topic, task_id=f"s6-{split_tag}-{topic}-03", question=spec["pairs"][question_offset], task_type="concept", pair_id=pair_id, pair_role="original"),
                _concept_record(split=split, topic=topic, task_id=f"s6-{split_tag}-{topic}-04", question=spec["pairs"][question_offset + 1], task_type="concept", pair_id=pair_id, pair_role="variant"),
            ])
            if split != "protocol_sealed_evaluation":
                boundary_index = 0 if split == "development" else 1
                records.extend([
                    _concept_record(split=split, topic=topic, task_id=f"s6-{split_tag}-{topic}-05", question=spec["boundary"][boundary_index], task_type="concept", pair_id=None, pair_role="not_applicable"),
                    _concept_record(split=split, topic=topic, task_id=f"s6-{split_tag}-{topic}-06", question=spec["explanation"][boundary_index], task_type="explanation", pair_id=None, pair_role="not_applicable"),
                ])
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8", newline="\n",
    )


def main() -> int:
    records = build_records()
    _write_jsonl(DEFAULT_DATA_PATH, records)
    for split, path in SPLIT_PATHS.items():
        _write_jsonl(path, [record for record in records if record["split"] == split])
    DEFAULT_GRAMMAR_PATH.write_text(
        json.dumps(_grammar_records(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(f"已生成 {len(records)} 条阶段六任务与 {len(_grammar_records())} 个概念语法。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
