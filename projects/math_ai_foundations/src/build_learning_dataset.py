"""用透明的题目模板生成 100 条阶段一学习数据。

模板让源数据保持紧凑且便于检查。每个题目家族包含四个数值或表述变体；
``split_tasks.py`` 会让同一家族完整进入同一个数据集，避免相近题目跨集合泄漏。
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "sample" / "math_tasks_sample.jsonl"
SOURCE_NOTE = "我为阶段一编写的学习样例"


def _format_fraction(numerator: int, denominator: int) -> str:
    """把有理数写成约分后的整数或分数，避免浮点数近似影响精确答案。"""
    value = Fraction(numerator, denominator)
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _exact(topic: str, family: str, subtopic: str, difficulty: str, question: str, answer: str) -> dict[str, Any]:
    """构造一条规范化后可以精确比较答案的计算题。"""
    return {
        "topic": topic,
        "template_family": family,
        "subtopic": subtopic,
        "difficulty": difficulty,
        "question_type": "calculation",
        "question": question,
        "answer_format": "short_text",
        "verifier_type": "exact_value",
        "source_note": SOURCE_NOTE,
        "reference_answer": answer,
        "answer_kind": "exact",
        # 精确答案没有概念清单；为它人为添加关键词会混淆两种验证逻辑。
        "required_keywords": [],
    }


def _rubric(topic: str, family: str, subtopic: str, difficulty: str, question: str, answer: str, keywords: list[str]) -> dict[str, Any]:
    """构造一条使用少量、透明关键词规则的解释题。"""
    return {
        "topic": topic,
        "template_family": family,
        "subtopic": subtopic,
        "difficulty": difficulty,
        "question_type": "concept_explanation",
        "question": question,
        "answer_format": "short_explanation",
        "verifier_type": "rubric",
        "source_note": SOURCE_NOTE,
        "reference_answer": answer,
        "answer_kind": "keyword_rubric",
        # 关键词 rubric 只能说明概念覆盖情况，不能证明数学推理本身正确。
        "required_keywords": keywords,
    }


def build_records() -> list[dict[str, Any]]:
    """返回五个主题、每主题五个家族、每家族四个变体，共 100 条记录。"""
    records: list[dict[str, Any]] = []

    # 每个循环都为五个主题各加入同一模板家族的四个变体。固定家族大小，
    # 才能在后续稳定得到每类 12/4/4 的 family-aware 划分。
    for a, b in ((2, 3), (3, 5), (4, 7), (5, 9)):
        records.append(_exact("algebra", "algebra-linear", "linear_equation", "easy", f"解方程 {a}x={a*b}。", f"x={b}"))
        records.append(_exact("calculus", "calculus-derivative", "derivative", "easy", f"求 f(x)=x^{a} 的导数。", f"{a}x^{a-1}"))
        records.append(_exact("linear_algebra", "linear-diagonal", "diagonal_matrix", "easy", f"对角矩阵 diag({a}, {b}, -1) 的迹是多少？", str(a+b-1)))
        records.append(_exact("probability", "probability-dice", "dice_probability", "easy", f"掷一枚公平 {a+2} 面骰子，掷出 1 的概率是多少？", f"1/{a+2}"))
        records.append(_exact("statistics", "statistics-mean", "arithmetic_mean", "easy", f"样本 {a}、{b}、{a+b} 的算术平均数是多少？", _format_fraction(2*a+2*b, 3)))
    for root in (2, 3, 4, 5):
        records.append(_exact("algebra", "algebra-factor", "factorization", "medium", f"将 x^2-{root*root} 分解为实系数一次因子的乘积。", f"(x-{root})(x+{root})"))
        records.append(_exact("calculus", "calculus-integral", "definite_integral", "medium", f"计算积分从 0 到 1 的 ∫ x^{root} dx。", f"1/{root+1}"))
        records.append(_exact("linear_algebra", "linear-rank", "matrix_rank", "medium", f"一个 {root}×{root} 矩阵的所有行都相同，它的秩最多是多少？", "1"))
        records.append(_exact("probability", "probability-expectation", "discrete_expectation", "medium", f"均匀随机变量取值 1 到 {root}，它的数学期望是多少？", _format_fraction(root+1, 2)))
        records.append(_exact("statistics", "statistics-variance", "population_variance", "medium", f"数据 0、{root} 的总体方差是多少？", _format_fraction(root*root, 4)))
    for slope, intercept in ((2, 1), (3, -2), (4, 5), (5, -1)):
        inverse = f"(x-{intercept})/{slope}" if intercept >= 0 else f"(x+{-intercept})/{slope}"
        records.append(_exact("algebra", "algebra-inverse", "function_inverse", "medium", f"函数 f(x)={slope}x+({intercept}) 的反函数是什么？", inverse))
        records.append(_exact("calculus", "calculus-limit", "basic_limit", "medium", f"计算极限 lim(x→0) sin({slope}x)/x。", str(slope)))
        records.append(_exact("linear_algebra", "linear-eigenvalue", "eigenvalue", "medium", f"对角矩阵 diag({slope}, {intercept}, 0) 的特征值集合是什么？", f"{{{slope},{intercept},0}}"))
        records.append(_exact("probability", "probability-coin", "binomial_probability", "medium", f"连续抛掷 {slope} 枚公平硬币，全部为正面的概率是多少？", f"1/{2**slope}"))
        records.append(_exact("statistics", "statistics-standardize", "standardization", "medium", f"若均值为 {intercept}、标准差为 {slope}，观测值 {intercept+slope} 的 z 分数是多少？", "1"))
    for n in (2, 3, 4, 5):
        records.append(_exact("algebra", "algebra-quadratic", "quadratic_roots", "hard", f"方程 x^2-{n+1}x+{n}=0 的两个根是什么？", f"{{1,{n}}}"))
        records.append(_exact("calculus", "calculus-second-derivative", "second_derivative", "hard", f"求 f(x)=x^{n+1} 的二阶导数。", f"{n*(n+1)}x^{n-1}"))
        records.append(_exact("linear_algebra", "linear-dimension", "dimension", "hard", f"R^{n} 的标准基包含多少个向量？", str(n)))
        records.append(_exact("probability", "probability-conditional", "conditional_probability", "hard", f"袋中有 {n} 个红球和 {n} 个蓝球。已知第一次取到红球，第二次取到蓝球的条件概率是多少？", f"{n}/{2*n-1}"))
        records.append(_exact("statistics", "statistics-normal", "normal_distribution", "hard", f"一个正态分布的均值为 {n}、方差为 {n*n}，它的标准差是多少？", str(n)))
    # 每个主题的第五个家族用于练习解释题检查。关键词数量有意保持很少，
    # 这样可以直接看见这种简单 rubric 的能力边界。
    rubric_variants = {
        "algebra": ("algebra-positivity", "inequality", [
            "对任意实数 x，解释为什么 x^2+1>0。",
            "说明为什么实数 x 总满足 x^2+2 为正。",
            "从平方的非负性出发，解释 x^2+3>0。",
            "为什么 x^2+4 不可能等于或小于 0？",
        ], "平方项非负，常数为正，所以和为正。", ["非负", "正"]),
        "calculus": ("calculus-mvt", "mean_value_theorem", [
            "说明拉格朗日中值定理需要的两个基本条件。",
            "使用拉格朗日中值定理前，需要检查函数满足哪些条件？",
            "拉格朗日中值定理对闭区间和开区间分别有什么要求？",
            "写出应用拉格朗日中值定理时需要确认的连续性与可导性条件。",
        ], "函数在闭区间连续且在开区间可导。", ["连续", "可导"]),
        "linear_algebra": ("linear-independence", "linear_independence", [
            "解释为什么包含零向量的向量组线性相关。",
            "一个向量组含有零向量时，为什么它不可能线性无关？",
            "怎样利用非零系数说明含零向量的向量组线性相关？",
            "从线性组合的定义解释零向量为何会导致向量组线性相关。",
        ], "零向量可取非零系数而线性组合仍为零。", ["零向量", "非零系数"]),
        "probability": ("probability-independence", "independence", [
            "解释独立事件 A、B 同时发生的概率公式。",
            "事件 A 与 B 独立时，它们的联合概率怎样计算？",
            "为什么独立事件的交事件概率可以写成两个概率的乘积？",
            "写出独立事件 A、B 的乘法公式，并说明其中的关系。",
        ], "独立时联合概率等于两个边缘概率的乘积。", ["独立", "乘积"]),
        "statistics": ("statistics-significance", "hypothesis_testing", [
            "解释显著性水平 α 与第一类错误的关系。",
            "假设检验中的显著性水平怎样限制第一类错误？",
            "为什么显著性水平可以理解为第一类错误概率的控制界限？",
            "说明设定 α 时，我控制的是哪一类错误及其什么量。",
        ], "显著性水平限制第一类错误概率。", ["第一类错误", "概率"]),
    }
    for topic, (family, subtopic, prompts, answer, keywords) in rubric_variants.items():
        for prompt in prompts:
            records.append(_rubric(topic, family, subtopic, "hard", prompt, answer, keywords))

    # 上面按主题交错追加记录；这里统一排序并分配稳定 ID，方便比较多次生成的报告与测试结果。
    topic_order = ["algebra", "calculus", "linear_algebra", "probability", "statistics"]
    records.sort(key=lambda record: (topic_order.index(record["topic"]), record["template_family"], record["question"]))
    for index, record in enumerate(records, start=1):
        record["id"] = f"math-{index:03d}"
    return records


def write_dataset(destination: Path = DEFAULT_DESTINATION) -> list[dict[str, Any]]:
    """生成数据并写成 UTF-8 JSONL；返回记录便于脚本和测试继续使用。"""
    records = build_records()
    if len(records) != 100:
        raise ValueError(f"Expected 100 records, received {len(records)}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8", newline="\n")
    return records


if __name__ == "__main__":
    written = write_dataset()
    print(f"Wrote {len(written)} Stage 1 learning tasks to {DEFAULT_DESTINATION}")
