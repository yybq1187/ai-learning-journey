"""阶段四白名单数学工具与公开证据结构。

工具只接受程序预先冻结的结构化参数，不接收模型生成的 Python 代码，也不使用
``eval``。我把输入校验、执行和错误记录放在同一边界内，便于区分“工具算错”与
“输入不属于工具能力范围”。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Literal

import sympy
from sympy.parsing.sympy_parser import convert_xor, parse_expr, standard_transformations


ToolStatus = Literal["success", "validation_error", "execution_error"]
ALLOWED_TOOLS = {
    "solve_linear_equation",
    "differentiate_expression",
    "dot_product",
    "finite_uniform_probability",
    "weighted_mean",
}
MAX_ABSOLUTE_NUMBER = 10**9
MAX_VECTOR_LENGTH = 20
TRANSFORMATIONS = standard_transformations + (convert_xor,)


@dataclass(frozen=True)
class ToolEvidence:
    """保存一次确定性工具执行的可公开证据。"""

    evidence_id: str
    task_id: str
    tool_name: str
    status: ToolStatus
    normalized_input: dict[str, Any]
    result_text: str | None
    result_value: str | None
    assumptions: list[str]
    latency_ms: int
    error_type: str | None
    sanitized_error: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _evidence_id(task_id: str, tool_name: str, tool_args: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"task_id": task_id, "tool_name": tool_name, "tool_args": tool_args},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"tool-{task_id}-{digest}"


def _fraction(value: Any, field: str) -> Fraction:
    """只接受有限、短小的整数或十进制/分数字符串。"""
    if isinstance(value, bool):
        raise ValueError(f"{field} 不能是布尔值。")
    if isinstance(value, int):
        result = Fraction(value)
    elif isinstance(value, str) and re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:/[+-]?\d+)?", value):
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            if "." in numerator or "." in denominator:
                raise ValueError(f"{field} 的分数必须使用整数分子和分母。")
            if int(denominator) == 0:
                raise ValueError(f"{field} 的分母不能为零。")
            result = Fraction(int(numerator), int(denominator))
        else:
            result = Fraction(value)
    else:
        raise ValueError(f"{field} 必须是整数或有限十进制/分数字符串。")
    if abs(result) > MAX_ABSOLUTE_NUMBER:
        raise ValueError(f"{field} 超过工具允许的数值范围。")
    return result


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _require_exact_fields(args: dict[str, Any], expected: set[str]) -> None:
    if not isinstance(args, dict):
        raise ValueError("tool_args 必须是 JSON 对象。")
    missing = sorted(expected - set(args))
    extra = sorted(set(args) - expected)
    if missing:
        raise ValueError("工具参数缺少字段：" + "、".join(missing) + "。")
    if extra:
        raise ValueError("工具参数包含未定义字段：" + "、".join(extra) + "。")


def _linear(args: dict[str, Any]) -> tuple[dict[str, Any], str, str, list[str]]:
    _require_exact_fields(args, {"coefficient", "constant", "variable"})
    coefficient = _fraction(args["coefficient"], "coefficient")
    constant = _fraction(args["constant"], "constant")
    variable = args["variable"]
    if not isinstance(variable, str) or re.fullmatch(r"[A-Za-z]", variable) is None:
        raise ValueError("variable 必须是单个英文字母。")
    if coefficient == 0:
        raise ValueError("一元一次方程的 coefficient 不能为零。")
    solution = -constant / coefficient
    value = f"{variable}={_fraction_text(solution)}"
    normalized = {
        "coefficient": _fraction_text(coefficient),
        "constant": _fraction_text(constant),
        "variable": variable,
    }
    return normalized, f"由 a·{variable}+b=0 得 {value}。", value, ["coefficient 非零"]


def _restricted_expression(expression: Any, variable: Any, positive: bool) -> tuple[sympy.Expr, sympy.Symbol]:
    if not isinstance(expression, str) or not expression or len(expression) > 80:
        raise ValueError("expression 必须是长度不超过 80 的非空字符串。")
    if not isinstance(variable, str) or re.fullmatch(r"[A-Za-z]", variable) is None:
        raise ValueError("variable 必须是单个英文字母。")
    if "__" in expression or not re.fullmatch(r"[0-9A-Za-z_+\-*/^().]+", expression):
        raise ValueError("expression 包含白名单之外的字符。")
    names = set(re.findall(r"[A-Za-z_]\w*", expression))
    if names - {variable, "sqrt"}:
        raise ValueError("expression 包含未允许的变量或函数。")
    symbol = sympy.Symbol(variable, real=True, positive=positive)
    local_dict = {variable: symbol, "sqrt": sympy.sqrt}
    global_dict = {
        "__builtins__": {}, "Symbol": sympy.Symbol, "Integer": sympy.Integer,
        "Float": sympy.Float, "Rational": sympy.Rational, "Add": sympy.Add,
        "Mul": sympy.Mul, "Pow": sympy.Pow,
    }
    parsed = parse_expr(
        expression,
        local_dict=local_dict,
        global_dict=global_dict,
        transformations=TRANSFORMATIONS,
        evaluate=True,
    )
    if parsed.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
        raise ValueError("expression 产生未定义或非有限值。")
    return parsed, symbol


def _differentiate(args: dict[str, Any]) -> tuple[dict[str, Any], str, str, list[str]]:
    _require_exact_fields(args, {"expression", "variable", "assumptions"})
    assumptions = args["assumptions"]
    if not isinstance(assumptions, list) or any(not isinstance(item, str) for item in assumptions):
        raise ValueError("assumptions 必须是字符串列表。")
    variable = args["variable"]
    allowed_assumption = f"{variable}>0" if isinstance(variable, str) else ""
    if any(item != allowed_assumption for item in assumptions):
        raise ValueError("当前求导工具只允许记录题目给出的 variable>0 假设。")
    parsed, symbol = _restricted_expression(args["expression"], variable, allowed_assumption in assumptions)
    derivative = sympy.simplify(sympy.diff(parsed, symbol))
    if derivative.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
        raise ValueError("导数产生未定义或非有限值。")
    value = str(derivative)
    normalized = {
        "expression": str(parsed), "variable": variable, "assumptions": assumptions,
    }
    return normalized, f"对 {parsed} 关于 {variable} 求导得到 {value}。", value, assumptions


def _vector(value: Any, field: str) -> list[Fraction]:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_VECTOR_LENGTH:
        raise ValueError(f"{field} 必须包含 1 到 {MAX_VECTOR_LENGTH} 个数值。")
    return [_fraction(item, f"{field}[{index}]") for index, item in enumerate(value)]


def _dot_product(args: dict[str, Any]) -> tuple[dict[str, Any], str, str, list[str]]:
    _require_exact_fields(args, {"left", "right"})
    left = _vector(args["left"], "left")
    right = _vector(args["right"], "right")
    if len(left) != len(right):
        raise ValueError("两个向量的维数必须相同。")
    result = sum((a * b for a, b in zip(left, right)), Fraction(0))
    value = _fraction_text(result)
    normalized = {
        "left": [_fraction_text(item) for item in left],
        "right": [_fraction_text(item) for item in right],
    }
    return normalized, f"逐项相乘后求和得到内积 {value}。", value, ["两个向量维数相同"]


def _uniform_probability(args: dict[str, Any]) -> tuple[dict[str, Any], str, str, list[str]]:
    _require_exact_fields(args, {"favorable_count", "total_count"})
    favorable = args["favorable_count"]
    total = args["total_count"]
    if any(isinstance(item, bool) or not isinstance(item, int) for item in (favorable, total)):
        raise ValueError("事件数和样本总数必须是整数。")
    if total <= 0 or total > MAX_ABSOLUTE_NUMBER:
        raise ValueError("total_count 必须是允许范围内的正整数。")
    if favorable < 0 or favorable > total:
        raise ValueError("favorable_count 必须位于 0 与 total_count 之间。")
    result = Fraction(favorable, total)
    value = _fraction_text(result)
    normalized = {"favorable_count": favorable, "total_count": total}
    return normalized, f"等可能概率为 {favorable}/{total}，约分得 {value}。", value, ["所有基本结果等可能"]


def _weighted_mean(args: dict[str, Any]) -> tuple[dict[str, Any], str, str, list[str]]:
    _require_exact_fields(args, {"values", "weights"})
    values = _vector(args["values"], "values")
    weights = _vector(args["weights"], "weights")
    if len(values) != len(weights):
        raise ValueError("values 与 weights 的长度必须相同。")
    if any(weight < 0 for weight in weights):
        raise ValueError("权重不能为负数。")
    weight_sum = sum(weights, Fraction(0))
    if weight_sum == 0:
        raise ValueError("权重之和不能为零。")
    result = sum((value * weight for value, weight in zip(values, weights)), Fraction(0)) / weight_sum
    exact = _fraction_text(result)
    decimal = format(float(result), ".12g")
    normalized = {
        "values": [_fraction_text(item) for item in values],
        "weights": [_fraction_text(item) for item in weights],
    }
    return normalized, f"加权和除以权重和得到 {exact}（十进制 {decimal}）。", exact, ["权重非负", "权重和非零"]


EXECUTORS = {
    "solve_linear_equation": _linear,
    "differentiate_expression": _differentiate,
    "dot_product": _dot_product,
    "finite_uniform_probability": _uniform_probability,
    "weighted_mean": _weighted_mean,
}


def execute_tool_contract(contract: dict[str, Any]) -> ToolEvidence:
    """执行一条已冻结契约；所有失败都转成显式证据而不是静默降级。"""
    started = time.perf_counter()
    task_id = str(contract.get("task_id", ""))
    tool_name = str(contract.get("tool_name", ""))
    tool_args = contract.get("tool_args")
    stable_args = tool_args if isinstance(tool_args, dict) else {}
    evidence_id = _evidence_id(task_id, tool_name, stable_args)
    try:
        if not contract.get("tool_applicable"):
            raise ValueError("该任务未被工具契约标记为可使用工具。")
        if tool_name not in ALLOWED_TOOLS:
            raise ValueError("工具不在阶段四白名单中。")
        normalized, result_text, result_value, assumptions = EXECUTORS[tool_name](tool_args)
        return ToolEvidence(
            evidence_id, task_id, tool_name, "success", normalized,
            result_text, result_value, assumptions,
            round((time.perf_counter() - started) * 1000), None, None,
        )
    except (ValueError, TypeError, SyntaxError, sympy.SympifyError) as exc:
        return ToolEvidence(
            evidence_id, task_id, tool_name, "validation_error", {}, None, None, [],
            round((time.perf_counter() - started) * 1000), type(exc).__name__, str(exc)[:500],
        )
    except Exception as exc:  # 工具边界统一记录未预期的执行异常，调用方据此停止请求。
        return ToolEvidence(
            evidence_id, task_id, tool_name, "execution_error", {}, None, None, [],
            round((time.perf_counter() - started) * 1000), type(exc).__name__, str(exc)[:500],
        )
