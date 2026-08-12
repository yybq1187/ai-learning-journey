"""在受限语法内检查两个数学表达式是否等价。

这个模块只服务于阶段三中事先定义好的基础代数表达式。它不会执行 Python 代码，也
不会接受属性访问、下标、字符串、未知函数或任意变量。即使 SymPy 本身能够解析更
复杂的内容，我仍在进入解析器之前主动缩小输入范围；超出范围时返回 ``unsupported``
或 ``unsafe``，交给人工复核，而不是猜测答案。
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Literal

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


SymbolicStatus = Literal["equivalent", "not_equivalent", "unsupported", "unsafe", "timeout"]

# 这些替换必须在 NFKC 之前进行。例如 NFKC 会把上标 ² 变成普通字符 2，进而把
# x² 错写成 x2；先把它改成显式幂运算可以保留数学含义。
MATH_CHARACTER_REPLACEMENTS = {
    "²": "^2",
    "³": "^3",
    "×": "*",
    "·": "*",
    "÷": "/",
    "−": "-",
    "–": "-",
}
ALLOWED_FUNCTIONS = {
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "exp": sympy.exp,
    "log": sympy.log,
    "sqrt": sympy.sqrt,
}
DEFAULT_SYMBOLS = ("x", "y", "t", "n", "p")
TRANSFORMATIONS = standard_transformations + (convert_xor, implicit_multiplication_application)


@dataclass(frozen=True)
class SymbolicCheck:
    """保存符号检查结论与可公开复查的证据。"""

    status: SymbolicStatus
    candidate_expression: str | None
    reference_expression: str | None
    simplified_difference: str | None
    reason: str
    elapsed_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_math_text(value: str) -> str:
    """统一常见数学字符、空白、LaTeX 外壳和句末标点。"""
    text = value.strip()
    for source, target in MATH_CHARACTER_REPLACEMENTS.items():
        text = text.replace(source, target)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\\(", "").replace("\\)", "").replace("$", "")
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"^(?:最终答案|答案|答)[:：]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[。.!！?？;；,，]+$", "", text)
    return text


def _strip_descriptive_prefix(text: str) -> str:
    """只移除有限的中文答案前缀，不从长篇推导中搜索数字。"""
    patterns = (
        r"^(?:所以|因此|故)",
        r"^(?:平均数|均值|迹|概率)(?:为|是|等于|=)",
        r"^(?:最终结果|结果)(?:为|是|等于|=)",
    )
    result = text
    for pattern in patterns:
        result = re.sub(pattern, "", result)
    return result


def expression_part(value: str) -> str:
    """从短答案中提取允许进入符号解析器的表达式部分。"""
    text = _strip_descriptive_prefix(normalize_math_text(value))
    if "=" in text:
        left, right = text.split("=", 1)
        # 导数标记或中文说明只是答案标签；参考答案通常只保存右侧表达式。
        if "'" in left or re.search(r"[\u4e00-\u9fff]", left):
            return right
    return text


def _safe_environment(symbol_names: Iterable[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """构造没有 Python builtins、属性或任意函数的 SymPy 解析环境。"""
    local_dict = {name: sympy.Symbol(name, real=True) for name in symbol_names}
    local_dict.update(ALLOWED_FUNCTIONS)
    global_dict = {
        "__builtins__": {},
        "Symbol": sympy.Symbol,
        "Integer": sympy.Integer,
        "Float": sympy.Float,
        "Rational": sympy.Rational,
        "Add": sympy.Add,
        "Mul": sympy.Mul,
        "Pow": sympy.Pow,
    }
    return local_dict, global_dict


def _precheck(expression: str, symbol_names: set[str]) -> tuple[bool, str, SymbolicStatus]:
    """在解析前拒绝可疑字符、未知名称和过高复杂度。"""
    if not expression:
        return False, "表达式为空。", "unsupported"
    if len(expression) > 120:
        return False, "表达式超过 120 个字符，触发解析资源上限。", "timeout"
    if expression.count("^") + expression.count("**") > 12 or expression.count("(") > 16:
        return False, "表达式嵌套或幂运算过多，触发解析资源上限。", "timeout"
    if "__" in expression or any(token in expression for token in ("[", "]", "{", "}", '"', "'", ";", ":")):
        return False, "表达式包含属性、下标、字符串或语句类字符。", "unsafe"
    if not re.fullmatch(r"[0-9A-Za-z_+\-*/^().,=]+", expression):
        return False, "表达式包含白名单之外的字符。", "unsupported"
    names = set(re.findall(r"[A-Za-z_]\w*", expression))
    unknown = names - symbol_names - set(ALLOWED_FUNCTIONS)
    if unknown:
        return False, "出现未声明的变量或函数：" + "、".join(sorted(unknown)), "unsupported"
    if expression.count("(") != expression.count(")"):
        return False, "括号不配对。", "unsupported"
    return True, "通过解析前检查。", "equivalent"


def _parse_equation_or_expression(
    expression: str,
    local_dict: dict[str, Any],
    global_dict: dict[str, Any],
) -> sympy.Expr:
    """把等式转成“左侧减右侧”，普通表达式则直接解析。"""
    if expression.count("=") > 1:
        raise ValueError("只支持至多一个等号。")
    parts = expression.split("=")
    parsed = [
        parse_expr(
            part,
            local_dict=local_dict,
            global_dict=global_dict,
            transformations=TRANSFORMATIONS,
            evaluate=True,
        )
        for part in parts
    ]
    result = parsed[0] - parsed[1] if len(parsed) == 2 else parsed[0]
    if result.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
        raise ZeroDivisionError("表达式产生无穷或未定义值。")
    return result


def check_symbolic_equivalence(
    candidate: str,
    reference: str,
    *,
    allowed_symbols: Iterable[str] = DEFAULT_SYMBOLS,
    timeout_ms: int = 250,
) -> SymbolicCheck:
    """在受限语法内比较表达式；无法可靠判断时显式退出自动评分。"""
    started = time.perf_counter()
    candidate_expression = expression_part(candidate)
    reference_expression = expression_part(reference)
    symbol_names = set(allowed_symbols)
    if not symbol_names or any(not re.fullmatch(r"[A-Za-z]\w*", name) for name in symbol_names):
        return SymbolicCheck(
            "unsafe", candidate_expression, reference_expression, None,
            "allowed_symbols 配置无效。", 0,
        )

    for label, expression in (("候选", candidate_expression), ("参考", reference_expression)):
        passed, reason, status = _precheck(expression, symbol_names)
        if not passed:
            elapsed = round((time.perf_counter() - started) * 1000)
            return SymbolicCheck(status, candidate_expression, reference_expression, None, f"{label}{reason}", elapsed)

    try:
        local_dict, global_dict = _safe_environment(symbol_names)
        candidate_parsed = _parse_equation_or_expression(candidate_expression, local_dict, global_dict)
        reference_parsed = _parse_equation_or_expression(reference_expression, local_dict, global_dict)
        difference = sympy.simplify(candidate_parsed - reference_parsed)
        elapsed = round((time.perf_counter() - started) * 1000)
        if elapsed > timeout_ms:
            return SymbolicCheck(
                "timeout", candidate_expression, reference_expression, None,
                f"解析和化简耗时 {elapsed} ms，超过 {timeout_ms} ms 上限。", elapsed,
            )
        equivalent = difference == 0
        return SymbolicCheck(
            "equivalent" if equivalent else "not_equivalent",
            candidate_expression,
            reference_expression,
            str(difference),
            "化简后的差为 0。" if equivalent else "化简后的差不为 0。",
            elapsed,
        )
    except ZeroDivisionError as exc:
        elapsed = round((time.perf_counter() - started) * 1000)
        return SymbolicCheck("unsafe", candidate_expression, reference_expression, None, str(exc), elapsed)
    except (SyntaxError, TypeError, ValueError, sympy.SympifyError) as exc:
        elapsed = round((time.perf_counter() - started) * 1000)
        return SymbolicCheck(
            "unsupported", candidate_expression, reference_expression, None,
            f"受限解析器无法处理该表达式：{type(exc).__name__}。", elapsed,
        )
