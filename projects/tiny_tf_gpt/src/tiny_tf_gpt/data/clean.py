"""对真实文本做最小、可解释且可测试的规范化。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class CleanTextResult:
    """清洗后的文本与不含正文的派生统计。"""

    text: str
    raw_character_count: int
    clean_character_count: int
    line_count: int
    clean_sha256: str
    transformations: tuple[str, ...]


def clean_utf8_text(raw_bytes: bytes) -> CleanTextResult:
    """严格解码 UTF-8，仅统一 BOM、换行和文件末尾换行。

    我不做小写化、去标点或压缩空格，因为这些符号本身就是字符级语言模型
    需要学习的对象。NUL 字符通常意味着输入不是预期文本，因此直接拒绝。
    """

    text = raw_bytes.decode("utf-8", errors="strict")
    transformations: list[str] = []
    raw_count = len(text)
    if text.startswith("\ufeff"):
        text = text.removeprefix("\ufeff")
        transformations.append("removed_utf8_bom")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        transformations.append("normalized_newlines_to_lf")
    if "\x00" in text:
        raise ValueError("文本包含 NUL 字符，拒绝继续处理。")
    if not text:
        raise ValueError("清洗后文本为空。")
    if not text.endswith("\n"):
        text += "\n"
        transformations.append("added_final_newline")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return CleanTextResult(
        text=text,
        raw_character_count=raw_count,
        clean_character_count=len(text),
        line_count=text.count("\n"),
        clean_sha256=digest,
        transformations=tuple(transformations),
    )
