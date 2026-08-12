"""读取并校验阶段四扩展后的固定双语教材片段。

OpenStax 与 Hefferon 内容分文件保存，避免不同许可证在数据层混淆。运行时只读本地
固定语料，不抓取网页；来源网址和许可只作为可追溯元数据保留。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
DEFAULT_CORPUS_PATHS = (
    CORPUS_DIR / "openstax_chunks.jsonl",
    CORPUS_DIR / "hefferon_chunks.jsonl",
)
ALLOWED_TOPICS = {"algebra", "calculus", "linear_algebra", "probability", "statistics"}
EXPECTED_TOPIC_COUNTS = {topic: 8 for topic in ALLOWED_TOPICS}
EXPECTED_FILE_COUNTS = {"openstax_chunks.jsonl": 32, "hefferon_chunks.jsonl": 8}
EXPECTED_LICENSE_BY_FILE = {
    "openstax_chunks.jsonl": "CC BY-NC-SA 4.0",
    "hefferon_chunks.jsonl": "CC BY-SA 3.0",
}
REQUIRED_FIELDS = {
    "source_id",
    "topic",
    "title",
    "text_en",
    "text_zh",
    "source_title",
    "authors",
    "section",
    "source_url",
    "license",
    "license_url",
    "adaptation_note",
}


@dataclass(frozen=True)
class CorpusValidation:
    """保存通过校验的片段和带文件行号的错误。"""

    records: list[dict[str, Any]]
    errors: list[str]


def _is_public_https_url(value: Any) -> bool:
    """只接受带主机名的 HTTPS 来源链接。"""
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def load_and_validate_corpus(paths: Iterable[Path] = DEFAULT_CORPUS_PATHS) -> CorpusValidation:
    """读取全部 JSONL，并检查字段、许可证、主题和稳定 ID。"""
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    for path in paths:
        if not path.is_file():
            errors.append(f"语料文件不存在：{path}")
            continue
        expected_license = EXPECTED_LICENSE_BY_FILE.get(path.name)
        if expected_license is None:
            errors.append(f"未知语料文件，无法确定许可边界：{path.name}")
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            prefix = f"{path.name} 第 {line_number} 行："
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(prefix + f"JSON 无效（{exc.msg}）。")
                continue
            if not isinstance(record, dict) or set(record) != REQUIRED_FIELDS:
                errors.append(prefix + "字段集合不符合语料契约。")
                continue
            string_fields = REQUIRED_FIELDS - {"authors"}
            if any(not isinstance(record[field], str) or not record[field].strip() for field in string_fields):
                errors.append(prefix + "所有文本字段必须是非空字符串。")
                continue
            if not isinstance(record["authors"], list) or not record["authors"] or any(
                not isinstance(author, str) or not author.strip() for author in record["authors"]
            ):
                errors.append(prefix + "authors 必须是非空字符串列表。")
            if record["topic"] not in ALLOWED_TOPICS:
                errors.append(prefix + "topic 不在五个允许主题中。")
            if record["license"] != expected_license:
                errors.append(prefix + f"该文件必须统一使用 {expected_license}。")
            if not _is_public_https_url(record["source_url"]) or not _is_public_https_url(record["license_url"]):
                errors.append(prefix + "来源与许可链接必须是公开 HTTPS 地址。")
            if record["source_id"] in seen_ids:
                errors.append(prefix + f"source_id 重复：{record['source_id']}")
            if any(error.startswith(prefix) for error in errors):
                continue
            seen_ids.add(record["source_id"])
            records.append(record)
    path_names = {path.name for path in paths}
    if path_names == set(EXPECTED_FILE_COUNTS) and not errors:
        topic_counts = {topic: sum(record["topic"] == topic for record in records) for topic in ALLOWED_TOPICS}
        file_counts = {
            "openstax_chunks.jsonl": sum(record["license"] == "CC BY-NC-SA 4.0" for record in records),
            "hefferon_chunks.jsonl": sum(record["license"] == "CC BY-SA 3.0" for record in records),
        }
        if topic_counts != EXPECTED_TOPIC_COUNTS:
            errors.append(f"固定语料必须在五个主题上各有 8 条，实际为 {dict(sorted(topic_counts.items()))}。")
        if file_counts != EXPECTED_FILE_COUNTS:
            errors.append(f"两个许可文件的记录数必须为 32/8，实际为 {file_counts}。")
    return CorpusValidation(records, errors)
