"""阶段五 evidence-unit 侧车数据的生成、校验与检索上下文拼接。

原有 40 条教材片段保持字节不变。侧车只把每条既有中英文片段各切成前后两个
子串，不添加新教材内容，也不改变原许可证；运行时不会抓取网页。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from corpus import DEFAULT_CORPUS_PATHS, load_and_validate_corpus
from retrieval import BM25Index, SearchResult
from task_data_v3 import PROJECT_ROOT, TOPICS


OPENSTAX_EVIDENCE_PATH = PROJECT_ROOT / "data" / "corpus" / "evidence_units" / "openstax_evidence_units.jsonl"
HEFFERON_EVIDENCE_PATH = PROJECT_ROOT / "data" / "corpus" / "evidence_units" / "hefferon_evidence_units.jsonl"
DEFAULT_EVIDENCE_PATHS = (OPENSTAX_EVIDENCE_PATH, HEFFERON_EVIDENCE_PATH)
REQUIRED_RECORD_FIELDS = {
    "source_id", "topic", "source_title", "license", "adaptation_note", "evidence_units"
}
REQUIRED_UNIT_FIELDS = {"evidence_unit_id", "text_zh", "text_en"}


@dataclass(frozen=True)
class EvidenceValidation:
    records: list[dict[str, Any]]
    errors: list[str]

    @property
    def passed(self) -> bool:
        return not self.errors


def _split_text(text: str) -> tuple[str, str]:
    """在接近中点的句末或空白处分割，同时让两侧仍是原文的连续子串。"""
    if not isinstance(text, str) or len(text.strip()) < 20:
        raise ValueError("教材片段过短，不能稳定拆成两个证据单元。")
    stripped = text.strip()
    midpoint = len(stripped) // 2
    candidates = [
        match.end() for match in re.finditer(r"[。！？；.!?;]\s*", stripped)
        if 8 <= match.end() <= len(stripped) - 8
    ]
    if not candidates:
        candidates = [
            match.start() for match in re.finditer(r"\s+", stripped)
            if 8 <= match.start() <= len(stripped) - 8
        ]
    cut = min(candidates, key=lambda value: abs(value - midpoint)) if candidates else midpoint
    left, right = stripped[:cut].strip(), stripped[cut:].strip()
    if not left or not right:
        raise ValueError("教材片段无法拆成两个非空证据单元。")
    return left, right


def build_evidence_records() -> list[dict[str, Any]]:
    corpus = load_and_validate_corpus(DEFAULT_CORPUS_PATHS)
    if corpus.errors:
        raise ValueError("阶段四语料未通过校验：" + "；".join(corpus.errors))
    records: list[dict[str, Any]] = []
    for source in corpus.records:
        zh = _split_text(source["text_zh"])
        en = _split_text(source["text_en"])
        source_id = source["source_id"]
        records.append({
            "source_id": source_id,
            "topic": source["topic"],
            "source_title": source["source_title"],
            "license": source["license"],
            "adaptation_note": "我只把既有固定片段细分为两个双语证据单元，未新增教材内容。",
            "evidence_units": [
                {"evidence_unit_id": f"{source_id}#u1", "text_zh": zh[0], "text_en": en[0]},
                {"evidence_unit_id": f"{source_id}#u2", "text_zh": zh[1], "text_en": en[1]},
            ],
        })
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8", newline="\n",
    )


def write_evidence_sidecars(records: list[dict[str, Any]]) -> None:
    _write_jsonl(OPENSTAX_EVIDENCE_PATH, [record for record in records if record["source_id"].startswith("openstax-")])
    _write_jsonl(HEFFERON_EVIDENCE_PATH, [record for record in records if record["source_id"].startswith("hefferon-")])


def load_and_validate_evidence_units(paths: tuple[Path, ...] = DEFAULT_EVIDENCE_PATHS) -> EvidenceValidation:
    corpus = load_and_validate_corpus(DEFAULT_CORPUS_PATHS)
    source_map = {record["source_id"]: record for record in corpus.records}
    records: list[dict[str, Any]] = []
    errors = list(corpus.errors)
    for path in paths:
        if not path.is_file():
            errors.append(f"证据单元文件不存在：{path.name}。")
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name} 第 {line_number} 行 JSON 无效：{exc.msg}。")
                continue
            records.append(record)
            if not isinstance(record, dict) or set(record) != REQUIRED_RECORD_FIELDS:
                errors.append(f"{path.name} 第 {line_number} 行字段不完整或含未知字段。")
                continue
            source_id = record["source_id"]
            source = source_map.get(source_id)
            if source is None:
                errors.append(f"{source_id}: 找不到对应的阶段四固定语料。")
                continue
            if record["topic"] != source["topic"] or record["source_title"] != source["source_title"]:
                errors.append(f"{source_id}: 主题或教材标题与固定语料不一致。")
            if record["license"] != source["license"]:
                errors.append(f"{source_id}: evidence unit 不能改变原许可证。")
            units = record["evidence_units"]
            if not isinstance(units, list) or len(units) != 2:
                errors.append(f"{source_id}: 必须恰好包含两个 evidence units。")
                continue
            for index, unit in enumerate(units, start=1):
                if not isinstance(unit, dict) or set(unit) != REQUIRED_UNIT_FIELDS:
                    errors.append(f"{source_id}: 第 {index} 个 unit 字段不完整或含未知字段。")
                    continue
                expected_id = f"{source_id}#u{index}"
                if unit["evidence_unit_id"] != expected_id:
                    errors.append(f"{source_id}: unit ID 应为 {expected_id}。")
                for language, source_field in (("text_zh", "text_zh"), ("text_en", "text_en")):
                    value = unit[language]
                    if not isinstance(value, str) or not value.strip() or value.strip() not in source[source_field]:
                        errors.append(f"{source_id}: {expected_id} 的 {language} 不是原固定片段的连续子串。")

    source_ids = [record.get("source_id") for record in records if isinstance(record, dict)]
    unit_ids = [
        unit.get("evidence_unit_id")
        for record in records if isinstance(record, dict)
        for unit in record.get("evidence_units", []) if isinstance(unit, dict)
    ]
    if len(records) != 40 or set(source_ids) != set(source_map):
        errors.append("evidence-unit 侧车必须恰好覆盖 40 个阶段四 source。")
    if len(source_ids) != len(set(source_ids)):
        errors.append("source_id 在 evidence-unit 侧车中不能重复。")
    if len(unit_ids) != 80 or len(unit_ids) != len(set(unit_ids)):
        errors.append("必须包含 80 个全局唯一的 evidence_unit_id。")
    topic_counts = Counter(
        record.get("topic") for record in records if isinstance(record, dict)
        for _ in record.get("evidence_units", [])
    )
    if topic_counts != Counter({topic: 16 for topic in TOPICS}):
        errors.append("五个主题必须各包含 16 个 evidence units。")
    return EvidenceValidation(records, list(dict.fromkeys(errors)))


def units_by_source(records: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    return {record["source_id"]: record["evidence_units"] for record in records}


def attach_evidence_units(result: SearchResult, evidence_map: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    public = result.to_public_dict()
    return {
        "source_id": public["source_id"],
        "title": public["title"],
        "score": public["score"],
        "snippet": public.get("snippet", ""),
        "evidence_units": evidence_map[public["source_id"]],
    }


def retrieve_with_evidence(
    index: BM25Index,
    question: str,
    evidence_map: dict[str, list[dict[str, str]]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """查询参数只有题面；evidence unit 在 source 检索完成后才拼接。"""
    return [attach_evidence_units(result, evidence_map) for result in index.search(question, top_k)]


def main() -> int:
    records = build_evidence_records()
    write_evidence_sidecars(records)
    validation = load_and_validate_evidence_units()
    if validation.errors:
        raise ValueError("evidence-unit 侧车未通过校验：" + "；".join(validation.errors))
    print("已生成并校验 40 个 source、80 个 evidence units。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
