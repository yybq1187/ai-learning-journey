"""实现可解释的本地 BM25 检索，并评估 10 条任务的 Recall@3。

检索只接收题目文本。预期来源只在检索结束后参与离线 Recall 计算，不会进入查询、
索引或模型提示词。BM25 分数表示词项相关性，不代表答案或数学推理正确。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from corpus import DEFAULT_CORPUS_PATHS, load_and_validate_corpus
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPECTATIONS_PATH = PROJECT_ROOT / "data" / "retrieval_expectations.json"
DEFAULT_JSON_REPORT_PATH = PROJECT_ROOT / "reports" / "retrieval_evaluation.json"
DEFAULT_MARKDOWN_REPORT_PATH = PROJECT_ROOT / "reports" / "retrieval_evaluation.md"
BM25_K1 = 1.5
BM25_B = 0.75
ENGLISH_OR_NUMBER = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?", re.IGNORECASE)
CJK_SEQUENCE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


@dataclass(frozen=True)
class SearchResult:
    """保存单条检索结果的展示字段和完整记录。"""

    source_id: str
    title: str
    score: float
    snippet: str
    record: dict[str, Any]

    def to_public_dict(self) -> dict[str, Any]:
        """返回提示词、报告和界面共同使用的稳定字段。"""
        return {
            "source_id": self.source_id,
            "title": self.title,
            "score": round(self.score, 6),
            "snippet": self.snippet,
            "text_zh": self.record["text_zh"],
            "text_en": self.record["text_en"],
            "source_title": self.record["source_title"],
        }


def tokenize(text: str) -> list[str]:
    """把中文拆成单字和相邻双字，把英文、数字拆成小写词块。"""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens = ENGLISH_OR_NUMBER.findall(normalized)
    for sequence in CJK_SEQUENCE.findall(normalized):
        tokens.extend(sequence)
        tokens.extend(sequence[index:index + 2] for index in range(len(sequence) - 1))
    return tokens


class BM25Index:
    """在极小固定语料上实现标准 Okapi BM25。"""

    def __init__(self, records: list[dict[str, Any]], k1: float = BM25_K1, b: float = BM25_B) -> None:
        if not records:
            raise ValueError("BM25 索引至少需要一条语料。")
        self.records = records
        self.k1 = k1
        self.b = b
        self.documents = [
            tokenize(" ".join((record["title"], record["text_zh"], record["text_en"])))
            for record in records
        ]
        self.term_frequencies = [Counter(document) for document in self.documents]
        self.average_length = sum(map(len, self.documents)) / len(self.documents)
        self.document_frequency = Counter(
            token for document in self.documents for token in set(document)
        )

    def _idf(self, token: str) -> float:
        """使用带 0.5 平滑的 BM25 IDF，避免极小语料中的零除。"""
        document_count = len(self.documents)
        frequency = self.document_frequency.get(token, 0)
        return math.log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        """按分数降序、source_id 升序返回稳定 Top-K。"""
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0。")
        query_terms = Counter(tokenize(query))
        scored: list[SearchResult] = []
        for record, document, frequencies in zip(self.records, self.documents, self.term_frequencies):
            document_length = len(document)
            normalization = self.k1 * (
                1 - self.b + self.b * document_length / self.average_length
            )
            score = 0.0
            for token, query_frequency in query_terms.items():
                term_frequency = frequencies.get(token, 0)
                if not term_frequency:
                    continue
                score += query_frequency * self._idf(token) * (
                    term_frequency * (self.k1 + 1) / (term_frequency + normalization)
                )
            snippet = record["text_zh"][:120] + ("…" if len(record["text_zh"]) > 120 else "")
            scored.append(SearchResult(record["source_id"], record["title"], score, snippet, record))
        scored.sort(key=lambda result: (-result.score, result.source_id))
        return scored[: min(top_k, len(scored))]


def load_default_index() -> BM25Index:
    """校验固定语料后建立默认索引。"""
    validation = load_and_validate_corpus(DEFAULT_CORPUS_PATHS)
    if validation.errors:
        raise ValueError("语料未通过校验：" + "；".join(validation.errors))
    return BM25Index(validation.records)


def retrieve_for_task(record: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
    """只使用题目文本查询默认索引，返回可直接进入提示词的公开字段。"""
    return [result.to_public_dict() for result in load_default_index().search(record["question"], top_k)]


def evaluate_retrieval(
    task_path: Path = DEFAULT_DATA_PATH,
    expectations_path: Path = DEFAULT_EXPECTATIONS_PATH,
    top_k: int = 3,
) -> dict[str, Any]:
    """在全部固定任务上计算预期来源 Recall@K。"""
    task_validation = load_and_validate_tasks(task_path)
    if task_validation.errors:
        raise ValueError("任务数据未通过校验：" + "；".join(task_validation.errors))
    expectations = json.loads(expectations_path.read_text(encoding="utf-8"))
    if set(expectations) != {record["id"] for record in task_validation.records}:
        raise ValueError("检索预期必须恰好覆盖全部固定任务。")
    index = load_default_index()
    details: list[dict[str, Any]] = []
    expected_total = 0
    recalled_total = 0
    for record in task_validation.records:
        expected_ids = set(expectations[record["id"]])
        results = index.search(record["question"], top_k)
        result_ids = [result.source_id for result in results]
        recalled_ids = sorted(expected_ids.intersection(result_ids))
        expected_total += len(expected_ids)
        recalled_total += len(recalled_ids)
        details.append({
            "task_id": record["id"],
            "question": record["question"],
            "expected_source_ids": sorted(expected_ids),
            "recalled_source_ids": recalled_ids,
            "top_results": [result.to_public_dict() for result in results],
            "hit": bool(recalled_ids),
        })
    recall = recalled_total / expected_total if expected_total else 0.0
    return {
        "scope_note": "查询只使用题目文本；预期来源仅用于检索后的 Recall 计算。BM25 分数不表示数学正确性。",
        "corpus_count": len(index.records),
        "task_count": len(details),
        "top_k": top_k,
        "bm25": {"k1": index.k1, "b": index.b},
        "expected_source_count": expected_total,
        "recalled_source_count": recalled_total,
        "recall_at_k": recall,
        "tasks": details,
    }


def render_retrieval_markdown(report: dict[str, Any]) -> str:
    """把检索结果写成可读的逐题 Top-K 报告。"""
    lines = [
        "# 本地 BM25 检索评估",
        "",
        "我只使用题目文本作为查询。预期来源在检索完成后才参与 Recall 计算，不进入查询或模型提示词。BM25 得分只表示词项相关性，不表示数学正确性。",
        "",
        f"- 固定语料：{report['corpus_count']} 条",
        f"- 固定任务：{report['task_count']} 条",
        f"- 参数：`k1={report['bm25']['k1']}`，`b={report['bm25']['b']}`，`top_k={report['top_k']}`",
        f"- Recall@{report['top_k']}：{report['recalled_source_count']}/{report['expected_source_count']} = {report['recall_at_k']:.3f}",
        "",
        "## 逐题结果",
        "",
    ]
    for task in report["tasks"]:
        lines.extend([
            f"### {task['task_id']}",
            "",
            f"题目：{task['question']}",
            "",
            f"预期来源：`{', '.join(task['expected_source_ids'])}`；Top-{report['top_k']} 命中：{task['hit']}",
            "",
            "| 排名 | source_id | 标题 | BM25 | 命中文本片段 |",
            "| --- | --- | --- | ---: | --- |",
        ])
        for rank, result in enumerate(task["top_results"], start=1):
            lines.append(
                f"| {rank} | `{result['source_id']}` | {result['title']} | {result['score']:.6f} | {result['snippet']} |"
            )
        lines.append("")
    return "\n".join(lines)


def write_retrieval_reports(report: dict[str, Any], json_path: Path, markdown_path: Path) -> None:
    """保存公开 JSON 与 Markdown 检索报告。"""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_retrieval_markdown(report), encoding="utf-8", newline="\n")


def main() -> int:
    """运行固定检索评估并生成公开报告。"""
    parser = argparse.ArgumentParser(description="评估阶段二本地 BM25 检索。")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--expectations", type=Path, default=DEFAULT_EXPECTATIONS_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json-report", type=Path, default=DEFAULT_JSON_REPORT_PATH)
    parser.add_argument("--markdown-report", type=Path, default=DEFAULT_MARKDOWN_REPORT_PATH)
    args = parser.parse_args()
    report = evaluate_retrieval(args.tasks, args.expectations, args.top_k)
    write_retrieval_reports(report, args.json_report, args.markdown_report)
    print(f"Recall@{report['top_k']}：{report['recalled_source_count']}/{report['expected_source_count']} = {report['recall_at_k']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
