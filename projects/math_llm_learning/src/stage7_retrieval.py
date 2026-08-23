"""阶段七 BM25、固定多语种稠密检索与 RRF 融合。"""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from task_data_v5 import PROJECT_ROOT


MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "a21e66302fef369bf6ef050b5dcd6936d18b681f"
BM25_K1 = 1.5; BM25_B = 0.75; TOP_K = 5; RRF_K = 60
SOURCE_PATH = PROJECT_ROOT / "data" / "stage7_claim_sources.jsonl"
UNIT_PATH = PROJECT_ROOT / "data" / "stage7_evidence_units.jsonl"
MODEL_CACHE = PROJECT_ROOT / "artifacts" / "stage7_models"
ENGLISH_OR_NUMBER = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?", re.I)
CJK_SEQUENCE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens = ENGLISH_OR_NUMBER.findall(normalized)
    for sequence in CJK_SEQUENCE.findall(normalized):
        tokens.extend(sequence); tokens.extend(sequence[i:i + 2] for i in range(len(sequence) - 1))
    return tokens


def load_stage7_corpus() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    sources = [json.loads(line) for line in SOURCE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    units = [json.loads(line) for line in UNIT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(sources) != 60 or any(row.get("source_kind") != "project_authored_math_fact" for row in sources):
        raise ValueError("阶段七只接受 60 条 project_authored_math_fact；历史 OpenStax 语料被显式拒绝。")
    unit_map = {unit["evidence_unit_id"]: unit for unit in units}
    if len(unit_map) != 120: raise ValueError("阶段七 evidence unit 必须恰好 120 条且 ID 唯一。")
    by_source: dict[str, list[dict[str, Any]]] = {}
    for unit in units: by_source.setdefault(unit["source_id"], []).append(unit)
    records = []
    for source in sources:
        attached = sorted(by_source.get(source["source_id"], []), key=lambda row: row["evidence_unit_id"])
        if len(attached) != 2: raise ValueError(f"{source['source_id']} 并非恰好两个 evidence units。")
        records.append({**source, "evidence_units": attached})
    return records, unit_map


def document_text(record: dict[str, Any]) -> str:
    return " ".join([
        record["title_zh"], record["title_en"], record["summary_zh"], record["summary_en"],
        *[unit["text_zh"] + " " + unit["text_en"] for unit in record["evidence_units"]],
    ])


class Encoder(Protocol):
    def encode(self, texts: list[str], *, normalize_embeddings: bool = True, show_progress_bar: bool = False) -> np.ndarray: ...


class Stage7Retriever:
    def __init__(self, records: list[dict[str, Any]], encoder: Encoder | None = None) -> None:
        self.records = records; self.encoder = encoder
        self.docs = [tokenize(document_text(record)) for record in records]
        self.tf = [Counter(doc) for doc in self.docs]
        self.avg_len = sum(map(len, self.docs)) / len(self.docs)
        self.df = Counter(token for doc in self.docs for token in set(doc))
        self.dense_matrix: np.ndarray | None = None
        self.index_ms: int | None = None
        if encoder is not None:
            started = time.perf_counter()
            self.dense_matrix = np.asarray(encoder.encode([document_text(r) for r in records], normalize_embeddings=True, show_progress_bar=False), dtype=float)
            self.index_ms = round((time.perf_counter() - started) * 1000)

    def _idf(self, token: str) -> float:
        n = len(self.docs); f = self.df.get(token, 0)
        return math.log(1 + (n - f + .5) / (f + .5))

    def bm25(self, question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        terms = Counter(tokenize(question)); scored = []
        for record, doc, tf in zip(self.records, self.docs, self.tf):
            norm = BM25_K1 * (1 - BM25_B + BM25_B * len(doc) / self.avg_len)
            score = sum(qf * self._idf(t) * (tf.get(t, 0) * (BM25_K1 + 1) / (tf.get(t, 0) + norm)) for t, qf in terms.items() if tf.get(t, 0))
            scored.append((score, record))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["source_id"]))
        return [public_context(record, score, "bm25", rank) for rank, (score, record) in enumerate(scored[:top_k], 1)]

    def dense(self, question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        if self.encoder is None or self.dense_matrix is None: raise RuntimeError("稠密编码器尚未初始化。")
        query = np.asarray(self.encoder.encode([question], normalize_embeddings=True, show_progress_bar=False), dtype=float)[0]
        scores = self.dense_matrix @ query
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), self.records[i]["source_id"]))[:top_k]
        return [public_context(self.records[i], float(scores[i]), "dense", rank) for rank, i in enumerate(order, 1)]

    def hybrid(self, question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        bm = self.bm25(question, len(self.records)); dense = self.dense(question, len(self.records))
        bm_rank = {row["source_id"]: i for i, row in enumerate(bm, 1)}
        de_rank = {row["source_id"]: i for i, row in enumerate(dense, 1)}
        by_id = {r["source_id"]: r for r in self.records}
        scored = [(1 / (RRF_K + bm_rank[sid]) + 1 / (RRF_K + de_rank[sid]), sid) for sid in by_id]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [public_context(by_id[sid], score, "rrf", rank, bm_rank[sid], de_rank[sid]) for rank, (score, sid) in enumerate(scored[:top_k], 1)]


def public_context(record: dict[str, Any], score: float, method: str, rank: int,
                   bm25_rank: int | None = None, dense_rank: int | None = None) -> dict[str, Any]:
    return {
        "source_id": record["source_id"], "topic": record["topic"],
        "title_zh": record["title_zh"], "score": round(score, 8), "method": method, "rank": rank,
        "bm25_rank": bm25_rank, "dense_rank": dense_rank,
        "evidence_units": record["evidence_units"],
    }


def load_real_encoder() -> Encoder:
    from sentence_transformers import SentenceTransformer
    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    return SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, cache_folder=str(MODEL_CACHE), device="cpu")


def ranking_metrics(result_ids: list[str], expected_ids: set[str], *, k: int = TOP_K) -> dict[str, float]:
    ranked = result_ids[:k]
    hits = [1 if sid in expected_ids else 0 for sid in ranked]
    recall = len(set(ranked) & expected_ids) / len(expected_ids) if expected_ids else 1.0
    rr = next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0)
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(expected_ids), k)))
    return {"recall_at_5": recall, "mrr_at_5": rr, "ndcg_at_5": dcg / ideal if ideal else 0.0}
