"""阶段七 v5 三种提示词渲染。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from structured_output_v5 import SCHEMA
from task_data_v5 import PROJECT_ROOT, model_projection_v5


VariantV5 = Literal["baseline_v5", "bm25_v5", "hybrid_v5"]
VERSIONS: dict[str, str] = {"baseline_v5": "math_answer_v5", "bm25_v5": "math_answer_bm25_v5", "hybrid_v5": "math_answer_hybrid_v5"}


@dataclass(frozen=True)
class RenderedPromptV5:
    version: str; fingerprint: str; system_prompt: str; user_prompt: str; output_schema: dict[str, Any]


def render_prompt_v5(task: dict[str, Any], variant: VariantV5, contexts: list[dict[str, Any]] | None = None) -> RenderedPromptV5:
    version = VERSIONS[variant]; directory = PROJECT_ROOT / "prompts" / version
    system = (directory / "system.txt").read_text(encoding="utf-8").strip()
    user = (directory / "user_template.txt").read_text(encoding="utf-8").strip()
    system = system.replace("{{OUTPUT_SCHEMA}}", json.dumps(SCHEMA, ensure_ascii=False, indent=2))
    user = user.replace("{{TASK_INPUT}}", json.dumps(model_projection_v5(task), ensure_ascii=False, indent=2))
    if variant == "baseline_v5":
        if contexts is not None: raise ValueError("baseline_v5 不能接收检索上下文。")
    else:
        if not contexts: raise ValueError(f"{variant} 必须提供 Top-5 上下文。")
        safe = [{
            "source_id": row["source_id"], "title_zh": row["title_zh"], "rank": row["rank"],
            "score": row["score"], "evidence_units": [{
                "evidence_unit_id": unit["evidence_unit_id"], "text_zh": unit["text_zh"],
                "text_en": unit["text_en"], "supported_claim_ids": unit["supported_claim_ids"],
            } for unit in row["evidence_units"]],
        } for row in contexts]
        user = user.replace("{{RETRIEVAL_CONTEXT}}", json.dumps(safe, ensure_ascii=False, indent=2))
    if "{{" in system or "{{" in user: raise ValueError("v5 提示词存在未替换占位符。")
    fingerprint = hashlib.sha256((system + "\n---USER---\n" + user).encode("utf-8")).hexdigest()[:16]
    return RenderedPromptV5(version, fingerprint, system, user, SCHEMA)
