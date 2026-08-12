"""渲染阶段五三个 v3 提示词，并只暴露登记的公开数据。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from structured_output_v3 import VariantV3
from task_data_v3 import to_model_input


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "schemas" / "math_answer_v3.schema.json"
PROMPT_VERSION_BY_VARIANT: dict[VariantV3, str] = {
    "baseline_v3": "math_answer_v3",
    "retrieval_v3": "math_answer_rag_v3",
    "retrieval_tool_v3": "math_answer_tool_v3",
}
PUBLIC_TOOL_FIELDS = (
    "evidence_id", "task_id", "tool_name", "status", "normalized_input",
    "result_text", "result_value", "assumptions",
)


@dataclass(frozen=True)
class RenderedPromptV3:
    version: str
    fingerprint: str
    system_prompt: str
    user_prompt: str
    output_schema: dict[str, Any]


def _fingerprint(system_prompt: str, user_prompt: str) -> str:
    content = (system_prompt + "\n---USER---\n" + user_prompt).encode("utf-8")
    return hashlib.sha256(content).hexdigest()[:16]


def _load_templates(version: str) -> tuple[str, str]:
    directory = PROJECT_ROOT / "prompts" / version
    return (
        (directory / "system.txt").read_text(encoding="utf-8").strip(),
        (directory / "user_template.txt").read_text(encoding="utf-8").strip(),
    )


def render_stage5_prompt(
    task: dict[str, Any],
    variant: VariantV3,
    *,
    contexts: list[dict[str, Any]] | None = None,
    tool_evidence: dict[str, Any] | None = None,
) -> RenderedPromptV3:
    version = PROMPT_VERSION_BY_VARIANT[variant]
    system, user = _load_templates(version)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    system = system.replace("{{OUTPUT_SCHEMA}}", json.dumps(schema, ensure_ascii=False, indent=2))
    user = user.replace("{{TASK_INPUT}}", json.dumps(to_model_input(task), ensure_ascii=False, indent=2))
    if variant == "baseline_v3":
        if contexts is not None or tool_evidence is not None:
            raise ValueError("baseline_v3 不能接收检索上下文或工具证据。")
    else:
        if not contexts:
            raise ValueError(f"{variant} 必须显式提供检索上下文。")
        safe_contexts: list[dict[str, Any]] = []
        for context in contexts:
            safe_contexts.append({
                "source_id": context["source_id"],
                "title": context["title"],
                "score": context.get("score"),
                "evidence_units": [
                    {
                        "evidence_unit_id": unit["evidence_unit_id"],
                        "text_zh": unit["text_zh"],
                        "text_en": unit["text_en"],
                    }
                    for unit in context["evidence_units"]
                ],
            })
        user = user.replace("{{RETRIEVAL_CONTEXT}}", json.dumps(safe_contexts, ensure_ascii=False, indent=2))
    if variant == "retrieval_tool_v3":
        if tool_evidence is None:
            raise ValueError("retrieval_tool_v3 必须显式提供一条工具证据。")
        safe_tool = {field: tool_evidence[field] for field in PUBLIC_TOOL_FIELDS if field in tool_evidence}
        user = user.replace("{{TOOL_EVIDENCE}}", json.dumps(safe_tool, ensure_ascii=False, indent=2))
    elif tool_evidence is not None:
        raise ValueError(f"{variant} 不能接收工具证据。")
    if "{{" in system or "{{" in user:
        raise ValueError("阶段五提示词仍有未替换占位符。")
    return RenderedPromptV3(version, _fingerprint(system, user), system, user, schema)
