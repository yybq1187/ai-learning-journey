"""加载并渲染阶段四三个固定提示词变体。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from structured_output_v2 import VariantV2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "schemas" / "math_answer_v2.schema.json"
PROMPT_VERSION_BY_VARIANT: dict[VariantV2, str] = {
    "baseline_v2": "math_answer_v2",
    "retrieval_v2": "math_answer_rag_v2",
    "retrieval_tool_v2": "math_answer_tool_v2",
}
PUBLIC_CONTEXT_FIELDS = (
    "source_id", "title", "score", "snippet", "text_zh", "text_en", "source_title"
)
PUBLIC_TOOL_FIELDS = (
    "evidence_id", "task_id", "tool_name", "status", "normalized_input",
    "result_text", "result_value", "assumptions",
)


@dataclass(frozen=True)
class RenderedPromptV2:
    version: str
    fingerprint: str
    system_prompt: str
    user_prompt: str
    output_schema: dict[str, Any]


def _read_template(version: str) -> tuple[str, str]:
    prompt_dir = PROJECT_ROOT / "prompts" / version
    system_path = prompt_dir / "system.txt"
    user_path = prompt_dir / "user_template.txt"
    if not system_path.is_file() or not user_path.is_file():
        raise FileNotFoundError(f"阶段四提示词版本不完整：{version}")
    return (
        system_path.read_text(encoding="utf-8").strip(),
        user_path.read_text(encoding="utf-8").strip(),
    )


def _fingerprint(system_prompt: str, user_prompt: str) -> str:
    payload = (system_prompt + "\n---USER---\n" + user_prompt).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def render_stage4_prompt(
    task: dict[str, Any],
    variant: VariantV2,
    *,
    contexts: list[dict[str, Any]] | None = None,
    tool_evidence: dict[str, Any] | None = None,
) -> RenderedPromptV2:
    """只渲染公开题面、检索片段与程序生成的工具证据。"""
    version = PROMPT_VERSION_BY_VARIANT[variant]
    system_template, user_template = _read_template(version)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    safe_task = {
        "task_id": task["id"],
        "topic": task["topic"],
        "difficulty": task["difficulty"],
        "task_type": task["task_type"],
        "question": task["question"],
    }
    system_prompt = system_template.replace(
        "{{OUTPUT_SCHEMA}}", json.dumps(schema, ensure_ascii=False, indent=2)
    )
    user_prompt = user_template.replace(
        "{{TASK_INPUT}}", json.dumps(safe_task, ensure_ascii=False, indent=2)
    )
    if variant == "baseline_v2":
        if contexts is not None or tool_evidence is not None:
            raise ValueError("baseline_v2 不能接收检索上下文或工具证据。")
    else:
        if not contexts:
            raise ValueError(f"{variant} 必须显式提供检索上下文。")
        public_contexts = [
            {field: context[field] for field in PUBLIC_CONTEXT_FIELDS if field in context}
            for context in contexts
        ]
        user_prompt = user_prompt.replace(
            "{{RETRIEVAL_CONTEXT}}",
            json.dumps(public_contexts, ensure_ascii=False, indent=2),
        )
    if variant == "retrieval_tool_v2":
        if tool_evidence is None:
            raise ValueError("retrieval_tool_v2 必须显式提供一条工具证据。")
        public_evidence = {
            field: tool_evidence[field] for field in PUBLIC_TOOL_FIELDS if field in tool_evidence
        }
        user_prompt = user_prompt.replace(
            "{{TOOL_EVIDENCE}}",
            json.dumps(public_evidence, ensure_ascii=False, indent=2),
        )
    elif tool_evidence is not None:
        raise ValueError(f"{variant} 不能接收工具证据。")
    if "{{" in system_prompt or "{{" in user_prompt:
        raise ValueError("阶段四提示词仍有未替换的占位符。")
    return RenderedPromptV2(
        version=version,
        fingerprint=_fingerprint(system_prompt, user_prompt),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        output_schema=schema,
    )
