"""加载版本化提示词，并渲染不包含评测答案的模型消息。"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from task_data import build_prompt_input


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_VERSION = "math_answer_v1"


@dataclass(frozen=True)
class PromptTemplate:
    """保存一个不可变的提示词版本及其结构化输出模式。"""

    version: str
    system_template: str
    user_template: str
    output_schema: dict[str, Any]


@dataclass(frozen=True)
class RenderedPrompt:
    """保存可以传给模型的两条消息及可追踪内容指纹。"""

    version: str
    fingerprint: str
    system_prompt: str
    user_prompt: str


def load_prompt_template(version: str = DEFAULT_PROMPT_VERSION) -> PromptTemplate:
    """从项目目录读取指定提示词；拒绝路径字符，避免版本名越过目录边界。"""
    if re.fullmatch(r"[A-Za-z0-9_-]+", version) is None:
        raise ValueError("提示词版本名只能包含英文字母、数字、连字符和下划线。")
    prompt_dir = PROJECT_ROOT / "prompts" / version
    schema_path = PROJECT_ROOT / "schemas" / f"{version}.schema.json"
    required_paths = (prompt_dir / "system.txt", prompt_dir / "user_template.txt", schema_path)
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("提示词版本文件不完整：" + ", ".join(missing))
    return PromptTemplate(
        version=version,
        system_template=required_paths[0].read_text(encoding="utf-8").strip(),
        user_template=required_paths[1].read_text(encoding="utf-8").strip(),
        output_schema=json.loads(schema_path.read_text(encoding="utf-8")),
    )


def _content_fingerprint(system_prompt: str, user_prompt: str) -> str:
    """计算短 SHA-256 指纹，便于实验日志判断提示词内容是否真的相同。"""
    payload = (system_prompt + "\n---USER---\n" + user_prompt).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def render_prompt(
    record: dict[str, Any],
    template: PromptTemplate,
    contexts: list[dict[str, Any]] | None = None,
) -> RenderedPrompt:
    """把隔离后的任务输入、可选检索上下文和 JSON Schema 填入模板。"""
    schema_text = json.dumps(template.output_schema, ensure_ascii=False, indent=2)
    # 阶段二记录使用 difficulty，阶段三 v2 使用 basic/advanced/confusable；两者都只
    # 暴露题目元数据，verification、参考答案和预期来源不会进入模型输入。
    if {"id", "topic", "difficulty", "question"}.issubset(record):
        safe_task_input = {
            "task_id": record["id"],
            "topic": record["topic"],
            "difficulty": record["difficulty"],
            "question": record["question"],
        }
    else:
        safe_task_input = build_prompt_input(record)
    task_text = json.dumps(safe_task_input, ensure_ascii=False, indent=2)
    if "{{OUTPUT_SCHEMA}}" not in template.system_template:
        raise ValueError("system.txt 缺少 {{OUTPUT_SCHEMA}} 占位符。")
    if "{{TASK_INPUT}}" not in template.user_template:
        raise ValueError("user_template.txt 缺少 {{TASK_INPUT}} 占位符。")
    system_prompt = template.system_template.replace("{{OUTPUT_SCHEMA}}", schema_text)
    user_prompt = template.user_template.replace("{{TASK_INPUT}}", task_text)
    has_context_placeholder = "{{RETRIEVAL_CONTEXT}}" in user_prompt
    if contexts is not None:
        if not has_context_placeholder:
            raise ValueError("当前提示词版本没有 {{RETRIEVAL_CONTEXT}} 占位符。")
        # 只序列化检索层已经筛选过的公开字段，不把任务评测答案带入上下文。
        context_text = json.dumps(contexts, ensure_ascii=False, indent=2)
        user_prompt = user_prompt.replace("{{RETRIEVAL_CONTEXT}}", context_text)
    elif has_context_placeholder:
        raise ValueError("检索提示词需要显式提供 contexts。")
    return RenderedPrompt(
        version=template.version,
        fingerprint=_content_fingerprint(system_prompt, user_prompt),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
