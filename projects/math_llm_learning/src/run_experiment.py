"""预览或执行阶段二实验，并从本地 JSONL 安全恢复。

``--dry-run`` 只构造任务与提示词，不初始化 SDK 客户端。``--execute`` 才允许发起
网络请求。调用成功但结构解析失败仍是一条真实实验结果，不会自动重跑。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from evaluation import evaluate_response
from llm_api import CallRequest, call_llm, create_openai_client
from prompting import load_prompt_template, render_prompt
from run_logging import (
    append_run_record,
    build_run_record,
    existing_statuses,
    experiment_log_path,
    load_run_records,
)
from settings import LLMSettings, load_settings, require_execution_settings, require_model_setting
from structured_output import parse_structured_answer
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks


PlanVariant = Literal["baseline", "retrieval", "paired"]
ExecutionBackend = Literal["openai_sdk", "codex_cli"]
CallAdapter = Callable[[LLMSettings, CallRequest, dict[str, Any]], Any]


@dataclass(frozen=True)
class ExperimentItem:
    """保存一项等待执行的任务、变体和检索上下文。"""

    record: dict[str, Any]
    variant: Literal["baseline", "retrieval"]
    prompt_version: str
    contexts: list[dict[str, Any]]

    @property
    def allowed_source_ids(self) -> list[str]:
        """只把实际进入提示词的资料 ID 交给结构校验器。"""
        return [str(context["source_id"]) for context in self.contexts]


ContextProvider = Callable[[dict[str, Any]], list[dict[str, Any]]]


def _load_retrieval_contexts(record: dict[str, Any]) -> list[dict[str, Any]]:
    """延迟导入检索模块，使基础调用模块可以先独立完成和测试。"""
    try:
        from retrieval import retrieve_for_task  # 模块 E 提供
    except ImportError as exc:
        raise RuntimeError("检索模块尚未就绪，当前只能运行 baseline。") from exc
    return retrieve_for_task(record, top_k=3)


def build_experiment_items(
    records: list[dict[str, Any]],
    variant: PlanVariant,
    context_provider: ContextProvider | None = None,
) -> list[ExperimentItem]:
    """按每题 baseline 后 retrieval 的固定顺序构造实验计划。"""
    provider = context_provider or _load_retrieval_contexts
    items: list[ExperimentItem] = []
    for record in records:
        if variant in {"baseline", "paired"}:
            items.append(ExperimentItem(record, "baseline", "math_answer_v1", []))
        if variant in {"retrieval", "paired"}:
            items.append(
                ExperimentItem(record, "retrieval", "math_answer_rag_v1", provider(record))
            )
    return items


def _render_item(item: ExperimentItem) -> tuple[Any, Any]:
    """读取对应提示词版本，并把检索上下文交给渲染层。"""
    template = load_prompt_template(item.prompt_version)
    # 模块 B 的渲染器在模块 E 中会增加可选 contexts 参数。为了让模块 C 的
    # baseline 先保持兼容，这里只在 retrieval 变体下传入该参数。
    if item.variant == "retrieval":
        rendered = render_prompt(item.record, template, contexts=item.contexts)
    else:
        rendered = render_prompt(item.record, template)
    return template, rendered


def build_call_request(
    experiment_id: str,
    item: ExperimentItem,
    model: str,
) -> tuple[CallRequest, dict[str, Any]]:
    """把实验项转换成统一调用契约，同时返回本地校验使用的 Schema。"""
    template, rendered = _render_item(item)
    request = CallRequest(
        experiment_id=experiment_id,
        task_id=item.record["id"],
        variant=item.variant,
        model=model,
        prompt_version=rendered.version,
        prompt_fingerprint=rendered.fingerprint,
        system_prompt=rendered.system_prompt,
        user_prompt=rendered.user_prompt,
        allowed_source_ids=item.allowed_source_ids,
    )
    return request, template.output_schema


def dry_run_summary(
    items: list[ExperimentItem],
    settings: LLMSettings,
    experiment_id: str,
    execution_backend: ExecutionBackend = "openai_sdk",
) -> dict[str, Any]:
    """渲染全部计划项并返回脱敏摘要；此函数不会建立客户端。"""
    model_for_preview = settings.model or "未配置"
    details: list[dict[str, Any]] = []
    for item in items:
        request, _ = build_call_request(experiment_id, item, model_for_preview)
        details.append({
            "task_id": request.task_id,
            "variant": request.variant,
            "prompt_version": request.prompt_version,
            "prompt_fingerprint": request.prompt_fingerprint,
            "allowed_source_ids": request.allowed_source_ids,
        })
    return {
        "mode": "dry-run（不会初始化客户端，也不会发送请求）",
        "experiment_id": experiment_id,
        "planned_call_count": len(details),
        "configuration": settings.public_summary() | {"execution_backend": execution_backend},
        "items": details,
    }


def execute_items(
    items: list[ExperimentItem],
    settings: LLMSettings,
    experiment_id: str,
    log_path: Path,
    *,
    resume: bool,
    retry_failed: bool,
    limit: int | None,
    client: Any | None = None,
    execution_backend: ExecutionBackend = "openai_sdk",
    call_adapter: CallAdapter | None = None,
    codex_executable: str | None = None,
    codex_reasoning_effort: str = "low",
) -> dict[str, Any]:
    """顺序执行实验项；API 错误会写入日志并停止，避免连续产生无效请求。"""
    if execution_backend == "openai_sdk":
        require_execution_settings(settings)
    else:
        require_model_setting(settings)
    existing_records = load_run_records(log_path)
    statuses = existing_statuses(existing_records)
    if existing_records and not resume:
        raise ValueError("该 experiment_id 已有本地日志；请检查后使用 --resume。")

    pending: list[ExperimentItem] = []
    skipped_success = 0
    skipped_failure = 0
    for item in items:
        key = (experiment_id, item.record["id"], item.variant)
        previous_status = statuses.get(key)
        if previous_status == "success":
            skipped_success += 1
            continue
        if previous_status and not retry_failed:
            skipped_failure += 1
            continue
        pending.append(item)
    if limit is not None:
        pending = pending[:limit]

    if execution_backend == "codex_cli" and client is not None:
        raise ValueError("Codex CLI 后端不接受 OpenAI SDK 客户端。")
    active_client = None
    if execution_backend == "openai_sdk":
        active_client = client if client is not None else create_openai_client(settings)
    completed = 0
    stopped_on_api_error = False
    for item in pending:
        assert settings.model is not None
        request, schema = build_call_request(experiment_id, item, settings.model)
        if call_adapter is not None:
            result = call_adapter(settings, request, schema)
        elif execution_backend == "codex_cli":
            from codex_cli import call_codex_cli

            result = call_codex_cli(
                settings,
                request,
                schema,
                executable=codex_executable,
                reasoning_effort=codex_reasoning_effort,
            )
        else:
            result = call_llm(active_client, settings, request, schema)
        parsed_response: dict[str, Any] | None = None
        structure_errors: list[str] = []
        parsed = None
        if result.status == "success" and result.raw_response is not None:
            parsed = parse_structured_answer(
                result.raw_response,
                expected_task_id=request.task_id,
                allowed_source_ids=request.allowed_source_ids,
            )
            parsed_response = parsed.answer
            structure_errors = parsed.errors
        evaluation = evaluate_response(
            task=item.record,
            call_status=result.status,
            parsed=parsed,
            variant=item.variant,
            allowed_source_ids=request.allowed_source_ids,
        )
        record = build_run_record(
            request,
            result,
            settings,
            parsed_response=parsed_response,
            structure_errors=structure_errors,
            evaluation=evaluation.to_dict(),
            execution_backend=execution_backend,
            backend_details=(
                {"codex_reasoning_effort": codex_reasoning_effort}
                if execution_backend == "codex_cli"
                else {}
            ),
        )
        append_run_record(log_path, record)
        completed += 1
        if result.status == "api_error":
            stopped_on_api_error = True
            break
    return {
        "experiment_id": experiment_id,
        "planned_count": len(items),
        "executed_in_this_process": completed,
        "skipped_success": skipped_success,
        "skipped_previous_failure": skipped_failure,
        "stopped_on_api_error": stopped_on_api_error,
        "execution_backend": execution_backend,
        "log_path": str(log_path),
    }


def main() -> int:
    """解析命令行并运行明确的 dry-run 或 execute 模式。"""
    parser = argparse.ArgumentParser(description="运行阶段二数学大模型实验。")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="只检查配置和调用计划。")
    mode.add_argument("--execute", action="store_true", help="明确允许发送真实请求。")
    parser.add_argument("--experiment-id", default="stage2-paired-v1")
    parser.add_argument("--variant", choices=("baseline", "retrieval", "paired"), default="paired")
    parser.add_argument(
        "--backend",
        choices=("openai_sdk", "codex_cli"),
        default="openai_sdk",
        help="显式选择直接 SDK 或 Codex 官方 CLI；两者之间不会自动切换。",
    )
    parser.add_argument(
        "--codex-executable",
        help="可选的 Codex CLI 可执行文件路径；只用于 codex_cli 后端且不会写入日志。",
    )
    parser.add_argument(
        "--codex-reasoning-effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        default="low",
        help="Codex 子调用的固定推理强度；默认 low，结果会写入实验日志。",
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="显式允许重试已有失败项；不会由 --resume 自动触发。",
    )
    parser.add_argument("--limit", type=int, help="限制本进程最多执行的项目数。")
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于 0。")
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed 必须与 --resume 一起使用。")

    validation = load_and_validate_tasks(args.tasks)
    if validation.errors:
        print("任务数据未通过校验：")
        print(*[f"  - {error}" for error in validation.errors], sep="\n")
        return 1
    try:
        settings = load_settings()
        items = build_experiment_items(validation.records, args.variant)
        if args.dry_run:
            summary = dry_run_summary(items, settings, args.experiment_id, args.backend)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

        log_path = experiment_log_path(args.experiment_id)
        summary = execute_items(
            items,
            settings,
            args.experiment_id,
            log_path,
            resume=args.resume,
            retry_failed=args.retry_failed,
            limit=args.limit,
            execution_backend=args.backend,
            codex_executable=args.codex_executable,
            codex_reasoning_effort=args.codex_reasoning_effort,
        )
        # 终端只显示摘要，不显示原始响应、错误全文或本地接口地址。
        safe_summary = {key: value for key, value in summary.items() if key != "log_path"}
        print(json.dumps(safe_summary, ensure_ascii=False, indent=2))
        return 2 if summary["stopped_on_api_error"] else 0
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"无法继续：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
