"""阶段七冻结、dry-run、事件化执行和脱敏结果入口。"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

from evaluation_v5 import evaluate_answer_v5
from llm_api import CallRequest
from settings import LLMSettings, load_settings
from stage6_codex_telemetry import Stage6CodexOutcome, call_codex_cli_stage6, public_telemetry
from stage7_event_store import append_event, load_events, terminal_keys, verify_chain
from stage7_prompting import RenderedPromptV5, render_prompt_v5
from stage7_retrieval import MODEL_ID, MODEL_REVISION, Stage7Retriever, load_real_encoder, load_stage7_corpus
from structured_output_v5 import parse_structured_answer_v5
from task_data_v5 import PROJECT_ROOT, evaluation_tasks_v5, load_tasks_v5, validate_tasks_v5


EXPERIMENT_ID = "stage7-terra-external-retrieval-v1"
MODEL = "gpt-5.6-terra"; BACKEND = "codex_cli"; REASONING_EFFORT = "low"
EVENT_PATH = PROJECT_ROOT / "artifacts" / "runs" / f"{EXPERIMENT_ID}-events.jsonl"
RAW_RUN_PATH = PROJECT_ROOT / "artifacts" / "runs" / f"{EXPERIMENT_ID}.jsonl"
MANIFEST_PATH = PROJECT_ROOT / "data" / "stage7_freeze_manifest.json"
PUBLIC_RESULTS = PROJECT_ROOT / "reports" / "stage7_results.jsonl"
PUBLIC_SUMMARY = PROJECT_ROOT / "reports" / "stage7_summary.json"


@dataclass(frozen=True)
class Stage7PlanItem:
    position: int; task_id: str; variant: str


@dataclass(frozen=True)
class PreparedStage7Item:
    plan: Stage7PlanItem; task: dict[str, Any]; contexts: list[dict[str, Any]]; prompt: RenderedPromptV5


Caller = Callable[[LLMSettings, CallRequest, dict[str, Any]], Stage6CodexOutcome]


def build_plan() -> list[Stage7PlanItem]:
    items = []; position = 0
    for task in evaluation_tasks_v5():
        for variant in ("baseline_v5", "bm25_v5", "hybrid_v5"):
            position += 1; items.append(Stage7PlanItem(position, task["task_id"], variant))
    return items


def prepare_items(retriever: Stage7Retriever) -> list[PreparedStage7Item]:
    tasks = {task["task_id"]: task for task in evaluation_tasks_v5()}; prepared = []
    for item in build_plan():
        task = tasks[item.task_id]
        contexts = [] if item.variant == "baseline_v5" else (retriever.bm25(task["question"]) if item.variant == "bm25_v5" else retriever.hybrid(task["question"]))
        prompt = render_prompt_v5(task, item.variant, contexts or None)
        prepared.append(PreparedStage7Item(item, task, contexts, prompt))
    return prepared


def create_retriever(real_dense: bool = True) -> Stage7Retriever:
    records, _ = load_stage7_corpus()
    return Stage7Retriever(records, load_real_encoder() if real_dense else None)


def _request(item: PreparedStage7Item) -> CallRequest:
    return CallRequest(EXPERIMENT_ID, item.task["task_id"], item.plan.variant, MODEL,
                       item.prompt.version, item.prompt.fingerprint, item.prompt.system_prompt,
                       item.prompt.user_prompt, [row["source_id"] for row in item.contexts])


def _default_caller(settings: LLMSettings, request: CallRequest, schema: dict[str, Any]) -> Stage6CodexOutcome:
    return call_codex_cli_stage6(settings, request, schema, reasoning_effort=REASONING_EFFORT)


def _append_raw(record: dict[str, Any], path: Path | None = None) -> None:
    path = path or RAW_RUN_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream: stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_raw(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or RAW_RUN_PATH
    if not path.is_file(): return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _transition(current: str | None, target: str, item: PreparedStage7Item, payload: Any = None) -> str:
    append_event(EVENT_PATH, experiment_id=EXPERIMENT_ID, task_id=item.task["task_id"], variant=item.plan.variant,
                 from_state=current, to_state=target, payload=payload)
    return target


def execute(settings: LLMSettings, retriever: Stage7Retriever, *, caller: Caller = _default_caller,
            limit: int | None = None) -> list[dict[str, Any]]:
    errors = validate_manifest()
    if errors: raise ValueError("冻结 manifest 失效：" + "；".join(errors))
    settings = replace(settings, model=MODEL)
    events = load_events(EVENT_PATH); done = terminal_keys(events); calls = 0; systemic = 0
    records, unit_map = load_stage7_corpus(); source_ids = {row["source_id"] for row in records}
    claim_ids = {claim for row in records for claim in row["claim_ids"]}
    contracts = json.loads((PROJECT_ROOT / "data" / "stage7_task_claim_contracts.json").read_text(encoding="utf-8"))
    for item in prepare_items(retriever):
        key = (EXPERIMENT_ID, item.task["task_id"], item.plan.variant)
        if key in done: continue
        if limit is not None and calls >= limit: break
        state = _transition(None, "planned", item, {"position": item.plan.position})
        state = _transition(state, "task_validated", item)
        state = _transition(state, "context_ready", item, {"source_ids": [r["source_id"] for r in item.contexts]})
        state = _transition(state, "request_intent_recorded", item, {"prompt_fingerprint": item.prompt.fingerprint})
        outcome = caller(settings, _request(item), item.prompt.output_schema); calls += 1
        if outcome.telemetry.process_started: state = _transition(state, "process_started", item)
        if outcome.telemetry.first_event_ms is not None: state = _transition(state, "first_event_received", item)
        result = outcome.result
        record: dict[str, Any] = {
            "experiment_id": EXPERIMENT_ID, "run_id": f"{item.plan.position:03d}",
            "task_id": item.task["task_id"], "topic": item.task["topic"], "task_type": item.task["task_type"],
            "variant": item.plan.variant, "model": MODEL, "backend": BACKEND, "reasoning_effort": REASONING_EFFORT,
            "prompt_version": item.prompt.version, "prompt_fingerprint": item.prompt.fingerprint,
            "retrieved_source_ids": [row["source_id"] for row in item.contexts],
            "retrieval_results": item.contexts, "call_status": result.status, "raw_response": result.raw_response,
            "request_id": result.request_id, "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
            "total_tokens": result.total_tokens, "latency_ms": result.latency_ms,
            "error_type": result.error_type, "sanitized_error": result.sanitized_error,
            "telemetry": outcome.telemetry.to_dict(),
        }
        if result.status == "success" and result.raw_response:
            state = _transition(state, "response_received", item)
            provided = {unit["evidence_unit_id"]: unit for context in item.contexts for unit in context["evidence_units"]}
            parsed = parse_structured_answer_v5(result.raw_response, task=item.task, variant=item.plan.variant, provided_units=provided)
            record["parsed_response"] = parsed.answer; record["structure_errors"] = parsed.errors
            if parsed.passed:
                state = _transition(state, "parsed", item)
                evaluation = evaluate_answer_v5(item.task, parsed.answer, structure_passed=True,
                    retrieved_source_ids=record["retrieved_source_ids"], provided_units=provided,
                    all_source_ids=source_ids, all_units=unit_map, all_claim_ids=claim_ids, contract=contracts[item.task["task_id"]])
                record["evaluation"] = evaluation.to_dict(); state = _transition(state, "evaluated", item)
                state = _transition(state, "logged", item)
            else:
                failure = "json_parse_error" if parsed.errors == ["json_parse_error"] else "schema_error"
                state = _transition(state, failure, item, parsed.errors)
        else:
            timeout = outcome.telemetry.timeout_layer
            failure = timeout or ("empty_response" if result.status == "empty_response" else "api_error")
            state = _transition(state, failure, item, {"error_type": result.error_type})
        record["terminal_state"] = state; _append_raw(record)
        systemic_error = result.error_type in {"AuthenticationError", "ModelNotFound", "FileNotFoundError", "CodexCliError"}
        systemic = systemic + 1 if systemic_error else 0
        if state == "request_outcome_unknown" or systemic >= 2: break
    return _load_raw()


def freeze_paths() -> list[Path]:
    paths = [
        PROJECT_ROOT / "data" / "math_tasks_v5.jsonl", PROJECT_ROOT / "data" / "stage7_external_snapshot.json",
        PROJECT_ROOT / "data" / "stage7_claim_sources.jsonl", PROJECT_ROOT / "data" / "stage7_evidence_units.jsonl",
        PROJECT_ROOT / "data" / "stage7_task_claim_contracts.json",
    ]
    paths += [PROJECT_ROOT / "schemas" / "math_answer_v5.schema.json"] + [
        PROJECT_ROOT / "src" / name for name in ("build_stage7_dataset.py", "build_stage7_claim_corpus.py", "task_data_v5.py", "structured_output_v5.py", "stage7_prompting.py", "stage7_retrieval.py", "evaluation_v5.py", "stage7_event_store.py", "stage7_experiment.py", "stage7_reporting.py")
    ]
    for version in ("math_answer_v5", "math_answer_bm25_v5", "math_answer_hybrid_v5"):
        paths += [PROJECT_ROOT / "prompts" / version / "system.txt", PROJECT_ROOT / "prompts" / version / "user_template.txt"]
    return paths


def _sha(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT.parents[1], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def build_manifest(retriever: Stage7Retriever, commit: str | None = None) -> dict[str, Any]:
    prepared = prepare_items(retriever); tasks = load_tasks_v5(); errors = validate_tasks_v5(tasks)
    if errors: raise ValueError("；".join(errors))
    model_files = sorted(path for path in (PROJECT_ROOT / "artifacts" / "stage7_models").rglob("*") if path.is_file() and not path.name.endswith((".lock", ".incomplete")))
    payload = {
        "experiment_id": EXPERIMENT_ID, "implementation_commit": commit or implementation_commit(),
        "external_task_count": 60, "split_counts": {"development": 20, "calibration": 20, "evaluation": 20},
        "planned_call_count": 60, "variant_counts": dict(Counter(item.plan.variant for item in prepared)),
        "claim_source_count": 60, "evidence_unit_count": 120, "top_k": 5,
        "bm25": {"k1": 1.5, "b": .75}, "rrf": {"k": 60, "bm25_weight": 1, "dense_weight": 1},
        "embedding_model": MODEL_ID, "embedding_revision": MODEL_REVISION,
        "model": MODEL, "backend": BACKEND, "reasoning_effort": REASONING_EFFORT,
        "retry_policy": "at-most-one-automatic-attempt; retry=0",
        "file_sha256": {path.relative_to(PROJECT_ROOT).as_posix(): _sha(path) for path in freeze_paths()},
        "embedding_cache_file_sha256": {path.relative_to(PROJECT_ROOT / "artifacts" / "stage7_models").as_posix(): _sha(path) for path in model_files},
        "items": [{"position": p.plan.position, "task_id": p.task["task_id"], "variant": p.plan.variant,
                   "prompt_version": p.prompt.version, "prompt_fingerprint": p.prompt.fingerprint,
                   "retrieved_source_ids": [r["source_id"] for r in p.contexts]} for p in prepared],
    }
    payload["manifest_fingerprint"] = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return payload


def validate_manifest() -> list[str]:
    if not MANIFEST_PATH.is_file(): return ["阶段七冻结 manifest 不存在。"]
    stored = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")); fingerprint = stored.pop("manifest_fingerprint", None)
    errors = []
    if fingerprint != hashlib.sha256(json.dumps(stored, ensure_ascii=False, sort_keys=True).encode()).hexdigest(): errors.append("manifest 自身指纹不一致。")
    for relative, digest in stored.get("file_sha256", {}).items():
        path = PROJECT_ROOT / relative
        if not path.is_file() or _sha(path) != digest: errors.append(f"冻结文件哈希失效：{relative}")
    model_root = PROJECT_ROOT / "artifacts" / "stage7_models"
    for relative, digest in stored.get("embedding_cache_file_sha256", {}).items():
        path = model_root / relative
        if not path.is_file() or _sha(path) != digest: errors.append(f"embedding 缓存哈希失效：{relative}")
    if stored.get("planned_call_count") != 60: errors.append("计划项不是 60。")
    return errors


def dry_run(retriever: Stage7Retriever, codex_available: bool) -> dict[str, Any]:
    prepared = prepare_items(retriever); manifest_errors = validate_manifest()
    return {"external_task_count": 60, "development": 20, "calibration": 20, "evaluation": 20,
            "planned_call_count": len(prepared), **dict(Counter(item.plan.variant for item in prepared)),
            "claim_source_count": 60, "evidence_unit_count": 120, "top_k": 5,
            "model": MODEL, "backend": BACKEND, "reasoning_effort": REASONING_EFFORT,
            "manifest_valid": not manifest_errors, "manifest_errors": manifest_errors,
            "codex_cli_available": codex_available, "embedding_model_available": retriever.dense_matrix is not None,
            "model_calls_initialized": False}


def main() -> int:
    parser = argparse.ArgumentParser(); mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true"); mode.add_argument("--execute", action="store_true")
    parser.add_argument("--limit", type=int); args = parser.parse_args()
    retriever = create_retriever(True)
    if args.dry_run:
        from codex_cli import discover_codex_executable
        try: discover_codex_executable(); available = True
        except FileNotFoundError: available = False
        print(json.dumps(dry_run(retriever, available), ensure_ascii=False, indent=2)); return 0
    execute(load_settings(), retriever, limit=args.limit); return 0


if __name__ == "__main__": raise SystemExit(main())
