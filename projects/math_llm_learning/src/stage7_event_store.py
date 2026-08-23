"""阶段七追加式事件存储与 SHA-256 哈希链验证。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TERMINAL_STATES = {
    "logged", "task_error", "retrieval_error", "embedding_error", "process_launch_timeout",
    "first_event_timeout", "idle_output_timeout", "total_execution_timeout", "unknown_timeout",
    "api_error", "empty_response", "json_parse_error", "schema_error", "evaluation_error",
    "request_outcome_unknown",
}


@dataclass(frozen=True)
class RunEvent:
    event_id: str; experiment_id: str; task_id: str; variant: str
    sequence_number: int; attempt_number: int; from_state: str | None; to_state: str
    timestamp_utc: str; payload_digest: str; previous_event_hash: str | None; event_hash: str


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def load_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file(): return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_event(path: Path, *, experiment_id: str, task_id: str, variant: str,
                 from_state: str | None, to_state: str, payload: Any = None,
                 attempt_number: int = 1) -> dict[str, Any]:
    events = load_events(path)
    previous = events[-1]["event_hash"] if events else None
    sequence = len(events) + 1
    payload_digest = hashlib.sha256(_canonical(payload)).hexdigest()
    body = {
        "event_id": f"evt-{sequence:06d}", "experiment_id": experiment_id,
        "task_id": task_id, "variant": variant, "sequence_number": sequence,
        "attempt_number": attempt_number, "from_state": from_state, "to_state": to_state,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "payload_digest": payload_digest,
        "previous_event_hash": previous,
    }
    body["event_hash"] = hashlib.sha256(_canonical(body)).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(body, ensure_ascii=False) + "\n")
    return body


def verify_chain(events: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []; previous = None
    for expected_sequence, event in enumerate(events, 1):
        if event.get("sequence_number") != expected_sequence: errors.append(f"事件 {expected_sequence} 序号错误。")
        if event.get("previous_event_hash") != previous: errors.append(f"事件 {expected_sequence} 前驱哈希错误。")
        body = {key: value for key, value in event.items() if key != "event_hash"}
        expected = hashlib.sha256(_canonical(body)).hexdigest()
        if event.get("event_hash") != expected: errors.append(f"事件 {expected_sequence} 哈希错误。")
        previous = event.get("event_hash")
    return errors


def terminal_keys(events: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    return {(row["experiment_id"], row["task_id"], row["variant"]) for row in events if row["to_state"] in TERMINAL_STATES}


def reduce_item(events: list[dict[str, Any]], experiment_id: str, task_id: str, variant: str) -> str | None:
    subset = [e for e in events if (e["experiment_id"], e["task_id"], e["variant"]) == (experiment_id, task_id, variant)]
    return subset[-1]["to_state"] if subset else None
