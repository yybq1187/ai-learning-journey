"""从阶段四本地日志生成不含连接细节和绝对路径的公开报告。

实验运行器保留了足够诊断问题的本地错误；公开版本只需要错误类型和统一概括。
这个后处理层不改变任何评测值，也不读取或输出凭据。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from run_logging import experiment_log_path
from stage4_experiment import (
    DEFAULT_EXPERIMENT_ID,
    build_public_reports,
    load_prepared_items,
    write_public_reports,
)


WINDOWS_PATH_MARKERS = ("C:\\Users\\", "C:/Users/", "E:\\work\\", "E:/work/")


def sanitize_public_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉公开结果中不需要的 CLI 细节，同时保留失败这一事实。"""
    for record in records:
        if record.get("sanitized_error"):
            record["sanitized_error"] = "模型调用失败；详细脱敏诊断仅保存在本地忽略日志。"
    serialized = json.dumps(records, ensure_ascii=False)
    forbidden = [marker for marker in WINDOWS_PATH_MARKERS if marker in serialized]
    if forbidden:
        raise ValueError("公开结果仍包含本地绝对路径标记：" + "、".join(forbidden))
    if "Bearer " in serialized or "Authorization" in serialized:
        raise ValueError("公开结果仍包含认证头标记。")
    return records


def build_and_write_safe_reports(experiment_id: str, log_path: Path) -> dict[str, Any]:
    tasks, items, _ = load_prepared_items()
    records, summary = build_public_reports(tasks, items, experiment_id, log_path)
    sanitize_public_records(records)
    summary["public_sanitization"] = {
        "raw_response_included": False,
        "request_id_included": False,
        "local_diagnostic_paths_included": False,
        "note": "公开失败项只保留错误类型和统一概括；详细诊断仅存在于 Git 忽略日志。",
    }
    write_public_reports(records, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="生成阶段四安全公开报告。")
    parser.add_argument("--experiment-id", default=DEFAULT_EXPERIMENT_ID)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    summary = build_and_write_safe_reports(
        args.experiment_id, args.log or experiment_log_path(args.experiment_id)
    )
    print(json.dumps({
        "record_count": summary["record_count"],
        "call_success_count": summary["call_success_count"],
        "public_sanitization": summary["public_sanitization"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
