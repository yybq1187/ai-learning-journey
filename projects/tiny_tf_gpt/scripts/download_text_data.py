#!/usr/bin/env python3
"""下载并校验阶段 C 原始文本；只有 --execute 才会访问网络。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tiny_tf_gpt.data.config import load_stage_c_config  # noqa: E402
from tiny_tf_gpt.data.download import download_verified_text, sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true", help="只检查配置和本地文件。")
    action.add_argument("--execute", action="store_true", help="缺少有效文件时执行 HTTPS 下载。")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_stage_c_config(PROJECT_ROOT / "configs" / "stage_c_char_data.json")
    target = PROJECT_ROOT / "data" / "raw" / config.raw_filename
    locally_verified = target.exists() and sha256_file(target) == config.expected_sha256
    plan = {
        "mode": "execute" if args.execute else "dry-run",
        "source_id": config.source_id,
        "download_host": "storage.googleapis.com",
        "target_scope": "git_ignored_data_raw",
        "expected_sha256": config.expected_sha256,
        "locally_verified": locally_verified,
        "network_initialized": False,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    result = download_verified_text(
        config.download_url,
        target,
        expected_sha256=config.expected_sha256,
        max_bytes=config.max_download_bytes,
        allowed_hosts={"storage.googleapis.com"},
    )
    plan.update(
        {
            "network_initialized": result.status == "downloaded",
            "status": result.status,
            "byte_count": result.byte_count,
            "actual_sha256": result.sha256,
        }
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
