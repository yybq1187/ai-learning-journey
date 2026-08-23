#!/usr/bin/env python3
"""运行脱敏的 TensorFlow CPU/GPU 实算检查并写入公开环境报告。"""

from __future__ import annotations

import argparse
from pathlib import Path

from tiny_tf_gpt.config import load_environment_config
from tiny_tf_gpt.environment import build_environment_report, write_json_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "environment.json",
        help="环境检查配置文件。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "environment_report.json",
        help="脱敏 JSON 报告输出位置。",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_environment_config(args.config)
    report = build_environment_report(config)
    write_json_report(report, args.output)

    print(f"TensorFlow: {report['runtime']['tensorflow_version']}")
    print(f"Python: {report['runtime']['python_version']}")
    print(f"CPU probes passed: {report['summary']['cpu_probe_passed']}")
    print(f"GPU detected: {report['summary']['gpu_detected']}")
    print(f"GPU probes passed: {report['summary']['gpu_probe_passed']}")
    print(f"Overall status: {report['summary']['status']}")
    print(f"Report: {args.output.relative_to(PROJECT_ROOT)}")
    return 0 if report["summary"]["required_probes_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
