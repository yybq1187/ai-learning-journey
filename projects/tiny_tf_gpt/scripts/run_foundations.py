#!/usr/bin/env python3
"""验证解析梯度、TensorFlow 自动微分和最小线性回归训练。"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from tiny_tf_gpt.config import load_environment_config
from tiny_tf_gpt.foundations.autodiff_demo import (
    compare_quadratic_gradients,
    train_tiny_linear_regression,
)
from tiny_tf_gpt.reproducibility import set_global_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "environment.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "foundations_report.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_environment_config(args.config)
    set_global_seed(config.seed, config.enable_op_determinism)

    gradient_check = compare_quadratic_gradients(w=2.0, b=1.0, x=3.0)
    regression = train_tiny_linear_regression(
        steps=config.linear_regression_steps,
        learning_rate=config.linear_regression_learning_rate,
        seed=config.seed,
    )
    report = {
        "schema_version": "tiny_tf_gpt.foundations.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gradient_check": gradient_check,
        "linear_regression": regression,
        "summary": {
            "analytic_matches_autodiff": gradient_check["passed"],
            "loss_decreased": regression["loss_decreased"],
            "status": (
                "passed"
                if gradient_check["passed"] and regression["loss_decreased"]
                else "failed"
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Gradient check passed: {gradient_check['passed']}")
    print(f"Initial loss: {regression['initial_loss']:.8f}")
    print(f"Final loss: {regression['final_loss']:.8f}")
    print(f"Learned weight: {regression['learned_weight']:.6f}")
    print(f"Learned bias: {regression['learned_bias']:.6f}")
    print(f"Report: {args.output.relative_to(PROJECT_ROOT)}")
    return 0 if report["summary"]["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
