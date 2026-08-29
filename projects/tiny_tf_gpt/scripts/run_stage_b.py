#!/usr/bin/env python3
"""运行阶段 B 的张量、tf.data、回归和执行模式实验并保存脱敏报告。"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from tiny_tf_gpt.config import load_stage_b_config
from tiny_tf_gpt.data.pipeline import build_dataset, collect_batch_ids, make_regression_split
from tiny_tf_gpt.foundations.execution_modes import execution_modes_report
from tiny_tf_gpt.foundations.linear_regression import (
    parameter_results_close,
    train_minibatch_regression,
)
from tiny_tf_gpt.foundations.tensor_ops import tensor_operations_report
from tiny_tf_gpt.reproducibility import set_global_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "stage_b_foundations.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "stage_b_foundations_report.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_stage_b_config(args.config)
    set_global_seed(config.seed, config.enable_op_determinism)

    tensor_report = tensor_operations_report()
    split = make_regression_split(config.sample_count, config.test_stride)

    common_dataset_args = {
        "ids": split.train_ids,
        "features": split.train_features,
        "labels": split.train_labels,
        "batch_size": config.batch_size,
        "shuffle": True,
    }
    order_a = collect_batch_ids(
        build_dataset(**common_dataset_args, seed=config.seed)
    )
    order_b = collect_batch_ids(
        build_dataset(**common_dataset_args, seed=config.seed)
    )
    order_other_seed = collect_batch_ids(
        build_dataset(**common_dataset_args, seed=config.seed + 1)
    )
    mapped_dataset = build_dataset(
        split.train_ids[:3],
        split.train_features[:3],
        split.train_labels[:3],
        batch_size=3,
        seed=config.seed,
        shuffle=False,
        feature_scale=config.feature_scale,
    )
    _, original_features, _ = next(
        iter(
            build_dataset(
                split.train_ids[:3],
                split.train_features[:3],
                split.train_labels[:3],
                batch_size=3,
                seed=config.seed,
                shuffle=False,
            )
        )
    )
    _, mapped_features, _ = next(iter(mapped_dataset))

    training_args = {
        "split": split,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "seed": config.seed,
    }
    manual = train_minibatch_regression(method="manual", **training_args)
    keras_optimizer = train_minibatch_regression(method="keras_optimizer", **training_args)
    execution_report = execution_modes_report()

    data_report = {
        "pipeline": "shuffle -> map -> batch -> prefetch",
        "train_sample_count": int(len(split.train_ids)),
        "test_sample_count": int(len(split.test_ids)),
        "train_ids": split.train_ids.tolist(),
        "test_ids": split.test_ids.tolist(),
        "train_test_ids_disjoint": not bool(
            set(split.train_ids.tolist()) & set(split.test_ids.tolist())
        ),
        "batch_size": config.batch_size,
        "batch_sizes": [len(batch) for batch in order_a],
        "final_partial_batch_retained": len(order_a[-1]) == len(split.train_ids) % config.batch_size,
        "same_seed_order_equal": order_a == order_b,
        "different_seed_order_changed": order_a != order_other_seed,
        "first_run_batch_ids": order_a,
        "map_feature_scale": config.feature_scale,
        "map_original_preview": original_features.numpy().reshape(-1).tolist(),
        "map_result_preview": mapped_features.numpy().reshape(-1).tolist(),
    }
    regression_report = {
        "manual": manual,
        "keras_optimizer": keras_optimizer,
        "same_seed_initial_parameters_equal": (
            manual["initial_weight"] == keras_optimizer["initial_weight"]
            and manual["initial_bias"] == keras_optimizer["initial_bias"]
        ),
        "update_paths_numerically_close": parameter_results_close(manual, keras_optimizer),
    }
    checks = {
        "broadcast_shape_is_2_by_3": tensor_report["broadcast"]["result_shape"] == [2, 3],
        "train_test_ids_disjoint": data_report["train_test_ids_disjoint"],
        "same_seed_order_equal": data_report["same_seed_order_equal"],
        "different_seed_order_changed": data_report["different_seed_order_changed"],
        "final_partial_batch_retained": data_report["final_partial_batch_retained"],
        "same_seed_initial_parameters_equal": regression_report[
            "same_seed_initial_parameters_equal"
        ],
        "manual_loss_decreased": manual["loss_decreased"],
        "keras_optimizer_loss_decreased": keras_optimizer["loss_decreased"],
        "update_paths_numerically_close": regression_report[
            "update_paths_numerically_close"
        ],
        "eager_graph_outputs_equal": execution_report["outputs_equal"],
        "eager_graph_gradients_equal": execution_report["gradients_equal"],
    }
    report = {
        "schema_version": "tiny_tf_gpt.stage_b_foundations.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "seed": config.seed,
            "sample_count": config.sample_count,
            "test_stride": config.test_stride,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "feature_scale": config.feature_scale,
        },
        "tensor_operations": tensor_report,
        "data_pipeline": data_report,
        "linear_regression": regression_report,
        "execution_modes": execution_report,
        "checks": checks,
        "summary": {
            "passed_check_count": sum(bool(value) for value in checks.values()),
            "check_count": len(checks),
            "status": "passed" if all(checks.values()) else "failed",
            "language_model_trained": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Stage B status: {report['summary']['status']}")
    print(f"Checks: {report['summary']['passed_check_count']}/{report['summary']['check_count']}")
    print(f"Manual final loss: {manual['final_train_loss']:.8f}")
    print(f"Keras optimizer final loss: {keras_optimizer['final_train_loss']:.8f}")
    print(f"Train/test IDs disjoint: {data_report['train_test_ids_disjoint']}")
    print(f"Report: {args.output.relative_to(PROJECT_ROOT)}")
    return 0 if report["summary"]["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
