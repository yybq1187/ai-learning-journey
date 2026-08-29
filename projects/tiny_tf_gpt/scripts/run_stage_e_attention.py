#!/usr/bin/env python3
"""执行阶段 E dry-run 或因果多头自注意力正确性验证。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tiny_tf_gpt.attention.causal_self_attention import (  # noqa: E402
    CausalSelfAttention,
    build_causal_mask,
)
from tiny_tf_gpt.experiments.stage_e import (  # noqa: E402
    StageEConfig,
    load_stage_e_config,
)
from tiny_tf_gpt.reproducibility import set_global_seed  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "configs" / "stage_e_attention.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "stage_e_attention_report.json"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "STAGE_E_SUMMARY.md"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _config_fingerprint() -> str:
    return hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


def build_public_plan(config: StageEConfig) -> dict[str, object]:
    """返回不会创建模型或读取数据的 dry-run 计划。"""

    return {
        "schema_version": "tiny_tf_gpt.stage_e_plan.v1",
        "experiment_id": config.experiment_id,
        "d_model": config.d_model,
        "num_heads": config.num_heads,
        "head_dim": config.head_dim,
        "parameter_count": 4 * config.d_model * config.d_model,
        "external_api_used": False,
        "language_model_training_initialized": False,
        "data_split_read": False,
        "mode": "dry-run",
    }


def explicit_attention_reference(
    inputs: np.ndarray,
    *,
    query_kernel: np.ndarray,
    key_kernel: np.ndarray,
    value_kernel: np.ndarray,
    output_kernel: np.ndarray,
) -> dict[str, np.ndarray]:
    """用独立 NumPy 运算实现单头缩放点积因果注意力参考。

    该函数不调用自定义层的 mask、拆头或 softmax 辅助函数，避免待验证代码
    和参考实现共享关键逻辑。
    """

    x = np.asarray(inputs, dtype=np.float64)
    query = x @ np.asarray(query_kernel, dtype=np.float64)
    key = x @ np.asarray(key_kernel, dtype=np.float64)
    value = x @ np.asarray(value_kernel, dtype=np.float64)
    raw_scores = query @ np.swapaxes(key, -1, -2)
    scaled_scores = raw_scores / math.sqrt(query.shape[-1])
    length = x.shape[1]
    mask = np.tril(np.ones((length, length), dtype=bool))
    masked_scores = np.where(mask[None, :, :], scaled_scores, -1e9)
    shifted = masked_scores - np.max(masked_scores, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    weights = exponentials / exponentials.sum(axis=-1, keepdims=True)
    context = weights @ value
    output = context @ np.asarray(output_kernel, dtype=np.float64)
    return {
        "raw_scores": raw_scores,
        "masked_scores": masked_scores,
        "weights": weights,
        "output": output,
    }


def _future_weight_max(scores: np.ndarray) -> float:
    """返回所有 head 的严格上三角注意力最大值。"""

    length = scores.shape[-1]
    future = np.triu(np.ones((length, length), dtype=bool), k=1)
    return float(np.max(scores[..., future])) if future.any() else 0.0


def _actual_projection_shapes(
    layer: CausalSelfAttention, inputs: tf.Tensor
) -> dict[str, list[int]]:
    """记录实现实际产生的中间形状，不把这些值作为参考公式。"""

    query_projected = layer.query_projection(inputs)
    key_projected = layer.key_projection(inputs)
    value_projected = layer.value_projection(inputs)
    query_heads = layer._split_heads(query_projected)  # noqa: SLF001 - 教学审计
    key_heads = layer._split_heads(key_projected)  # noqa: SLF001 - 教学审计
    value_heads = layer._split_heads(value_projected)  # noqa: SLF001 - 教学审计
    scores = tf.matmul(query_heads, key_heads, transpose_b=True)
    return {
        "inputs": inputs.shape.as_list(),
        "query_projected": query_projected.shape.as_list(),
        "key_projected": key_projected.shape.as_list(),
        "value_projected": value_projected.shape.as_list(),
        "query_heads": query_heads.shape.as_list(),
        "key_heads": key_heads.shape.as_list(),
        "value_heads": value_heads.shape.as_list(),
        "scores": scores.shape.as_list(),
    }


def _formula_check(atol: float) -> dict[str, object]:
    """让恒等投影的自定义层与独立 NumPy 单头公式对照。"""

    inputs = np.asarray(
        [
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
            ]
        ],
        dtype=np.float32,
    )
    # 公式级容差检查固定在 CPU 上执行，避免部分 GPU 对 float32 matmul 使用
    # 降低尾数精度的快速路径。GPU 的真实前向和梯度由主配置检查单独覆盖。
    with tf.device("/CPU:0"):
        layer = CausalSelfAttention(
            d_model=4,
            num_heads=1,
            dropout_rate=0.0,
            use_bias=False,
            seed=7,
            name="formula_attention",
        )
        layer(inputs, training=False)
        identity = np.eye(4, dtype=np.float32)
        for projection in (
            layer.query_projection,
            layer.key_projection,
            layer.value_projection,
            layer.output_projection,
        ):
            projection.kernel.assign(identity)
        custom_output, custom_scores = layer(
            inputs, training=False, return_attention_scores=True
        )
    reference = explicit_attention_reference(
        inputs,
        query_kernel=identity,
        key_kernel=identity,
        value_kernel=identity,
        output_kernel=identity,
    )
    output_diff = float(
        np.max(np.abs(custom_output.numpy().astype(np.float64) - reference["output"]))
    )
    score_diff = float(
        np.max(
            np.abs(
                custom_scores.numpy()[:, 0].astype(np.float64) - reference["weights"]
            )
        )
    )
    if output_diff > atol or score_diff > atol:
        raise RuntimeError("自定义注意力与独立公式参考不一致。")
    return {
        "execution_device_policy": "CPU for strict float32 formula tolerance",
        "input_shape": list(inputs.shape),
        "output_shape": custom_output.shape.as_list(),
        "attention_shape": custom_scores.shape.as_list(),
        "raw_scores": reference["raw_scores"][0].tolist(),
        "masked_scores": reference["masked_scores"][0].tolist(),
        "reference_weights": reference["weights"][0].tolist(),
        "output_max_abs_difference": output_diff,
        "score_max_abs_difference": score_diff,
        "passed": True,
    }


def _build_demo_inputs(config: StageEConfig) -> tuple[tf.Tensor, tf.Tensor, int]:
    """构造前缀相同、未来位置不同的固定合成张量。"""

    generator = np.random.default_rng(config.seed)
    first = generator.normal(
        size=(config.demo_batch_size, config.demo_sequence_length, config.d_model)
    ).astype(np.float32)
    second = first.copy()
    prefix_length = config.demo_sequence_length // 2
    second[:, prefix_length:, :] = generator.normal(
        loc=5.0,
        scale=2.0,
        size=(
            config.demo_batch_size,
            config.demo_sequence_length - prefix_length,
            config.d_model,
        ),
    ).astype(np.float32)
    return tf.constant(first), tf.constant(second), prefix_length


def _custom_causality_check(
    config: StageEConfig,
) -> tuple[CausalSelfAttention, tf.Tensor, dict[str, object]]:
    """检查主配置层的形状、因果性、归一化和推理确定性。"""

    inputs_a, inputs_b, prefix_length = _build_demo_inputs(config)
    layer = CausalSelfAttention(
        d_model=config.d_model,
        num_heads=config.num_heads,
        dropout_rate=config.dropout_rate,
        use_bias=config.use_bias,
        seed=config.seed,
        name="stage_e_causal_attention",
    )
    output_a, scores_a = layer(inputs_a, training=False, return_attention_scores=True)
    output_b, scores_b = layer(inputs_b, training=False, return_attention_scores=True)
    repeated_output, repeated_scores = layer(
        inputs_a, training=False, return_attention_scores=True
    )
    score_values = scores_a.numpy()
    prefix_output_diff = float(
        np.max(
            np.abs(
                output_a[:, :prefix_length].numpy()
                - output_b[:, :prefix_length].numpy()
            )
        )
    )
    prefix_score_diff = float(
        np.max(
            np.abs(
                scores_a[:, :, :prefix_length].numpy()
                - scores_b[:, :, :prefix_length].numpy()
            )
        )
    )
    row_sum_error = float(np.max(np.abs(score_values.sum(axis=-1) - 1.0)))
    future_max = _future_weight_max(score_values)
    inference_output_diff = float(
        np.max(np.abs(output_a.numpy() - repeated_output.numpy()))
    )
    inference_score_diff = float(
        np.max(np.abs(scores_a.numpy() - repeated_scores.numpy()))
    )
    limits = {
        "prefix_output_max_abs_difference": prefix_output_diff,
        "prefix_score_max_abs_difference": prefix_score_diff,
        "future_attention_max": future_max,
        "row_sum_max_abs_error": row_sum_error,
        "inference_repeat_output_max_abs_difference": inference_output_diff,
        "inference_repeat_score_max_abs_difference": inference_score_diff,
    }
    if (
        prefix_output_diff > config.comparison_atol
        or prefix_score_diff > config.comparison_atol
        or future_max > 1e-7
        or row_sum_error > config.comparison_atol
        or inference_output_diff > config.comparison_atol
        or inference_score_diff > config.comparison_atol
    ):
        raise RuntimeError(f"自定义因果性验证失败: {limits}")
    shapes = _actual_projection_shapes(layer, inputs_a)
    shapes["output"] = output_a.shape.as_list()
    shapes["attention_scores"] = scores_a.shape.as_list()
    return layer, inputs_a, {
        "prefix_length": prefix_length,
        "shapes": shapes,
        **limits,
        "passed": True,
    }


def _gradient_and_dropout_check(
    layer: CausalSelfAttention,
    inputs: tf.Tensor,
) -> dict[str, object]:
    """检查所有投影变量的梯度、参数更新和 dropout 训练路径。"""

    before = [variable.numpy().copy() for variable in layer.trainable_variables]
    with tf.GradientTape() as tape:
        training_output, training_scores = layer(
            inputs, training=True, return_attention_scores=True
        )
        objective = tf.reduce_mean(tf.square(training_output))
    gradients = tape.gradient(objective, layer.trainable_variables)
    if any(gradient is None for gradient in gradients):
        raise RuntimeError("至少一个注意力变量没有获得梯度。")
    gradient_norms = [float(tf.norm(gradient).numpy()) for gradient in gradients]
    all_finite = all(math.isfinite(value) for value in gradient_norms)
    if not all_finite or not any(value > 0.0 for value in gradient_norms):
        raise RuntimeError("注意力梯度没有得到有限非零证据。")
    # 在参数更新前比较训练与推理调用。返回的 scores 位于 dropout 之前，
    # 因此两者应相同；output 则应因 dropout 而不同。
    inference_output, inference_scores = layer(
        inputs, training=False, return_attention_scores=True
    )
    dropout_output_difference = float(
        np.max(np.abs(training_output.numpy() - inference_output.numpy()))
    )
    raw_score_difference = float(
        np.max(np.abs(training_scores.numpy() - inference_scores.numpy()))
    )
    optimizer = tf.keras.optimizers.SGD(learning_rate=1e-3)
    optimizer.apply_gradients(zip(gradients, layer.trainable_variables))
    max_parameter_change = max(
        float(np.max(np.abs(variable.numpy() - old)))
        for variable, old in zip(layer.trainable_variables, before)
    )
    future_max = _future_weight_max(training_scores.numpy())
    if max_parameter_change <= 0.0 or dropout_output_difference <= 0.0:
        raise RuntimeError("梯度更新或 dropout 训练路径没有真实生效。")
    return {
        "trainable_variable_count": len(layer.trainable_variables),
        "gradient_count": len(gradients),
        "gradient_norms": gradient_norms,
        "all_gradients_finite": all_finite,
        "nonzero_gradient_count": sum(value > 0.0 for value in gradient_norms),
        "max_parameter_change": max_parameter_change,
        "dropout_training_output_differs_from_inference": dropout_output_difference > 0.0,
        "dropout_output_max_abs_difference": dropout_output_difference,
        "returned_scores_are_pre_dropout": raw_score_difference <= 1e-6,
        "returned_score_max_abs_difference": raw_score_difference,
        "training_scores_future_attention_max": future_max,
        "language_model_training_performed": False,
        "passed": True,
    }


def _keras_semantic_check(config: StageEConfig) -> dict[str, object]:
    """独立检查 Keras 内置 MHA 的形状与因果语义。"""

    inputs_a, inputs_b, prefix_length = _build_demo_inputs(config)
    layer = tf.keras.layers.MultiHeadAttention(
        num_heads=config.num_heads,
        key_dim=config.head_dim,
        dropout=config.dropout_rate,
        use_bias=config.use_bias,
        seed=config.seed,
        name="keras_causal_attention_reference",
    )
    output_a, scores_a = layer(
        query=inputs_a,
        value=inputs_a,
        key=inputs_a,
        use_causal_mask=True,
        return_attention_scores=True,
        training=False,
    )
    output_b, scores_b = layer(
        query=inputs_b,
        value=inputs_b,
        key=inputs_b,
        use_causal_mask=True,
        return_attention_scores=True,
        training=False,
    )
    repeated_output, repeated_scores = layer(
        query=inputs_a,
        value=inputs_a,
        key=inputs_a,
        use_causal_mask=True,
        return_attention_scores=True,
        training=False,
    )
    metrics = {
        "output_shape": output_a.shape.as_list(),
        "attention_shape": scores_a.shape.as_list(),
        "prefix_output_max_abs_difference": float(
            np.max(
                np.abs(
                    output_a[:, :prefix_length].numpy()
                    - output_b[:, :prefix_length].numpy()
                )
            )
        ),
        "prefix_score_max_abs_difference": float(
            np.max(
                np.abs(
                    scores_a[:, :, :prefix_length].numpy()
                    - scores_b[:, :, :prefix_length].numpy()
                )
            )
        ),
        "future_attention_max": _future_weight_max(scores_a.numpy()),
        "inference_repeat_output_max_abs_difference": float(
            np.max(np.abs(output_a.numpy() - repeated_output.numpy()))
        ),
        "inference_repeat_score_max_abs_difference": float(
            np.max(np.abs(scores_a.numpy() - repeated_scores.numpy()))
        ),
    }
    if any(
        metrics[name] > config.comparison_atol
        for name in (
            "prefix_output_max_abs_difference",
            "prefix_score_max_abs_difference",
            "inference_repeat_output_max_abs_difference",
            "inference_repeat_score_max_abs_difference",
        )
    ) or metrics["future_attention_max"] > 1e-7:
        raise RuntimeError(f"Keras MHA 因果语义对照失败: {metrics}")
    return {
        "comparison_scope": "shape_and_causal_semantics_not_projection_value_equality",
        **metrics,
        "passed": True,
    }


def _save_figures(mask: np.ndarray, attention_scores: np.ndarray) -> None:
    """保存因果 mask 与固定合成输入的注意力热力图。"""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5.5, 4.5))
    image = plt.imshow(mask.astype(int), cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(image, ticks=[0, 1], label="Visible (1) / masked (0)")
    plt.xlabel("Key position")
    plt.ylabel("Query position")
    plt.title("Stage E causal mask (T=4)")
    plt.xticks(range(mask.shape[1]))
    plt.yticks(range(mask.shape[0]))
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "stage_e_causal_mask.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 5))
    image = plt.imshow(attention_scores[0, 0], cmap="viridis", vmin=0.0)
    plt.colorbar(image, label="Attention probability")
    plt.xlabel("Key position")
    plt.ylabel("Query position")
    plt.title("Stage E synthetic attention weights (head 0)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "stage_e_attention_weights.png", dpi=160)
    plt.close()


def _write_summary(report: dict[str, object]) -> None:
    """用第一人称写入阶段 E 中文学习总结。"""

    custom = report["custom_attention"]
    formula = report["formula_reference"]
    gradient = report["gradient_and_dropout"]
    text = f"""# 阶段 E 总结：从公式实现因果多头自注意力

## 我完成的内容

我没有直接把 Keras 的完整多头注意力层当作主实现，而是显式完成 Q/K/V 投影、拆头、缩放点积、softmax 前因果遮挡、加权汇总、拼头和输出投影。主配置为 `d_model=64`、4 个 head、每个 head 16 维，共 {report['parameter_count']:,} 个参数。

## 正确性证据

- 恒等投影小矩阵与独立 NumPy 公式的输出最大差：`{formula['output_max_abs_difference']:.3e}`；
- 注意力概率最大差：`{formula['score_max_abs_difference']:.3e}`；
- 改变未来输入后，前缀输出最大差：`{custom['prefix_output_max_abs_difference']:.3e}`；
- 改变未来输入后，前缀权重最大差：`{custom['prefix_score_max_abs_difference']:.3e}`；
- 所有未来位置注意力最大值：`{custom['future_attention_max']:.3e}`；
- 注意力行和最大误差：`{custom['row_sum_max_abs_error']:.3e}`；
- {gradient['gradient_count']} 个可训练变量都获得有限梯度，一次 SGD 更新后的最大参数变化为 `{gradient['max_parameter_change']:.3e}`。

## Keras 对照

我使用 `tf.keras.layers.MultiHeadAttention(..., use_causal_mask=True)` 独立检查了相同的输出形状、注意力形状、未来位置遮挡、前缀不变性和推理确定性。两层没有对齐随机投影权重，因此不比较未经对齐的绝对输出数值；自定义实现的数值正确性由独立公式参考负责。

## 实现中遇到的问题

我最初在 GPU 上同时执行小矩阵公式级 `1e-6` 容差检查，注意力概率差约为 `2.6e-8`，但连续 float32 矩阵乘法的输出差约为 `1.4e-4`。我没有放宽容差，而是把严格小矩阵公式对照固定在 CPU 上，同时继续使用 GPU 验证主配置的真实前向和梯度。最终 CPU 公式输出差为 `{formula['output_max_abs_difference']:.3e}`。这一区分只处理数值精度审计，不改变注意力公式或主设备执行证据。

## 边界

- 本阶段只验证注意力层，没有读取阶段 C 的数据切分，也没有训练语言模型；
- 图中的 attention heatmap 来自固定合成输入和随机初始化参数，只用于观察形状与遮挡；
- 未来信息不变性说明 causal mask 生效，不说明模型已经理解语言；
- 当前没有位置编码、残差、LayerNorm 或前馈网络，因此不是 Transformer Block，也不是 GPT；
- 阶段 F 才会把这些组件组合为 decoder-only 模型并重新建立训练与评测边界。
"""
    SUMMARY_PATH.write_text(text, encoding="utf-8")


def execute(config: StageEConfig) -> dict[str, object]:
    """运行全部确定性检查并生成脱敏公开报告。"""

    set_global_seed(config.seed)
    formula = _formula_check(config.comparison_atol)
    custom_layer, demo_inputs, custom = _custom_causality_check(config)
    # 梯度检查会更新内存中的随机初始化参数，但不会保存权重，也不会读取数据。
    gradient = _gradient_and_dropout_check(custom_layer, demo_inputs)
    keras_reference = _keras_semantic_check(config)
    mask = build_causal_mask(config.mask_example_length).numpy()[0, 0]
    _, visualization_scores = custom_layer(
        demo_inputs, training=False, return_attention_scores=True
    )
    _save_figures(mask, visualization_scores.numpy())

    variable = custom_layer.trainable_variables[0]
    device = getattr(getattr(variable, "value", variable), "device", "unknown")
    report = {
        "schema_version": "tiny_tf_gpt.stage_e_report.v1",
        "status": "verified",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": config.experiment_id,
        "config_fingerprint_sha256": _config_fingerprint(),
        "runtime": {
            "python_version": platform.python_version(),
            "tensorflow_version": tf.__version__,
            "keras_version": tf.keras.__version__,
            "trainable_variable_device": device,
        },
        "configuration": {
            "seed": config.seed,
            "d_model": config.d_model,
            "num_heads": config.num_heads,
            "head_dim": config.head_dim,
            "dropout_rate": config.dropout_rate,
            "use_bias": config.use_bias,
            "demo_batch_size": config.demo_batch_size,
            "demo_sequence_length": config.demo_sequence_length,
            "comparison_atol": config.comparison_atol,
        },
        "parameter_count": custom_layer.count_params(),
        "expected_parameter_count": 4 * config.d_model * config.d_model,
        "causal_mask": {
            "shape": list(mask.shape),
            "values": mask.astype(int).tolist(),
            "meaning": "key_position <= query_position",
            "applied_before_softmax": True,
        },
        "formula_reference": formula,
        "custom_attention": custom,
        "gradient_and_dropout": gradient,
        "keras_semantic_reference": keras_reference,
        "boundaries": {
            "external_api_used": False,
            "language_model_trained": False,
            "stage_c_data_read": False,
            "stage_d_test_metrics_used": False,
            "weights_saved": False,
            "attention_visualization_is_learned_language_evidence": False,
            "is_transformer_block": False,
            "is_gpt": False,
        },
    }
    if report["parameter_count"] != report["expected_parameter_count"]:
        raise RuntimeError("阶段 E 参数量与冻结公式不一致。")
    _write_json(REPORT_PATH, report)
    _write_summary(report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_stage_e_config(CONFIG_PATH)
    if args.dry_run:
        print(json.dumps(build_public_plan(config), ensure_ascii=False, indent=2))
        return 0
    report = execute(config)
    print(
        json.dumps(
            {
                "status": report["status"],
                "parameter_count": report["parameter_count"],
                "formula_output_max_abs_difference": report["formula_reference"][
                    "output_max_abs_difference"
                ],
                "future_attention_max": report["custom_attention"][
                    "future_attention_max"
                ],
                "prefix_output_max_abs_difference": report["custom_attention"][
                    "prefix_output_max_abs_difference"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
