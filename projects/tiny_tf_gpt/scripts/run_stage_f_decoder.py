#!/usr/bin/env python3
"""执行阶段 F dry-run 或随机初始化 decoder-only GPT 结构验证。"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tempfile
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

from tiny_tf_gpt.experiments.stage_f import (  # noqa: E402
    StageFConfig,
    expected_parameter_breakdown,
    load_stage_f_config,
)
from tiny_tf_gpt.models import CharacterDecoderOnlyGPT  # noqa: E402
from tiny_tf_gpt.reproducibility import set_global_seed  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "configs" / "stage_f_decoder.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "stage_f_decoder_report.json"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "STAGE_F_SUMMARY.md"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def _config_fingerprint() -> str:
    return hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


def build_public_plan(config: StageFConfig) -> dict[str, object]:
    """只用配置公式构造计划，不实例化模型或读取数据。"""

    parameters = expected_parameter_breakdown(config)
    return {
        "schema_version": "tiny_tf_gpt.stage_f_plan.v1",
        "experiment_id": config.experiment_id,
        "vocabulary_size": config.vocabulary_size,
        "context_length": config.context_length,
        "d_model": config.d_model,
        "num_heads": config.num_heads,
        "num_layers": config.num_layers,
        "expected_parameter_count": parameters["total"],
        "external_api_used": False,
        "data_split_read": False,
        "model_initialized": False,
        "language_model_training_initialized": False,
        "mode": "dry-run",
    }


def _build_model(config: StageFConfig) -> CharacterDecoderOnlyGPT:
    return CharacterDecoderOnlyGPT(
        vocabulary_size=config.vocabulary_size,
        context_length=config.context_length,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        d_ff=config.d_ff,
        embedding_dropout_rate=config.embedding_dropout_rate,
        attention_dropout_rate=config.attention_dropout_rate,
        residual_dropout_rate=config.residual_dropout_rate,
        layer_norm_epsilon=config.layer_norm_epsilon,
        attention_use_bias=config.attention_use_bias,
        ffn_use_bias=config.ffn_use_bias,
        output_use_bias=config.output_use_bias,
        tie_token_embeddings=config.tie_token_embeddings,
        seed=config.seed,
        name="character_decoder_only_gpt",
    )


def _synthetic_ids(config: StageFConfig) -> tf.Tensor:
    values = np.arange(
        config.demo_batch_size * config.demo_sequence_length, dtype=np.int32
    ).reshape(config.demo_batch_size, config.demo_sequence_length)
    return tf.constant(values % config.vocabulary_size)


def _shape_trace(
    model: CharacterDecoderOnlyGPT, input_ids: tf.Tensor
) -> tuple[dict[str, object], tf.Tensor, tuple[tf.Tensor, ...]]:
    token, position, combined = model.embedding_components(input_ids)
    hidden = model.embedding_dropout(combined, training=False)
    block_shapes: list[list[int]] = []
    score_shapes: list[list[int]] = []
    scores_all: list[tf.Tensor] = []
    for block in model.blocks:
        hidden, scores = block(
            hidden, training=False, return_attention_scores=True
        )
        block_shapes.append(hidden.shape.as_list())
        score_shapes.append(scores.shape.as_list())
        scores_all.append(scores)
    final_hidden = model.final_layer_norm(hidden)
    logits = model.vocabulary_projection(final_hidden)
    return (
        {
            "input_ids": input_ids.shape.as_list(),
            "token_embedding": token.shape.as_list(),
            "position_embedding": position.shape.as_list(),
            "combined_embedding": combined.shape.as_list(),
            "block_outputs": block_shapes,
            "attention_scores": score_shapes,
            "final_hidden": final_hidden.shape.as_list(),
            "logits": logits.shape.as_list(),
        },
        logits,
        tuple(scores_all),
    )


def _actual_parameter_breakdown(model: CharacterDecoderOnlyGPT) -> dict[str, object]:
    blocks = [block.count_params() for block in model.blocks]
    result = {
        "token_embedding": model.token_embedding.count_params(),
        "position_embedding": model.position_embedding.count_params(),
        "blocks": blocks,
        "all_blocks": sum(blocks),
        "final_layer_norm": model.final_layer_norm.count_params(),
        "output_projection": model.vocabulary_projection.count_params(),
    }
    result["total"] = sum(
        int(value) if not isinstance(value, list) else sum(value)
        for key, value in result.items()
        if key != "all_blocks"
    )
    return result


def _future_weight_max(scores: np.ndarray) -> float:
    length = scores.shape[-1]
    future = np.triu(np.ones((length, length), dtype=bool), k=1)
    return float(np.max(scores[..., future])) if future.any() else 0.0


def _causality_check(
    model: CharacterDecoderOnlyGPT, config: StageFConfig
) -> dict[str, object]:
    original = _synthetic_ids(config).numpy()
    changed = original.copy()
    prefix_length = config.demo_sequence_length // 2
    changed[:, prefix_length:] = (
        changed[:, prefix_length:] + config.vocabulary_size // 2
    ) % config.vocabulary_size
    logits_a, scores_a = model(
        original, training=False, return_attention_scores=True
    )
    logits_b, scores_b = model(
        changed, training=False, return_attention_scores=True
    )
    prefix_logit_diff = float(
        np.max(
            np.abs(
                logits_a[:, :prefix_length].numpy()
                - logits_b[:, :prefix_length].numpy()
            )
        )
    )
    per_layer: list[dict[str, float | int]] = []
    for index, (first, second) in enumerate(zip(scores_a, scores_b, strict=True)):
        first_values = first.numpy()
        per_layer.append(
            {
                "layer_index": index,
                "prefix_score_max_abs_difference": float(
                    np.max(
                        np.abs(
                            first_values[:, :, :prefix_length]
                            - second[:, :, :prefix_length].numpy()
                        )
                    )
                ),
                "future_attention_max": _future_weight_max(first_values),
                "row_sum_max_abs_error": float(
                    np.max(np.abs(first_values.sum(axis=-1) - 1.0))
                ),
            }
        )
    passed = prefix_logit_diff <= config.comparison_atol and all(
        item["prefix_score_max_abs_difference"] <= config.comparison_atol
        and item["future_attention_max"] <= 1e-7
        and item["row_sum_max_abs_error"] <= config.comparison_atol
        for item in per_layer
    )
    return {
        "prefix_length": prefix_length,
        "prefix_logit_max_abs_difference": prefix_logit_diff,
        "layers": per_layer,
        "passed": bool(passed),
    }


def _position_check(
    model: CharacterDecoderOnlyGPT, config: StageFConfig
) -> dict[str, object]:
    repeated = tf.constant([[7, 7]], tf.int32)
    token, position, combined = model.embedding_components(repeated)
    token_difference = float(np.max(np.abs(token[:, 0].numpy() - token[:, 1].numpy())))
    position_difference = float(np.max(np.abs(position[0].numpy() - position[1].numpy())))
    combined_difference = float(
        np.max(np.abs(combined[:, 0].numpy() - combined[:, 1].numpy()))
    )
    return {
        "same_token_embedding_max_abs_difference": token_difference,
        "position_embedding_max_abs_difference": position_difference,
        "combined_embedding_max_abs_difference": combined_difference,
        "passed": token_difference <= config.comparison_atol
        and position_difference > 0.0
        and combined_difference > 0.0,
    }


def _gradient_values(gradient: tf.Tensor | tf.IndexedSlices) -> tf.Tensor:
    return gradient.values if isinstance(gradient, tf.IndexedSlices) else gradient


def _gradient_check(
    model: CharacterDecoderOnlyGPT, input_ids: tf.Tensor, config: StageFConfig
) -> dict[str, object]:
    targets = (input_ids + 1) % config.vocabulary_size
    before = [variable.numpy().copy() for variable in model.trainable_variables]
    with tf.GradientTape() as tape:
        logits = model(input_ids, training=False)
        losses = tf.keras.losses.sparse_categorical_crossentropy(
            targets, logits, from_logits=True
        )
        loss = tf.reduce_mean(losses)
    gradients = tape.gradient(loss, model.trainable_variables)
    records: list[dict[str, object]] = []
    for variable, gradient in zip(model.trainable_variables, gradients, strict=True):
        name = getattr(variable, "path", variable.name)
        if gradient is None:
            records.append({"variable": name, "present": False})
            continue
        values = _gradient_values(gradient)
        records.append(
            {
                "variable": name,
                "present": True,
                "finite": bool(tf.reduce_all(tf.math.is_finite(values)).numpy()),
                "norm": float(tf.linalg.global_norm([values]).numpy()),
            }
        )
    unchanged = all(
        np.array_equal(previous, variable.numpy())
        for previous, variable in zip(before, model.trainable_variables, strict=True)
    )
    all_present = all(record.get("present") for record in records)
    all_finite = all(record.get("finite") for record in records)
    all_nonzero = all(float(record.get("norm", 0.0)) > 0.0 for record in records)
    return {
        "synthetic_cross_entropy": float(loss.numpy()),
        "trainable_variable_count": len(model.trainable_variables),
        "gradient_count": sum(bool(record.get("present")) for record in records),
        "all_gradients_finite": all_finite,
        "all_gradient_norms_nonzero": all_nonzero,
        "variable_gradients": records,
        "parameters_unchanged": unchanged,
        "optimizer_created": False,
        "optimizer_update_performed": False,
        "passed": all_present and all_finite and all_nonzero and unchanged,
    }


def _dropout_check(
    model: CharacterDecoderOnlyGPT, input_ids: tf.Tensor
) -> dict[str, object]:
    inference_a = model(input_ids, training=False).numpy()
    inference_b = model(input_ids, training=False).numpy()
    training_a = model(input_ids, training=True).numpy()
    training_b = model(input_ids, training=True).numpy()
    _, _, combined = model.embedding_components(input_ids)
    embedding_training = model.embedding_dropout(combined, training=True).numpy()
    normalized = model.blocks[0].layer_norm_1(combined)
    attention_inference = model.blocks[0].attention(
        normalized, training=False
    ).numpy()
    attention_training = model.blocks[0].attention(
        normalized, training=True
    ).numpy()
    residual_training = model.blocks[0].attention_output_dropout(
        attention_inference, training=True
    ).numpy()
    result = {
        "inference_repeat_max_abs_difference": float(
            np.max(np.abs(inference_a - inference_b))
        ),
        "training_repeat_max_abs_difference": float(
            np.max(np.abs(training_a - training_b))
        ),
        "training_vs_inference_max_abs_difference": float(
            np.max(np.abs(training_a - inference_a))
        ),
        "embedding_dropout_active": bool(
            np.max(np.abs(embedding_training - combined.numpy())) > 0.0
        ),
        "attention_dropout_active": bool(
            np.max(np.abs(attention_training - attention_inference)) > 0.0
        ),
        "residual_dropout_active": bool(
            np.max(np.abs(residual_training - attention_inference)) > 0.0
        ),
    }
    result["passed"] = (
        result["inference_repeat_max_abs_difference"] == 0.0
        and result["training_repeat_max_abs_difference"] > 0.0
        and result["training_vs_inference_max_abs_difference"] > 0.0
        and result["embedding_dropout_active"]
        and result["attention_dropout_active"]
        and result["residual_dropout_active"]
    )
    return result


def _serialization_check(
    model: CharacterDecoderOnlyGPT, input_ids: tf.Tensor, config: StageFConfig
) -> dict[str, object]:
    expected = model(input_ids, training=False).numpy()
    serialized = tf.keras.utils.serialize_keras_object(model)
    restored_config = tf.keras.utils.deserialize_keras_object(serialized)
    restored_config(input_ids, training=False)
    restored_config.set_weights(model.get_weights())
    memory_difference = float(
        np.max(np.abs(expected - restored_config(input_ids, training=False).numpy()))
    )
    temporary_removed = False
    with tempfile.TemporaryDirectory(prefix="stage_f_keras_") as directory:
        model_path = Path(directory) / "decoder.keras"
        model.save(model_path)
        restored_file = tf.keras.models.load_model(model_path)
        file_difference = float(
            np.max(np.abs(expected - restored_file(input_ids, training=False).numpy()))
        )
    temporary_removed = not Path(directory).exists()
    return {
        "memory_round_trip_max_abs_difference": memory_difference,
        "temporary_keras_round_trip_max_abs_difference": file_difference,
        "temporary_artifact_removed": temporary_removed,
        "persistent_weight_artifact_created": False,
        "passed": memory_difference <= config.comparison_atol
        and file_difference <= config.comparison_atol
        and temporary_removed,
    }


def _variable_device(model: CharacterDecoderOnlyGPT) -> str:
    variable = model.trainable_variables[0]
    value = getattr(variable, "value", variable)
    return str(getattr(value, "device", "unknown"))


def _architecture_figure(path: Path, config: StageFConfig) -> None:
    labels = [
        "Token IDs\n[B,T]",
        "Token + Position\nEmbedding",
        "Embedding\nDropout",
        f"{config.num_layers} x Pre-LN\nTransformer Block",
        "Final\nLayerNorm",
        "Vocabulary\nProjection",
        "Logits\n[B,T,V]",
    ]
    figure, axis = plt.subplots(figsize=(14, 3.2))
    axis.set_xlim(-0.5, len(labels) - 0.5)
    axis.set_ylim(-0.8, 0.8)
    axis.axis("off")
    for index, label in enumerate(labels):
        axis.text(
            index,
            0,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.45", "fc": "#dceeff", "ec": "#3274a1"},
        )
        if index < len(labels) - 1:
            axis.annotate(
                "",
                xy=(index + 0.68, 0),
                xytext=(index + 0.32, 0),
                arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#333333"},
            )
    axis.set_title("Stage F decoder-only forward path (random initialization)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _parameter_figure(path: Path, breakdown: dict[str, int]) -> None:
    labels = ["Token emb.", "Position emb.", "4 blocks", "Final LN", "LM head"]
    values = [
        breakdown["token_embedding"],
        breakdown["position_embedding"],
        breakdown["all_blocks"],
        breakdown["final_layer_norm"],
        breakdown["output_projection"],
    ]
    figure, axis = plt.subplots(figsize=(9, 4.8))
    bars = axis.bar(labels, values, color=["#4c78a8", "#72b7b2", "#f58518", "#54a24b", "#e45756"])
    axis.set_ylabel("Trainable parameters")
    axis.set_title(f"Stage F parameter breakdown (total {breakdown['total']:,})")
    axis.ticklabel_format(axis="y", style="plain")
    for bar, value in zip(bars, values, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=9)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _write_summary(report: dict[str, object]) -> None:
    shapes = report["shape_trace"]
    causality = report["causality"]
    gradients = report["gradients"]
    text = f"""# 阶段 F：Pre-LN Transformer Block 与字符级 Decoder-only GPT

## 我完成了什么

我把阶段 E 的手写因果注意力组合进四个 Pre-LN Transformer Block，并加入字符 token embedding、可学习位置 embedding、逐位置前馈网络、残差连接、最终 LayerNorm 和独立词表投影。固定模型共有 **{report['actual_parameter_count']:,}** 个可训练参数，随机初始化前向输出形状为 `{shapes['logits']}`。

## 我怎样检查结构

- 四层输出都保持 `[B,T,128]`，四组注意力概率都是 `[B,4,T,T]`；
- 改变未来 token 后，前缀 logits 最大差为 `{causality['prefix_logit_max_abs_difference']:.3e}`；
- 所有未来注意力均为 0，未 dropout 的注意力概率行和只含浮点舍入误差；
- 53 个可训练变量全部获得有限且非零梯度，参数在检查前后保持不变；
- embedding、attention 和 residual dropout 均在训练模式启用，推理模式重复调用完全一致；
- 内存和临时 `.keras` 往返后的 logits 都在冻结容差内一致，临时文件已经删除。

## 当前边界

阶段 F 只验证随机初始化模型的结构、信息边界、梯度和工程接口。我没有读取原始或处理正文，没有运行优化器更新，没有训练语言模型，也没有保存 checkpoint。随机 logits、attention 或位置表示不能被解释为已经学到语言模式。下一步阶段 G 才会建立训练、验证、checkpoint 和恢复流程。

## 实施中遇到的问题

第一次执行使用了 Keras 已移除的旧模型序列化入口，程序在写报告前停止。改用当前对象序列化接口后，内存往返通过，但临时 `.keras` 加载未恢复同一组变量，logits 最大差约为 4.64。Keras 的警告指向子类化模型缺少显式构建协议；我为 Block 和完整模型补充 `build()`，没有改变冻结配置或容差。最终内存和文件往返 logits 最大差都为 0，临时文件已经删除。
"""
    SUMMARY_PATH.write_text(text, encoding="utf-8")


def run_execute(config: StageFConfig) -> dict[str, object]:
    set_global_seed(config.seed)
    model = _build_model(config)
    input_ids = _synthetic_ids(config)
    # 先通过完整公开接口统一建立所有子层，再读取教学用的中间形状。
    # 避免先单独调用子层后，Keras 又尝试执行一次模型级 build。
    model(input_ids, training=False)
    shape_trace, logits, scores = _shape_trace(model, input_ids)
    del scores
    theoretical = expected_parameter_breakdown(config)
    actual = _actual_parameter_breakdown(model)
    maximum_logits = model(
        tf.zeros([1, config.context_length], tf.int32), training=False
    )
    causality = _causality_check(model, config)
    position = _position_check(model, config)
    gradients = _gradient_check(model, input_ids, config)
    dropout = _dropout_check(model, input_ids)
    serialization = _serialization_check(model, input_ids, config)

    checks = {
        "demo_shape": logits.shape.as_list()
        == [config.demo_batch_size, config.demo_sequence_length, config.vocabulary_size],
        "maximum_context_shape": maximum_logits.shape.as_list()
        == [1, config.context_length, config.vocabulary_size],
        "parameter_formula_matches": theoretical["total"] == 824_576,
        "parameter_actual_matches": actual["total"] == theoretical["total"] == model.count_params(),
        "variable_count": len(model.trainable_variables) == 53,
        "causality": bool(causality["passed"]),
        "position_embedding": bool(position["passed"]),
        "gradients": bool(gradients["passed"]),
        "dropout": bool(dropout["passed"]),
        "serialization": bool(serialization["passed"]),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"阶段 F 验证失败，未写公开报告: {failed}")

    report: dict[str, object] = {
        "schema_version": "tiny_tf_gpt.stage_f_report.v1",
        "status": "verified",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": config.experiment_id,
        "config_fingerprint_sha256": _config_fingerprint(),
        "runtime": {
            "python_version": platform.python_version(),
            "tensorflow_version": tf.__version__,
            "keras_version": tf.keras.__version__,
            "trainable_variable_device": _variable_device(model),
        },
        "configuration": {
            "vocabulary_size": config.vocabulary_size,
            "context_length": config.context_length,
            "d_model": config.d_model,
            "num_heads": config.num_heads,
            "head_dim": config.head_dim,
            "num_layers": config.num_layers,
            "d_ff": config.d_ff,
            "embedding_dropout_rate": config.embedding_dropout_rate,
            "attention_dropout_rate": config.attention_dropout_rate,
            "residual_dropout_rate": config.residual_dropout_rate,
            "layer_norm_epsilon": config.layer_norm_epsilon,
            "tie_token_embeddings": config.tie_token_embeddings,
        },
        "vocabulary_contract": {
            "vocabulary_size": config.vocabulary_size,
            "vocabulary_fingerprint": config.vocabulary_fingerprint,
            "vocabulary_manifest_read_during_execute": False,
        },
        "theoretical_parameters": theoretical,
        "actual_parameters": actual,
        "actual_parameter_count": model.count_params(),
        "trainable_variable_count": len(model.trainable_variables),
        "shape_trace": shape_trace,
        "maximum_context_logits_shape": maximum_logits.shape.as_list(),
        "causality": causality,
        "position_representation": position,
        "gradients": gradients,
        "dropout": dropout,
        "serialization": serialization,
        "checks": checks,
        "boundaries": {
            "external_api_used": False,
            "raw_or_processed_text_read": False,
            "data_split_read": False,
            "stage_d_test_metrics_used": False,
            "language_model_trained": False,
            "optimizer_update_performed": False,
            "weights_persisted": False,
            "checkpoint_created": False,
            "is_decoder_only_gpt_architecture": True,
            "is_trained_language_model": False,
        },
    }
    _architecture_figure(FIGURE_DIR / "stage_f_decoder_architecture.png", config)
    _parameter_figure(FIGURE_DIR / "stage_f_parameter_breakdown.png", theoretical)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_summary(report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_stage_f_config(CONFIG_PATH)
    if args.dry_run:
        print(json.dumps(build_public_plan(config), ensure_ascii=False, indent=2))
        return 0
    report = run_execute(config)
    print(
        json.dumps(
            {
                "status": report["status"],
                "experiment_id": report["experiment_id"],
                "actual_parameter_count": report["actual_parameter_count"],
                "report": str(REPORT_PATH.relative_to(PROJECT_ROOT)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
