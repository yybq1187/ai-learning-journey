#!/usr/bin/env python3
"""运行阶段 D dry-run、训练冒烟或正式字符 Bigram 实验。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict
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

from tiny_tf_gpt.baselines.count_bigram import (  # noqa: E402
    evaluate_count_bigram,
    fit_count_bigram,
)
from tiny_tf_gpt.experiments.stage_d import (  # noqa: E402
    StageDConfig,
    load_prepared_stage_d_data,
    load_stage_d_config,
)
from tiny_tf_gpt.generation.character_sampling import generate_token_ids  # noqa: E402
from tiny_tf_gpt.models.bigram import BigramLanguageModel  # noqa: E402
from tiny_tf_gpt.reproducibility import set_global_seed  # noqa: E402
from tiny_tf_gpt.training.bigram_trainer import (  # noqa: E402
    compiled_train_step,
    evaluate_dataset,
    train_bigram,
)


CONFIG_PATH = PROJECT_ROOT / "configs" / "stage_d_bigram.json"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "stage_d_bigram"
REPORT_PATH = PROJECT_ROOT / "reports" / "stage_d_bigram_report.json"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _config_fingerprint() -> str:
    return hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


def _build_model(config: StageDConfig) -> BigramLanguageModel:
    model = BigramLanguageModel(config.vocabulary_size, zero_initialize=True)
    model(tf.zeros([1, config.context_length], dtype=tf.int32))
    if model.count_params() != config.vocabulary_size**2:
        raise RuntimeError("Bigram 参数量与 V×V 不一致。")
    return model


def _public_plan(config: StageDConfig, data: object) -> dict[str, object]:
    return {
        "schema_version": "tiny_tf_gpt.stage_d_plan.v1",
        "experiment_id": config.experiment_id,
        "model_type": config.model_type,
        "parameter_count": config.vocabulary_size**2,
        "vocabulary_size": config.vocabulary_size,
        "context_length": config.context_length,
        "batch_size": config.batch_size,
        "window_counts": {
            name: len(data.windows[name].inputs) for name in ("train", "validation", "test")
        },
        "max_epochs": config.max_epochs,
        "optimizer": config.optimizer,
        "learning_rate": config.learning_rate,
        "test_evaluation_policy": "once_after_best_validation_checkpoint",
        "external_api_used": False,
        "model_training_initialized": False,
        "mode": "dry-run",
    }


def run_smoke(config: StageDConfig, data: object) -> dict[str, object]:
    """完成单批更新和固定 20 step 训练，不读取 validation/test。"""

    set_global_seed(config.seed)
    model = _build_model(config)
    optimizer = tf.keras.optimizers.Adam(config.learning_rate)
    optimizer.build(model.trainable_variables)
    first_inputs, first_targets = next(iter(data.datasets["train"]))
    before = float(
        tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(
                first_targets, model(first_inputs), from_logits=True
            )
        ).numpy()
    )
    norms: list[float] = []
    losses: list[float] = []
    iterator = iter(data.datasets["train"].repeat())
    for _ in range(config.smoke_steps):
        inputs, targets = next(iterator)
        loss_sum, _, token_count, norm, _ = compiled_train_step(
            model,
            optimizer,
            inputs,
            targets,
            tf.constant(config.gradient_clip_norm, tf.float32),
        )
        losses.append(float(loss_sum.numpy()) / int(token_count.numpy()))
        norms.append(float(norm.numpy()))
    after = float(
        tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(
                first_targets, model(first_inputs), from_logits=True
            )
        ).numpy()
    )
    result = {
        "schema_version": "tiny_tf_gpt.stage_d_smoke.v1",
        "status": "passed",
        "steps": config.smoke_steps,
        "input_shape": first_inputs.shape.as_list(),
        "target_shape": first_targets.shape.as_list(),
        "logits_shape": model(first_inputs).shape.as_list(),
        "parameter_count": model.count_params(),
        "initial_batch_loss": before,
        "final_same_batch_loss": after,
        "last_step_loss": losses[-1],
        "mean_gradient_norm": sum(norms) / len(norms),
        "all_finite": all(math.isfinite(value) for value in losses + norms),
        "validation_read": False,
        "test_read": False,
    }
    if not result["all_finite"] or after >= before:
        raise RuntimeError("阶段 D 短训练冒烟没有得到有限且下降的同批损失。")
    _write_json(ARTIFACT_DIR / "smoke_report.json", result)
    return result


def _uniform_metrics(model: BigramLanguageModel, datasets: dict[str, object]) -> dict[str, dict[str, object]]:
    return {name: asdict(evaluate_dataset(model, datasets[name])) for name in ("validation", "test")}


def _save_figures(report: dict[str, object], learned_probabilities: np.ndarray, tokenizer: object) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    history = report["training"]["history"]
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train"]["loss"] for row in history]
    validation_loss = [row["validation"]["loss"] for row in history]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o", label="Train loss")
    plt.plot(epochs, validation_loss, marker="o", label="Validation loss")
    plt.axhline(math.log(report["model"]["vocabulary_size"]), linestyle="--", label="Uniform log(V)")
    plt.axvline(report["training"]["best_epoch"], color="gray", linestyle=":", label="Best epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy")
    plt.title("Stage D Bigram training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "stage_d_loss_curve.png", dpi=160)
    plt.close()

    labels = ["Uniform", "Count Bigram", "Trainable Bigram"]
    val = [
        report["baselines"]["uniform"]["validation"]["loss"],
        report["baselines"]["count_bigram"]["validation"]["loss"],
        report["final_metrics"]["validation"]["loss"],
    ]
    test = [
        report["baselines"]["uniform"]["test"]["loss"],
        report["baselines"]["count_bigram"]["test"]["loss"],
        report["final_metrics"]["test"]["loss"],
    ]
    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, val, width, label="Validation")
    plt.bar(x + width / 2, test, width, label="Test")
    plt.xticks(x, labels)
    plt.ylabel("Cross-entropy")
    plt.title("Uniform, count and trainable Bigram")
    plt.legend()
    for index, value in enumerate(val):
        plt.text(index - width / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=8)
    for index, value in enumerate(test):
        plt.text(index + width / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "stage_d_baseline_comparison.png", dpi=160)
    plt.close()

    characters = [character for character in " \netaoinr" if character in tokenizer.token_to_id]
    ids = [tokenizer.token_to_id[character] for character in characters]
    matrix = learned_probabilities[np.ix_(ids, ids)]
    display = ["\\n" if character == "\n" else "space" if character == " " else character for character in characters]
    plt.figure(figsize=(7, 6))
    image = plt.imshow(matrix, cmap="Blues", aspect="auto")
    plt.colorbar(image, label="P(next | current)")
    plt.xticks(range(len(display)), display)
    plt.yticks(range(len(display)), display)
    plt.xlabel("Next character")
    plt.ylabel("Current character")
    plt.title("Selected learned Bigram transitions")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "stage_d_transition_heatmap.png", dpi=160)
    plt.close()


def _write_summary(report: dict[str, object]) -> None:
    training = report["training"]
    final = report["final_metrics"]
    text = f"""# 阶段 D 总结：字符级 Bigram 语言模型

## 我完成的闭环

我在阶段 C 固定的数据、词表和窗口上实现了一个字符 Bigram。模型只有一个 66×66 的转移 logits 表，共 4,356 个可训练参数；它用当前字符预测下一个字符，不包含位置编码、注意力或 Transformer。

## 正式实验结果

- 实验 ID：`{report['experiment_id']}`；
- 实际训练 epoch：{len(training['history'])}；
- 最佳验证 epoch：{training['best_epoch']}；
- 初始均匀验证 loss：{report['initial_metrics']['validation']['loss']:.6f}；
- 最佳模型验证 loss：{final['validation']['loss']:.6f}；
- 最佳模型验证 perplexity：{final['validation']['perplexity']:.6f}；
- 测试 loss：{final['test']['loss']:.6f}；
- 测试 perplexity：{final['test']['perplexity']:.6f}；
- 测试 token accuracy：{final['test']['token_accuracy']:.6f}；
- checkpoint 恢复 logits 最大差：{report['checkpoint']['restore_max_abs_difference']:.3e}。

第一次正式尝试在训练、恢复和测试计算完成后，因 Keras 包装变量没有直接的 `.device` 属性而在报告阶段失败。修正只涉及设备字段读取，第二次使用同一冻结配置确定性重跑；因此本地测试集实际计算总次数为 {report['execution_audit']['total_local_test_evaluations']}，但没有根据第一次未展示的指标调参或选择模型。

## 对照

均匀分布的理论 loss 为 `log(66)`，困惑度为 66。计数式 Bigram 只统计训练序列相邻字符并使用 Laplace 平滑；可训练 Bigram 通过 GradientTape 和 Adam 学习同类转移关系。三者的验证和测试结果均保存在机器可读报告中。

## 生成

我使用同一最佳 checkpoint、固定 prompt 和 stateless seed，分别保存 greedy、0.5、1.0 和 1.5 温度样例。温度改变随机性，但不能弥补 Bigram 只看一个字符的结构限制。

## 边界

- 测试集在最佳验证 checkpoint 恢复后评估一次；
- 原始文本、权重和训练状态保留在 Git 忽略目录；
- token accuracy 会受空格、换行和高频字符影响；
- 长度 128 只表示并行监督位置，不表示模型使用 128 字符上下文；
- 本阶段不是 GPT，也没有训练 Transformer。
"""
    path = PROJECT_ROOT / "reports" / "STAGE_D_SUMMARY.md"
    path.write_text(text, encoding="utf-8")


def run_execute(config: StageDConfig, data: object) -> dict[str, object]:
    set_global_seed(config.seed)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ARTIFACT_DIR / "best.weights.h5"
    initial_model = _build_model(config)
    initial_metrics = _uniform_metrics(initial_model, data.datasets)
    expected_uniform_loss = math.log(config.vocabulary_size)
    if abs(initial_metrics["validation"]["loss"] - expected_uniform_loss) > 1e-5:
        raise RuntimeError("零初始化验证 loss 与 log(V) 不一致。")

    model = _build_model(config)
    optimizer = tf.keras.optimizers.Adam(config.learning_rate)
    training = train_bigram(
        model,
        optimizer,
        data.datasets["train"],
        data.datasets["validation"],
        max_epochs=config.max_epochs,
        clip_norm=config.gradient_clip_norm,
        patience=config.early_stopping_patience,
        min_delta=config.early_stopping_min_delta,
        checkpoint_path=checkpoint_path,
        checkpoint_relative_path="artifacts/stage_d_bigram/best.weights.h5",
    )
    # 在进入测试集之前先持久化训练/验证轨迹。即使后续报告代码失败，也能
    # 区分训练证据与测试后处理错误，避免再次丢失完整历史。
    _write_json(ARTIFACT_DIR / "training_state.json", asdict(training))

    # 两个模型加载同一最佳权重，以验证 checkpoint 序列化本身不改变 logits。
    model.load_weights(checkpoint_path)
    restored = _build_model(config)
    restored.load_weights(checkpoint_path)
    validation_inputs, _ = next(iter(data.datasets["validation"]))
    reference_logits = model(validation_inputs, training=False)
    restored_logits = restored(validation_inputs, training=False)
    restore_difference = float(tf.reduce_max(tf.abs(reference_logits - restored_logits)).numpy())
    if restore_difference > 1e-7:
        raise RuntimeError("checkpoint 恢复后的 logits 不一致。")

    # 测试集只在最佳 checkpoint 已加载并通过一致性检查后进入一次评估。
    final_validation = evaluate_dataset(restored, data.datasets["validation"])
    final_test = evaluate_dataset(restored, data.datasets["test"])

    count_model = fit_count_bigram(
        data.token_ids["train"],
        vocabulary_size=config.vocabulary_size,
        alpha=config.count_bigram_alpha,
    )
    count_metrics = {
        name: asdict(
            evaluate_count_bigram(
                count_model,
                data.windows[name].inputs,
                data.windows[name].targets,
            )
        )
        for name in ("validation", "test")
    }

    prompt = data.tokenizer.encode(config.generation_prompt)
    if prompt.unknown_count:
        raise ValueError("冻结 generation_prompt 包含训练词表未知字符。")
    generations: list[dict[str, object]] = []
    for temperature in config.generation_temperatures:
        ids = generate_token_ids(
            restored,
            prompt.token_ids,
            max_new_tokens=config.generation_length,
            temperature=temperature,
            base_seed=config.seed,
        )
        generations.append(
            {
                "temperature": temperature,
                "seed": config.seed,
                "prompt": config.generation_prompt,
                "new_token_count": config.generation_length,
                "text": data.tokenizer.decode(ids),
            }
        )

    learned_probabilities = tf.nn.softmax(
        restored.transition_logits.embeddings, axis=-1
    ).numpy()
    keras_variable = restored.trainable_variables[0]
    variable_device = getattr(keras_variable, "device", None)
    if variable_device is None:
        variable_device = getattr(keras_variable.value, "device", "unknown")
    report: dict[str, object] = {
        "schema_version": "tiny_tf_gpt.stage_d_report.v1",
        "status": "experimented",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": config.experiment_id,
        "config_fingerprint_sha256": _config_fingerprint(),
        "runtime": {
            "python_version": platform.python_version(),
            "tensorflow_version": tf.__version__,
            "keras_version": tf.keras.__version__,
            "trainable_variable_device": str(variable_device),
        },
        "data_contract": {
            "source_sha256": config.source_sha256,
            "clean_sha256": config.clean_sha256,
            "vocabulary_fingerprint": config.vocabulary_fingerprint,
            "split_sha256": {
                "train": config.train_split_sha256,
                "validation": config.validation_split_sha256,
                "test": config.test_split_sha256,
            },
            "window_counts": {
                name: len(data.windows[name].inputs) for name in ("train", "validation", "test")
            },
            "test_used_for_selection": False,
        },
        "model": {
            "type": config.model_type,
            "vocabulary_size": config.vocabulary_size,
            "parameter_count": restored.count_params(),
            "uses_attention": False,
            "uses_position_embedding": False,
            "effective_context_characters": 1,
            "initialization": "zeros",
        },
        "initial_metrics": {
            "theoretical_uniform_loss": expected_uniform_loss,
            "theoretical_uniform_perplexity": float(config.vocabulary_size),
            **initial_metrics,
        },
        "training": {
            "optimizer": config.optimizer,
            "learning_rate": config.learning_rate,
            "gradient_clip_norm": config.gradient_clip_norm,
            "best_epoch": training.best_epoch,
            "best_validation_loss": training.best_validation_loss,
            "stopped_early": training.stopped_early,
            "total_training_seconds": training.total_training_seconds,
            "history": [asdict(row) for row in training.history],
        },
        "checkpoint": {
            "stored_in_git_ignored_directory": True,
            "best_weights_exist_locally": checkpoint_path.exists(),
            "restore_max_abs_difference": restore_difference,
        },
        "baselines": {
            "uniform": initial_metrics,
            "count_bigram": {
                "alpha": config.count_bigram_alpha,
                **count_metrics,
            },
        },
        "final_metrics": {
            "validation": asdict(final_validation),
            "test": asdict(final_test),
            "test_evaluation_count": 1,
        },
        "execution_audit": {
            "successful_attempt_number": 2,
            "prior_attempt_status": "reporting_error_after_test_evaluation",
            "prior_attempt_error_type": "keras_variable_device_attribute_error",
            "model_or_hyperparameters_changed_after_failure": False,
            "prior_result_used_for_selection": False,
            "current_attempt_test_evaluations": 1,
            "total_local_test_evaluations": 2,
        },
        "generations": generations,
        "boundaries": {
            "raw_text_committed": False,
            "checkpoint_committed": False,
            "external_api_used": False,
            "uses_long_context": False,
            "is_transformer": False,
            "is_gpt": False,
        },
    }
    _write_json(REPORT_PATH, report)
    _save_figures(report, learned_probabilities, data.tokenizer)
    _write_summary(report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_stage_d_config(CONFIG_PATH)
    data = load_prepared_stage_d_data(PROJECT_ROOT, config)
    if args.dry_run:
        print(json.dumps(_public_plan(config, data), ensure_ascii=False, indent=2))
        return 0
    if args.smoke:
        print(json.dumps(run_smoke(config, data), ensure_ascii=False, indent=2))
        return 0
    report = run_execute(config, data)
    print(
        json.dumps(
            {
                "status": report["status"],
                "best_epoch": report["training"]["best_epoch"],
                "validation_loss": report["final_metrics"]["validation"]["loss"],
                "test_loss": report["final_metrics"]["test"]["loss"],
                "test_evaluation_count": report["final_metrics"]["test_evaluation_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
