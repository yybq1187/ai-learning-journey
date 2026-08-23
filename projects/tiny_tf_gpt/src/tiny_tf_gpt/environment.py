"""TensorFlow 运行环境的脱敏实算检查。"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import keras
import tensorflow as tf

from tiny_tf_gpt.config import EnvironmentConfig
from tiny_tf_gpt.reproducibility import set_global_seed


def _is_wsl() -> bool:
    release = platform.release().lower()
    return "microsoft" in release or "wsl" in release or bool(os.environ.get("WSL_DISTRO_NAME"))


def _public_device_details(device: tf.config.PhysicalDevice) -> dict[str, Any]:
    """只保留设备复现需要的公开字段，不写本地文件路径。"""

    details = tf.config.experimental.get_device_details(device)
    return {
        "logical_name": device.name,
        "device_type": device.device_type,
        "device_name": str(details.get("device_name", "unknown")),
        "compute_capability": list(details.get("compute_capability", ())),
    }


def _run_device_probe(device_name: str, matrix_size: int, seed: int) -> dict[str, Any]:
    """在指定设备上完成矩阵乘法、梯度和一次参数更新。

    这里检查结果张量的实际设备字符串，避免 GPU 不可用时 TensorFlow 的
    soft placement 把 CPU 计算误报为 GPU 成功。
    """

    started = perf_counter()
    result: dict[str, Any] = {
        "requested_device": device_name,
        "status": "failed",
        "matrix_shape": [matrix_size, matrix_size],
    }
    try:
        with tf.device(device_name):
            left = tf.random.stateless_normal([matrix_size, matrix_size], seed=[seed, 1])
            right = tf.random.stateless_normal([matrix_size, matrix_size], seed=[seed, 2])
            product = tf.linalg.matmul(left, right)
            product_mean = tf.reduce_mean(product)

            variable = tf.Variable([2.0, -1.0], dtype=tf.float32)
            with tf.GradientTape() as tape:
                objective = tf.reduce_sum((variable * 3.0 + 1.0) ** 2)
            gradient = tape.gradient(objective, variable)
            if gradient is None:
                raise RuntimeError("GradientTape 返回了 None 梯度。")

            optimizer = keras.optimizers.SGD(learning_rate=0.01)
            value_before = variable.numpy().tolist()
            optimizer.apply_gradients([(gradient, variable)])
            value_after = variable.numpy().tolist()

            # `.numpy()` 强制同步计算，使计时和异常都覆盖真实设备执行。
            mean_value = float(product_mean.numpy())
            gradient_values = [float(value) for value in gradient.numpy().tolist()]
            tensor_device = product.device

        expected_kind = "GPU" if "GPU" in device_name.upper() else "CPU"
        actual_kind_matches = f"DEVICE:{expected_kind}" in tensor_device.upper()
        finite = math.isfinite(mean_value) and all(math.isfinite(v) for v in gradient_values)
        updated = value_before != value_after
        passed = actual_kind_matches and finite and updated
        result.update(
            {
                "status": "passed" if passed else "failed",
                "tensor_device": tensor_device,
                "actual_device_matches_request": actual_kind_matches,
                "finite_values": finite,
                "parameter_updated": updated,
                "product_mean": mean_value,
                "gradient": gradient_values,
                "value_before": value_before,
                "value_after": value_after,
            }
        )
    except Exception as exc:  # 报告异常类型和简短信息，但不写 traceback 或本地路径。
        result.update(
            {
                "error_type": type(exc).__name__,
                "error_message": str(exc).replace(str(Path.home()), "<HOME>")[:500],
            }
        )
    result["latency_ms"] = round((perf_counter() - started) * 1000, 3)
    return result


def build_environment_report(config: EnvironmentConfig) -> dict[str, Any]:
    """生成不包含认证信息和本地绝对路径的环境报告。"""

    set_global_seed(config.seed, config.enable_op_determinism)
    physical_cpus = tf.config.list_physical_devices("CPU")
    physical_gpus = tf.config.list_physical_devices("GPU")

    # 在 GPU 初始化前尝试启用按需显存增长，降低小型实验占满显存的风险。
    memory_growth: list[dict[str, Any]] = []
    for gpu in physical_gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            memory_growth.append({"device": gpu.name, "enabled": True})
        except (RuntimeError, ValueError) as exc:
            memory_growth.append(
                {"device": gpu.name, "enabled": False, "error_type": type(exc).__name__}
            )

    cpu_probe = _run_device_probe("/CPU:0", config.matrix_size, config.seed)
    gpu_probe = None
    if physical_gpus:
        gpu_probe = _run_device_probe("/GPU:0", config.matrix_size, config.seed)

    cpu_passed = cpu_probe["status"] == "passed"
    gpu_detected = bool(physical_gpus)
    gpu_passed = bool(gpu_probe and gpu_probe["status"] == "passed")
    # CPU 是最低可运行要求；检测到 GPU 时，GPU 实算失败会形成 degraded 状态，
    # 但不会阻止后续使用 CPU 进行小规模学习实验。
    required_passed = cpu_passed
    status = "passed"
    if not cpu_passed:
        status = "failed"
    elif gpu_detected and not gpu_passed:
        status = "degraded_gpu_fallback"

    return {
        "schema_version": "tiny_tf_gpt.environment_report.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python_version": platform.python_version(),
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__,
            "system": platform.system(),
            "machine": platform.machine(),
            "wsl": _is_wsl(),
        },
        "configuration": {
            "seed": config.seed,
            "matrix_size": config.matrix_size,
            "enable_op_determinism": config.enable_op_determinism,
        },
        "devices": {
            "cpu_count": len(physical_cpus),
            "gpu_count": len(physical_gpus),
            "cpus": [_public_device_details(device) for device in physical_cpus],
            "gpus": [_public_device_details(device) for device in physical_gpus],
            "memory_growth": memory_growth,
        },
        "probes": {
            "cpu": cpu_probe,
            "gpu": gpu_probe,
        },
        "summary": {
            "cpu_probe_passed": cpu_passed,
            "gpu_detected": gpu_detected,
            "gpu_probe_passed": gpu_passed,
            "required_probes_passed": required_passed,
            "status": status,
        },
    }


def write_json_report(report: dict[str, Any], path: Path) -> None:
    """以 UTF-8 和稳定缩进写入报告。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
