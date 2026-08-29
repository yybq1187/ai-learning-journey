#!/usr/bin/env python3
"""从阶段 B 的公开报告生成并执行只读学习 Notebook。"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "notebooks" / "01_tensorflow_and_data.ipynb",
    )
    parser.add_argument("--no-execute", action="store_true")
    return parser.parse_args()


def build_notebook() -> nbformat.NotebookNode:
    """构造只读取脱敏 JSON 报告的 Notebook 内容。"""

    cells = [
        nbformat.v4.new_markdown_cell(
            """# 阶段 B：TensorFlow 张量、自动微分与 `tf.data`

这个 Notebook 读取已经由脚本真实生成的公开报告，集中展示张量形状、广播、动态批大小、数据顺序、mini-batch 训练和执行模式差异。它不会下载数据、读取 `.env`，也不会启动语言模型训练。"""
        ),
        nbformat.v4.new_code_cell(
            """import json
from pathlib import Path
import pandas as pd

project_root = Path.cwd()
report_path = project_root / "reports" / "stage_b_foundations_report.json"
report = json.loads(report_path.read_text(encoding="utf-8"))
report["summary"]"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 1. 标量、向量、矩阵和批量张量

`rank` 是轴的数量，`shape` 记录每个轴的长度。批量张量 `[2, 3, 4]` 可以理解为 2 个样本，每个样本含 3×4 的数值。"""
        ),
        nbformat.v4.new_code_cell(
            """tensor_report = report["tensor_operations"]
pd.DataFrame([
    {"名称": name, "rank": tensor_report[name]["rank"], "shape": tensor_report[name]["shape"]}
    for name in ["scalar", "vector", "matrix", "batch"]
])"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 2. 广播、矩阵乘法和动态形状

广播比较的是从右向左对应的维度：维度相等或其中一个为 1 才合法。`[2, 3] + [3]` 会把长度为 3 的向量用于矩阵的每一行。矩阵乘法 `[2, 3] @ [3, 2]` 则要求内侧的两个 3 相等。"""
        ),
        nbformat.v4.new_code_cell(
            """{
    "broadcast": tensor_report["broadcast"],
    "matmul": tensor_report["matmul"],
    "reshape": tensor_report["reshape"],
    "transpose": tensor_report["transpose"],
    "gather": tensor_report["gather"],
    "dynamic_shape": tensor_report["dynamic_shape"],
}"""
        ),
        nbformat.v4.new_markdown_cell(
            """静态签名中的 `None` 表示构图时允许不同的批大小；运行时 `tf.shape` 仍能得到本次输入的 2 或 4。这不是“没有形状”，而是某个维度在追踪时保持动态。"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 3. `tf.data` 的边界和复现

流水线顺序是 `shuffle → map → batch → prefetch`。集合划分先于这些操作完成，训练 ID 与测试 ID 由程序检查为不重叠。相同 seed 产生相同顺序；最后 5 条样本没有被默认丢弃。"""
        ),
        nbformat.v4.new_code_cell(
            """data = report["data_pipeline"]
{
    "pipeline": data["pipeline"],
    "train/test": (data["train_sample_count"], data["test_sample_count"]),
    "batch_sizes": data["batch_sizes"],
    "same_seed_order_equal": data["same_seed_order_equal"],
    "different_seed_order_changed": data["different_seed_order_changed"],
    "train_test_ids_disjoint": data["train_test_ids_disjoint"],
    "map_before": data["map_original_preview"],
    "map_after": data["map_result_preview"],
}"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 4. 手工更新与 Keras SGD

两条路径使用相同初始参数、mini-batch 顺序、前向函数和 MSE。手工路径执行 `variable.assign_sub(lr * gradient)`；Keras 路径由 `SGD.apply_gradients` 完成同一更新。"""
        ),
        nbformat.v4.new_code_cell(
            """regression = report["linear_regression"]
pd.DataFrame([
    {
        "更新方式": key,
        "初始损失": value["initial_train_loss"],
        "最终训练损失": value["final_train_loss"],
        "测试损失": value["test_loss"],
        "weight": value["learned_weight"],
        "bias": value["learned_bias"],
    }
    for key, value in [
        ("manual", regression["manual"]),
        ("keras_optimizer", regression["keras_optimizer"]),
    ]
])"""
        ),
        nbformat.v4.new_code_cell(
            """pd.DataFrame(regression["manual"]["loss_trace"])"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 5. Eager 与 `@tf.function`

Eager 模式便于逐步调试；`@tf.function` 会追踪 TensorFlow 运算并复用计算图。这个纯 TensorFlow 多项式示例中，两者输出和梯度完全一致，但 Python 副作用、输入签名变化和动态控制流在图模式下需要额外检查。"""
        ),
        nbformat.v4.new_code_cell(
            """report["execution_modes"]"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 6. 当前结论与边界

- 我已经验证张量形状、合法/非法广播、矩阵乘法、动态批大小和索引操作。
- 我已经验证同种子下的输入顺序和参数初始化可复现。
- 我已经验证手工更新与 Keras SGD 在相同条件下得到一致参数，并让 MSE 明显下降。
- 这些结果仍是 TensorFlow 基础实验，不是文本建模，也不是 GPT 训练结果。
- 后续进入字符 tokenizer 前，我仍需要能够不看代码解释 `Y=XW+b`、MSE 和一次 mini-batch 更新。"""
        ),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {
        "display_name": "TinyTF-GPT Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata.language_info = {"name": "python", "version": "3.13"}
    return notebook


def main() -> int:
    args = parse_args()
    notebook = build_notebook()
    if not args.no_execute:
        client = NotebookClient(
            notebook,
            timeout=120,
            kernel_name="python3",
            resources={"metadata": {"path": str(PROJECT_ROOT)}},
        )
        client.execute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, args.output)
    print(f"Notebook written: {args.output.relative_to(PROJECT_ROOT)}")
    print(f"Executed: {not args.no_execute}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
