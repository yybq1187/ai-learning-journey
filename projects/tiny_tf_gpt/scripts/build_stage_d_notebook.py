#!/usr/bin/env python3
"""从公开阶段 D 报告生成并执行只读 Notebook。"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "notebooks" / "03_bigram_language_model.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    cells = [
        nbformat.v4.new_markdown_cell(
            """# 阶段 D：字符级 Bigram 语言模型

这个 Notebook 只读取公开脱敏报告和图表，不读取原始语料、checkpoint 或本地训练状态，也不启动训练。Bigram 只依据当前字符预测下一个字符，是后续注意力模型的最小基线。"""
        ),
        nbformat.v4.new_code_cell(
            """import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

project_root = Path.cwd()
report = json.loads((project_root / "reports" / "stage_d_bigram_report.json").read_text(encoding="utf-8"))
report["boundaries"]"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 1. 最小语言模型结构

词表大小是 66，转移表形状是 66×66，因此只有 4,356 个参数。输入 `[B,T]` 后，每个字符查询一行 logits，输出 `[B,T,66]`。长度 128 只提供并行监督位置，不改变模型只看当前字符的事实。"""
        ),
        nbformat.v4.new_code_cell("report[\"model\"]"),
        nbformat.v4.new_markdown_cell(
            """## 2. 均匀初始化与交叉熵

所有 logits 从 0 开始时，66 个字符概率相等，理论 loss 是 `log(66)`，理论困惑度是 66。真实初始评估应与理论值一致。"""
        ),
        nbformat.v4.new_code_cell("report[\"initial_metrics\"]"),
        nbformat.v4.new_markdown_cell("## 3. 训练与验证"),
        nbformat.v4.new_code_cell(
            """history = pd.DataFrame([
    {
        "epoch": row["epoch"],
        "train_loss": row["train"]["loss"],
        "validation_loss": row["validation"]["loss"],
        "train_ppl": row["train"]["perplexity"],
        "validation_ppl": row["validation"]["perplexity"],
        "gradient_norm": row["mean_gradient_norm"],
        "checkpoint_saved": row["checkpoint_saved"],
    }
    for row in report["training"]["history"]
])
history"""
        ),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(project_root / 'reports' / 'figures' / 'stage_d_loss_curve.png')))"
        ),
        nbformat.v4.new_markdown_cell("## 4. 均匀、计数与可训练 Bigram"),
        nbformat.v4.new_code_cell(
            """pd.DataFrame([
    {"model": "uniform", **report["baselines"]["uniform"]["test"]},
    {"model": "count_bigram", **report["baselines"]["count_bigram"]["test"]},
    {"model": "trainable_bigram", **report["final_metrics"]["test"]},
])"""
        ),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(project_root / 'reports' / 'figures' / 'stage_d_baseline_comparison.png')))"
        ),
        nbformat.v4.new_markdown_cell("## 5. 已学习的局部转移概率"),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(project_root / 'reports' / 'figures' / 'stage_d_transition_heatmap.png')))"
        ),
        nbformat.v4.new_markdown_cell(
            """## 6. 固定种子生成

Greedy 容易进入重复循环；温度升高会增加随机性，但不能让 Bigram 获得人物、句法或跨句记忆。下面的文本是模型输出，不是对解释质量的人工评审。"""
        ),
        nbformat.v4.new_code_cell(
            """for sample in report["generations"]:
    print(f"--- temperature={sample['temperature']} ---")
    print(sample["text"])
    print()"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 7. 当前结论与限制

- 我已经真实完成 logits、稀疏交叉熵、GradientTape、Adam、验证选优、checkpoint 恢复、测试和采样闭环。
- 测试集只在最佳验证 checkpoint 恢复后评估一次。
- Count Bigram 和可训练 Bigram 都只利用局部转移；局部词形不等于长程语言理解。
- 本阶段没有位置编码、注意力、Transformer 或 GPT。"""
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
    notebook = build_notebook()
    NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    ).execute()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, OUTPUT)
    print(f"Notebook written and executed: {OUTPUT.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
