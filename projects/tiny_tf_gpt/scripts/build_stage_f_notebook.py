#!/usr/bin/env python3
"""从阶段 F 公开报告生成并执行只读学习 Notebook。"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "notebooks" / "05_decoder_only_gpt_architecture.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    """构造只读取阶段 F JSON 和 PNG 的 Notebook。"""

    cells = [
        nbformat.v4.new_markdown_cell(
            """# 阶段 F：Pre-LN Transformer Block 与字符级 Decoder-only GPT

这个 Notebook 只读取阶段 F 的公开脱敏报告和两张图，不导入模型或执行入口，不读取语料，不计算梯度，也不发起训练。这里展示的是随机初始化模型的结构验证，不是语言模型效果。"""
        ),
        nbformat.v4.new_code_cell(
            """import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

project_root = Path.cwd()
report = json.loads((project_root / "reports" / "stage_f_decoder_report.json").read_text(encoding="utf-8"))
report["boundaries"]"""
        ),
        nbformat.v4.new_markdown_cell(
            r"""## 1. 完整前向路径

输入字符 ID 的形状是 $[B,T]$。token embedding 与位置 embedding 相加后得到 $[B,T,C]$，经过四个 decoder Block、最终 LayerNorm 和词表投影，得到 $[B,T,V]$ logits。每个位置的 logits 用来预测下一个字符。"""
        ),
        nbformat.v4.new_code_cell("pd.Series(report['shape_trace'], name='shape')"),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(project_root / 'reports' / 'figures' / 'stage_f_decoder_architecture.png')))"
        ),
        nbformat.v4.new_markdown_cell(
            r"""## 2. Pre-LN 与残差

每个 Block 固定执行：

$$x_1=x+\operatorname{Dropout}(\operatorname{Attention}(\operatorname{LN}_1(x))),$$

$$x_2=x_1+\operatorname{FFN}(\operatorname{LN}_2(x_1)).$$

LayerNorm 位于子层之前，因此称为 Pre-LN。残差路径让输入可以直接绕过注意力或 FFN。"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 3. token 与位置表示

相同字符具有相同 token embedding，但位于不同位置时会加上不同的可学习位置向量。没有位置表示，自注意力只能看到内容集合，无法直接区分先后位置。"""
        ),
        nbformat.v4.new_code_cell("pd.Series(report['position_representation'])"),
        nbformat.v4.new_markdown_cell(
            """## 4. 参数量

输入 embedding、位置 embedding、四个 Block、最终 LayerNorm 和独立输出投影分别计数。输出投影没有与 token embedding 共享权重。"""
        ),
        nbformat.v4.new_code_cell("pd.Series(report['theoretical_parameters'])"),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(project_root / 'reports' / 'figures' / 'stage_f_parameter_breakdown.png')))"
        ),
        nbformat.v4.new_markdown_cell(
            """## 5. 完整模型的因果性

只修改序列后半部分时，前半部分的 logits 和每层前缀注意力都应保持不变。这个检查把阶段 E 的局部注意力性质扩展到了 embedding、四个 Block、最终归一化和输出头组成的完整前向路径。"""
        ),
        nbformat.v4.new_code_cell(
            """pd.DataFrame(report["causality"]["layers"]).set_index("layer_index")"""
        ),
        nbformat.v4.new_code_cell(
            """pd.Series({
    "prefix_logit_max_abs_difference": report["causality"]["prefix_logit_max_abs_difference"],
    "causality_passed": report["causality"]["passed"],
})"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 6. 梯度、dropout 与序列化

合成目标只用于确认所有参数位于反向图中；没有创建优化器，也没有更新权重。三个 dropout 路径只在训练模式生效。临时模型文件用于 Keras 往返检查，完成后立即删除。"""
        ),
        nbformat.v4.new_code_cell(
            """pd.DataFrame({
    "gradient": {
        "variable_count": report["gradients"]["trainable_variable_count"],
        "all_finite": report["gradients"]["all_gradients_finite"],
        "all_nonzero": report["gradients"]["all_gradient_norms_nonzero"],
        "parameters_unchanged": report["gradients"]["parameters_unchanged"],
    },
    "dropout": {
        "variable_count": None,
        "all_finite": report["dropout"]["passed"],
        "all_nonzero": None,
        "parameters_unchanged": True,
    },
    "serialization": {
        "variable_count": None,
        "all_finite": report["serialization"]["passed"],
        "all_nonzero": None,
        "parameters_unchanged": True,
    },
})"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 7. 为什么这仍不是训练完成的语言模型

模型结构现在符合 decoder-only GPT 风格，但全部参数仍是随机初始化。形状正确、梯度可达和因果遮挡正确，只说明程序具备进入训练阶段的条件。阶段 G 才会读取训练窗口、运行优化器、按验证损失保存 checkpoint，并报告 loss、perplexity 和生成样例。"""
        ),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python", "version": "3.13"}
    return notebook


def main() -> int:
    notebook = build_notebook()
    client = NotebookClient(notebook, timeout=120, kernel_name="python3")
    executed = client.execute(cwd=str(PROJECT_ROOT))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(executed, OUTPUT)
    print(f"wrote executed notebook: {OUTPUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
