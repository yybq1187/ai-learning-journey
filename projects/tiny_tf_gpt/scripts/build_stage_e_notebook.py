#!/usr/bin/env python3
"""从阶段 E 公开报告生成并执行只读学习 Notebook。"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "notebooks" / "04_causal_self_attention.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    """构造只读取公开 JSON 和 PNG 的阶段 E Notebook。"""

    cells = [
        nbformat.v4.new_markdown_cell(
            """# 阶段 E：从公式实现因果多头自注意力

这个 Notebook 只读取阶段 E 的公开脱敏报告和图表，不导入注意力执行入口，不读取阶段 C 语料，不更新参数，也不调用外部 API。这里展示的是注意力层正确性证据，不是语言模型训练结果。"""
        ),
        nbformat.v4.new_code_cell(
            """import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

project_root = Path.cwd()
report = json.loads((project_root / "reports" / "stage_e_attention_report.json").read_text(encoding="utf-8"))
report["boundaries"]"""
        ),
        nbformat.v4.new_markdown_cell(
            r"""## 1. Query、Key、Value 与缩放点积

对输入 $X\in\mathbb{R}^{B\times T\times C}$，我分别计算

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V.$$

每个 head 的注意力为

$$\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.$$

$\sqrt{d_k}$ 用于控制点积随维度增大而增长，避免 softmax 过早进入非常尖锐的区域。"""
        ),
        nbformat.v4.new_code_cell(
            """pd.Series({
    "d_model": report["configuration"]["d_model"],
    "num_heads": report["configuration"]["num_heads"],
    "head_dim": report["configuration"]["head_dim"],
    "parameter_count": report["parameter_count"],
})"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 2. 张量形状

主配置把 `[B,T,C]` 投影为三个 `[B,T,C]` 张量，再拆为 `[B,H,T,D]`。Q 和 K 相乘得到 `[B,H,T,T]`，最后把各 head 的 context 拼回 `[B,T,C]`。"""
        ),
        nbformat.v4.new_code_cell(
            "pd.Series(report['custom_attention']['shapes'], name='shape')"
        ),
        nbformat.v4.new_markdown_cell(
            """## 3. causal mask

第三个维度是 query 位置，第四个维度是 key 位置。只有 `key_position <= query_position` 的位置可见。mask 必须在 softmax 前应用，否则未来位置已经参与了概率归一化。"""
        ),
        nbformat.v4.new_code_cell("pd.DataFrame(report['causal_mask']['values'])"),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(project_root / 'reports' / 'figures' / 'stage_e_causal_mask.png')))"
        ),
        nbformat.v4.new_markdown_cell(
            """## 4. 独立公式对照

恒等投影的小矩阵由独立 NumPy 公式计算。参考实现没有调用自定义层的 mask、拆头或 softmax 辅助函数，从而避免用同一逻辑验证自己。"""
        ),
        nbformat.v4.new_code_cell(
            """pd.Series({
    "output_max_abs_difference": report["formula_reference"]["output_max_abs_difference"],
    "score_max_abs_difference": report["formula_reference"]["score_max_abs_difference"],
    "passed": report["formula_reference"]["passed"],
})"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 5. future-token invariance

两组输入的前半部分完全相同，后半部分被替换。如果 causal mask 正确，未来 token 的变化不能改变更早 query 的输出和注意力概率。这个性质比只看一张 mask 图更直接。"""
        ),
        nbformat.v4.new_code_cell(
            """pd.Series({
    key: value
    for key, value in report["custom_attention"].items()
    if key.endswith("difference") or key.endswith("error") or key == "future_attention_max"
})"""
        ),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(project_root / 'reports' / 'figures' / 'stage_e_attention_weights.png')))"
        ),
        nbformat.v4.new_markdown_cell(
            """## 6. 单头与多头

单头只在一个特征子空间计算相似度；多头把通道拆成多个子空间，各自产生 `[T,T]` 权重，再拼接 context。多个 head 并不自动意味着已经学到不同语言关系，尤其这里的参数仍是随机初始化。"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 7. 梯度与 dropout

梯度检查证明 Q/K/V/输出投影能参与反向传播。dropout 只作用于用于计算 context 的概率；为了审计 mask 和归一化，公开返回的 attention scores 保留 dropout 前概率。"""
        ),
        nbformat.v4.new_code_cell("pd.Series(report['gradient_and_dropout'])"),
        nbformat.v4.new_markdown_cell(
            """## 8. 与 Keras 内置层的对照

我用 Keras `MultiHeadAttention(use_causal_mask=True)` 检查形状、未来遮挡、前缀不变性和推理确定性。两层没有对齐随机投影，所以不比较未经对齐的绝对输出值。"""
        ),
        nbformat.v4.new_code_cell("pd.Series(report['keras_semantic_reference'])"),
        nbformat.v4.new_markdown_cell(
            """## 9. 为什么这还不是 Transformer 或 GPT

当前层没有位置编码、残差连接、LayerNorm、前馈网络和语言模型输出头，也没有在文本上训练。future-token invariance 只证明信息边界正确，不能证明语言理解。阶段 F 才会把这些组件组合成 decoder-only 模型。"""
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
