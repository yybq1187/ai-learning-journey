#!/usr/bin/env python3
"""从公开阶段 C 报告生成并执行只读 Notebook。"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "notebooks" / "02_character_data_pipeline.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    cells = [
        nbformat.v4.new_markdown_cell(
            """# 阶段 C：字符语料、词表与下一字符窗口

这个 Notebook 只读取公开的脱敏报告和字符词表，不读取原始文本、`.env` 或本地缓存，也不训练模型。它展示真实数据经过哈希校验、最小清洗、连续切分和训练集词表编码后的结构。"""
        ),
        nbformat.v4.new_code_cell(
            """import json
from pathlib import Path
import pandas as pd

project_root = Path.cwd()
report = json.loads((project_root / "reports" / "stage_c_data_report.json").read_text(encoding="utf-8"))
vocabulary = json.loads((project_root / "data" / "manifests" / "char_vocabulary.json").read_text(encoding="utf-8"))
report["boundaries"]"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 1. 来源与完整性

原始文本保留在 Git 忽略目录。公开 manifest 记录官方 URL、字节数和 SHA-256，因此我能判断本地文件是否仍是准备阶段使用的同一份快照。"""
        ),
        nbformat.v4.new_code_cell(
            """{key: report["source"][key] for key in ["source_id", "title", "author", "raw_byte_count", "raw_sha256", "redistribution_policy"]}"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 2. 最小清洗与连续切分

清洗只处理编码、BOM 和换行，不删除大小写、标点或空格。90%/5%/5% 的连续区间先于窗口构造确定，因此任何滑动窗口都只属于一个集合。"""
        ),
        nbformat.v4.new_code_cell(
            """pd.DataFrame(report["split"]["partitions"])[["name", "start", "end_exclusive", "character_count", "unknown_character_count", "window_count", "batch_count"]]"""
        ),
        nbformat.v4.new_code_cell(
            """report["split"]["boundary_checks"]"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 3. 训练集字符词表

词表只从训练区间建立，`[UNK]` 固定为 0。验证集和测试集出现训练阶段未见字符时会映射为 0，但不会反向修改词表。"""
        ),
        nbformat.v4.new_code_cell(
            """{
    "vocabulary_size": vocabulary["vocabulary_size"],
    "unknown_token": vocabulary["unknown_token"],
    "construction_scope": vocabulary["construction_scope"],
    "first_20_entries": vocabulary["entries"][:20],
    "fingerprint": vocabulary["fingerprint_sha256"],
}"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 4. 下一字符监督样本

每个完整窗口含 129 个 token。输入取前 128 个，标签取后 128 个，因此同一位置的目标是输入的下一个字符。窗口步长 64 会产生重叠上下文，但不会越过切分边界。"""
        ),
        nbformat.v4.new_code_cell("report[\"language_model_windows\"]"),
        nbformat.v4.new_markdown_cell(
            """## 5. 当前结论与限制

- 我已经建立可校验的真实文本来源，而不是把语料内容直接提交到仓库。
- 我已经验证训练集、验证集和测试集连续、不重叠且完整覆盖清洗文本。
- 我已经验证字符 ID 的 round-trip、未知字符处理和输入/标签右移关系。
- 当前只完成了数据层。窗口数量很多不等于模型已经学习；阶段 C 没有定义网络、损失训练或文本生成。"""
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
