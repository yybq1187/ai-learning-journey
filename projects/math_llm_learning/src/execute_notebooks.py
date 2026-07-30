"""在项目目录中执行两个只读 notebook 并保存输出。"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from create_notebooks import NOTEBOOK_DIR, write_notebooks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOKS = (
    NOTEBOOK_DIR / "offline_pipeline.ipynb",
    NOTEBOOK_DIR / "paired_experiment_analysis.ipynb",
)


def execute_notebook(path: Path, timeout: int = 180) -> None:
    """执行单个 notebook；工作目录固定为阶段二项目根目录。"""
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )
    client.execute(cwd=str(PROJECT_ROOT))
    path.write_text(nbformat.writes(notebook) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    """重新生成后执行，确保源码单元与保存输出同步。"""
    parser = argparse.ArgumentParser(description="执行阶段二只读 notebook。")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    write_notebooks()
    for path in DEFAULT_NOTEBOOKS:
        execute_notebook(path, args.timeout)
        print(f"已执行：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
