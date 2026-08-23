"""构建并执行阶段六离线检查点 Notebook。

当前 Notebook 只总结任务、回归、检索和 dry-run。真实 50 项结果获得授权并完成后，
同一文件会继续加入正式指标和六张图；离线版本不会用空数据伪造模型图表。
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "stage6_evaluator_protocol.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    cells = [
        nbformat.v4.new_markdown_cell(
            "# 阶段六：统一数学值、概念语法与协议封存\n\n"
            "我在这个离线检查点只读取可公开报告。Notebook 不读取 `.env`、`artifacts/` "
            "或原始日志，不导入真实实验入口，也不会发起模型调用。"
        ),
        nbformat.v4.new_code_cell(
            "import json\nfrom pathlib import Path\nfrom collections import Counter\nimport pandas as pd\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "DATA = PROJECT_ROOT / 'data'\nREPORTS = PROJECT_ROOT / 'reports'\n"
            "def load_json(path):\n    return json.loads(path.read_text(encoding='utf-8'))\n"
            "def load_jsonl(path):\n    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]\n"
            "tasks = load_jsonl(DATA / 'math_tasks_v4.jsonl')\n"
            "regression = load_json(REPORTS / 'stage6_evaluator_v4_regression.json')\n"
            "retrieval = load_json(REPORTS / 'stage6_retrieval_pre_freeze.json')\n"
            "plan = load_json(REPORTS / 'stage6_offline_plan.json')\n"
            "print('只读公开离线报告；模型调用数:', regression['model_calls'])"
        ),
        nbformat.v4.new_markdown_cell("## 80 条任务和三个集合"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame([\n"
            "    {'集合': split, '任务数': sum(t['split']==split for t in tasks)}\n"
            "    for split in ['development','calibration','protocol_sealed_evaluation']\n"
            "]))\n"
            "display(pd.crosstab(pd.Series([t['split'] for t in tasks], name='集合'), pd.Series([t['topic'] for t in tasks], name='主题')))\n"
            "formal=[t for t in tasks if t['split']=='protocol_sealed_evaluation']\n"
            "print('正式任务:', len(formal), '；确定性:', sum(t['task_type']=='deterministic' for t in formal), '；概念:', sum(t['task_type']=='concept' for t in formal))"
        ),
        nbformat.v4.new_markdown_cell("## 统一数学值与概念语法离线回归"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame([{\n"
            "    '人工样例': regression['case_count'],\n"
            "    '符合预期': regression['matched_count'],\n"
            "    '模型调用': regression['model_calls'],\n"
            "    '范围': regression['scope'],\n"
            "}]))\n"
            "print('这些样例由人工编写，只验证评测程序，不代表真实模型表现。')"
        ),
        nbformat.v4.new_markdown_cell("## 冻结前 BM25 检索覆盖"),
        nbformat.v4.new_code_cell(
            "recall=retrieval['recall_at_3']\n"
            "display(pd.DataFrame([{'任务数':retrieval['task_count'], 'Recall@3':f\"{recall['numerator']}/{recall['denominator']}\", '比例':recall['ratio']}]))\n"
            "misses=[row for row in retrieval['rows'] if not row['recall_at_3_hit']]\n"
            "display(pd.DataFrame(misses)[['task_id','topic','query','retrieved_source_ids','expected_source_ids']])\n"
            "print('查询严格等于题面；Recall 只表示冻结教材 source 的词项覆盖。')"
        ),
        nbformat.v4.new_markdown_cell("## 50 项 dry-run 与暂停边界"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame([{\n"
            "    '正式任务':plan['task_count'], '计划项':plan['planned_call_count'],\n"
            "    'baseline_v4':plan['variant_counts']['baseline_v4'],\n"
            "    'retrieval_v4':plan['variant_counts']['retrieval_v4'],\n"
            "    'retrieval_tool_v4':plan['variant_counts']['retrieval_tool_v4'],\n"
            "    '模型':plan['model'], '后端':plan['execution_backend'],\n"
            "    '真实调用初始化':plan['model_calls_initialized'],\n"
            "}]))\n"
            "print(plan['mode'])"
        ),
        nbformat.v4.new_markdown_cell(
            "## 当前边界\n\n"
            "- 这里是离线冻结检查点，不包含阶段六真实模型表现。\n"
            "- `3.5` 与 `7/2` 的桥梁、概念否定与冲突规则只通过人工回归验证。\n"
            "- BM25 沿用阶段五配置，没有同时更换检索器。\n"
            "- explanation 仍为 `not_manually_reviewed`。\n"
            "- 真实 50 项调用必须在用户再次明确确认后才能开始。"
        ),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata.language_info = {"name": "python", "version": "3"}
    return notebook


def main() -> int:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    NotebookClient(
        notebook, timeout=180, kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    ).execute(cwd=str(PROJECT_ROOT))
    nbformat.write(notebook, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
