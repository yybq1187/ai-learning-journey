"""构建只读取公开报告的阶段三 Notebook。"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "stage3_evaluation_validity.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    cells = [
        nbformat.v4.new_markdown_cell(
            "# 阶段三：评测有效性与数学任务集 v2\n\n"
            "我在这个 Notebook 中只读取公开 JSON/JSONL 报告，不发起模型调用，也不读取 `.env` 或 `artifacts/`。"
        ),
        nbformat.v4.new_code_cell(
            "import json\nfrom pathlib import Path\nfrom collections import Counter\n"
            "import pandas as pd\nimport matplotlib.pyplot as plt\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "REPORTS = PROJECT_ROOT / 'reports'\nDATA = PROJECT_ROOT / 'data'\n"
            "print('项目目录名:', PROJECT_ROOT.name)"
        ),
        nbformat.v4.new_markdown_cell("## 60 条任务的数据边界"),
        nbformat.v4.new_code_cell(
            "tasks = [json.loads(line) for line in (DATA / 'math_tasks_v2.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]\n"
            "task_df = pd.DataFrame([{k: row[k] for k in ['id','topic','task_type','split','difficulty','family_id']} for row in tasks])\n"
            "display(pd.crosstab(task_df['topic'], task_df['task_type']))\n"
            "display(pd.crosstab(task_df['topic'], task_df['split']))\n"
            "print('任务/唯一题面/family:', len(tasks), len({r['question'] for r in tasks}), len({r['family_id'] for r in tasks}))"
        ),
        nbformat.v4.new_markdown_cell("## 评测器 v2 离线校准"),
        nbformat.v4.new_code_cell(
            "calibration = json.loads((REPORTS / 'evaluation_v2_calibration.json').read_text(encoding='utf-8'))\n"
            "print('一致率:', calibration['passed_count'], '/', calibration['case_count'], '=', calibration['consistency'])\n"
            "display(pd.DataFrame(calibration['details'])[['case_id','method','expected_status','actual_status','passed']])"
        ),
        nbformat.v4.new_markdown_cell("## 阶段二结果为何需要重审"),
        nbformat.v4.new_code_cell(
            "reaudit = json.loads((REPORTS / 'stage2_reaudit_summary.json').read_text(encoding='utf-8'))\n"
            "display(pd.DataFrame([reaudit['overall']]))\n"
            "print('旧自动失败不能直接解释为数学错误；分层复核确认 19 条正确、1 条错误。')"
        ),
        nbformat.v4.new_markdown_cell("## 20 题、40 项真实配对实验"),
        nbformat.v4.new_code_cell(
            "experiment = json.loads((REPORTS / 'stage3_paired_summary.json').read_text(encoding='utf-8'))\n"
            "rows = [json.loads(line) for line in (REPORTS / 'stage3_paired_results.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]\n"
            "metric_rows=[]\n"
            "for variant in ['baseline','retrieval']:\n"
            "    stats=experiment['variants'][variant]\n"
            "    metric_rows.append({'variant':variant,'structure':stats['structure_pass']['rate'],'deterministic_auto':stats['deterministic_pass']['rate'],'concept_auto':stats['concept_pass']['rate'],'needs_review':stats['needs_review']['rate'],'tokens':stats['tokens']['total'],'latency_min':stats['latency_ms_total']/60000})\n"
            "display(pd.DataFrame(metric_rows))"
        ),
        nbformat.v4.new_markdown_cell("## 自动状态和人工核心结论必须分开"),
        nbformat.v4.new_code_cell(
            "audit = json.loads((REPORTS / 'stage3_manual_audit_summary.json').read_text(encoding='utf-8'))\n"
            "auto_counts = pd.crosstab(pd.Series([r['variant'] for r in rows], name='variant'), pd.Series([r['evaluation_v2']['automatic_status'] for r in rows], name='automatic_status'))\n"
            "display(auto_counts)\n"
            "display(pd.DataFrame(audit['by_variant']).T)\n"
            "print('人工核心结论:', audit['mathematical_status_counts'])\n"
            "print('解释严谨性已复核:', audit['manual_explanation_rigor_reviewed'])"
        ),
        nbformat.v4.new_markdown_cell("## 检索命中、引用 ID 与内容支持"),
        nbformat.v4.new_code_cell(
            "retrieval = json.loads((REPORTS / 'stage3_retrieval_evaluation.json').read_text(encoding='utf-8'))\n"
            "print('BM25 Recall@3:', retrieval['recalled_source_count'], '/', retrieval['expected_source_count'])\n"
            "print('引用内容支持:', audit['retrieval_citation_support_counts'])\n"
            "print('结论：高 Recall 和合法 source_id 仍不能替代逐条内容支持复核。')"
        ),
        nbformat.v4.new_markdown_cell("## 真实资源消耗"),
        nbformat.v4.new_code_cell(
            "resource = pd.DataFrame(metric_rows).set_index('variant')[['tokens','latency_min']]\n"
            "display(resource)\n"
            "resource.plot(kind='bar', subplots=True, layout=(1,2), figsize=(9,3.5), legend=False, title=['tokens','latency (minutes)'])\n"
            "plt.tight_layout(); plt.show()\n"
            "print('没有配置价格，因此不估造费用。')"
        ),
        nbformat.v4.new_markdown_cell(
            "## 当前限制\n\n"
            "- 任务只有 60 条，真实实验只使用其中 20 条。\n"
            "- 所有题面是自编学习样例，不是通用基准。\n"
            "- 40/40 核心结论正确只描述本批回答，不能外推。\n"
            "- explanation 任务没有人工审查证明严谨性。\n"
            "- Codex CLI 自带系统上下文，不能等同于直接 API。\n"
            "- 评测器保守拒绝完整句子是可见限制，不在实验后改规则追分。"
        ),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata.language_info = {"name": "python", "version": "3"}
    return notebook


def main() -> int:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    # 在项目目录执行，使所有路径稳定；Notebook 本身不会触发网络或真实调用。
    client = NotebookClient(notebook, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(PROJECT_ROOT)}})
    client.execute()
    nbformat.write(notebook, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
