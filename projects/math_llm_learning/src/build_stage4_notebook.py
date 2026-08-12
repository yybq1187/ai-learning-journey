"""构建并执行只读取公开报告的阶段四 Notebook。"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

from make_stage4_figures import build_figures, write_corpus_summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "stage4_controlled_tool_workflow.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    """返回只依赖 ``reports/`` 公开文件的 Notebook 对象。"""

    cells = [
        nbformat.v4.new_markdown_cell(
            "# 阶段四：短答案契约、受控数学工具与学习助手 v2\n\n"
            "我在这个 Notebook 中只读取公开脱敏报告，不发起模型调用，也不读取本地凭据或原始实验日志。"
        ),
        nbformat.v4.new_code_cell(
            "import json\nfrom pathlib import Path\nfrom collections import Counter\n"
            "import pandas as pd\nfrom IPython.display import Image, display\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "REPORTS = PROJECT_ROOT / 'reports'\n"
            "def load_json(name):\n    return json.loads((REPORTS / name).read_text(encoding='utf-8'))\n"
            "def load_jsonl(name):\n    return [json.loads(line) for line in (REPORTS / name).read_text(encoding='utf-8').splitlines() if line.strip()]\n"
            "summary = load_json('stage4_fixed_summary.json')\n"
            "retrieval = load_json('stage4_retrieval_evaluation.json')\n"
            "posthoc = load_json('stage4_posthoc_format_diagnostic.json')\n"
            "corpus = load_json('stage4_corpus_summary.json')\n"
            "rows = load_jsonl('stage4_fixed_results.jsonl')\n"
            "print('已加载公开记录:', len(rows))"
        ),
        nbformat.v4.new_markdown_cell("## 15 条固定评测任务\n\n这些题在阶段四设计期间已经可见，因此我不把它们称为严格盲测 holdout。"),
        nbformat.v4.new_code_cell(
            "task_df = pd.DataFrame([{k: row[k] for k in ['task_id','topic','task_type']} for row in rows]).drop_duplicates()\n"
            "display(pd.crosstab(task_df['topic'], task_df['task_type']))\n"
            "print('任务数:', len(task_df), '；每个主题:', task_df.groupby('topic').size().to_dict())"
        ),
        nbformat.v4.new_markdown_cell("## 40 条固定教材语料"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame({'主题': corpus['topic_counts'].keys(), '片段数': corpus['topic_counts'].values()}))\n"
            "display(pd.DataFrame({'教材': corpus['source_title_counts'].keys(), '片段数': corpus['source_title_counts'].values()}))\n"
            "print('语料总数:', corpus['record_count'], '；许可分布:', corpus['license_counts'])"
        ),
        nbformat.v4.new_markdown_cell("## 35 个冻结实验项与运行状态"),
        nbformat.v4.new_code_cell(
            "status_table = pd.crosstab(pd.Series([row['variant'] for row in rows], name='variant'), pd.Series([row['call_status'] for row in rows], name='call_status'))\n"
            "display(status_table)\n"
            "print('初始矩阵完整:', summary['complete_initial_matrix'])\n"
            "print('成功调用:', summary['call_success_count'], '/', summary['record_count'])\n"
            "print('首项 Schema 失败被保留且没有重试；其余 34 项成功。')"
        ),
        nbformat.v4.new_markdown_cell("## 结构检查与冻结短答案检查"),
        nbformat.v4.new_code_cell(
            "metric_rows=[]\n"
            "for variant, stats in summary['variants'].items():\n"
            "    metric_rows.append({\n"
            "        'variant': variant,\n"
            "        'structure': f\"{stats['structure_pass']['numerator']}/{stats['structure_pass']['denominator']}\",\n"
            "        'short_answer_decided': f\"{stats['short_answer_pass']['numerator']}/{stats['short_answer_pass']['denominator']}\",\n"
            "        'high_confidence_failure': stats['high_confidence_failure_count'],\n"
            "        'needs_review': stats['needs_review_count'],\n"
            "    })\n"
            "display(pd.DataFrame(metric_rows))\n"
            "print('短答案分母只包括冻结规则能够自动作出通过/失败判断的项目，不能和 35 个实验项直接混为同一分母。')"
        ),
        nbformat.v4.new_markdown_cell("## 5 条确定性题与工具一致性"),
        nbformat.v4.new_code_cell(
            "tool_primary = summary['variants']['retrieval_tool_v2']\n"
            "tool_diag = posthoc['variants']['retrieval_tool_v2']\n"
            "display(pd.DataFrame([{\n"
            "    '工具执行': f\"{tool_primary['tool_execution_pass']['numerator']}/{tool_primary['tool_execution_pass']['denominator']}\",\n"
            "    '冻结工具一致性': f\"{tool_primary['tool_answer_consistent']['numerator']}/{tool_primary['tool_answer_consistent']['denominator']}\",\n"
            "    '结果后有限格式一致性': f\"{tool_diag['tool_posthoc_consistent']['numerator']}/{tool_diag['tool_posthoc_consistent']['denominator']}\",\n"
            "}]))\n"
            "print('结果后诊断是在查看回答后建立的，只用于定位自然语言短答案的格式误判，不替代冻结主指标。')"
        ),
        nbformat.v4.new_markdown_cell("## BM25 Recall@3 与引用检查"),
        nbformat.v4.new_code_cell(
            "fixed = retrieval['fixed_evaluation']; development = retrieval['development_calibration']\n"
            "print('固定评测集 Recall@3:', fixed['recalled_source_count'], '/', fixed['expected_source_count'], '=', round(fixed['recall_at_k'], 4))\n"
            "print('开发/校准集 Recall@3:', development['recalled_source_count'], '/', development['expected_source_count'], '=', round(development['recall_at_k'], 4))\n"
            "citation_rows=[]\n"
            "for variant in ['retrieval_v2','retrieval_tool_v2']:\n"
            "    stats=summary['variants'][variant]\n"
            "    citation_rows.append({'variant':variant, **{name: f\"{stats[name]['numerator']}/{stats[name]['denominator']}\" for name in ['citation_present','citation_known','citation_retrieved','citation_expected_relevant']}})\n"
            "display(pd.DataFrame(citation_rows))\n"
            "print('来源 ID 合法、来自 Top-3 或属于预登记来源，仍不能证明引用内容支持模型的每个结论。')"
        ),
        nbformat.v4.new_markdown_cell("## Token、延迟与错误类型"),
        nbformat.v4.new_code_cell(
            "resource_rows=[]\nerror_counter=Counter()\n"
            "for variant, stats in summary['variants'].items():\n"
            "    resource_rows.append({'variant':variant,'tokens':stats['tokens']['total'],'latency_seconds':stats['latency_ms']['total']/1000,'mean_latency_seconds':stats['latency_ms']['mean']/1000})\n"
            "    error_counter.update(stats['error_type_counts'])\n"
            "display(pd.DataFrame(resource_rows))\n"
            "display(pd.DataFrame(error_counter.most_common(), columns=['错误/边界标签','次数']))\n"
            "print('总 token:', sum(row['tokens'] for row in resource_rows), '；未配置价格，因此不估算费用。')"
        ),
        nbformat.v4.new_markdown_cell("## 高置信度失败与模型主动复核"),
        nbformat.v4.new_code_cell(
            "case_rows=[]\n"
            "for row in rows:\n"
            "    evaluation=row.get('evaluation') or {}\n"
            "    if evaluation.get('high_confidence_failure') or evaluation.get('needs_review'):\n"
            "        case_rows.append({'task_id':row['task_id'],'variant':row['variant'],'short_answer':(row.get('parsed_response') or {}).get('short_answer'),'high_confidence_failure':evaluation.get('high_confidence_failure'),'needs_review':evaluation.get('needs_review'),'error_types':', '.join(evaluation.get('error_types', []))})\n"
            "display(pd.DataFrame(case_rows))\n"
            "print('这些标签来自自动规则；explanation_review_status 始终是 not_manually_reviewed。')"
        ),
        nbformat.v4.new_markdown_cell("## 四张公开图表"),
        nbformat.v4.new_code_cell(
            "for filename in ['stage4_variant_metrics.png','stage4_tool_format_diagnostic.png','stage4_retrieval_citations.png','stage4_token_latency.png']:\n"
            "    display(Image(filename=str(REPORTS / 'figures' / filename), width=900))"
        ),
        nbformat.v4.new_markdown_cell(
            "## 我保留的限制\n\n"
            "- 这是 15 条可见、自编固定任务，不是通用数学基准或严格盲测。\n"
            "- 自动精确比较只覆盖规范化后的短答案，关键词覆盖不能证明解释完整。\n"
            "- 五个工具只覆盖已编码的确定性题型；本阶段没有开放式工具选择或 Agent 循环。\n"
            "- 引用 ID 检查不能替代引用内容支持性审查。\n"
            "- explanation 没有经过人工数学严谨性复核。\n"
            "- 本次工作是推理调用与评测流程，不是模型训练或微调。\n"
            "- 结果后格式诊断不改变冻结评测值，也不作为预注册指标。"
        ),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata.language_info = {"name": "python", "version": "3"}
    return notebook


def main() -> int:
    """先刷新公开图表，再执行 Notebook 并保存所有输出。"""

    write_corpus_summary()
    build_figures()
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    client = NotebookClient(
        notebook,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )
    client.execute(cwd=str(PROJECT_ROOT))
    nbformat.write(notebook, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
