"""构建并执行只读取公开报告的阶段五 Notebook。"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

from make_stage5_figures import build_figures, write_artifact_summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "stage5_robust_evaluation.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    """返回仅依赖 ``reports/`` 公开文件的可执行 Notebook。"""

    cells = [
        nbformat.v4.new_markdown_cell(
            "# 阶段五：预冻结评测器、协议封存任务与稳健性验证\n\n"
            "我在这个 Notebook 中只读取公开脱敏报告。这里没有模型调用，不读取 `.env`，"
            "也不读取本地原始运行日志。"
        ),
        nbformat.v4.new_code_cell(
            "import json\nfrom pathlib import Path\nfrom collections import Counter\n"
            "import pandas as pd\nfrom IPython.display import Image, display\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "REPORTS = PROJECT_ROOT / 'reports'\n"
            "def load_json(name):\n    return json.loads((REPORTS / name).read_text(encoding='utf-8'))\n"
            "def load_jsonl(name):\n    return [json.loads(line) for line in (REPORTS / name).read_text(encoding='utf-8').splitlines() if line.strip()]\n"
            "artifact = load_json('stage5_artifact_summary.json')\n"
            "summary = load_json('stage5_robust_summary.json')\n"
            "rows = load_jsonl('stage5_robust_results.jsonl')\n"
            "support = load_json('stage5_citation_support_review.json')\n"
            "posthoc = load_json('stage5_posthoc_format_diagnostic.json')\n"
            "replay = load_json('stage4_v3_replay.json')\n"
            "print('已加载公开实验记录:', len(rows))"
        ),
        nbformat.v4.new_markdown_cell("## 60 条任务、三个集合与 20 条正式任务"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame([{'集合': key, '任务数': value} for key, value in artifact['split_counts'].items()]))\n"
            "display(pd.DataFrame(artifact['split_topic_counts']).fillna(0).astype(int))\n"
            "print('题型分布:', artifact['task_type_counts'])\n"
            "print('正式任务:', artifact['formal_task_count'], '；稳健性配对:', artifact['robustness_pair_count'])"
        ),
        nbformat.v4.new_markdown_cell("## 40 个 source 与 80 个 evidence units"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame([{'主题': key, 'evidence units': value} for key, value in artifact['evidence_topic_counts'].items()]))\n"
            "print('source:', artifact['evidence_source_count'], '；evidence units:', artifact['evidence_unit_count'])"
        ),
        nbformat.v4.new_markdown_cell("## 评测器 v3 的人工离线回归"),
        nbformat.v4.new_code_cell(
            "reg = artifact['evaluator_regression']\n"
            "display(pd.DataFrame([{'人工样例': reg['case_count'], '预期一致': reg['matched_count'], '模型调用': reg['model_calls'], '自动决策覆盖': f\"{reg['automatic_decision_coverage']['numerator']}/{reg['automatic_decision_coverage']['denominator']}\"}]))\n"
            "print('这些样例由人工编写，只验证评测程序，不代表真实模型表现。')"
        ),
        nbformat.v4.new_markdown_cell("## 50 项冻结矩阵与运行状态"),
        nbformat.v4.new_code_cell(
            "status = pd.crosstab(pd.Series([row['variant'] for row in rows], name='variant'), pd.Series([row['call_status'] for row in rows], name='call_status'))\n"
            "display(status)\n"
            "print('正式任务:', summary['task_count'], '；实验项:', summary['record_count'], '；调用成功:', summary['call_success_count'])\n"
            "print('1 项 CLI 超时按冻结规则保留，没有重试。')"
        ),
        nbformat.v4.new_markdown_cell("## 自动决策覆盖与类型化答案"),
        nbformat.v4.new_code_cell(
            "variant_rows=[]\n"
            "for variant, stats in summary['variants'].items():\n"
            "    variant_rows.append({'variant':variant, 'call_success':f\"{stats['call_success']['numerator']}/{stats['call_success']['denominator']}\", 'structure':f\"{stats['structure_pass']['numerator']}/{stats['structure_pass']['denominator']}\", 'automatic_coverage':f\"{stats['automatic_decision_coverage']['numerator']}/{stats['automatic_decision_coverage']['denominator']}\", 'typed_pass':f\"{stats['typed_answer_pass']['numerator']}/{stats['typed_answer_pass']['denominator']}\"})\n"
            "display(pd.DataFrame(variant_rows))\n"
            "by_type=[]\n"
            "for answer_type in sorted({row['answer_type'] for row in rows}):\n"
            "    decided=[row for row in rows if row['answer_type']==answer_type and row['evaluation']['automatic_decision_made']]\n"
            "    by_type.append({'answer_type':answer_type,'passed':sum(row['evaluation']['typed_answer_passed'] is True for row in decided),'decided':len(decided)})\n"
            "display(pd.DataFrame(by_type))"
        ),
        nbformat.v4.new_markdown_cell("## 五组表面改写稳健性"),
        nbformat.v4.new_code_cell(
            "pair_rows=[]\n"
            "for pair in summary['robustness_pairs']:\n"
            "    for comparison in pair['comparisons']:\n"
            "        pair_rows.append({'pair':pair['robustness_pair_id'],'topic':pair['topic'], **comparison})\n"
            "display(pd.DataFrame(pair_rows)[['pair','topic','variant','pair_answer_consistent','pair_structure_consistent','pair_tool_result_consistent','pair_confidence_consistent','pair_retrieval_overlap']])\n"
            "print('一致不等于正确；不一致也不自动等于数学错误。')"
        ),
        nbformat.v4.new_markdown_cell("## 工具冻结指标与结果后有限格式诊断"),
        nbformat.v4.new_code_cell(
            "tool = summary['variants']['retrieval_tool_v3']\n"
            "display(pd.DataFrame([{'工具执行':f\"{tool['tool_execution_passed']['numerator']}/{tool['tool_execution_passed']['denominator']}\", '冻结回答一致性':f\"{tool['tool_answer_consistent']['numerator']}/{tool['tool_answer_consistent']['denominator']}\", '工具参考值检查':f\"{tool['tool_reference_passed']['numerator']}/{tool['tool_reference_passed']['denominator']}\", '结果后有限格式诊断':f\"{posthoc['posthoc_diagnostic']['numerator']}/{posthoc['posthoc_diagnostic']['denominator']}\"}]))\n"
            "print('结果后诊断:', posthoc['created_after_result_inspection'], '；替代冻结指标:', posthoc['replaces_frozen_metrics'])"
        ),
        nbformat.v4.new_markdown_cell("## BM25、引用机械检查与 AI 辅助支持审核"),
        nbformat.v4.new_code_cell(
            "print('冻结前开发/校准 Recall@3:', artifact['pre_freeze_retrieval']['recall_at_3'])\n"
            "print('正式 evaluation source-level Recall@3:', summary['source_level_retrieval_recall_at_3'])\n"
            "print('历史字段说明:', summary['historical_retrieval_field_note'])\n"
            "citation_rows=[]\n"
            "for variant in ['retrieval_v3','retrieval_tool_v3']:\n"
            "    stats=summary['variants'][variant]\n"
            "    citation_rows.append({'variant':variant, **{name:f\"{stats[name]['numerator']}/{stats[name]['denominator']}\" for name in ['citation_present','citation_source_retrieved','citation_unit_provided','citation_expected_relevant']}})\n"
            "display(pd.DataFrame(citation_rows))\n"
            "display(pd.DataFrame([{'审核实验项':support['audited_experiment_item_count'],'引用记录':support['citation_record_count'],'方法':support['review_method'],'标签分布':str(support['label_counts'])}]))\n"
            "print('审核不是独立盲审，引用合法也不等于完整解释严谨。')"
        ),
        nbformat.v4.new_markdown_cell("## Token、延迟、错误与需要复核的样例"),
        nbformat.v4.new_code_cell(
            "resources=[]; errors=Counter(); cases=[]\n"
            "for variant, stats in summary['variants'].items():\n"
            "    resources.append({'variant':variant,'tokens':stats['tokens']['total'],'latency_minutes':stats['latency_ms']['total']/60000})\n"
            "    errors.update(stats['error_type_counts'])\n"
            "for row in rows:\n"
            "    ev=row['evaluation']\n"
            "    if ev.get('high_confidence_failure') or ev.get('needs_review'):\n"
            "        cases.append({'task_id':row['task_id'],'variant':row['variant'],'answer_value':(row.get('parsed_response') or {}).get('answer_value'),'high_confidence_failure':ev.get('high_confidence_failure'),'needs_review':ev.get('needs_review'),'errors':', '.join(ev.get('error_types',[]))})\n"
            "display(pd.DataFrame(resources)); display(pd.DataFrame(errors.most_common(), columns=['错误/边界标签','次数'])); display(pd.DataFrame(cases))\n"
            "print('总 token:', sum(item['tokens'] for item in resources), '；未配置价格，因此不估算费用。')"
        ),
        nbformat.v4.new_markdown_cell("## 阶段四公开回答的 v3 只读回放"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame([{'阶段四记录':replay['record_count'],'v2 冻结通过':replay['v2_frozen_pass_count'],'v3 回放通过':replay['v3_replay_pass_count'],'v3 自动决策覆盖':f\"{replay['v3_automatic_decision_coverage']['numerator']}/{replay['v3_automatic_decision_coverage']['denominator']}\",'模型调用':replay['model_calls'],'替代冻结指标':replay['replaces_frozen_metrics']}]))\n"
            "print(replay['scope_note'])"
        ),
        nbformat.v4.new_markdown_cell("## 六张公开图表"),
        nbformat.v4.new_code_cell(
            "figure_names=['stage5_variant_coverage.png','stage5_answer_type_pass.png','stage5_robustness_pairs.png','stage5_tool_diagnostics.png','stage5_retrieval_citation_support.png','stage5_resources_errors.png']\n"
            "for name in figure_names:\n    display(Image(filename=str(REPORTS / 'figures' / name), width=950))"
        ),
        nbformat.v4.new_markdown_cell(
            "## 我保留的边界\n\n"
            "- 20 条正式任务在冻结后才进入调用，但仍是自编小样本，不是外部通用基准。\n"
            "- 类型化答案规则不能证明 explanation 完整或严谨；所有 explanation 都是 `not_manually_reviewed`。\n"
            "- 五个工具只覆盖已编码的确定性问题，没有模型自主路由和循环。\n"
            "- 内容支持审核是 AI 辅助、非独立审核，不替代人工数学审阅。\n"
            "- 冻结主指标与结果后诊断分开保留，后者不覆盖前者。\n"
            "- 这是推理、检索、工具与评测协议实验，不是训练、微调或开放式 Agent。"
        ),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata.language_info = {"name": "python", "version": "3"}
    return notebook


def main() -> int:
    write_artifact_summary()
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
