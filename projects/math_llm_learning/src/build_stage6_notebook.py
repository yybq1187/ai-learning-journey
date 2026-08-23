"""构建并执行只读取阶段六公开脱敏报告的最终 Notebook。"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

from make_stage6_figures import build_figures, write_artifact_summary


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "stage6_evaluator_protocol.ipynb"


def build_notebook() -> nbformat.NotebookNode:
    """返回不读取凭据、原始日志或真实调用入口的可执行 Notebook。"""

    cells = [
        nbformat.v4.new_markdown_cell(
            "# 阶段六：统一数学值、概念语法与新封存实验\n\n"
            "我在这个 Notebook 中只读取公开脱敏报告。这里不读取 `.env` 或本地原始日志，"
            "不导入真实实验入口，也不会发起模型调用。"
        ),
        nbformat.v4.new_code_cell(
            "import json\nfrom pathlib import Path\nfrom collections import Counter\n"
            "import pandas as pd\nfrom IPython.display import Image, display\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "REPORTS = PROJECT_ROOT / 'reports'\n"
            "def load_json(name):\n    return json.loads((REPORTS / name).read_text(encoding='utf-8'))\n"
            "def load_jsonl(name):\n    return [json.loads(line) for line in (REPORTS / name).read_text(encoding='utf-8').splitlines() if line.strip()]\n"
            "artifact = load_json('stage6_artifact_summary.json')\n"
            "summary = load_json('stage6_summary.json')\n"
            "rows = load_jsonl('stage6_results.jsonl')\n"
            "regression = load_json('stage6_evaluator_v4_regression.json')\n"
            "replay = load_json('stage5_v4_replay.json')\n"
            "print('已加载阶段六公开实验记录:', len(rows))"
        ),
        nbformat.v4.new_markdown_cell("## 80 条任务、三个集合与 20 条正式任务"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame([{'集合': key, '任务数': value} for key, value in artifact['split_counts'].items()]))\n"
            "display(pd.DataFrame(artifact['split_topic_counts']).fillna(0).astype(int))\n"
            "print('正式任务:', artifact['formal_task_count'], '；正式 pair:', artifact['formal_pair_count'])\n"
            "print('source:', artifact['evidence_source_count'], '；evidence units:', artifact['evidence_unit_count'])"
        ),
        nbformat.v4.new_markdown_cell("## 统一数学值和概念语法的人工离线回归"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame([{\n"
            "    '人工样例': regression['case_count'], '符合预期': regression['matched_count'],\n"
            "    '模型调用': regression['model_calls'], '用途': regression['scope'],\n"
            "}]))\n"
            "print('人工回归只验证程序分支，不代表真实模型表现。')"
        ),
        nbformat.v4.new_markdown_cell("## 50 项冻结矩阵与运行状态"),
        nbformat.v4.new_code_cell(
            "display(pd.crosstab(pd.Series([row['variant'] for row in rows], name='variant'), pd.Series([row['call_status'] for row in rows], name='call_status')))\n"
            "print('实验项:', summary['record_count'], '；唯一键:', summary['unique_experiment_key_count'])\n"
            "print('调用成功:', summary['call_success_count'], '；结构通过:', summary['structure_pass_count'])\n"
            "print('自动重试:', summary['configuration']['automatic_retry_count'])"
        ),
        nbformat.v4.new_markdown_cell("## 自动决策覆盖、类型化答案与 canonical value"),
        nbformat.v4.new_code_cell(
            "variant_rows=[]\n"
            "for variant, stats in summary['variants'].items():\n"
            "    variant_rows.append({\n"
            "        'variant': variant,\n"
            "        '调用成功': f\"{stats['call_success']['numerator']}/{stats['call_success']['denominator']}\",\n"
            "        '结构通过': f\"{stats['structure_pass']['numerator']}/{stats['structure_pass']['denominator']}\",\n"
            "        '自动决策覆盖': f\"{stats['automatic_decision_coverage']['numerator']}/{stats['automatic_decision_coverage']['denominator']}\",\n"
            "        '已决定项通过': f\"{stats['typed_answer_pass']['numerator']}/{stats['typed_answer_pass']['denominator']}\",\n"
            "        'canonicalization': f\"{stats['canonicalization_success']['numerator']}/{stats['canonicalization_success']['denominator']}\",\n"
            "    })\n"
            "display(pd.DataFrame(variant_rows))\n"
            "print('总体自动决策覆盖:', summary['automatic_decision_coverage'])\n"
            "print('总体已决定项通过:', summary['typed_answer_pass'])"
        ),
        nbformat.v4.new_markdown_cell("## Fraction/Decimal 跨表示与阶段五 v4 只读回放"),
        nbformat.v4.new_code_cell(
            "display(pd.DataFrame([{\n"
            "    '阶段五冻结工具一致': f\"{replay['stage5_frozen_tool_consistency']['numerator']}/{replay['stage5_frozen_tool_consistency']['denominator']}\",\n"
            "    'v4 只读回放': f\"{replay['v4_replay_tool_consistency']['numerator']}/{replay['v4_replay_tool_consistency']['denominator']}\",\n"
            "    '回放桥梁使用': replay['bridge_used_count'],\n"
            "    '阶段六桥梁实际触发': f\"{summary['cross_representation_bridge_used']['numerator']}/{summary['cross_representation_bridge_used']['denominator']}\",\n"
            "}]))\n"
            "print('结果后回放不替代阶段五冻结主指标:', replay['replaces_stage5_frozen_metrics'])"
        ),
        nbformat.v4.new_markdown_cell("## 概念 required、forbidden、冲突与 abstention"),
        nbformat.v4.new_code_cell(
            "concept = summary['concept_grammar']\n"
            "display(pd.DataFrame([{\n"
            "    '概念回答': concept['record_count'], '自动通过': concept['automatic_pass_count'],\n"
            "    '自动失败': concept['automatic_fail_count'], 'abstention': concept['abstention_count'],\n"
            "    'forbidden': concept['forbidden_claim_record_count'], 'conflict': concept['conflict_record_count'],\n"
            "    'negated': concept['negated_record_count'],\n"
            "}]))\n"
            "cases=[]\n"
            "for row in rows:\n"
            "    if row['task_type']=='concept':\n"
            "        ev=row['evaluation']; cases.append({'task_id':row['task_id'],'variant':row['variant'],'status':ev['automatic_status'],'matched':ev['matched_required_concepts'],'missing':ev['missing_required_concepts'],'forbidden':ev['matched_forbidden_claims'],'negated':ev['negated_concept_mentions']})\n"
            "display(pd.DataFrame(cases))\n"
            "print('概念覆盖不能证明 explanation 完整或严谨。')"
        ),
        nbformat.v4.new_markdown_cell("## 工具、BM25 与引用机械检查"),
        nbformat.v4.new_code_cell(
            "tool=summary['variants']['retrieval_tool_v4']\n"
            "retrieval=summary['variants']['retrieval_v4']\n"
            "display(pd.DataFrame([{\n"
            "    '工具执行':f\"{tool['tool_execution_passed']['numerator']}/{tool['tool_execution_passed']['denominator']}\",\n"
            "    '回答-工具一致':f\"{tool['tool_answer_consistent']['numerator']}/{tool['tool_answer_consistent']['denominator']}\",\n"
            "    '工具-参考值一致':f\"{tool['tool_reference_passed']['numerator']}/{tool['tool_reference_passed']['denominator']}\",\n"
            "    '正式 Recall@3':f\"{summary['retrieval_recall_at_3']['numerator']}/{summary['retrieval_recall_at_3']['denominator']}\",\n"
            "    'retrieval source 来自 Top-3':f\"{retrieval['citation_source_retrieved']['numerator']}/{retrieval['citation_source_retrieved']['denominator']}\",\n"
            "    'retrieval unit 已提供':f\"{retrieval['citation_unit_provided']['numerator']}/{retrieval['citation_unit_provided']['denominator']}\",\n"
            "}]))\n"
            "print('引用 ID 合法不代表被引内容支持整个结论。')"
        ),
        nbformat.v4.new_markdown_cell("## 十组原题—表面变体"),
        nbformat.v4.new_code_cell(
            "pair_rows=[]\n"
            "for pair in summary['robustness_pairs']:\n"
            "    for comparison in pair['comparisons']:\n"
            "        pair_rows.append({'pair':pair['robustness_pair_id'],'topic':pair['topic'],'task_type':pair['task_type'],**comparison})\n"
            "display(pd.DataFrame(pair_rows)[['pair','topic','task_type','variant','pair_answer_consistent','pair_structure_consistent','pair_confidence_consistent','pair_needs_review_consistent','pair_tool_result_consistent','pair_retrieval_overlap']])\n"
            "print('pair 一致不代表两条都正确；检索 overlap 低也不自动表示检索失败。')"
        ),
        nbformat.v4.new_markdown_cell("## Token、延迟和分层 timeout"),
        nbformat.v4.new_code_cell(
            "resources=[]\n"
            "for variant, stats in summary['variants'].items():\n"
            "    resources.append({'variant':variant,'tokens':stats['tokens']['total'],'latency_minutes':stats['latency_ms']['total']/60000,'timeout_layers':stats['timeout_layer_counts']})\n"
            "display(pd.DataFrame(resources))\n"
            "print('总 token:', summary['tokens']['total'], '；累计调用延迟（分钟）:', round(summary['latency_ms']['total']/60000,2))\n"
            "print(summary['tokens']['cost_note'])\n"
            "print('日志限制:', summary['state_trace_limit'])"
        ),
        nbformat.v4.new_markdown_cell("## 六张公开图表"),
        nbformat.v4.new_code_cell(
            "figure_names=[\n"
            "    'stage6_variant_coverage.png','stage6_answer_type_pass.png',\n"
            "    'stage6_cross_representation.png','stage6_concept_grammar.png',\n"
            "    'stage6_robustness_pairs.png','stage6_tools_retrieval_resources.png',\n"
            "]\n"
            "for name in figure_names:\n    display(Image(filename=str(REPORTS / 'figures' / name), width=950))"
        ),
        nbformat.v4.new_markdown_cell(
            "## 我保留的边界\n\n"
            "- 20 条正式任务是自编协议封存小样本，不是外部通用基准。\n"
            "- 结构正确、数学答案正确和 explanation 严谨性不能互相替代。\n"
            "- 所有 explanation 都是 `not_manually_reviewed`。\n"
            "- 概念语法覆盖不等于解释完整；工具只覆盖五类确定性任务。\n"
            "- 引用机械检查不能证明内容支持，pair 一致也不等于两题都正确。\n"
            "- 阶段五 v4 回放是在查看历史结果后建立的，不替代阶段五冻结 8/10。\n"
            "- 冻结日志只保存终态，缺少完整状态转换序列；我没有事后伪造轨迹。\n"
            "- 阶段六是推理与评测工作流，不是训练、微调或开放式 Agent。"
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
    NotebookClient(
        notebook, timeout=240, kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    ).execute(cwd=str(PROJECT_ROOT))
    nbformat.write(notebook, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
