"""确定性生成两个阶段二只读 notebook。

notebook 只读取版本化数据与公开报告，不导入调用适配器，也不发起 API 请求。第一
个用于复查任务、语料和 BM25；第二个用于分析正式 20 项配对报告。报告尚未生成时，
第二个 notebook 会清楚显示等待状态，而不是用离线样例冒充真实结果。
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


def _metadata() -> dict:
    """使用项目虚拟环境的 Python 3 内核元数据。"""
    return {
        "kernelspec": {"display_name": "Python 3 (math-llm-learning)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }


def build_pipeline_notebook():
    """构造任务、语料、检索与提示词的离线学习 notebook。"""
    cells = [
        new_markdown_cell(
            "# 阶段二离线流程检查\n\n"
            "我用这个 notebook 从公开文件复查 10 条任务、10 条固定教材片段、BM25 Top-3 和 RAG 提示词。"
            "这里不会读取 `.env`，也不会发起模型调用。"
        ),
        new_code_cell(
            "from pathlib import Path\n"
            "import json, sys\n"
            "import pandas as pd\n"
            "PROJECT_ROOT = Path.cwd()\n"
            "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n"
            "from task_data import load_and_validate_tasks\n"
            "from corpus import load_and_validate_corpus\n"
            "from retrieval import evaluate_retrieval, retrieve_for_task\n"
            "from prompting import load_prompt_template, render_prompt\n"
            "print('项目目录：', PROJECT_ROOT.name)"
        ),
        new_markdown_cell("## 任务与语料分布\n\n我先确认题目与资料都覆盖五个主题，并检查许可字段。"),
        new_code_cell(
            "tasks = load_and_validate_tasks().records\n"
            "corpus = load_and_validate_corpus().records\n"
            "display(pd.DataFrame(tasks)[['id', 'topic', 'difficulty', 'question']])\n"
            "display(pd.DataFrame(corpus)[['source_id', 'topic', 'title', 'source_title', 'license']])"
        ),
        new_code_cell(
            "distribution = pd.DataFrame({\n"
            "    '任务数': pd.Series([item['topic'] for item in tasks]).value_counts(),\n"
            "    '语料数': pd.Series([item['topic'] for item in corpus]).value_counts(),\n"
            "}).fillna(0).astype(int)\n"
            "display(distribution)"
        ),
        new_markdown_cell("## BM25 Top-3 与 Recall@3\n\n查询只使用题目文本；预期来源只在检索完成后计算 Recall。"),
        new_code_cell(
            "retrieval_report = evaluate_retrieval()\n"
            "print(f\"Recall@{retrieval_report['top_k']}: "
            "{retrieval_report['recalled_source_count']}/{retrieval_report['expected_source_count']} "
            "= {retrieval_report['recall_at_k']:.3f}\")\n"
            "rows = []\n"
            "for task in retrieval_report['tasks']:\n"
            "    for rank, result in enumerate(task['top_results'], start=1):\n"
            "        rows.append({'task_id': task['task_id'], 'rank': rank, 'source_id': result['source_id'], "
            "'score': result['score'], 'expected_hit': result['source_id'] in task['expected_source_ids']})\n"
            "display(pd.DataFrame(rows))"
        ),
        new_markdown_cell("## 一条 RAG 提示词\n\n我只展示允许进入模型输入的任务字段与检索上下文，不显示参考答案或关键词 rubric。"),
        new_code_cell(
            "task = tasks[0]\n"
            "contexts = retrieve_for_task(task, top_k=3)\n"
            "template = load_prompt_template('math_answer_rag_v1')\n"
            "rendered = render_prompt(task, template, contexts=contexts)\n"
            "print('版本：', rendered.version)\n"
            "print('指纹：', rendered.fingerprint)\n"
            "print(rendered.user_prompt)"
        ),
        new_markdown_cell(
            "## 当前边界\n\n"
            "BM25 分数只表示词项重合。资料进入提示词、引用 ID 合法或关键词被覆盖，都不能单独证明数学答案正确。"
        ),
    ]
    return new_notebook(cells=cells, metadata=_metadata())


def build_experiment_notebook():
    """构造只读取正式公开报告的配对实验 notebook。"""
    cells = [
        new_markdown_cell(
            "# 阶段二配对实验分析\n\n"
            "这个 notebook 只读取脱敏后的正式报告，不发起 API 请求。正式报告不存在时，我保留明确的等待状态；"
            "不会用人工离线样例代替真实 20 项实验。"
        ),
        new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "from collections import Counter\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n"
            "PROJECT_ROOT = Path.cwd()\n"
            "REPORT_DIR = PROJECT_ROOT / 'reports'\n"
            "summary_path = REPORT_DIR / 'paired_experiment_summary.json'\n"
            "results_path = REPORT_DIR / 'paired_experiment_results.jsonl'\n"
            "REPORT_READY = summary_path.is_file() and results_path.is_file()\n"
            "print('正式配对报告已就绪：', REPORT_READY)"
        ),
        new_code_cell(
            "if REPORT_READY:\n"
            "    summary = json.loads(summary_path.read_text(encoding='utf-8'))\n"
            "    records = [json.loads(line) for line in results_path.read_text(encoding='utf-8').splitlines() if line.strip()]\n"
            "    print(f\"公开实验项：{len(records)}/{summary['planned_count']}\")\n"
            "else:\n"
            "    summary, records = None, []\n"
            "    print('等待 .env 凭据检查点与真实 20 项实验；当前没有模型结果可分析。')"
        ),
        new_markdown_cell("## 10 条任务与 20 项状态\n\n我先核对每个任务是否同时具有 baseline 与 retrieval 记录。"),
        new_code_cell(
            "if REPORT_READY:\n"
            "    status_frame = pd.DataFrame([{\n"
            "        'task_id': item['task_id'], 'topic': item['topic'], 'variant': item['variant'],\n"
            "        'call_status': item['call_status'],\n"
            "        'structure_passed': item['evaluation']['structure_passed'],\n"
            "        'answer_passed': item['evaluation']['answer_passed'],\n"
            "    } for item in records])\n"
            "    display(status_frame)\n"
            "    display(pd.crosstab(status_frame['task_id'], status_frame['variant']))\n"
            "else:\n"
            "    print('无正式记录。')"
        ),
        new_markdown_cell("## 自动指标与逐题配对\n\n结构通过、答案规则通过和解释质量是不同概念。这里没有人工解释质量复核。"),
        new_code_cell(
            "if REPORT_READY:\n"
            "    metric_rows = []\n"
            "    for variant, values in summary['variants'].items():\n"
            "        metric_rows.append({\n"
            "            'variant': variant,\n"
            "            'structure_pass_rate': values['structure_pass']['rate'],\n"
            "            'answer_pass_rate': values['automatic_answer_pass']['rate'],\n"
            "            'keyword_coverage': values['keyword_coverage']['rate'],\n"
            "            'citation_id_valid_rate': values['citation_id_valid']['rate'],\n"
            "            'tokens': values['tokens']['total'],\n"
            "            'latency_ms': values['latency_ms']['total'],\n"
            "        })\n"
            "    display(pd.DataFrame(metric_rows))\n"
            "    display(pd.DataFrame(summary['paired_tasks']))\n"
            "else:\n"
            "    print('无正式指标。')"
        ),
        new_markdown_cell("## 错误、高置信度失败、复核与引用\n\n错误类型来自固定自动枚举，不包含程序无法可靠判断的“解释不完整”。"),
        new_code_cell(
            "if REPORT_READY:\n"
            "    error_counts = Counter(error for item in records for error in item['evaluation']['error_types'])\n"
            "    display(pd.DataFrame(error_counts.items(), columns=['error_type', 'count']).sort_values('count', ascending=False))\n"
            "    review_cases = [item for item in records if item['evaluation']['high_confidence_failure'] or item['evaluation']['needs_review']]\n"
            "    display(pd.DataFrame([{\n"
            "        'task_id': item['task_id'], 'variant': item['variant'],\n"
            "        'high_confidence_failure': item['evaluation']['high_confidence_failure'],\n"
            "        'needs_review': item['evaluation']['needs_review'],\n"
            "        'citation_present': item['evaluation']['citation_present'],\n"
            "        'citation_id_valid': item['evaluation']['citation_id_valid'],\n"
            "    } for item in review_cases]))\n"
            "else:\n"
            "    print('无正式错误或复核样例。')"
        ),
        new_markdown_cell("## 公开图表"),
        new_code_cell(
            "figure_paths = [\n"
            "    REPORT_DIR / 'figures' / 'automatic_metrics_comparison.png',\n"
            "    REPORT_DIR / 'figures' / 'error_type_distribution.png',\n"
            "    REPORT_DIR / 'figures' / 'token_latency_comparison.png',\n"
            "]\n"
            "if REPORT_READY and all(path.is_file() for path in figure_paths):\n"
            "    for path in figure_paths:\n"
            "        display(Image(filename=str(path)))\n"
            "else:\n"
            "    print('正式图表尚未生成。')"
        ),
        new_markdown_cell(
            "## 解释边界\n\n"
            "自动评测只检查结构、有限答案格式、关键词和引用 ID。关键词齐全不代表证明严谨，引用 ID 合法不代表资料真正支持结论。"
            "本阶段没有人工解释质量复核，因此不比较解释质量提升。"
        ),
    ]
    return new_notebook(cells=cells, metadata=_metadata())


def write_notebooks() -> list[Path]:
    """以 LF 和 UTF-8 保存两个 notebook。"""
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        (NOTEBOOK_DIR / "offline_pipeline.ipynb", build_pipeline_notebook()),
        (NOTEBOOK_DIR / "paired_experiment_analysis.ipynb", build_experiment_notebook()),
    ]
    for path, notebook in outputs:
        path.write_text(nbformat.writes(notebook) + "\n", encoding="utf-8", newline="\n")
    return [path for path, _ in outputs]


def main() -> int:
    """生成 notebook 文件。"""
    print(*[str(path) for path in write_notebooks()], sep="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
