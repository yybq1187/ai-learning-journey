"""生成阶段七只读公开报告的已执行 Notebook。"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

from task_data_v5 import PROJECT_ROOT


OUTPUT = PROJECT_ROOT / "notebooks" / "stage7_external_evidence_evaluation.ipynb"


def build() -> Path:
    nb = nbformat.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb["cells"] = [
        nbformat.v4.new_markdown_cell("# 阶段七：外部数学任务、混合检索与引用链\n\n本 Notebook 只读取公开脱敏报告，不读取 `.env`、`artifacts/` 或原始响应，也不发起模型调用。"),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json, pandas as pd\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nREPORTS = ROOT / 'reports'\nrows = [json.loads(x) for x in (REPORTS/'stage7_results.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]\nsummary = json.loads((REPORTS/'stage7_summary.json').read_text(encoding='utf-8'))\nretrieval = json.loads((REPORTS/'stage7_retrieval_evaluation.json').read_text(encoding='utf-8'))\nlen(rows), summary['planned_calls']"),
        nbformat.v4.new_markdown_cell("## 60 项实验状态与三变体"),
        nbformat.v4.new_code_cell("pd.DataFrame(summary['variants']).T[['records','call_success','structure_passed','answer_choice_passed','brier_score','ece','tokens']]"),
        nbformat.v4.new_markdown_cell("## 检索指标\n\n稠密相似度只表示语义相关性；事实卡与任务关联，不能外推到开放域。"),
        nbformat.v4.new_code_cell("pd.DataFrame(retrieval['aggregate']).T"),
        nbformat.v4.new_markdown_cell("## claim 引用链与事件哈希链"),
        nbformat.v4.new_code_cell("claim=json.loads((REPORTS/'stage7_claim_alignment.json').read_text(encoding='utf-8')); event=json.loads((REPORTS/'stage7_event_chain.json').read_text(encoding='utf-8')); pd.DataFrame(claim['metrics']).T, event"),
        nbformat.v4.new_markdown_cell("## 限制\n\n核心选项可以用外部标准答案自动判断，但 explanation 仍为 `not_manually_reviewed`。独立人工盲审状态是 `not_performed`。事件链证明本地日志未被静默改写，不等于跨崩溃 exactly-once。"),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True); nbformat.write(nb, OUTPUT)
    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(PROJECT_ROOT)}})
    executed = client.execute(); nbformat.write(executed, OUTPUT)
    return OUTPUT


if __name__ == "__main__": print(build())
