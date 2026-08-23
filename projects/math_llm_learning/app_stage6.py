"""阶段六数学学习助手：离线检查统一数学值、概念语法与冻结协议。"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage6_app_support import load_stage6_public_state  # noqa: E402


st.set_page_config(page_title="数学学习助手 v4", layout="wide")
st.title("数学学习助手 v4")
st.caption("我用这个页面复查统一数学值、预注册概念语法、检索上下文和阶段六封存边界。")
st.warning(
    "explanation 未经人工数学严谨性复核。自动概念语法、工具证据和引用 ID 检查都不能替代严格审阅。"
)

state = load_stage6_public_state()
tasks = state["tasks"]
plan = state["offline_plan"]
regression = state["regression"]
retrieval = state["retrieval"]

prep_tab, tasks_tab, results_tab = st.tabs(["离线冻结准备", "正式任务投影", "正式实验结果"])

with prep_tab:
    if plan is None:
        st.info("冻结 dry-run 报告尚未生成；页面仍可在没有 `.env` 时启动。")
    else:
        columns = st.columns(6)
        columns[0].metric("正式任务", plan["task_count"])
        columns[1].metric("计划项", plan["planned_call_count"])
        columns[2].metric("确定性 pair", plan["deterministic_pair_count"])
        columns[3].metric("概念 pair", plan["concept_pair_count"])
        columns[4].metric("工具项", plan["tool_applicable_count"])
        columns[5].metric("真实调用", "0")
        st.write({
            "模型": plan["model"],
            "后端": plan["execution_backend"],
            "reasoning effort": plan["reasoning_effort"],
            "Codex CLI 可用": plan["codex_cli_available"],
            "冻结清单有效": plan["freeze_manifest_valid"],
            "模式": plan["mode"],
        })
    if regression:
        st.subheader("人工离线评测器回归")
        st.write({
            "样例数": regression.get("case_count"),
            "符合预期": regression.get("matched_count"),
            "模型调用": regression.get("model_calls"),
            "用途": "只验证程序回归，不代表真实模型表现",
        })
    if retrieval:
        recall = retrieval["recall_at_3"]
        st.subheader("冻结前 BM25 覆盖")
        st.write({
            "任务": retrieval["task_count"],
            "Recall@3": f"{recall['numerator']}/{recall['denominator']}",
            "查询边界": "严格等于题面",
        })

with tasks_tab:
    topic = st.selectbox("主题", ["全部", *sorted({task["topic"] for task in tasks})])
    visible = [task for task in tasks if topic == "全部" or task["topic"] == topic]
    st.write({"任务数": len(visible), "题型分布": dict(Counter(task["task_type"] for task in visible))})
    st.dataframe(pd.DataFrame(visible), width="stretch", hide_index=True)
    st.caption("表格只含模型可见投影，不含参考值、概念语法、工具参数、预期来源或 pair 关系。")

with results_tab:
    if not state["real_experiment_available"]:
        st.info(
            "阶段六真实 50 项实验尚未获得再次确认，因此当前没有正式结果。"
            "离线准备、测试、dry-run 与冻结不会在这里伪装成模型表现。"
        )
    else:
        st.write(state["summary"])
        st.dataframe(pd.DataFrame(state["records"]), width="stretch", hide_index=True)
