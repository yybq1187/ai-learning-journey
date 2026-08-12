"""阶段四数学学习助手 v2：浏览固定实验，并可选发起一次探索性调用。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
DISPLAY_VARIANTS = {
    "baseline_v2": "baseline",
    "retrieval_v2": "retrieval",
    "retrieval_tool_v2": "retrieval + tool",
}

from settings import load_settings  # noqa: E402
from stage4_app_support import (  # noqa: E402
    build_stage4_live_preview,
    load_historical_summaries,
    load_stage4_public,
    run_single_stage4_live_call,
)
from stage4_workflow import load_fixed_evaluation_tasks  # noqa: E402


st.set_page_config(page_title="数学学习助手 v2", layout="wide")
st.title("数学学习助手 v2")
st.caption("我用这个界面复查短答案、教材检索、受控工具证据和自动评测之间的边界。")
st.warning(
    "explanation 未经人工数学复核。自动答案规则、引用 ID 和工具证据都不能替代严格的数学审阅。"
)

tasks = load_fixed_evaluation_tasks()
task_map = {task["id"]: task for task in tasks}
public = load_stage4_public()

stage4_tab, history_tab, live_tab = st.tabs([
    "阶段四固定实验", "阶段二/三记录", "单题实时调用",
])

with stage4_tab:
    summary = public["summary"]
    records = public["records"]
    if summary is None or not records:
        st.info("阶段四公开报告尚不存在；离线界面仍可启动，不需要 `.env`。")
    else:
        columns = st.columns(5)
        columns[0].metric("固定任务", summary["task_count"])
        columns[1].metric("实验项", f"{summary['record_count']}/35")
        columns[2].metric("调用成功", f"{summary['call_success_count']}/35")
        columns[3].metric("模型", summary["configuration"]["model"])
        columns[4].metric("解释复核", "未进行")

        selected = st.selectbox(
            "选择固定评测任务",
            list(task_map),
            format_func=lambda task_id: f"{task_id}｜{task_map[task_id]['question']}",
        )
        selected_rows = [row for row in records if row["task_id"] == selected]
        variant_columns = st.columns(len(selected_rows))
        for column, row in zip(variant_columns, selected_rows):
            with column:
                st.subheader(DISPLAY_VARIANTS.get(row["variant"], row["variant"]))
                response = row.get("parsed_response") or {}
                st.markdown("**短答案**")
                st.write(response.get("short_answer") or "—")
                st.markdown("**简洁说明**")
                st.write(response.get("explanation") or "—")
                evaluation = row.get("evaluation") or {}
                st.markdown("**分层自动检查**")
                st.write({
                    "调用状态": row.get("call_status"),
                    "结构通过": evaluation.get("structure_passed"),
                    "短答案通过": evaluation.get("short_answer_passed"),
                    "自动状态": evaluation.get("automatic_status"),
                    "引用存在": evaluation.get("citation_present"),
                    "引用已知": evaluation.get("citation_known"),
                    "引用来自 Top-3": evaluation.get("citation_retrieved"),
                    "引用命中预登记来源": evaluation.get("citation_expected_relevant"),
                    "工具执行成功": evaluation.get("tool_execution_passed"),
                    "回答与工具一致": evaluation.get("tool_answer_consistent"),
                    "模型要求复核": evaluation.get("needs_review"),
                    "解释复核": evaluation.get("explanation_review_status"),
                    "错误类型": evaluation.get("error_types"),
                })
                contexts = row.get("retrieval_contexts") or []
                if contexts:
                    with st.expander("BM25 Top-3 教材片段"):
                        st.dataframe(pd.DataFrame([{
                            "source_id": context.get("source_id"),
                            "title": context.get("title"),
                            "score": context.get("score"),
                            "snippet": context.get("snippet"),
                        } for context in contexts]), width="stretch")
                tool = row.get("tool_evidence")
                if tool:
                    with st.expander("受控工具证据"):
                        st.write({
                            "evidence_id": tool.get("evidence_id"),
                            "tool_name": tool.get("tool_name"),
                            "status": tool.get("status"),
                            "normalized_input": tool.get("normalized_input"),
                            "result": tool.get("result_value"),
                            "assumptions": tool.get("assumptions"),
                        })

        st.markdown("### 冻结指标与结果后诊断")
        posthoc = public["posthoc"]
        if posthoc:
            st.info("结果后格式诊断不替换冻结主指标，只说明有限格式提取后的等价性。")
            rows_for_table = []
            for variant, stats in posthoc["variants"].items():
                rows_for_table.append({
                    "variant": variant,
                    "格式诊断等价": f"{stats['posthoc_equivalent']['numerator']}/{stats['posthoc_equivalent']['denominator']}",
                    "工具诊断一致": (
                        "不适用" if stats["tool_posthoc_consistent"]["denominator"] == 0
                        else f"{stats['tool_posthoc_consistent']['numerator']}/{stats['tool_posthoc_consistent']['denominator']}"
                    ),
                })
            st.dataframe(pd.DataFrame(rows_for_table), width="stretch")

with history_tab:
    history = load_historical_summaries()
    for label, key in (("阶段二", "stage2"), ("阶段三", "stage3")):
        st.subheader(label)
        summary = history[key]
        if summary is None:
            st.info("当前没有对应公开汇总。")
        else:
            st.write({
                "标题": summary.get("title"),
                "实验 ID": summary.get("experiment_id"),
                "公开记录数": summary.get("public_record_count", summary.get("record_count")),
                "人工解释复核": summary.get("manual_review_performed", summary.get("manual_explanation_review_performed")),
            })

with live_tab:
    settings = load_settings()
    task_id = st.selectbox(
        "选择一条已有任务",
        list(task_map),
        key="stage4-live-task",
        format_func=lambda value: f"{value}｜{task_map[value]['question']}",
    )
    allowed_variants = ["baseline_v2", "retrieval_v2"]
    if task_map[task_id]["task_type"] == "deterministic":
        allowed_variants.append("retrieval_tool_v2")
    variant = st.radio("调用变体", allowed_variants, horizontal=True)
    preview = build_stage4_live_preview(task_id, variant, settings)
    st.markdown("**调用前预览**")
    st.write({
        "任务": preview["task"],
        "变体": preview["variant"],
        "模型": preview["model"],
        "执行后端": preview["execution_backend"],
        "reasoning effort": preview["reasoning_effort"],
        "本次最多调用": preview["call_count"],
        "Codex CLI": "可用" if preview["codex_cli_available"] else "未找到",
    })
    if preview["contexts"]:
        st.dataframe(pd.DataFrame([{
            "source_id": context.get("source_id"),
            "title": context.get("title"),
            "score": context.get("score"),
            "snippet": context.get("snippet"),
        } for context in preview["contexts"]]), width="stretch")
    if preview["tool_evidence"]:
        st.write({
            "tool_name": preview["tool_evidence"].get("tool_name"),
            "normalized_input": preview["tool_evidence"].get("normalized_input"),
            "assumptions": preview["tool_evidence"].get("assumptions"),
            "说明": "调用前只展示工具计划；确定性结果会在本次调用完成后显示。",
        })
    acknowledged = st.checkbox("我了解此次操作会发起一次真实模型调用")
    ready = bool(settings.model) and preview["codex_cli_available"] and acknowledged
    if not settings.model or not preview["codex_cli_available"]:
        st.info("实时模式需要配置模型，并确保本机可以找到已登录的 Codex CLI。")
    if st.button("只调用这一条任务", type="primary", disabled=not ready):
        with st.spinner("正在执行一次独立调用，并写入本地忽略日志……"):
            result = run_single_stage4_live_call(
                task_id, variant, settings, call_acknowledged=acknowledged
            )
        st.json(result, expanded=True)
        st.caption("自动结果不是人工数学审阅；本次完整运行日志不会上传 Git。")
