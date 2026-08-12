"""阶段五数学学习助手 v3：浏览协议封存实验与类型化评测证据。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from settings import load_settings  # noqa: E402
from stage5_app_support import (  # noqa: E402
    build_stage5_live_preview,
    load_stage5_public,
    run_single_stage5_live_call,
)
from stage5_workflow import load_protocol_sealed_tasks  # noqa: E402


VARIANT_LABELS = {
    "baseline_v3": "baseline",
    "retrieval_v3": "retrieval",
    "retrieval_tool_v3": "retrieval + tool",
}

st.set_page_config(page_title="数学学习助手 v3", layout="wide")
st.title("数学学习助手 v3")
st.caption("我用这个界面复查类型化答案、表面改写、教材证据单元与受控工具之间的关系。")
st.warning(
    "explanation 未经人工数学严谨性复核。自动答案检查、工具结果、引用 ID 和 AI 辅助支持标签都不能替代严格审阅。"
)

tasks = load_protocol_sealed_tasks()
task_map = {task["task_id"]: task for task in tasks}
public = load_stage5_public()
records = public["records"]
summary = public["summary"]

results_tab, robustness_tab, evidence_tab, live_tab = st.tabs([
    "协议封存实验", "稳健性与诊断", "证据单元审核", "探索性单题调用",
])

with results_tab:
    if summary is None or not records:
        st.info("阶段五公开报告尚不存在；离线界面仍可启动，不需要 `.env`。")
    else:
        metrics = st.columns(6)
        metrics[0].metric("正式任务", f"{summary['task_count']}/20")
        metrics[1].metric("冻结实验项", f"{summary['record_count']}/50")
        metrics[2].metric("调用成功", f"{summary['call_success_count']}/50")
        metrics[3].metric("模型", summary["configuration"]["model"])
        source_recall = summary.get("source_level_retrieval_recall_at_3", summary["retrieval_recall_at_3"])
        metrics[4].metric("BM25 Recall@3", f"{source_recall['numerator']}/{source_recall['denominator']}")
        metrics[5].metric("解释复核", "未进行")

        filter_columns = st.columns(3)
        topics = sorted({row["topic"] for row in records})
        task_types = sorted({row["task_type"] for row in records})
        answer_types = sorted({row["answer_type"] for row in records})
        topic_filter = filter_columns[0].selectbox("主题", ["全部", *topics])
        task_type_filter = filter_columns[1].selectbox("题型", ["全部", *task_types])
        answer_type_filter = filter_columns[2].selectbox("答案类型", ["全部", *answer_types])
        visible_ids = [
            task_id for task_id, task in task_map.items()
            if (topic_filter == "全部" or task["topic"] == topic_filter)
            and (task_type_filter == "全部" or task["task_type"] == task_type_filter)
            and (answer_type_filter == "全部" or task["answer_type"] == answer_type_filter)
        ]
        if not visible_ids:
            st.info("当前筛选条件没有任务。")
        else:
            selected = st.selectbox(
                "选择正式任务", visible_ids,
                format_func=lambda task_id: f"{task_id}｜{task_map[task_id]['question']}",
            )
            selected_rows = [row for row in records if row["task_id"] == selected]
            columns = st.columns(len(selected_rows))
            for column, row in zip(columns, selected_rows):
                with column:
                    st.subheader(VARIANT_LABELS.get(row["variant"], row["variant"]))
                    response = row.get("parsed_response") or {}
                    st.markdown("**类型化核心答案**")
                    st.write({
                        "answer_type": response.get("answer_type"),
                        "answer_value": response.get("answer_value"),
                        "short_answer": response.get("short_answer"),
                    })
                    st.markdown("**说明**")
                    st.write(response.get("explanation") or "—")
                    evaluation = row.get("evaluation") or {}
                    st.markdown("**分层自动检查**")
                    st.write({
                        "调用状态": row.get("call_status"),
                        "结构通过": evaluation.get("structure_passed"),
                        "类型化答案通过": evaluation.get("typed_answer_passed"),
                        "自动决策": evaluation.get("automatic_status"),
                        "验证方法": evaluation.get("verification_method"),
                        "规范化步骤": evaluation.get("normalization_steps"),
                        "高置信度失败": evaluation.get("high_confidence_failure"),
                        "模型要求复核": evaluation.get("needs_review"),
                        "解释复核": evaluation.get("explanation_review_status"),
                        "错误类型": evaluation.get("error_types"),
                    })
                    contexts = row.get("retrieval_contexts") or []
                    if contexts:
                        with st.expander("BM25 Top-3 与 evidence units"):
                            for context in contexts:
                                st.markdown(f"**{context['source_id']}｜{context['title']}｜{context['score']:.3f}**")
                                st.write(context.get("snippet"))
                                st.dataframe(pd.DataFrame(context.get("evidence_units", [])), width="stretch")
                            st.write({
                                "引用存在": evaluation.get("citation_present"),
                                "source 已知": evaluation.get("citation_source_known"),
                                "source 来自 Top-3": evaluation.get("citation_source_retrieved"),
                                "unit 已知": evaluation.get("citation_unit_known"),
                                "unit 属于 source": evaluation.get("citation_unit_belongs_to_source"),
                                "unit 已提供": evaluation.get("citation_unit_provided"),
                                "预登记相关": evaluation.get("citation_expected_relevant"),
                            })
                    tool = row.get("tool_evidence")
                    if tool:
                        with st.expander("受控工具证据"):
                            st.write({
                                "tool_name": tool.get("tool_name"),
                                "status": tool.get("status"),
                                "normalized_input": tool.get("normalized_input"),
                                "result_value": tool.get("result_value"),
                                "assumptions": tool.get("assumptions"),
                                "工具执行": evaluation.get("tool_execution_passed"),
                                "冻结回答一致性": evaluation.get("tool_answer_consistent"),
                            })

with robustness_tab:
    if summary is None:
        st.info("当前没有阶段五公开汇总。")
    else:
        st.subheader("五组原题—表面变体")
        for pair in summary["robustness_pairs"]:
            with st.expander(f"{pair['topic']}｜{pair['robustness_pair_id']}"):
                st.write({"原题": pair["original_question"], "表面变体": pair["surface_variant_question"]})
                st.dataframe(pd.DataFrame(pair["comparisons"]), width="stretch")
                st.caption("一致不代表两题都正确；检索重叠低也不自动表示检索失败。")
        posthoc = public["posthoc"]
        if posthoc:
            st.subheader("冻结指标与结果后诊断")
            st.info("结果后诊断不替代冻结主指标，只定位 decimal 与精确分数之间的格式桥梁。")
            st.write({
                "冻结工具一致性": f"{posthoc['frozen_metric']['numerator']}/{posthoc['frozen_metric']['denominator']}",
                "结果后有限格式诊断": f"{posthoc['posthoc_diagnostic']['numerator']}/{posthoc['posthoc_diagnostic']['denominator']}",
                "created_after_result_inspection": posthoc["created_after_result_inspection"],
                "replaces_frozen_metrics": posthoc["replaces_frozen_metrics"],
            })
        replay = public["stage4_replay"]
        if replay:
            st.subheader("阶段四公开回答的 v3 回放")
            st.write({
                "公开记录": replay["record_count"],
                "v3 自动决策覆盖": replay["v3_automatic_decision_coverage"],
                "阶段四冻结工具一致性": replay["stage4_frozen_tool_consistency"],
                "替代冻结指标": replay["replaces_frozen_metrics"],
            })

with evidence_tab:
    support_summary = public["support_summary"]
    support_records = public["support_records"]
    if support_summary is None:
        st.info("当前没有 evidence-unit 内容支持审核。")
    else:
        st.write({
            "审核方法": support_summary["review_method"],
            "独立审核": support_summary["independent_review"],
            "新增模型调用": support_summary["additional_model_calls"],
            "覆盖实验项": f"{support_summary['audited_experiment_item_count']}/30",
            "引用记录": support_summary["citation_record_count"],
            "标签分布": support_summary["label_counts"],
        })
        st.dataframe(pd.DataFrame(support_records), width="stretch", hide_index=True)
        st.caption("支持标签为 AI 辅助、非独立审核；它只检查被引单元与声明的支持关系。")

with live_tab:
    settings = load_settings()
    task_id = st.selectbox(
        "选择一条正式任务", list(task_map), key="stage5-live-task",
        format_func=lambda value: f"{value}｜{task_map[value]['question']}",
    )
    variants = ["baseline_v3", "retrieval_v3"]
    if task_map[task_id]["task_type"] == "deterministic":
        variants.append("retrieval_tool_v3")
    variant = st.radio("探索性变体", variants, horizontal=True)
    preview = build_stage5_live_preview(task_id, variant, settings)
    st.warning("这里的实时调用是探索性调用，不属于冻结的 50 项正式实验。")
    st.write({
        "任务": preview["task"], "模型": preview["model"], "变体": preview["variant"],
        "后端": preview["execution_backend"], "reasoning effort": preview["reasoning_effort"],
        "本次最多调用": preview["call_count"],
        "Codex CLI": "可用" if preview["codex_cli_available"] else "未找到",
    })
    if preview["contexts"]:
        st.write("**本次检索上下文**")
        for context in preview["contexts"]:
            st.write({"source_id": context["source_id"], "title": context["title"], "score": context["score"]})
    if preview["tool_plan"]:
        st.write("**本次工具计划（调用前不展示结果）**", preview["tool_plan"])
    acknowledged = st.checkbox("我了解此次操作会发起一次真实模型调用")
    ready = bool(settings.model) and preview["codex_cli_available"] and acknowledged
    if not settings.model or not preview["codex_cli_available"]:
        st.info("实时模式需要配置模型，并确保本机可以找到已登录的 Codex CLI。")
    if st.button("只探索这一条任务", type="primary", disabled=not ready):
        with st.spinner("正在执行一次独立探索性调用，并写入本地忽略日志……"):
            result = run_single_stage5_live_call(
                task_id, variant, settings, call_acknowledged=acknowledged
            )
        st.json(result, expanded=True)
        st.caption("本次调用不改变冻结实验指标；完整运行日志不会上传 Git。")
