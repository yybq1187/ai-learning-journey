"""阶段六数学学习助手：统一数学值、概念语法、检索证据与分层遥测。"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from settings import load_settings  # noqa: E402
from stage6_app_support import load_stage6_public_state  # noqa: E402
from stage6_live_support import build_stage6_live_preview, run_single_stage6_live_call  # noqa: E402


VARIANT_LABELS = {
    "baseline_v4": "baseline",
    "retrieval_v4": "retrieval",
    "retrieval_tool_v4": "retrieval + tool",
}

st.set_page_config(page_title="数学学习助手 v4", layout="wide")
st.title("数学学习助手 v4")
st.caption("我用这个页面复查统一数学值、预注册概念语法、检索上下文、受控工具和执行层遥测。")
st.warning(
    "explanation 未经人工数学严谨性复核。概念语法、工具证据和引用 ID 检查都不能替代严格审阅。"
)

state = load_stage6_public_state()
tasks = state["tasks"]
task_map = {task["task_id"]: task for task in tasks}
plan = state["offline_plan"]
regression = state["regression"]
retrieval = state["retrieval"]
records = state["records"]
summary = state["summary"]

prep_tab, results_tab, pairs_tab, live_tab = st.tabs([
    "协议与冻结准备", "50 项正式结果", "十组表面变体", "探索性单题调用",
])

with prep_tab:
    if plan is None:
        st.info("冻结 dry-run 报告尚未生成；页面仍可在没有 `.env` 时启动。")
    else:
        columns = st.columns(6)
        columns[0].metric("正式任务", plan["task_count"])
        columns[1].metric("冻结计划项", plan["planned_call_count"])
        columns[2].metric("确定性 pair", plan["deterministic_pair_count"])
        columns[3].metric("概念 pair", plan["concept_pair_count"])
        columns[4].metric("工具项", plan["tool_applicable_count"])
        columns[5].metric("冻结清单", "有效" if plan["freeze_manifest_valid"] else "失效")
        st.write({
            "模型": plan["model"], "后端": plan["execution_backend"],
            "reasoning effort": plan["reasoning_effort"],
            "dry-run 初始化模型调用": plan["model_calls_initialized"],
        })
    if regression:
        st.subheader("人工离线评测器回归")
        st.write({
            "样例数": regression["case_count"], "符合预期": regression["matched_count"],
            "模型调用": regression["model_calls"], "用途": "只验证程序回归，不代表模型表现",
        })
    if retrieval:
        recall = retrieval["recall_at_3"]
        st.subheader("冻结前 BM25 覆盖")
        st.write({
            "任务": retrieval["task_count"],
            "Recall@3": f"{recall['numerator']}/{recall['denominator']}",
            "查询边界": "严格等于题面",
        })

with results_tab:
    if summary is None or not records:
        st.info("当前没有阶段六公开正式结果；离线界面仍可启动，不需要 `.env`。")
    else:
        metrics = st.columns(7)
        metrics[0].metric("实验项", f"{summary['record_count']}/50")
        metrics[1].metric("调用成功", f"{summary['call_success_count']}/50")
        metrics[2].metric("结构通过", f"{summary['structure_pass_count']}/50")
        coverage = summary["automatic_decision_coverage"]
        metrics[3].metric("自动决策覆盖", f"{coverage['numerator']}/{coverage['denominator']}")
        passed = summary["typed_answer_pass"]
        metrics[4].metric("已决定项通过", f"{passed['numerator']}/{passed['denominator']}")
        recall = summary["retrieval_recall_at_3"]
        metrics[5].metric("正式 Recall@3", f"{recall['numerator']}/{recall['denominator']}")
        metrics[6].metric("timeout", "0/50")

        filters = st.columns(3)
        topic = filters[0].selectbox("主题", ["全部", *sorted({row["topic"] for row in records})], key="s6-topic")
        task_type = filters[1].selectbox("题型", ["全部", "deterministic", "concept"], key="s6-type")
        answer_type = filters[2].selectbox("答案类型", ["全部", *sorted({row["answer_type"] for row in records})], key="s6-answer")
        visible_ids = [
            task_id for task_id, task in task_map.items()
            if (topic == "全部" or task["topic"] == topic)
            and (task_type == "全部" or task["task_type"] == task_type)
            and (answer_type == "全部" or task["answer_type"] == answer_type)
        ]
        selected = st.selectbox(
            "选择正式任务", visible_ids, key="s6-result-task",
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
                    "confidence": response.get("confidence"),
                    "needs_review": response.get("needs_review"),
                })
                st.markdown("**explanation（未经人工严谨性复核）**")
                st.write(response.get("explanation") or "—")
                evaluation = row.get("evaluation") or {}
                st.markdown("**统一数学值与概念语法证据**")
                st.write({
                    "结构通过": evaluation.get("structure_passed"),
                    "类型化答案通过": evaluation.get("typed_answer_passed"),
                    "自动状态": evaluation.get("automatic_status"),
                    "canonicalization": evaluation.get("canonicalization_status"),
                    "canonical value": evaluation.get("canonical_value"),
                    "跨表示桥梁": evaluation.get("cross_representation_bridge_used"),
                    "验证方法": evaluation.get("verification_method"),
                    "规范化步骤": evaluation.get("normalization_steps"),
                    "required 已命中": evaluation.get("matched_required_concepts"),
                    "required 缺失": evaluation.get("missing_required_concepts"),
                    "forbidden": evaluation.get("matched_forbidden_claims"),
                    "否定": evaluation.get("negated_concept_mentions"),
                    "冲突": evaluation.get("conflicting_claims"),
                })
                contexts = row.get("retrieval_contexts") or []
                if contexts:
                    with st.expander("BM25 Top-3、evidence units 与引用检查"):
                        for context in contexts:
                            st.markdown(f"**{context['source_id']}｜{context['title']}｜{context['score']:.3f}**")
                            st.write(context.get("snippet"))
                            st.dataframe(pd.DataFrame(context.get("evidence_units", [])), width="stretch", hide_index=True)
                        st.write({
                            "引用存在": evaluation.get("citation_present"),
                            "source 已知": evaluation.get("citation_source_known"),
                            "source 来自 Top-3": evaluation.get("citation_source_retrieved"),
                            "unit 已知": evaluation.get("citation_unit_known"),
                            "unit 属于 source": evaluation.get("citation_unit_belongs_to_source"),
                            "unit 已提供": evaluation.get("citation_unit_provided"),
                            "预登记相关": evaluation.get("citation_expected_relevant"),
                        })
                if row.get("tool_evidence"):
                    with st.expander("受控工具证据"):
                        st.write(row["tool_evidence"])
                        st.write({
                            "工具执行": evaluation.get("tool_execution_passed"),
                            "证据 ID 合法": evaluation.get("tool_evidence_id_valid"),
                            "回答-工具一致": evaluation.get("tool_answer_consistent"),
                            "工具-参考值一致": evaluation.get("tool_reference_passed"),
                        })
                with st.expander("资源与分层遥测"):
                    st.write({
                        "token": row.get("token_usage"), "latency_ms": row.get("latency_ms"),
                        "telemetry": row.get("telemetry"), "terminal_state": row.get("terminal_state"),
                    })

with pairs_tab:
    if summary is None:
        st.info("当前没有阶段六 pair 汇总。")
    else:
        st.caption("一致不代表两条都正确；检索 overlap 低也不自动表示检索失败。")
        for pair in summary["robustness_pairs"]:
            with st.expander(f"{pair['topic']}｜{pair['task_type']}｜{pair['robustness_pair_id']}"):
                st.write({"原题": pair["original_question"], "表面变体": pair["surface_variant_question"]})
                st.dataframe(pd.DataFrame(pair["comparisons"]), width="stretch", hide_index=True)

with live_tab:
    settings = load_settings()
    task_id = st.selectbox(
        "选择一条正式任务", list(task_map), key="s6-live-task",
        format_func=lambda value: f"{value}｜{task_map[value]['question']}",
    )
    variants = ["baseline_v4", "retrieval_v4"]
    if task_map[task_id]["task_type"] == "deterministic":
        variants.append("retrieval_tool_v4")
    variant = st.radio("探索性变体", variants, horizontal=True)
    preview = build_stage6_live_preview(task_id, variant, settings)
    st.warning("这里每次最多发起一次探索性调用，不属于也不覆盖冻结的 50 项实验。")
    st.write({
        "任务": preview["task"], "模型": preview["model"], "变体": preview["variant"],
        "后端": preview["execution_backend"], "reasoning effort": preview["reasoning_effort"],
        "Codex CLI": "可用" if preview["codex_cli_available"] else "未找到",
        "本次最多调用": preview["call_count"],
    })
    if preview["contexts"]:
        st.write("**本次检索上下文**")
        for context in preview["contexts"]:
            st.write({"source_id": context["source_id"], "title": context["title"], "score": context["score"]})
    if preview["tool_plan"]:
        st.write("**工具计划（调用前不展示工具结果）**", preview["tool_plan"])
    acknowledged = st.checkbox("我了解此次操作会发起一次真实模型调用")
    ready = bool(settings.model) and preview["codex_cli_available"] and acknowledged
    if not settings.model or not preview["codex_cli_available"]:
        st.info("探索模式需要配置模型，并确保本机可以找到已登录的 Codex CLI。")
    if st.button("只探索这一条任务", type="primary", disabled=not ready):
        with st.spinner("正在执行一次独立探索性调用，并写入本地忽略日志……"):
            result = run_single_stage6_live_call(
                task_id, variant, settings, call_acknowledged=acknowledged,
            )
        st.json(result, expanded=True)
        st.caption("本次调用不会修改冻结指标；完整运行日志不会上传 Git。")
