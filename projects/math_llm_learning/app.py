"""阶段二数学学习助手：离线浏览配对实验，可选单题实时调用。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app_support import build_live_preview, load_public_experiment, run_single_live_call  # noqa: E402
from settings import load_settings  # noqa: E402
from task_data import load_and_validate_tasks  # noqa: E402


st.set_page_config(page_title="数学大模型学习原型", layout="wide")
st.title("数学大模型学习原型")
st.caption("我用这个界面复查阶段二的结构化回答、自动规则和固定资料检索。")
st.warning("自动评测不等于人工数学审阅。所有解释题均未做人工质量复核；引用 ID 合法也不代表引用内容已经被人工核验。")

task_validation = load_and_validate_tasks()
if task_validation.errors:
    st.error("任务数据未通过校验，界面已停止加载。")
    st.stop()
tasks = {record["id"]: record for record in task_validation.records}

offline_tab, live_tab = st.tabs(["离线配对结果", "单题实时调用"])

with offline_tab:
    public_records, summary = load_public_experiment()
    if not public_records or summary is None:
        st.info("真实 20 项配对实验尚未生成公开报告。界面本身可以在没有 .env 的情况下正常启动。")
    else:
        configuration = summary["configuration"]
        metric_columns = st.columns(4)
        metric_columns[0].metric("公开实验项", f"{summary['public_record_count']}/{summary['planned_count']}")
        metric_columns[1].metric("模型", configuration.get("model") or "未记录")
        metric_columns[2].metric("接口模式", configuration.get("api_mode") or "未记录")
        metric_columns[3].metric("人工解释复核", "未进行")

        task_id = st.selectbox("选择任务", list(tasks), format_func=lambda value: f"{value}｜{tasks[value]['question']}")
        task_records = [record for record in public_records if record["task_id"] == task_id]
        left, right = st.columns(2)
        for column, variant in ((left, "baseline"), (right, "retrieval")):
            with column:
                st.subheader("无检索" if variant == "baseline" else "有检索")
                record = next((item for item in task_records if item["variant"] == variant), None)
                if record is None:
                    st.info("当前公开报告没有该变体。")
                    continue
                st.json(record.get("parsed_response"), expanded=True)
                evaluation = record.get("evaluation") or {}
                st.write({
                    "结构通过": evaluation.get("structure_passed"),
                    "自动答案通过": evaluation.get("answer_passed"),
                    "匹配关键词": evaluation.get("matched_keywords"),
                    "缺失关键词": evaluation.get("missing_keywords"),
                    "错误类型": evaluation.get("error_types"),
                    "模型置信度": evaluation.get("confidence"),
                    "模型要求复核": evaluation.get("needs_review"),
                })
                if variant == "retrieval":
                    st.markdown("**BM25 Top-3 上下文**")
                    contexts = record.get("retrieval_contexts") or []
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    key: context.get(key)
                                    for key in ("source_id", "title", "score", "snippet")
                                }
                                for context in contexts
                            ]
                        ),
                        width="stretch",
                    )
                    st.markdown("**引用检查**")
                    st.write({
                        "引用存在": evaluation.get("citation_present"),
                        "引用 ID 合法": evaluation.get("citation_id_valid"),
                    })

with live_tab:
    settings = load_settings()
    selected_task_id = st.selectbox(
        "选择已有任务",
        list(tasks),
        key="live-task",
        format_func=lambda value: f"{value}｜{tasks[value]['question']}",
    )
    selected_variant = st.radio("调用变体", ["baseline", "retrieval"], horizontal=True)
    selected_backend = st.radio(
        "执行后端",
        ["codex_cli", "openai_sdk"],
        horizontal=True,
        format_func=lambda value: "Codex CLI" if value == "codex_cli" else "OpenAI 兼容 SDK",
    )
    preview = build_live_preview(
        tasks[selected_task_id], selected_variant, settings, selected_backend
    )
    st.markdown("**调用前预览**")
    st.write({
        "任务": preview["task"],
        "变体": preview["variant"],
        "执行后端": preview["execution_backend"],
        "模型": preview["model"],
        "接口模式": preview["api_mode"],
        "Schema 模式": preview["schema_mode"],
        "API 密钥": "已配置" if preview["api_key_configured"] else "未配置",
        "自定义 base URL": "已配置" if preview["base_url_configured"] else "未配置",
        "Codex CLI": "可用" if preview["codex_cli_available"] else "未找到",
    })
    if preview["contexts"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        key: context.get(key)
                        for key in ("source_id", "title", "score", "snippet")
                    }
                    for context in preview["contexts"]
                ]
            ),
            width="stretch",
        )
    fee_acknowledged = st.checkbox("我了解此次操作可能产生 API 费用")
    if selected_backend == "codex_cli":
        ready = bool(settings.model) and preview["codex_cli_available"] and fee_acknowledged
        if not settings.model or not preview["codex_cli_available"]:
            st.info("Codex CLI 模式需要配置模型，并确保本机可以找到已登录的 Codex。")
    else:
        ready = settings.credentials_ready and fee_acknowledged
        if not settings.credentials_ready:
            st.info("SDK 模式需要在项目本地 .env 中配置 API key 和模型；界面不会显示具体值。")
    if st.button("调用这一条任务", type="primary", disabled=not ready):
        with st.spinner("正在执行一次独立调用并写入本地日志……"):
            result = run_single_live_call(
                tasks[selected_task_id],
                selected_variant,
                settings,
                fee_acknowledged=fee_acknowledged,
                execution_backend=selected_backend,
            )
        st.json(result, expanded=True)
        st.caption("本次结果只经过自动规则检查，没有经过人工数学审阅。")
