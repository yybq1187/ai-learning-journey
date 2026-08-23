"""阶段七 Streamlit v5：默认只浏览公开脱敏结果。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from settings import load_settings
from stage7_live_support import execute_exploratory, preview_exploratory
from stage7_retrieval import Stage7Retriever, load_real_encoder, load_stage7_corpus
RESULTS = ROOT / "reports" / "stage7_results.jsonl"
TASKS = ROOT / "data" / "math_tasks_v5.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file(): return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


st.set_page_config(page_title="数学学习助手 v5", layout="wide")
st.title("数学学习助手 v5：外部任务与引用链")
st.warning("解释未经人工严谨性复核；引用 ID 与 claim 对齐不等同于独立数学审阅。")
mode = st.radio("模式", ["离线浏览", "单题探索说明"], horizontal=True)

if mode == "单题探索说明":
    st.info("探索性调用不属于冻结 60 项；每次点击只允许一个任务和一个变体，并写入 Git 忽略日志。正式验收不会点击按钮。")
    all_tasks = [row for row in read_jsonl(TASKS) if row["split"] == "evaluation"]
    task_by_id = {row["task_id"]: row for row in all_tasks}
    task_id = st.selectbox("任务", list(task_by_id))
    live_variant = st.selectbox("变体", ["baseline_v5", "bm25_v5", "hybrid_v5"])
    @st.cache_resource(show_spinner="加载本地稠密检索模型…")
    def live_retriever():
        records, _ = load_stage7_corpus()
        return Stage7Retriever(records, load_real_encoder())
    retriever = live_retriever()
    st.json(preview_exploratory(task_by_id[task_id], live_variant, retriever))
    confirmed = st.checkbox("我了解此次操作会发起一次真实模型调用", key="stage7_live_confirm")
    if st.button("执行一次探索性调用", disabled=not confirmed):
        with st.spinner("正在执行单题调用…"):
            st.json(execute_exploratory(load_settings(), task_by_id[task_id], live_variant, retriever, acknowledged=confirmed))
    st.stop()

rows = read_jsonl(RESULTS); tasks = {row["task_id"]: row for row in read_jsonl(TASKS) if row["split"] == "evaluation"}
if not rows:
    st.info("尚无阶段七公开结果。离线页面仍可在没有 `.env` 的情况下启动。")
    st.stop()

left, right = st.columns(2)
with left: topic = st.selectbox("主题", ["全部"] + sorted({row["topic"] for row in rows}))
with right: variant = st.selectbox("变体", ["全部", "baseline_v5", "bm25_v5", "hybrid_v5"])
filtered = [row for row in rows if (topic == "全部" or row["topic"] == topic) and (variant == "全部" or row["variant"] == variant)]
st.dataframe(pd.DataFrame([{"task_id": r["task_id"], "variant": r["variant"], "status": r["call_status"], "answer_passed": (r.get("evaluation") or {}).get("answer_choice_passed"), "confidence": (r.get("parsed_response") or {}).get("confidence_percent"), "latency_ms": r.get("latency_ms")} for r in filtered]), use_container_width=True)

selected = st.selectbox("查看实验项", [f"{r['task_id']} | {r['variant']}" for r in filtered])
row = filtered[[f"{r['task_id']} | {r['variant']}" for r in filtered].index(selected)]
task = tasks.get(row["task_id"], {})
st.subheader(row["task_id"])
st.write(task.get("question", "")); st.write({chr(65+i): option for i, option in enumerate(task.get("options", []))})
response = row.get("parsed_response") or {}
c1, c2 = st.columns(2)
with c1:
    st.markdown("#### 回答")
    st.write("selected_option：", response.get("selected_option")); st.write("answer_value：", response.get("answer_value")); st.write(response.get("explanation_summary"))
with c2:
    st.markdown("#### 自动检查")
    st.json(row.get("evaluation") or {})
st.markdown("#### 检索与 source → unit → claim")
st.json(row.get("retrieval_results") or [])
st.markdown("#### 事件与资源")
st.json({"terminal_state": row.get("terminal_state"), "telemetry": row.get("telemetry"), "tokens": row.get("total_tokens"), "latency_ms": row.get("latency_ms")})
