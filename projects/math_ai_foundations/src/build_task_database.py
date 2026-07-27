"""Store the learning tasks in SQLite and export repeatable SQL observations."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from data_io import DEFAULT_DATA_PATH, load_and_validate_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "artifacts" / "math_tasks.sqlite"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "week03_sql_results.json"


def build_database(records: list[dict[str, Any]], database_path: Path) -> None:
    """Rebuild a local database so each run starts from the JSONL source of truth."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    try:
        # 每次重建数据库是有意的：JSONL 保持可追踪的源数据，SQLite 只是可查询的本地视图。
        connection.executescript("""
            DROP TABLE IF EXISTS task_keywords;
            DROP TABLE IF EXISTS tasks;
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY, topic TEXT NOT NULL, subtopic TEXT NOT NULL,
                template_family TEXT NOT NULL, difficulty TEXT NOT NULL, question_type TEXT NOT NULL,
                question TEXT NOT NULL, answer_format TEXT NOT NULL, verifier_type TEXT NOT NULL,
                reference_answer TEXT NOT NULL, answer_kind TEXT NOT NULL
            );
            CREATE TABLE task_keywords (
                task_id TEXT NOT NULL, keyword TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES tasks(id)
            );
            CREATE INDEX idx_tasks_topic ON tasks(topic);
            CREATE INDEX idx_task_keywords_task_id ON task_keywords(task_id);
        """)
        connection.executemany(
            """INSERT INTO tasks VALUES (:id, :topic, :subtopic, :template_family, :difficulty,
               :question_type, :question, :answer_format, :verifier_type, :reference_answer, :answer_kind)""",
            records,
        )
        # 关键词单独建表，因此一条题可以对应多个 rubric 概念，而不必把 JSON 列表塞进 SQL 文本。
        connection.executemany(
            "INSERT INTO task_keywords(task_id, keyword) VALUES (?, ?)",
            [(record["id"], keyword) for record in records for keyword in record["required_keywords"]],
        )
        connection.commit()
    finally:
        # SQLite context managers commit or roll back, but do not close Windows file handles.
        connection.close()


def query_observations(database_path: Path, topic: str = "probability") -> dict[str, Any]:
    """Use parameterized SQL rather than string formatting for the topic filter."""
    connection = sqlite3.connect(database_path)
    try:
        connection.row_factory = sqlite3.Row

        def grouped(column: str) -> dict[str, int]:
            query = f"SELECT {column}, COUNT(*) AS count FROM tasks GROUP BY {column} ORDER BY {column}"
            rows = connection.execute(query)
            return {row[column]: row["count"] for row in rows}

        # 查询值与 SQL 文本分开传入；未来即使主题来自用户输入，也不会改变 SQL 结构。
        selected = connection.execute(
            "SELECT id, subtopic, difficulty, question FROM tasks WHERE topic = ? ORDER BY id LIMIT 3", (topic,)
        ).fetchall()
        keyword_count = connection.execute("SELECT COUNT(*) FROM task_keywords").fetchone()[0]
        topic_counts = grouped("topic")
        result = {
            "task_count": sum(topic_counts.values()),
            "topic_counts": topic_counts,
            "difficulty_counts": grouped("difficulty"),
            "verifier_type_counts": grouped("verifier_type"),
            "rubric_keyword_count": keyword_count,
            "example_topic": topic,
            "example_tasks": [dict(row) for row in selected],
        }
    finally:
        connection.close()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the local SQLite view of the Stage 1 learning dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    validation = load_and_validate_jsonl(args.data)
    if validation.errors:
        print(*validation.errors, sep="\n")
        return 1
    build_database(validation.records, args.database)
    observations = query_observations(args.database)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(observations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Built {args.database} and wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
