"""SQLite 持久化层：保存人工复核改判、Badcase 归因标签与版本发布/回滚日志。"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any

from audit_copilot.config import PROJECT_ROOT

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "audit_copilot.db"


class WorkbenchDB:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS human_reviews (
                    audit_unit_id TEXT PRIMARY KEY,
                    reviewer_label TEXT NOT NULL,
                    badcase_category TEXT NOT NULL,
                    comment TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS release_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scenario_id TEXT NOT NULL,
                    proposal_title TEXT NOT NULL,
                    rule_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    active_strategy TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            now = dt.datetime.now(dt.timezone.utc).isoformat()
            conn.execute(
                "INSERT OR IGNORE INTO app_state(key, value, updated_at) VALUES ('active_strategy', 'v1_hybrid', ?)",
                (now,),
            )

    def get_active_strategy(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM app_state WHERE key='active_strategy'").fetchone()
            return row["value"] if row else "v1_hybrid"

    def set_active_strategy(self, strategy: str) -> None:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO app_state(key, value, updated_at) VALUES ('active_strategy', ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (strategy, now),
            )

    def upsert_human_review(
        self,
        audit_unit_id: str,
        reviewer_label: str,
        badcase_category: str,
        comment: str,
    ) -> dict[str, Any]:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO human_reviews(audit_unit_id, reviewer_label, badcase_category, comment, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(audit_unit_id) DO UPDATE SET
                    reviewer_label=excluded.reviewer_label,
                    badcase_category=excluded.badcase_category,
                    comment=excluded.comment,
                    updated_at=excluded.updated_at
                """,
                (audit_unit_id, reviewer_label, badcase_category, comment, now),
            )
        return {
            "audit_unit_id": audit_unit_id,
            "reviewer_label": reviewer_label,
            "badcase_category": badcase_category,
            "comment": comment,
            "updated_at": now,
        }

    def list_human_reviews(self) -> dict[str, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM human_reviews ORDER BY updated_at DESC").fetchall()
        return {r["audit_unit_id"]: dict(r) for r in rows}

    def add_release_event(
        self,
        scenario_id: str,
        proposal_title: str,
        rule_id: str,
        verdict: str,
        active_strategy: str,
        summary: str,
        detail: dict[str, Any],
    ) -> dict[str, Any]:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO release_history(scenario_id, proposal_title, rule_id, verdict, active_strategy, summary, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (scenario_id, proposal_title, rule_id, verdict, active_strategy, summary, json.dumps(detail, ensure_ascii=False), now),
            )
            rid = cur.lastrowid
        return {
            "id": rid,
            "scenario_id": scenario_id,
            "proposal_title": proposal_title,
            "rule_id": rule_id,
            "verdict": verdict,
            "active_strategy": active_strategy,
            "summary": summary,
            "detail": detail,
            "created_at": now,
        }

    def list_release_history(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM release_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = json.loads(d.pop("detail_json"))
            out.append(d)
        return out
