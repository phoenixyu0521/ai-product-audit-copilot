"""Step 4a：SQLite 预审记录与只追加（append-only）人工改判审计表。

设计边界：
1. 默认库路径为 `data/audit_records.db`（可通过环境变量 `AUDIT_DB_PATH` 覆盖），
   避免与历史遗留 `data/audit_copilot.db` 产生 schema 冲突。
2. `human_overrides` 为严格只追加（append-only）审计表：每次人工改判必须留存原结论、
   改判结论、操作者、理由、规则版本、规则文件 SHA-256 与 UTC 时间戳，绝不覆盖
   `audit_runs.label` 机器原始结论，也不得回填计入任何机器评测指标。
3. `preview_threshold_impact` 仅执行只读 SELECT，用于 Step 4b 反事实灰度滑块预览，
   不改动正式规则、不写库。
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = Path("data/audit_records.db")
VALID_LABELS = frozenset({"pass", "reject", "ambiguous"})


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def resolve_default_db_path() -> Path:
    env_val = os.environ.get("AUDIT_DB_PATH", "").strip()
    return Path(env_val) if env_val else DEFAULT_DB_PATH


class AuditDB:
    """轻量 SQLite 持久化封装（开启 WAL 与外键约束）。"""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else resolve_default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL,
                    rule_id TEXT NOT NULL,
                    rule_version TEXT NOT NULL,
                    rules_sha256 TEXT NOT NULL,
                    form_meta_json TEXT NOT NULL,
                    uploaded_files_json TEXT NOT NULL,
                    is_hang_tag INTEGER NOT NULL DEFAULT 0,
                    has_tag_connector INTEGER NOT NULL DEFAULT 0,
                    label TEXT NOT NULL,
                    applicability TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    trace_steps_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS human_overrides (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    override_id TEXT UNIQUE NOT NULL,
                    run_id TEXT NOT NULL REFERENCES audit_runs(run_id),
                    original_label TEXT NOT NULL,
                    override_label TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    rule_version TEXT NOT NULL,
                    rules_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_overrides_run_id ON human_overrides(run_id);
                CREATE INDEX IF NOT EXISTS idx_runs_rule_id ON audit_runs(rule_id);
                """
            )

    def save_audit_run(
        self,
        *,
        rule_id: str,
        rule_version: str,
        rules_sha256: str,
        form_meta: dict[str, Any],
        uploaded_files: list[dict[str, Any]],
        is_hang_tag: bool,
        has_tag_connector: bool,
        verdict: dict[str, Any],
        latency_ms: float,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        rid = run_id or f"run_{uuid.uuid4().hex[:16]}"
        created_at = _utc_now_iso()
        evidence = verdict.get("evidence", [])
        trace_steps = verdict.get("trace_steps", [])
        label = str(verdict["label"])
        applicability = str(verdict["applicability"])
        reason_code = str(verdict.get("reason_code", ""))
        reason = str(verdict.get("reason", ""))
        lat = round(float(latency_ms), 2)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_runs (
                    run_id, created_at, rule_id, rule_version, rules_sha256,
                    form_meta_json, uploaded_files_json, is_hang_tag, has_tag_connector,
                    label, applicability, reason_code, reason,
                    evidence_json, trace_steps_json, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    created_at,
                    rule_id,
                    str(rule_version),
                    rules_sha256,
                    json.dumps(form_meta, ensure_ascii=False),
                    json.dumps(uploaded_files, ensure_ascii=False),
                    1 if is_hang_tag else 0,
                    1 if has_tag_connector else 0,
                    label,
                    applicability,
                    reason_code,
                    reason,
                    json.dumps(evidence, ensure_ascii=False),
                    json.dumps(trace_steps, ensure_ascii=False),
                    lat,
                ),
            )

        return {
            "run_id": rid,
            "created_at": created_at,
            "rule_id": rule_id,
            "rule_version": str(rule_version),
            "rules_sha256": rules_sha256,
            "form_meta": form_meta,
            "uploaded_files": uploaded_files,
            "is_hang_tag": bool(is_hang_tag),
            "has_tag_connector": bool(has_tag_connector),
            "label": label,
            "effective_label": label,
            "applicability": applicability,
            "reason_code": reason_code,
            "reason": reason,
            "evidence": evidence,
            "trace_steps": trace_steps,
            "latency_ms": lat,
            "overrides": [],
        }

    def get_audit_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM audit_runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            ov_rows = conn.execute(
                """
                SELECT override_id, run_id, original_label, override_label,
                       operator, reason, rule_version, rules_sha256, created_at
                FROM human_overrides
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            ).fetchall()

        overrides = [dict(r) for r in ov_rows]
        effective_label = overrides[-1]["override_label"] if overrides else row["label"]
        return {
            "run_id": row["run_id"],
            "created_at": row["created_at"],
            "rule_id": row["rule_id"],
            "rule_version": row["rule_version"],
            "rules_sha256": row["rules_sha256"],
            "form_meta": json.loads(row["form_meta_json"]),
            "uploaded_files": json.loads(row["uploaded_files_json"]),
            "is_hang_tag": bool(row["is_hang_tag"]),
            "has_tag_connector": bool(row["has_tag_connector"]),
            "label": row["label"],
            "effective_label": effective_label,
            "applicability": row["applicability"],
            "reason_code": row["reason_code"],
            "reason": row["reason"],
            "evidence": json.loads(row["evidence_json"]),
            "trace_steps": json.loads(row["trace_steps_json"]),
            "latency_ms": row["latency_ms"],
            "overrides": overrides,
        }

    def list_audit_runs(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    r.run_id, r.created_at, r.rule_id, r.rule_version, r.rules_sha256,
                    r.form_meta_json, r.uploaded_files_json, r.is_hang_tag, r.has_tag_connector,
                    r.label, r.applicability, r.reason_code, r.reason, r.latency_ms,
                    (SELECT COUNT(*) FROM human_overrides o WHERE o.run_id = r.run_id) AS override_count,
                    (SELECT o2.override_label FROM human_overrides o2
                     WHERE o2.run_id = r.run_id ORDER BY o2.id DESC LIMIT 1) AS latest_override_label
                FROM audit_runs r
                ORDER BY r.id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

        items: list[dict[str, Any]] = []
        for row in rows:
            latest_ov = row["latest_override_label"]
            items.append(
                {
                    "run_id": row["run_id"],
                    "created_at": row["created_at"],
                    "rule_id": row["rule_id"],
                    "rule_version": row["rule_version"],
                    "rules_sha256": row["rules_sha256"],
                    "form_meta": json.loads(row["form_meta_json"]),
                    "uploaded_files": json.loads(row["uploaded_files_json"]),
                    "is_hang_tag": bool(row["is_hang_tag"]),
                    "has_tag_connector": bool(row["has_tag_connector"]),
                    "label": row["label"],
                    "effective_label": latest_ov if latest_ov is not None else row["label"],
                    "latest_override_label": latest_ov,
                    "override_count": int(row["override_count"]),
                    "applicability": row["applicability"],
                    "reason_code": row["reason_code"],
                    "reason": row["reason"],
                    "latency_ms": row["latency_ms"],
                }
            )
        return items

    def append_override(
        self,
        *,
        run_id: str,
        override_label: str,
        operator: str,
        reason: str,
    ) -> dict[str, Any]:
        """只追加写入人工改判审计记录，绝不修改 `audit_runs.label`。"""
        ov_label = override_label.strip()
        op = operator.strip()
        rsn = reason.strip()
        if ov_label not in VALID_LABELS:
            raise ValueError(f"override_label 必须是 {sorted(VALID_LABELS)} 之一")
        if not op:
            raise ValueError("operator 不能为空")
        if not rsn:
            raise ValueError("reason 不能为空")

        override_id = f"ov_{uuid.uuid4().hex[:16]}"
        created_at = _utc_now_iso()

        with self._connect() as conn:
            run_row = conn.execute(
                "SELECT run_id, label, rule_version, rules_sha256 FROM audit_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if run_row is None:
                raise KeyError(f"未找到审核记录 run_id={run_id}")

            conn.execute(
                """
                INSERT INTO human_overrides (
                    override_id, run_id, original_label, override_label,
                    operator, reason, rule_version, rules_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    override_id,
                    run_row["run_id"],
                    run_row["label"],
                    ov_label,
                    op,
                    rsn,
                    run_row["rule_version"],
                    run_row["rules_sha256"],
                    created_at,
                ),
            )

        return {
            "override_id": override_id,
            "run_id": run_row["run_id"],
            "original_label": run_row["label"],
            "override_label": ov_label,
            "operator": op,
            "reason": rsn,
            "rule_version": run_row["rule_version"],
            "rules_sha256": run_row["rules_sha256"],
            "created_at": created_at,
        }

    def preview_threshold_impact(
        self,
        threshold_mm: float,
        baseline_threshold_mm: float = 100.0,
    ) -> dict[str, Any]:
        """只读反事实预览：评估小包装附签阈值调整对已存 B001 记录的影响（严禁写库或改正式规则）。"""
        low_mm = min(float(threshold_mm), float(baseline_threshold_mm))
        high_mm = max(float(threshold_mm), float(baseline_threshold_mm))

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, rule_version, form_meta_json, is_hang_tag, has_tag_connector,
                       label, applicability, reason_code
                FROM audit_runs
                WHERE rule_id = 'B001'
                ORDER BY id DESC
                """
            ).fetchall()

        items: list[dict[str, Any]] = []
        affected_run_ids: list[str] = []
        for row in rows:
            meta = json.loads(row["form_meta_json"])
            edge_raw = meta.get("package_longest_edge_mm")
            is_tag = bool(row["is_hang_tag"])
            if edge_raw is None:
                continue
            edge_mm = float(edge_raw)
            baseline_carrier_pass = (not is_tag) or (edge_mm < float(baseline_threshold_mm))
            preview_carrier_pass = (not is_tag) or (edge_mm < float(threshold_mm))
            in_delta_band = is_tag and (low_mm <= edge_mm < high_mm)
            flips = (row["applicability"] == "applicable") and (
                baseline_carrier_pass != preview_carrier_pass
            )
            if flips:
                affected_run_ids.append(row["run_id"])
            items.append(
                {
                    "run_id": row["run_id"],
                    "declared_model": meta.get("declared_model"),
                    "saved_rule_version": row["rule_version"],
                    "saved_label": row["label"],
                    "package_longest_edge_mm": edge_mm,
                    "is_hang_tag": is_tag,
                    "in_threshold_delta_band": in_delta_band,
                    "baseline_carrier_ok": baseline_carrier_pass,
                    "preview_carrier_ok": preview_carrier_pass,
                    "impact_direction": (
                        "pass_to_reject"
                        if (baseline_carrier_pass and not preview_carrier_pass and flips)
                        else "reject_to_pass"
                        if (not baseline_carrier_pass and preview_carrier_pass and flips)
                        else "unchanged"
                    ),
                }
            )

        return {
            "read_only_counterfactual": True,
            "note": "仅基于历史已存 B001 记录做只读反事实预览，不修改 rules.json 正式规则、不写入数据库。",
            "threshold_mm": float(threshold_mm),
            "baseline_threshold_mm": float(baseline_threshold_mm),
            "delta_band_mm": [low_mm, high_mm],
            "total_b001_runs": len(items),
            "affected_count": len(affected_run_ids),
            "affected_run_ids": affected_run_ids,
            "items": items,
        }
