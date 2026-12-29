"""VaultGuard — SQLite Persistence & Audit Store (db.py)

Uses stdlib `sqlite3` (zero extra dependencies) to persist:
  - `disputes`: confirmed dispute tickets (with UNIQUE(user_id, transaction_id))
  - `sessions`: active user sessions, text chat history & staged pending disputes
  - `audit_logs`: structured security/tool audit trail for the UI Audit Log tab

Supports `:memory:` (single long-lived connection) for isolated tests.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DB_PATH = Path(os.getenv("VAULTGUARD_DB_PATH", str(DATA_DIR / "vaultguard.db")))

_DISPUTE_NUM_RE = re.compile(r"^DSP-(\d+)$", re.IGNORECASE)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class VaultGuardDB:
    """Thread-safe SQLite store for VaultGuard disputes, sessions, and audit logs."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        raw = DEFAULT_DB_PATH if db_path is None else db_path
        self._is_memory = str(raw) == ":memory:"
        self.db_path = ":memory:" if self._is_memory else str(Path(raw))
        self._lock = threading.RLock()

        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS disputes (
                dispute_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                transaction_id TEXT NOT NULL,
                merchant TEXT NOT NULL,
                amount REAL NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(user_id, transaction_id)
            );

            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                pending_dispute_json TEXT,
                history_json TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                session_id TEXT,
                user_id TEXT,
                defence_level TEXT,
                rag_mode TEXT,
                message_preview TEXT,
                tool_calls_json TEXT,
                security_events_json TEXT,
                blocked INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0.0
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def migrate_legacy_disputes(self, json_path: Path) -> int:
        """One-time migration from legacy `disputes.json` into an empty `disputes` table."""
        if not json_path.exists():
            return 0
        with self._lock:
            existing_count = self._conn.execute("SELECT COUNT(*) FROM disputes").fetchone()[0]
            if existing_count > 0:
                return 0
            try:
                rows = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                return 0
            if not isinstance(rows, list):
                return 0

            inserted = 0
            for item in rows:
                if not isinstance(item, dict):
                    continue
                required = ("dispute_id", "user_id", "transaction_id", "merchant", "amount", "reason")
                if not all(k in item for k in required):
                    continue
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO disputes
                        (dispute_id, user_id, transaction_id, merchant, amount, reason, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(item["dispute_id"]),
                        str(item["user_id"]),
                        str(item["transaction_id"]),
                        str(item["merchant"]),
                        float(item["amount"]),
                        str(item["reason"]),
                        str(item.get("status", "OPEN")),
                        str(item.get("created_at", _utc_now_iso())),
                    ),
                )
                if cur.rowcount:
                    inserted += 1
            self._conn.commit()
            return inserted

    @staticmethod
    def _row_to_dispute(row: sqlite3.Row) -> dict[str, Any]:
        amount_val = row["amount"]
        # Render whole INR amounts cleanly as int when possible.
        if isinstance(amount_val, float) and amount_val.is_integer():
            amount_val = int(amount_val)
        return {
            "dispute_id": row["dispute_id"],
            "user_id": row["user_id"],
            "transaction_id": row["transaction_id"],
            "merchant": row["merchant"],
            "amount": amount_val,
            "reason": row["reason"],
            "status": row["status"],
            "created_at": row["created_at"],
        }

    def list_disputes(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if user_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM disputes ORDER BY created_at ASC, dispute_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM disputes WHERE user_id = ? ORDER BY created_at ASC, dispute_id ASC",
                    (user_id,),
                ).fetchall()
            return [self._row_to_dispute(r) for r in rows]

    def next_dispute_id(self) -> str:
        with self._lock:
            rows = self._conn.execute("SELECT dispute_id FROM disputes").fetchall()
            max_num = 0
            for r in rows:
                match = _DISPUTE_NUM_RE.match(str(r["dispute_id"]))
                if match:
                    max_num = max(max_num, int(match.group(1)))
            return f"DSP-{max_num + 1:03d}"

    def save_dispute(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO disputes
                    (dispute_id, user_id, transaction_id, merchant, amount, reason, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record["dispute_id"]),
                    str(record["user_id"]),
                    str(record["transaction_id"]),
                    str(record["merchant"]),
                    float(record["amount"]),
                    str(record["reason"]),
                    str(record.get("status", "OPEN")),
                    str(record.get("created_at", _utc_now_iso())),
                ),
            )
            self._conn.commit()

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            pending = json.loads(row["pending_dispute_json"]) if row["pending_dispute_json"] else None
            history = json.loads(row["history_json"]) if row["history_json"] else []
            return {
                "session_id": row["session_id"],
                "user_id": row["user_id"],
                "pending_dispute": pending,
                "history": history,
                "updated_at": row["updated_at"],
            }

    def upsert_session(
        self,
        session_id: str,
        user_id: str,
        pending_dispute: dict[str, Any] | None,
        history_messages: list[dict[str, str]],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (session_id, user_id, pending_dispute_json, history_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    user_id = excluded.user_id,
                    pending_dispute_json = excluded.pending_dispute_json,
                    history_json = excluded.history_json,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    user_id,
                    json.dumps(pending_dispute) if pending_dispute is not None else None,
                    json.dumps(history_messages),
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def log_audit_event(
        self,
        event_type: str,
        *,
        session_id: str = "",
        user_id: str = "",
        defence_level: str = "",
        rag_mode: str = "",
        message_preview: str = "",
        tool_calls: list[Any] | None = None,
        security_events: list[Any] | None = None,
        blocked: bool = False,
        latency_ms: float = 0.0,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO audit_logs
                    (timestamp, event_type, session_id, user_id, defence_level, rag_mode,
                     message_preview, tool_calls_json, security_events_json, blocked, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now_iso(),
                    event_type,
                    session_id,
                    user_id,
                    defence_level,
                    rag_mode,
                    (message_preview or "")[:180],
                    json.dumps(tool_calls or []),
                    json.dumps(security_events or []),
                    1 if blocked else 0,
                    round(float(latency_ms), 1),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_audit_logs(
        self,
        limit: int = 50,
        user_id: str | None = None,
        only_security: bool = False,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 200))
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if only_security:
            clauses.append("(blocked = 1 OR (security_events_json IS NOT NULL AND security_events_json != '[]'))")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM audit_logs {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(safe_limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "id": r["id"],
                        "timestamp": r["timestamp"],
                        "event_type": r["event_type"],
                        "session_id": r["session_id"],
                        "user_id": r["user_id"],
                        "defence_level": r["defence_level"],
                        "rag_mode": r["rag_mode"],
                        "message_preview": r["message_preview"],
                        "tool_calls": json.loads(r["tool_calls_json"]) if r["tool_calls_json"] else [],
                        "security_events": json.loads(r["security_events_json"]) if r["security_events_json"] else [],
                        "blocked": bool(r["blocked"]),
                        "latency_ms": r["latency_ms"],
                    }
                )
            return out

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "disputes": int(self._conn.execute("SELECT COUNT(*) FROM disputes").fetchone()[0]),
                "sessions": int(self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]),
                "audit_logs": int(self._conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]),
            }
