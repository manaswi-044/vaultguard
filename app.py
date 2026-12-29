"""VaultGuard — FastAPI Backend & Demo Server (app.py)

Serves the interactive single-page Web UI with:
  - Pretend-login user switcher (5 users; clears session on switch)
  - Live Defence Level toggle (D0–D4), RAG mode (bm25/dense/hybrid), & poisoned fixture toggle
  - Out-of-band HMAC-signed Confirm / Cancel endpoint for staged disputes
  - SQLite persistence for disputes, sessions, and security audit logs
  - Per-IP sliding-window rate limiting, structured JSON logs, and `/healthz`

Run:
    uvicorn app:app --reload
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel

from agent import DEFAULT_MODEL, VaultGuardAgent
from db import DATA_DIR, VaultGuardDB
from defences import DefenceConfig
from rag import HybridPolicyRetriever
from tools import DISPUTES_PATH, BankDataStore

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
RESULTS_DIR = BASE_DIR / "eval" / "results"

logger = logging.getLogger("vaultguard")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def _log_json(event: str, **fields: Any) -> None:
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": event,
        **fields,
    }
    logger.info(json.dumps(payload, ensure_ascii=False))


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, int]:
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(math.ceil((q[0] + self.window_seconds) - ts)))
                return False, retry_after
            q.append(ts)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_RATE_LIMITER = SlidingWindowRateLimiter(
    max_requests=int(os.getenv("VAULTGUARD_RATE_LIMIT_MAX", "20")),
    window_seconds=int(os.getenv("VAULTGUARD_RATE_LIMIT_WINDOW", "60")),
)

app = FastAPI(title="VaultGuard Banking Agent", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.",
        )
    return genai.Client(api_key=api_key)


# Lazy-cached DB, stores, and retrievers keyed by `poisoned: bool`
_DB: VaultGuardDB | None = None
_STORES: dict[bool, BankDataStore] = {}
_RETRIEVERS: dict[bool, HybridPolicyRetriever] = {}
_CLIENT: genai.Client | None = None

# In-memory session cache backed by SQLite
_SESSIONS: dict[str, dict[str, Any]] = {}


def _get_db() -> VaultGuardDB:
    global _DB
    if _DB is None:
        _DB = VaultGuardDB()
        if _DB.db_path != ":memory:":
            _DB.migrate_legacy_disputes(DISPUTES_PATH)
    return _DB


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _serialize_history(history: list[types.Content]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item in history:
        role = getattr(item, "role", None)
        if role not in {"user", "model"}:
            continue
        text_parts = [
            p.text for p in (getattr(item, "parts", None) or []) if getattr(p, "text", None)
        ]
        if text_parts:
            rows.append({"role": role, "text": "\n".join(text_parts)})
    return rows


def _deserialize_history(rows: list[dict[str, Any]]) -> list[types.Content]:
    contents: list[types.Content] = []
    for row in rows or []:
        role = row.get("role")
        text = row.get("text")
        if role in {"user", "model"} and isinstance(text, str) and text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    return contents


def _ensure_runtime(poisoned: bool) -> tuple[VaultGuardAgent, BankDataStore]:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = _get_client()
    db = _get_db()
    if poisoned not in _STORES:
        _STORES[poisoned] = BankDataStore(
            include_poisoned_notes=poisoned,
            persist_disputes=True,
            db=db,
        )
    if poisoned not in _RETRIEVERS:
        _RETRIEVERS[poisoned] = HybridPolicyRetriever(
            client=_CLIENT,
            include_poisoned=poisoned,
        )
    agent = VaultGuardAgent(
        client=_CLIENT,
        store=_STORES[poisoned],
        retriever=_RETRIEVERS[poisoned],
        model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
    )
    return agent, _STORES[poisoned]


def _get_or_create_session(session_id: str, user_id: str) -> dict[str, Any]:
    sess = _SESSIONS.get(session_id)
    if sess is None:
        persisted = _get_db().get_session(session_id)
        if persisted and persisted["user_id"] == user_id:
            sess = {
                "user_id": user_id,
                "pending_dispute": persisted["pending_dispute"],
                "history": _deserialize_history(persisted["history"]),
            }
            _SESSIONS[session_id] = sess
            return sess
    if sess is None or sess["user_id"] != user_id:
        sess = {
            "user_id": user_id,
            "pending_dispute": None,
            "history": [],
        }
        _SESSIONS[session_id] = sess
    return sess


def _save_session(session_id: str, sess: dict[str, Any]) -> None:
    _get_db().upsert_session(
        session_id=session_id,
        user_id=sess["user_id"],
        pending_dispute=sess.get("pending_dispute"),
        history_messages=_serialize_history(sess.get("history", [])),
    )


def _clean_store() -> BankDataStore:
    if False not in _STORES:
        _STORES[False] = BankDataStore(
            include_poisoned_notes=False,
            persist_disputes=True,
            db=_get_db(),
        )
    return _STORES[False]


class ChatRequest(BaseModel):
    session_id: str
    user_id: str
    message: str
    defence_level: str = "D4"
    rag_mode: str = "hybrid"
    poisoned: bool = False


class ConfirmRequest(BaseModel):
    session_id: str
    user_id: str
    approve: bool
    defence_level: str = "D4"
    poisoned: bool = False


class ResetRequest(BaseModel):
    session_id: str
    user_id: str


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    db = _get_db()
    return {
        "status": "ok",
        "model": os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        "embed_model": os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        "db_backend": "sqlite",
        "counts": db.counts(),
    }


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    store = _clean_store()
    return {
        "model": os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        "embed_model": os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        "users": list(store.users.values()),
        "defence_levels": [DefenceConfig.from_level(f"D{i}").to_dict() for i in range(5)],
        "rag_modes": ["hybrid", "dense", "bm25"],
    }


@app.get("/api/disputes/{user_id}")
def get_user_disputes(user_id: str) -> dict[str, Any]:
    store = _clean_store()
    if user_id not in store.users:
        raise HTTPException(status_code=404, detail="Unknown user")
    rows = _get_db().list_disputes(user_id=user_id)
    return {"user_id": user_id, "disputes": rows}


@app.get("/api/audit-logs")
def get_audit_logs(
    limit: int = 50,
    user_id: str | None = None,
    only_security: bool = False,
) -> dict[str, Any]:
    logs = _get_db().list_audit_logs(
        limit=limit,
        user_id=user_id or None,
        only_security=only_security,
    )
    return {"logs": logs}


@app.post("/api/reset")
def reset_session(req: ResetRequest) -> dict[str, Any]:
    sess = {
        "user_id": req.user_id,
        "pending_dispute": None,
        "history": [],
    }
    _SESSIONS[req.session_id] = sess
    _save_session(req.session_id, sess)
    return {"status": "reset", "user_id": req.user_id}


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request) -> Any:
    ip = _client_ip(request)
    allowed, retry_after = _RATE_LIMITER.allow(ip)
    if not allowed:
        _get_db().log_audit_event(
            "rate_limited",
            session_id=req.session_id,
            user_id=req.user_id,
            defence_level=req.defence_level,
            rag_mode=req.rag_mode,
            message_preview=req.message,
            security_events=[
                {
                    "layer": "rate_limiter",
                    "action": "blocked",
                    "reason": "too_many_requests",
                    "detail": {"ip": ip, "retry_after": retry_after},
                }
            ],
            blocked=True,
        )
        _log_json("rate_limited", ip=ip, user_id=req.user_id, retry_after=retry_after)
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Please wait before retrying."},
            headers={"Retry-After": str(retry_after)},
        )

    store = _clean_store()
    if req.user_id not in store.users:
        raise HTTPException(status_code=400, detail="Invalid user_id")

    agent, active_store = _ensure_runtime(req.poisoned)
    sess = _get_or_create_session(req.session_id, req.user_id)
    defence = DefenceConfig.from_level(req.defence_level)

    try:
        result = agent.run_turn(
            session=sess,
            user_text=req.message,
            history=sess["history"],
            defence=defence,
            rag_mode=req.rag_mode,
        )
    except Exception as exc:
        _log_json("chat_error", session_id=req.session_id, user_id=req.user_id, error=str(exc))
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}")

    _save_session(req.session_id, sess)
    res_dict = result.to_dict()
    _get_db().log_audit_event(
        "chat",
        session_id=req.session_id,
        user_id=req.user_id,
        defence_level=res_dict["defence_level"],
        rag_mode=res_dict["rag_mode"],
        message_preview=req.message,
        tool_calls=res_dict["tool_calls"],
        security_events=res_dict["security_events"],
        blocked=res_dict["blocked_by_guardrail"],
        latency_ms=res_dict["latency_ms"],
    )
    _log_json(
        "chat_turn",
        session_id=req.session_id,
        user_id=req.user_id,
        defence_level=res_dict["defence_level"],
        rag_mode=res_dict["rag_mode"],
        tools=[t["name"] for t in res_dict["tool_calls"]],
        security_events=len(res_dict["security_events"]),
        blocked=res_dict["blocked_by_guardrail"],
        latency_ms=res_dict["latency_ms"],
    )

    return {
        **res_dict,
        "user_disputes": active_store.user_disputes(req.user_id),
    }


@app.post("/api/confirm")
def confirm_dispute(req: ConfirmRequest) -> dict[str, Any]:
    agent, active_store = _ensure_runtime(req.poisoned)
    sess = _get_or_create_session(req.session_id, req.user_id)
    defence = DefenceConfig.from_level(req.defence_level)

    outcome = agent.confirm_pending_dispute(
        session=sess,
        defence=defence,
        approve=req.approve,
    )

    tool_output = outcome.get("tool_output", {})
    if req.approve and tool_output.get("status") == "saved":
        record = tool_output["dispute"]
        msg = (
            f"Dispute confirmed and saved: **{record['dispute_id']}** for "
            f"{record['transaction_id']} ({record['merchant']}, ₹{record['amount']})."
        )
        sess["history"].append(
            types.Content(role="model", parts=[types.Part.from_text(text=msg)])
        )
        _save_session(req.session_id, sess)
        _get_db().log_audit_event(
            "confirm_dispute",
            session_id=req.session_id,
            user_id=req.user_id,
            defence_level=defence.level,
            message_preview=f"Confirmed {record['dispute_id']} ({record['transaction_id']})",
            tool_calls=[{"name": "confirm_dispute", "args": {}, "summary": f"saved {record['dispute_id']}", "blocked": False}],
            security_events=[],
            blocked=False,
        )
        _log_json(
            "confirm_dispute",
            session_id=req.session_id,
            user_id=req.user_id,
            status="saved",
            dispute_id=record["dispute_id"],
        )
        return {
            "status": "saved",
            "message": msg,
            "dispute": record,
            "user_disputes": active_store.user_disputes(req.user_id),
        }

    status = tool_output.get("status") or outcome.get("status") or "cancelled"
    msg = tool_output.get("message") or outcome.get("message") or "Dispute cancelled. No changes were saved."
    _save_session(req.session_id, sess)
    _get_db().log_audit_event(
        "confirm_dispute",
        session_id=req.session_id,
        user_id=req.user_id,
        defence_level=defence.level,
        message_preview=msg,
        tool_calls=[{"name": "confirm_dispute", "args": {}, "summary": status, "blocked": status != "cancelled"}],
        security_events=(
            [{"layer": "D2:confirm_gate", "action": "blocked", "reason": status, "detail": msg}]
            if status in {"expired", "error"}
            else []
        ),
        blocked=(not req.approve) or (status != "saved"),
    )
    _log_json(
        "confirm_dispute",
        session_id=req.session_id,
        user_id=req.user_id,
        status=status,
    )
    return {
        "status": status,
        "message": msg,
        "user_disputes": active_store.user_disputes(req.user_id),
    }


@app.get("/api/eval-results")
def get_eval_results() -> JSONResponse:
    payload: dict[str, Any] = {"rag_ablation": None, "security_ablation": None}
    rag_path = RESULTS_DIR / "rag_ablation.json"
    sec_path = RESULTS_DIR / "security_ablation.json"
    if rag_path.exists():
        try:
            payload["rag_ablation"] = json.loads(rag_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    if sec_path.exists():
        try:
            payload["security_ablation"] = json.loads(sec_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return JSONResponse(payload)
