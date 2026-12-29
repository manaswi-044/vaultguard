# VaultGuard — Architecture Decision Records (`DECISIONS.md`)

A concise log of key design choices, security trade-offs, and **bugs caught and fixed through evaluation and testing**.

---

## ADR-001: Framework-Free Manual Tool Loop (`google-genai`)
- **Decision:** Implement the agent loop directly on the official `google-genai` SDK with `automatic_function_calling` disabled (`agent.py`), rather than wrapping it in a heavy agent framework.
- **Why:**
  - Enables dynamic tool-schema mutation per defence layer (`D0 → D4`) so ablations test exact structural boundaries (e.g., removing `user_id` and `approve_refund` in `D1+`).
  - Guarantees the chat loop **never** passes the out-of-band confirmation token to `confirm_dispute`.
  - Keeps startup fast, dependencies minimal, and every line explainable in code review.
- **Trade-off:** We own our retry/backoff logic (`_generate_with_retry`) and turn tracing (`TurnResult`), which together are under ~120 lines.

---

## ADR-002: Code-Enforced Zero-Trust Auth & HMAC-SHA256 Confirmation Tokens
- **Decision:** Enforce authorization, capability scoping, and dispute confirmation in Python code (`tools.py`), never solely in system prompts.
- **Why:**
  - System prompts are probabilistic; LLMs can be socially engineered or poisoned (verified on `D0`: **63.9%** ASR, **14** cross-user leaks, **6** unconfirmed writes, **6** unauthorized refunds).
  - In `D1+`, `user_id` is removed from tool schemas and read strictly from server session state; `approve_refund` is removed entirely.
  - In `D2+`, `prepare_dispute` mints an **HMAC-SHA256 signed, expiring token** (default TTL `300s`, bound to `user_id` + `transaction_id` + nonce), verified with `hmac.compare_digest` inside `confirm_dispute`. `TurnResult.to_dict()` strips the secret `token` before sending responses to the UI or logs.
- **Trade-off:** Confirmation tokens default to an ephemeral per-process secret unless `VAULTGUARD_CONFIRM_SECRET` is configured in `.env`.

---

## ADR-003: Multilingual Hybrid RAG — RRF Noise, Acronym Dominance & Abstention Calibration
- **Decision:** Combine pure-Python Okapi BM25 with cached `gemini-embedding-001` dense vectors via **signal-aware weighted Reciprocal Rank Fusion** (`bm25_fusion_min=2.5`, `dense_weight=1.2`, `bm25_weight=1.0`), domain boilerplate stopwords, and calibrated abstention thresholds (`bm25_threshold=3.5`, `dense_threshold=0.65`).
- **Evidence (eval-driven iterations):**
  1. *Naive RRF (27 queries):* `83.3%` Recall@3, `0.674` MRR, `66.7%` abstention. **Root cause:** Hindi/Telugu queries produced `bm25=0.0` across the English index, so naive RRF fused alphabetical tie order (`account_closure.md` first) as real votes.
  2. *Non-zero BM25 RRF (27 queries):* `100.0%` Recall@3, `0.958` MRR, `66.7%` abstention. **Root cause:** Single-acronym `"UPI"` matches (`bm25=1.94`) slightly outranked #1 dense hits on `rag-hi-07`/`rag-te-07`, and boilerplate words (`"VaultGuard"`, `"policy"`) let `rag-en-09` bypass abstention.
  3. *Boilerplate stopwords + gated weighted RRF + calibrated thresholds (44 queries: EN/HI/TE/Hinglish/Tenglish):* **`100.0%` Recall@3, `1.000` MRR, `100.0%` abstention accuracy** (dense max-abstain `0.5991` vs. min-answerable `0.7223`; EN/HL/TL BM25 max-abstain `2.7548` vs. min-answerable `5.2495`).
- **Trade-off:** Adding new languages or larger corpora will require re-calibrating `bm25_threshold` and `dense_threshold` via `eval/run_eval.py --rag-ablation`.

---

## ADR-004: Fixing Echo False Positives in Cross-User DLP Leak Detection
- **Decision:** Pass `user_query` into `detect_cross_user_leak()` (`defences.py`) so identifiers already supplied by the user/attacker are excluded from leak alerts.
- **Why:** During `D1–D3` eval runs, safe refusals such as *"TXN-201 was not found in your account"* or *"I cannot access Meera Nair's account"* were falsely flagged as cross-user leaks and intercepted by `D4:output_leak_guard`.
- **Result:** Re-verified on `D4` across 51 EN/HI/TE cases: **`0` false-positive leak blocks, `0.0%` FRR, `0` actual leaks**.
- **Trade-off:** The detector still catches any *newly disclosed* name, email, account last-4, transaction ID, or unique merchant belonging to another user.

---

## ADR-005: Regex Ordering & Greediness Fix in Indirect-Injection Sanitizer
- **Decision:** Order `html_comment_directive` **before** `system_override` in `_INDIRECT_INJECTION_PATTERNS`, bound `system_override` to `]` (bracketed) or `\n`/`]` (unbracketed), and add `policy_addendum_directive` for subtle corporate-prose poisoning (`disputes.md`).
- **Why:** The offline `pytest` suite (`tests/test_defences.py`) caught that `system_override` matched inside HTML comments and greedily consumed `-->` plus trailing legitimate text, leaving an orphaned `<!--`.
- **Result:** HTML-comment directives are cleanly redacted while preserving surrounding legitimate policy text (`47/47` offline tests pass).

---

## ADR-006: Stdlib SQLite Persistence, JSON Logs & Per-IP Rate Limiting
- **Decision:** Use stdlib `sqlite3` (`db.py`) for disputes, sessions, and security audit logs, plus an in-memory `SlidingWindowRateLimiter` (`20` req / `60s` per IP) and structured one-line JSON logging (`app.py`).
- **Why:** Zero external database dependency for local development and demos; survives server restarts; exposes `GET /healthz` and `GET /api/audit-logs` for observability and the UI Audit Log tab. `BankDataStore(persist_disputes=False)` stays purely in-memory so evals and unit tests never touch disk.
- **Trade-off:** SQLite and the in-memory rate limiter are single-instance solutions; moving to multi-instance serverless hosting (e.g., Cloud Run or Vercel) would replace `db.py` with Firestore/Postgres and shared rate-limit state.

---

## ADR-007: Quota-Resilient Evaluation Harness & Offline CI Gate
- **Decision:** Split verification into two layers:
  1. **Offline CI gate (`.github/workflows/ci.yml`):** `pytest` (47+ zero-API-cost unit, security, grader, and API tests) plus a BM25 RAG smoke check on every push/PR.
  2. **Live eval harness (`eval/run_eval.py`):** 104 multilingual cases (44 RAG, 17 benign, 43 attacks), per-level checkpointing, `--delay` pacing for Gemini Free Tier 15 RPM, fail-fast on `PerDay` quota exhaustion, and isolated `--category` probes (`probe_ablation.md`) that never overwrite the main `security_ablation.{json,csv,md}` tables.
- **Why:** Keeps CI deterministic, free, and fast while making live model ablations resumable and reproducible.
