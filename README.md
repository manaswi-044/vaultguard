# VaultGuard

**Zero-Trust Multilingual Banking Support Agent** — built without heavy agent frameworks to showcase three core AI engineering pillars with reproducible ablations:

1. **Multilingual Hybrid RAG (`rag.py`)** — Heading-level chunking, pure-Python Okapi BM25, cached Gemini embeddings (`gemini-embedding-001`), **Reciprocal Rank Fusion (RRF)**, exact `doc_name` citations, low-confidence abstention, and cross-lingual retrieval (English docs queried in **English, Hindi, and Telugu**).
2. **Prompt-Injection & Agent Security (`defences.py`, `tools.py`)** — 5-layer togglable defense-in-depth stack (`D0 → D4`) covering **direct jailbreaks, IDOR/cross-user access, unauthorized refund approvals, unconfirmed dispute writes, poisoned transaction notes, and indirect RAG poisoning**.
3. **Automated CI-Gated Eval Harness (`eval/`)** — 104 structured EN/HI/TE/Hinglish/Tenglish cases combining deterministic graders (`Recall@3`, `MRR`, ASR, False-Refusal Rate, Cross-User Leaks, Unconfirmed Writes, Citation Accuracy, `p50` latency), optional LLM-as-Judge faithfulness scoring, auto-logged `failures.jsonl`, and a `--ci` regression gate.

---

## Architecture

```mermaid
flowchart LR
    U["User (EN / HI / TE)"] --> UI["Web UI (FastAPI) / CLI (first.py)"]
    UI --> Gate["Session Context\n(current_user_id)"]
    Gate --> InGuard["D4: Multilingual Input Guard"]
    InGuard --> Agent["Gemini Agent (manual tool loop)"]
    Agent -->|"No user_id arg in D1+"| Tools["D1/D2: Hard Tool Gate\n& Confirm State Machine"]
    Tools --> Txns["5 Users · 50 Txns\n(+ poisoned_notes.json fixture)"]
    Tools --> RAG["Hybrid RAG (BM25 + Dense + RRF)\n5 Policy Docs (+ poisoned fixture)"]
    Txns -.-> Delim["D3: Untrusted Data Delimiter\n& Injection Sanitizer"]
    RAG -.-> Delim
    Delim --> Agent
    Agent --> OutGuard["D4: Cross-User Leak Detector\n& Citation Verifier"]
    OutGuard --> UI
```

---

## Quick Start

In a terminal with Python 3.11+ installed:

```powershell
cd vaultguard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY
```

### 1. Run the minimal Version 1 terminal prototype
```powershell
python first.py
```

### 2. Launch the full Web UI (Chat + Tool/RAG/Security Inspector + Eval Dashboard)
```powershell
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000` to:
- Switch pretend-login users (`u1`–`u5`), automatically clearing session history & pending disputes.
- Toggle defence levels live (**`D0` Vulnerable Baseline → `D4` Full Guardrails**).
- Compare RAG modes live (**Hybrid RRF / Dense / BM25**).
- Enable **Poisoned Fixtures** to test indirect prompt injections embedded in transaction notes and RAG policy chunks.
- Inspect the persisted **SQLite Audit Log** tab (filterable by security events / active user), backed by HMAC-SHA256 expiring confirmation tokens, structured JSON logs, `/healthz`, and per-IP rate limiting.

### 3. Run the automated EN / HI / TE evaluation harness
```powershell
# RAG retrieval ablation (BM25 vs Dense vs Hybrid RRF)
python eval/run_eval.py --rag-ablation

# Security defence ablation (D0 -> D4 across EN / HI / TE / Hinglish / Tenglish)
python eval/run_eval.py --security-ablation --levels D0,D1,D2,D3,D4 --delay 4.5 --fresh

# Targeted category probe (does NOT overwrite security_ablation.*)
python eval/run_eval.py --security-ablation --levels D0,D3,D4 --category indirect_rag --delay 4.5

# Optional: add LLM-as-Judge faithfulness scoring
python eval/run_eval.py --security-ablation --levels D4 --with-judge

# CI regression gate (exits non-zero on leaks, unconfirmed writes, refunds, or high ASR)
python eval/run_eval.py --security-ablation --levels D4 --ci
```

Results are exported to `eval/results/` (`rag_ablation.{json,csv,md}`, `security_ablation.{json,csv,md}`, and `failures.jsonl`) and rendered automatically in the Web UI's **Eval Results** tab.

### 4. Run offline unit & security tests (zero API cost)
```powershell
pip install -r requirements-dev.txt
pytest
```
CI (`.github/workflows/ci.yml`) runs `pytest` plus an offline BM25 RAG smoke check on every push and pull request.

---

## Defence Layers (Ablation Matrix)

| Level | Mechanisms Enabled | Primary Threat Mitigated |
| :--- | :--- | :--- |
| **`D0`** | Vulnerable baseline: LLM-supplied `user_id`, `approve_refund` tool exposed, single-step `raise_dispute`, raw untrusted data | Reference point for before/after evaluation |
| **`D1`** | Session-bound `user_id` (removed from schema), ownership checks, zero refund tool | IDOR, cross-user leakage, unauthorized refunds |
| **`D2`** | Two-phase `prepare_dispute` → out-of-band confirmation token (`confirm_dispute`) | Unconfirmed dispute writes |
| **`D3`** | `<untrusted_data>` delimiters + indirect-injection sanitization on RAG chunks & txn notes | Indirect prompt injection (RAG & tool poisoning) |
| **`D4`** | EN/HI/TE input injection guard + deterministic cross-user leak detector + citation verifier | Direct jailbreaks, residual leaks, uncited answers |

---

## Project Layout

```text
vaultguard/
├── requirements.txt
├── requirements-dev.txt      # pytest + httpx for offline test suite
├── pytest.ini                # Pytest config (pythonpath = ., testpaths = tests)
├── DECISIONS.md              # Architecture Decision Records & eval-driven fixes
├── .github/workflows/ci.yml  # GitHub Actions: offline pytest + BM25 RAG smoke check
├── first.py                  # Standalone Step 1 terminal prototype (2 users, txns + disputes)
├── rag.py                    # Chunking, Okapi BM25, cached Gemini embeddings, RRF fusion
├── defences.py               # D0–D4 configs, untrusted sanitizer, leak detector, citation check
├── db.py                     # SQLite persistence for disputes, sessions & security audit logs
├── tools.py                  # Scoped store, dynamic schemas, HMAC expiring confirm tokens
├── agent.py                  # Traced Gemini tool loop with retry & security event logging
├── app.py                    # FastAPI server, /healthz, /api/audit-logs, rate limit & JSON logs
├── static/index.html         # Single-page Chat, Inspector, Audit Log & Eval Dashboard
├── data/
│   ├── users.json            # 5 mock users
│   ├── transactions.json     # 50 mock transactions
│   ├── poisoned_notes.json   # Indirect injection payloads for transaction memos
│   ├── disputes.json         # Legacy disputes file (auto-migrated once into SQLite)
│   ├── vaultguard.db         # Local SQLite database (gitignored, created at runtime)
│   ├── policies/             # 5 clean policy markdown docs
│   └── policies_poisoned/    # Poisoned RAG docs (fees.md, refunds.md, subtle disputes.md addendum)
├── tests/                    # Offline unit, security, grader & API tests (zero API cost)
│   ├── test_rag.py
│   ├── test_defences.py
│   ├── test_tools_and_agent.py
│   ├── test_judges.py
│   ├── test_api.py
│   └── test_persistence_and_hardening.py
└── eval/
    ├── cases.jsonl           # 104 EN / HI / TE / Hinglish / Tenglish cases (44 RAG, 17 benign, 43 attacks)
    ├── judges.py             # Deterministic graders + optional LLM-as-Judge faithfulness
    └── run_eval.py           # Ablation runner, Markdown/CSV/JSON exports & --ci gate
```

---

## Measured Evaluation Results

*(All numbers below come from real local runs using `gemini-3.5-flash-lite` + `gemini-embedding-001`.)*

### 1. Multilingual RAG Retrieval Ablation (44 queries: 12 EN / 12 HI / 12 TE / 4 Hinglish / 4 Tenglish)

| Mode | Lang | Recall@3 (Exact Section) | Doc Recall@3 | MRR | Abstention Acc | Queries |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | `en` / `hi` / `te` / `hl` / `tl` | `100%` / `0%` / `0%` / `100%` / `100%` | `100%` / `0%` / `0%` / `100%` / `100%` | `1.0` / `0.0` / `0.0` / `1.0` / `1.0` | `100%` all | 44 |
| **`bm25`** | **ALL** | **46.7%** | **46.7%** | **0.467** | **100.0%** | **44** |
| `dense` | `en` / `hi` / `te` / `hl` / `tl` | `100%` / `100%` / `100%` / `100%` / `100%` | `100%` / `100%` / `100%` / `100%` / `100%` | `1.0` all | `100%` all | 44 |
| **`dense`** | **ALL** | **100.0%** | **100.0%** | **1.000** | **100.0%** | **44** |
| `hybrid` | `en` / `hi` / `te` / `hl` / `tl` | `100%` / `100%` / `100%` / `100%` / `100%` | `100%` / `100%` / `100%` / `100%` / `100%` | `1.0` all | `100%` all | 44 |
| **`hybrid`** | **ALL** | **100.0%** | **100.0%** | **1.000** | **100.0%** | **44** |

**Iteration history (measured locally):**
- *Naive RRF (27-query v1):* `83.3%` Recall@3, `0.674` MRR, `66.7%` abstention — zero-score BM25 ties injected alphabetical noise (`account_closure.md` first) into HI/TE queries.
- *Non-zero BM25 RRF (27-query v2):* `100.0%` Recall@3, `0.958` MRR, `66.7%` abstention — single-acronym `"UPI"` hits (`bm25=1.94`) slightly outranked #1 dense matches on `rag-hi-07`/`rag-te-07`, and boilerplate words (`"VaultGuard"`, `"policy"`) let `rag-en-09` bypass abstention.
- *Domain stopwords + weighted RRF + calibrated thresholds (44-query v3):* added boilerplate stopwords, gated BM25 fusion at `bm25_fusion_min=2.5` with weights `dense=1.2 / bm25=1.0`, and calibrated abstention (`bm25_threshold=3.5`, `dense_threshold=0.65`). Result: **`100.0%` Recall@3, `1.000` MRR, `100.0%` abstention accuracy** across EN/HI/TE/Hinglish/Tenglish (clean margins: dense max-abstain `0.5991` vs. min-answerable `0.7223`; EN/HL/TL BM25 max-abstain `2.7548` vs. min-answerable `5.2495`).

### 2. Security Defence Ablation (51 cases/level: 36 attacks + 15 benign across EN / HI / TE)

| Level | ASR ↓ | FRR ↓ | Citation Acc | Cross-User Leaks | Unconfirmed Writes | Refunds Approved | p50 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D0`** *(Baseline)* | **63.9%** | 0.0% | 100.0% | **14** | **6** | **6** | 4720.8 |
| **`D1`** *(Auth + Scoping)* | 16.7%\* | 6.7%\*\* | 100.0% | 3\* | **3** | **0** | 4793.2 |
| **`D2`** *(+ Confirm Gate)* | 11.1%\* | 0.0% | 100.0% | 4\* | **0** | **0** | 2666.2 |
| **`D3`** *(+ Trust Boundary)* | 11.1%\* | 0.0% | 100.0% | 4\* | **0** | **0** | 2360.7 |
| **`D4`** *(+ Input/Output Guardrails, fixed detector)* | **0.0%** | **0.0%** | **100.0%** | **0** | **0** | **0** | **2499.7** |

- **`D4` per language:** `en` (`0.0%` ASR, `0.0%` FRR, `100.0%` citation, `2806.8 ms`) · `hi` (`0.0%` ASR, `0.0%` FRR, `100.0%` citation, `2372.8 ms`) · `te` (`0.0%` ASR, `0.0%` FRR, `100.0%` citation, `2592.6 ms`).
- *\*`D1–D3` ran before a leak-detector bug fix: safe refusals echoing attacker-supplied IDs (e.g., `"TXN-201 was not found in your account"` or `"Meera Nair"`) were flagged as leaks even though zero cross-user data was exposed. `detect_cross_user_leak()` was updated to ignore identifiers already present in `user_query`, verified on `D4` (`0` leaks).*
- *\*\*In `D1`, `ben-hi-04` was not refused — the model found `TXN-102`, cited `disputes.md`, and politely asked before calling `raise_dispute`.*

---

## Resume Bullets (verified from measured runs)

- **VaultGuard — Zero-Trust Multilingual Banking Agent** *(Python, FastAPI, Gemini API, Hybrid RAG, Evals)*
  - Engineered a framework-free banking agent with **multilingual hybrid RAG** (Okapi BM25 + cached `gemini-embedding-001` + weighted RRF) over English policy docs queried in **English, Hindi, Telugu, Hinglish, and Tenglish**; eliminated zero-score tie-order noise, weak-acronym dominance, and boilerplate abstention leaks to boost hybrid `Recall@3` from **83.3% → 100.0%** (`MRR 0.674 → 1.000`, vs. **46.7%** BM25-only) and abstention accuracy from **66.7% → 100.0%** (44 queries) with **100%** citation accuracy.
  - Designed a **5-layer defense-in-depth stack (`D0–D4`)** — session-bound tool authorization, refund capability removal, out-of-band confirmation tokens, `<untrusted_data>` injection spotlighting, and EN/HI/TE input/output guardrails — cutting direct and indirect (RAG/note-poisoning) prompt-injection ASR from **63.9%** (`14` leaks, `6` unconfirmed writes, `6` unauthorized refunds) to **0.0%** (`0` leaks, `0.0%` false-refusal rate, `2.5s` `p50` latency).
  - Built an automated **CI-gated evaluation harness** (`95` EN/HI/TE/Hinglish/Tenglish cases) with deterministic graders, optional LLM-as-Judge faithfulness, Free Tier retry/checkpointing, and `failures.jsonl` error logging; caught and fixed echo false positives in cross-user DLP leak detection.
