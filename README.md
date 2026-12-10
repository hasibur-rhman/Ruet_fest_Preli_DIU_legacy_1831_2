# Night Watch API — RUET CSE Fest 2K27 (Byte City Mission 01)

Real-time banking fraud rule engine API enforcing the Night Watch Problem Statement and Rule Language specifications.

## Architecture

- **Single-process async actor-per-session model** (`uvicorn app.main:app --workers 1`):
  - Every `session_id` has an isolated `SessionState` protected by an `asyncio.Lock`.
  - Pre-ordering raw JSON + strict type/schema validation runs before touching session ordering or idempotency caches (`400` errors never consume a `seq` slot).
  - Out-of-order buffering with a non-resetting `1500 ms` gap timer, idempotency replay across `RULES_UPDATE` and `422`, and `409 STALE_SEQ` / `409 PAYLOAD_MISMATCH`.
  - 7-step deterministic bank ledger & decision pipeline with Dhaka (`UTC+06:00`) hold capacity buckets, permanent account freezes, and `ANALYST_VERDICT` handling.
  - Declarative registry of all 8 built-in facts and 49 features (`f.*`) plus strict typed AST rule evaluation with Unicode NFC `contains_any`.
  - Async NL-to-AST rule compiler supporting Gemini (`google-genai`) and OpenAI-compatible APIs (`openai`) with a global SHA-256 rule-text cache and fast retry.

## Rule compiler: RAG + Groq

- `app/rag.py` indexes the §2 keyword table (BM25, pure Python, <1 ms). For each ruleset it retrieves
  the relevant event fields and feature *families* (every window / include-current variant), so the
  LLM prompt carries ~45% fewer tokens than the full table. If the model then reads a keyword that
  was not offered (e.g. `unknown.*`), those rules are re-checked once against the full table.
- Groq (OpenAI-compatible): primary `openai/gpt-oss-120b`, fallbacks `openai/gpt-oss-20b`,
  `qwen/qwen3.8-27b`. A slow primary is hedged after `LLM_HEDGE_DELAY_S`; a 429 moves to the next
  model at once; if all are limited it waits for the first to free up within the compile budget.
- Compiled rules are cached by SHA-256 of the text, so repeated texts never call the LLM again.

## Deploy (Render)

`render.yaml` is a Blueprint: Render Dashboard -> New -> Blueprint -> this repo, then paste
`LLM_API_KEY` when prompted (it is never committed). One worker only: state is in memory.

## Endpoints

- `GET /health` -> `200 {"status": "ok"}`
- `POST /decide` -> synchronous JSON decision or error response

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # runtime deps only (what the Docker image installs)
cp .env.example .env
# Fill in LLM_PROVIDER, LLM_API_KEY, LLM_MODEL in .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Testing

```bash
pip install -r requirements-dev.txt  # adds pytest, pytest-asyncio, httpx
pytest -v
```

## AI Coding Assistants Used

- Antigravity (Google Gemini) — used for architecture, implementation, and test development.
