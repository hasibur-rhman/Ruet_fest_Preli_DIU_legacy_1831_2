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

## Endpoints

- `GET /health` -> `200 {"status": "ok"}`
- `POST /decide` -> synchronous JSON decision or error response

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill in LLM_PROVIDER, LLM_API_KEY, LLM_MODEL in .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Testing

```bash
pytest -v
```

## AI Coding Assistants Used

- Antigravity (Google Gemini) — used for architecture, implementation, and test development.
