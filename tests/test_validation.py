"""Strict pre-ordering validation tests for all 400 error codes and seq non-consumption."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.rule_compiler import RuleCompiler
from app.session_manager import SessionManager


async def _noop_llm(_messages: list[dict[str, str]], _correction: str | None) -> str:
    return json.dumps({"compiled_rules": []})


def _make_app():
    settings = Settings(
        llm_provider="gemini",
        llm_api_key="test-key",
        llm_model="gemini-2.5-flash",
        llm_base_url=None,
        compiler_total_timeout_s=5.5,
        compiler_call_timeout_s=3.5,
        compiler_max_retries=1,
        log_level="WARNING",
    )
    manager = SessionManager(compiler=RuleCompiler(settings=settings, llm_caller=_noop_llm))
    return create_app(manager=manager), manager


def _session_start(session_id: str = "S-VAL") -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": 1,
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "type": "SESSION_START",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": 1500,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def _customer(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 365,
        "last_active_days": 0,
        "avg_monthly_out": 20000,
        "home_geo": "Dhaka",
    }


def _transfer(seq: int, session_id: str = "S-VAL", **overrides: Any) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "ts": f"2026-12-10T22:{seq:02d}:00+06:00",
        "received_at": f"2026-12-10T22:{seq:02d}:01+06:00",
        "type": "TRANSFER",
        "customer": _customer(),
        "account_id": "A-1",
        "amount": 1000,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": "X-999",
            "bank": "City Bank",
            "name": "Test Payee",
            "first_seen": None,
        },
    }
    ev.update(overrides)
    return ev


@pytest.mark.asyncio
async def test_all_400_error_codes_and_seq_preservation() -> None:
    app, manager = _make_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. MALFORMED_JSON
        for bad_raw in (b"{bad json", b"[1, 2, 3]", b'"string"', b'{"a": NaN}', b"\xff\xfe"):
            r = await client.post("/decide", content=bad_raw, headers={"content-type": "application/json"})
            assert r.status_code == 400
            assert r.json() == {"error": "MALFORMED_JSON"}

        # 2. UNKNOWN_SESSION (before SESSION_START)
        r = await client.post("/decide", json=_transfer(seq=2, session_id="S-MISSING"))
        assert r.status_code == 400
        assert r.json() == {"error": "UNKNOWN_SESSION"}

        # Start session S-VAL
        r = await client.post("/decide", json=_session_start("S-VAL"))
        assert r.status_code == 200

        # 3. UNKNOWN_TYPE
        bad_type = _transfer(seq=2)
        bad_type["type"] = "WIRE_TRANSFER"
        r = await client.post("/decide", json=bad_type)
        assert r.status_code == 400
        assert r.json() == {"error": "UNKNOWN_TYPE"}

        # 4. MISSING_FIELD (absent, null, or missing counterparty.first_seen key)
        missing_seq = _transfer(seq=2)
        del missing_seq["seq"]
        r = await client.post("/decide", json=missing_seq)
        assert r.status_code == 400
        assert r.json() == {"error": "MISSING_FIELD"}

        null_rail = _transfer(seq=2, rail=None)
        r = await client.post("/decide", json=null_rail)
        assert r.status_code == 400
        assert r.json() == {"error": "MISSING_FIELD"}

        missing_first_seen = _transfer(seq=2)
        del missing_first_seen["counterparty"]["first_seen"]
        r = await client.post("/decide", json=missing_first_seen)
        assert r.status_code == 400
        assert r.json() == {"error": "MISSING_FIELD"}

        # 5. INVALID_FIELD (strict int/bool, bounds, enums, timestamps, dates, memo)
        invalid_cases = [
            _transfer(seq=2, amount=0),
            _transfer(seq=2, amount=-100),
            _transfer(seq=2, amount=True),
            _transfer(seq=2, amount=10.5),
            _transfer(seq=2, rail="SWIFT"),
            _transfer(seq=2, ts="2026-12-10T22:02:00Z"),
            _transfer(seq=2, ts="2026-02-29T22:02:00+06:00"),
            _transfer(seq=2, memo=12345),
            _transfer(
                seq=2,
                counterparty={
                    "account_id": "X-1",
                    "bank": "B",
                    "name": "N",
                    "first_seen": "2026-02-29",
                },
            ),
            {
                "session_id": "S-VAL",
                "seq": True,
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "type": "SESSION_END",
            },
            {
                "session_id": "S-VAL",
                "seq": 2,
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "type": "LOGIN",
                "customer": _customer(),
                "device_id": "D-1",
                "geo": "Dhaka",
                "success": 1,
            },
            {
                "session_id": "S-VAL",
                "seq": 2,
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "type": "ANALYST_VERDICT",
                "ref_seq": 0,
                "verdict": "FRAUD",
            },
        ]
        for case in invalid_cases:
            r = await client.post("/decide", json=case)
            assert r.status_code == 400, f"Expected 400 for {case}"
            assert r.json() == {"error": "INVALID_FIELD"}

        # 6. UNKNOWN_ACCOUNT (sender unknown, and INTERNAL receiver unknown)
        r = await client.post("/decide", json=_transfer(seq=2, account_id="A-NOPE"))
        assert r.status_code == 400
        assert r.json() == {"error": "UNKNOWN_ACCOUNT"}

        internal_bad_cp = _transfer(
            seq=2,
            rail="INTERNAL",
            counterparty={
                "account_id": "X-999",
                "bank": "Byte City Bank",
                "name": "External",
                "first_seen": None,
            },
        )
        r = await client.post("/decide", json=internal_bad_cp)
        assert r.status_code == 400
        assert r.json() == {"error": "UNKNOWN_ACCOUNT"}

        # CRITICAL: All those invalid seq=2 requests MUST NOT have consumed seq=2!
        # Now send a valid seq=2 with extra unlisted fields & null memo -> must succeed!
        valid_seq2 = _transfer(seq=2, memo=None, unlisted_extra_field="ignored")
        valid_seq2["customer"]["unlisted_nested"] = 42
        r = await client.post("/decide", json=valid_seq2)
        assert r.status_code == 200
        assert r.json()["decision"] == "APPROVE"
        assert r.json()["balance_after"] == 49000

    await manager.shutdown()
