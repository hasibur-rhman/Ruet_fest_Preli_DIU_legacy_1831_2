"""Tests for OOO waves, 1500ms gap timeout, 409 STALE_SEQ, idempotency, and PAYLOAD_MISMATCH."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.rule_compiler import RuleCompiler
from app.session_manager import SessionManager


async def _compiler_llm(messages: list[dict[str, str]], _correction: str | None) -> str:
    content = messages[-1]["content"]
    compiled = []
    if "R-DECLINE-BIG" in content:
        compiled.append({
            "id": "R-DECLINE-BIG",
            "when": {"fact": "event.amount", "op": "gte", "value": 5000},
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": True,
        })
    return json.dumps({"compiled_rules": compiled})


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
    manager = SessionManager(compiler=RuleCompiler(settings=settings, llm_caller=_compiler_llm))
    return create_app(manager=manager), manager


def _start_event(session_id: str, gap_timeout_ms: int = 1500) -> dict[str, Any]:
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
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def _bill_pay(session_id: str, seq: int, amount: int = 6000) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "ts": f"2026-12-10T22:{seq:02d}:00+06:00",
        "received_at": f"2026-12-10T22:{seq:02d}:01+06:00",
        "type": "BILL_PAY",
        "customer": {
            "id": "C-1",
            "segment": "GENERAL",
            "age_band": "26-35",
            "account_age_days": 100,
            "last_active_days": 1,
            "avg_monthly_out": 10000,
            "home_geo": "Dhaka",
        },
        "account_id": "A-1",
        "amount": amount,
        "biller_category": "ELECTRICITY",
    }


def _login(session_id: str, seq: int, success: Any = True) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "ts": f"2026-12-10T22:{seq:02d}:00+06:00",
        "received_at": f"2026-12-10T22:{seq:02d}:01+06:00",
        "type": "LOGIN",
        "customer": {
            "id": "C-1",
            "segment": "GENERAL",
            "age_band": "26-35",
            "account_age_days": 100,
            "last_active_days": 1,
            "avg_monthly_out": 10000,
            "home_geo": "Dhaka",
        },
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": success,
    }


@pytest.mark.asyncio
async def test_gap_timeout_1500ms_not_reset_and_stale_after_session_end() -> None:
    app, manager = _make_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        assert (await client.post("/decide", json=_start_event("S-GAP", gap_timeout_ms=1500))).status_code == 200

        # seq 2 is dropped! Send seq 3 at t=0, and seq 4 at t=0.6s.
        # Gap timer MUST NOT reset when seq 4 arrives, so both resolve ~1.5s from seq 3!
        t0 = time.monotonic()
        task3 = asyncio.create_task(client.post("/decide", json=_bill_pay("S-GAP", seq=3, amount=1000)))
        await asyncio.sleep(0.6)
        task4 = asyncio.create_task(client.post("/decide", json=_bill_pay("S-GAP", seq=4, amount=2000)))

        r3, r4 = await asyncio.gather(task3, task4)
        elapsed = time.monotonic() - t0

        assert r3.status_code == 200 and r3.json()["balance_after"] == 49000
        assert r4.status_code == 200 and r4.json()["balance_after"] == 47000
        assert 1.4 <= elapsed < 2.0, f"Gap timer appears to have reset or misfired: {elapsed:.3f}s"

        # Send SESSION_END (seq 5)
        end_ev = {
            "session_id": "S-GAP",
            "seq": 5,
            "ts": "2026-12-10T22:05:00+06:00",
            "received_at": "2026-12-10T22:05:00+06:00",
            "type": "SESSION_END",
        }
        r5 = await client.post("/decide", json=end_ev)
        assert r5.status_code == 200

        # Late dropped seq 2 arrives AFTER SESSION_END -> 409 STALE_SEQ (session must not be deleted!)
        r_late = await client.post("/decide", json=_bill_pay("S-GAP", seq=2, amount=500))
        assert r_late.status_code == 409
        assert r_late.json() == {"error": "STALE_SEQ"}

        # Duplicate SESSION_END -> still returns cached 200 ACK
        r5_dup = await client.post("/decide", json=end_ev)
        assert r5_dup.status_code == 200
        assert r5_dup.json() == {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}

    await manager.shutdown()


@pytest.mark.asyncio
async def test_idempotency_across_rules_update_pending_dup_and_payload_mismatch() -> None:
    app, manager = _make_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        assert (await client.post("/decide", json=_start_event("S-IDEM", gap_timeout_ms=1500))).status_code == 200

        # seq 2 approved under R-1 (no rules)
        ev2 = _bill_pay("S-IDEM", seq=2, amount=6000)
        r2 = await client.post("/decide", json=ev2)
        assert r2.status_code == 200
        orig_r2 = r2.json()
        assert orig_r2["decision"] == "APPROVE"
        assert orig_r2["balance_after"] == 44000

        # seq 3: RULES_UPDATE adding R-DECLINE-BIG (amount >= 5000 -> DECLINE)
        ru = {
            "session_id": "S-IDEM",
            "seq": 3,
            "ts": "2026-12-10T22:03:00+06:00",
            "received_at": "2026-12-10T22:03:00+06:00",
            "type": "RULES_UPDATE",
            "rules": {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-DECLINE-BIG",
                        "priority": 10,
                        "enabled": True,
                        "text": "If the amount is 5000 Taka or more, decline it as an account takeover, and don't check any further rules.",
                    }
                ],
            },
        }
        assert (await client.post("/decide", json=ru)).status_code == 200

        # Duplicate seq 2 arrives AFTER RULES_UPDATE -> MUST return exact original APPROVE response!
        # Also reorder keys in JSON to verify canonical key-order independence.
        reordered_ev2 = {k: ev2[k] for k in reversed(list(ev2.keys()))}
        r2_dup = await client.post("/decide", json=reordered_ev2)
        assert r2_dup.status_code == 200
        assert r2_dup.json() == orig_r2

        # Different payload for seq 2 -> 409 PAYLOAD_MISMATCH
        r2_diff = await client.post("/decide", json=_bill_pay("S-IDEM", seq=2, amount=7000))
        assert r2_diff.status_code == 409
        assert r2_diff.json() == {"error": "PAYLOAD_MISMATCH"}

        # Duplicate & mismatch while seq 5 is buffered in pending (seq 4 held back)
        ev5 = _bill_pay("S-IDEM", seq=5, amount=1000)
        t5_a = asyncio.create_task(client.post("/decide", json=ev5))
        await asyncio.sleep(0.05)
        t5_dup = asyncio.create_task(client.post("/decide", json=ev5))
        await asyncio.sleep(0.02)
        r5_mismatch = await client.post("/decide", json=_bill_pay("S-IDEM", seq=5, amount=2000))
        assert r5_mismatch.status_code == 409
        assert r5_mismatch.json() == {"error": "PAYLOAD_MISMATCH"}

        # Send seq 4 so seq 4 & 5 drain
        r4 = await client.post("/decide", json=_login("S-IDEM", seq=4, success=True))
        assert r4.status_code == 200

        r5_a, r5_b = await asyncio.gather(t5_a, t5_dup)
        assert r5_a.status_code == 200 and r5_b.status_code == 200
        assert r5_a.json() == r5_b.json()

        # Verify canonical equality distinguishes 1 vs True (note: LOGIN.success=1 is 400 INVALID_FIELD,
        # so test canonical_serialize directly on strict JSON types)
        from app.session_manager import canonical_serialize

        assert canonical_serialize({"a": 1, "b": 0}) != canonical_serialize({"a": True, "b": False})

    await manager.shutdown()
