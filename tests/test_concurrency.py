"""Concurrency and multi-session isolation tests (30 simultaneous rush-hour withdrawals)."""

from __future__ import annotations

import asyncio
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


def _session_start(session_id: str, balance: int) -> dict[str, Any]:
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
            "accounts": [{"account_id": "A-100", "customer_id": "C-100", "balance": balance}],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def _bill_pay(session_id: str, seq: int, amount: int) -> dict[str, Any]:
    sec = seq % 60
    minute = (seq // 60) % 60
    return {
        "session_id": session_id,
        "seq": seq,
        "ts": f"2026-12-10T22:{minute:02d}:{sec:02d}+06:00",
        "received_at": f"2026-12-10T22:{minute:02d}:{sec:02d}+06:00",
        "type": "BILL_PAY",
        "customer": {
            "id": "C-100",
            "segment": "SALARIED",
            "age_band": "26-35",
            "account_age_days": 500,
            "last_active_days": 1,
            "avg_monthly_out": 20000,
            "home_geo": "Dhaka",
        },
        "account_id": "A-100",
        "amount": amount,
        "biller_category": "UTILITY",
    }


@pytest.mark.asyncio
async def test_30_concurrent_rush_hour_withdrawals_no_overdraft() -> None:
    app, manager = _make_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Opening balance 10,000; 30 concurrent 1,000 Taka withdrawals (seq 2..31) sent reversed/concurrently
        assert (await client.post("/decide", json=_session_start("S-RUSH", balance=10000))).status_code == 200

        seqs = list(range(2, 32))
        # Reverse order to also stress concurrent OOO draining under burst load
        coros = [client.post("/decide", json=_bill_pay("S-RUSH", seq=s, amount=1000)) for s in reversed(seqs)]
        responses = await asyncio.gather(*coros)
        by_seq = {s: r.json() for s, r in zip(reversed(seqs), responses)}

        for s in seqs:
            body = by_seq[s]
            if s <= 11:
                assert body["decision"] == "APPROVE"
                assert body["balance_after"] == 10000 - (s - 1) * 1000
            else:
                assert body["decision"] == "DECLINE"
                assert body["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert body["balance_after"] == 0

    await manager.shutdown()


@pytest.mark.asyncio
async def test_multi_session_isolation_identical_account_and_customer_ids() -> None:
    app, manager = _make_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Both sessions use identical account_id="A-100" and customer.id="C-100"
        await asyncio.gather(
            client.post("/decide", json=_session_start("S-ISO-1", balance=5000)),
            client.post("/decide", json=_session_start("S-ISO-2", balance=50000)),
        )

        # Spend 4000 in S-ISO-1 and 20000 in S-ISO-2 concurrently
        r1, r2 = await asyncio.gather(
            client.post("/decide", json=_bill_pay("S-ISO-1", seq=2, amount=4000)),
            client.post("/decide", json=_bill_pay("S-ISO-2", seq=2, amount=20000)),
        )
        assert r1.json()["balance_after"] == 1000
        assert r2.json()["balance_after"] == 30000

        # Trying 2000 in S-ISO-1 must fail INSUFFICIENT_FUNDS, while S-ISO-2 still has 30000
        r1_b, r2_b = await asyncio.gather(
            client.post("/decide", json=_bill_pay("S-ISO-1", seq=3, amount=2000)),
            client.post("/decide", json=_bill_pay("S-ISO-2", seq=3, amount=10000)),
        )
        assert r1_b.json()["decision"] == "DECLINE"
        assert r1_b.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert r1_b.json()["balance_after"] == 1000
        assert r2_b.json()["decision"] == "APPROVE"
        assert r2_b.json()["balance_after"] == 20000

    await manager.shutdown()
