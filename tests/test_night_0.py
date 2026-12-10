"""Replay tests for Night_Watch_Night_0.json including concurrent OOO wave [4, 3]."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.rule_compiler import RuleCompiler
from app.session_manager import SessionManager

NIGHT_0_PATH = Path(__file__).parent / "Night_Watch_Night_0.json"


async def _night0_mock_llm(messages: list[dict[str, str]], _correction: str | None) -> str:
    """Deterministic LLM test double returning exact §1.7 ASTs for Night 0 rules."""
    content = messages[-1]["content"]
    compiled = []
    if "R-ATO-02" in content:
        compiled.append({
            "id": "R-ATO-02",
            "when": {
                "all": [
                    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                    {"fact": "counterparty.is_new", "op": "eq", "value": True},
                    {
                        "any": [
                            {"fact": "event.amount", "op": "gte", "value": 50000},
                            {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                        ]
                    },
                ]
            },
            "then": {
                "decision": "DECLINE",
                "reason": "ACCOUNT_TAKEOVER",
                "freeze": True,
            },
            "stop": True,
        })
    if "R-ATO-03" in content:
        compiled.append({
            "id": "R-ATO-03",
            "when": {
                "all": [
                    {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                ]
            },
            "then": {
                "decision": "HOLD",
                "reason": "ACCOUNT_TAKEOVER",
                "freeze": False,
            },
            "stop": False,
        })
    return json.dumps({"compiled_rules": compiled})


def _assert_delivery_matches(actual_status: int, actual_body: dict, expected: dict) -> None:
    assert actual_status == expected["status"]
    exp_body = expected["body"]
    for key in ("decision", "reason_codes", "matched_rules", "actions"):
        assert actual_body[key] == exp_body[key], f"Mismatch on {key}: {actual_body} vs {exp_body}"

    if "balance_after" in exp_body:
        assert actual_body["balance_after"] == exp_body["balance_after"]
    else:
        assert actual_body.get("balance_after") is None

    if "facts" in exp_body:
        assert actual_body["facts"] == exp_body["facts"]

    if "explanation" in exp_body:
        assert isinstance(actual_body.get("explanation"), str)
        assert len(actual_body["explanation"]) > 0


@pytest.mark.asyncio
async def test_health_and_night_0_ooo_replay() -> None:
    night0 = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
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
    compiler = RuleCompiler(settings=settings, llm_caller=_night0_mock_llm)
    manager = SessionManager(compiler=compiler)
    app = create_app(manager=manager)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        # Ensure docs/openapi routes are disabled
        docs_resp = await client.get("/docs")
        assert docs_resp.status_code == 404

        deliveries = night0["deliveries"]
        by_seq = {d["event"]["seq"]: d for d in deliveries}

        # seq 1: SESSION_START alone
        r1 = await client.post("/decide", json=by_seq[1]["event"])
        _assert_delivery_matches(r1.status_code, r1.json(), by_seq[1])

        # seq 2: LOGIN
        r2 = await client.post("/decide", json=by_seq[2]["event"])
        _assert_delivery_matches(r2.status_code, r2.json(), by_seq[2])

        # OOO wave: send seq 4 BEFORE seq 3 concurrently with 30ms stagger
        async def send_delayed(seq: int, delay_s: float) -> tuple[int, httpx.Response]:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            resp = await client.post("/decide", json=by_seq[seq]["event"])
            return seq, resp

        ooo_results = await asyncio.gather(
            send_delayed(4, 0.0),
            send_delayed(3, 0.03),
        )
        for seq, resp in ooo_results:
            _assert_delivery_matches(resp.status_code, resp.json(), by_seq[seq])

        # seq 5, 6, 7 sequentially
        for seq in (5, 6, 7):
            resp = await client.post("/decide", json=by_seq[seq]["event"])
            _assert_delivery_matches(resp.status_code, resp.json(), by_seq[seq])

    await manager.shutdown()
