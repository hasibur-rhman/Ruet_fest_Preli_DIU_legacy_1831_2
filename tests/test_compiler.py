"""Tests for NL-to-AST rule compiler, AST validator, cache, retry, and 422 fallback semantics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.config import Settings
from app.facts_features import BUILTIN_FACTS, FEATURE_REGISTRY
from app.main import create_app
from app.rule_compiler import (
    SYSTEM_PROMPT,
    CompilationFailedError,
    RuleCompiler,
    validate_and_normalize_compiled_batch,
    validate_condition_ast,
)
from app.session_manager import SessionManager

NIGHT_0_PATH = Path(__file__).parent / "Night_Watch_Night_0.json"


def test_system_prompt_contains_all_keywords() -> None:
    for fact in BUILTIN_FACTS:
        assert fact in SYSTEM_PROMPT, f"Missing built-in fact in SYSTEM_PROMPT: {fact}"
    for feat in FEATURE_REGISTRY:
        assert feat in SYSTEM_PROMPT, f"Missing feature in SYSTEM_PROMPT: {feat}"


def test_ast_validator_edge_cases() -> None:
    # Valid depth 5 (not=1 -> not=2 -> all=3 -> any=4 -> leaf=5)
    valid_ast = {
        "not": {
            "not": {
                "all": [
                    {
                        "any": [
                            {"fact": "event.amount", "op": "gte", "value": 50000},
                        ]
                    }
                ]
            }
        }
    }
    validate_condition_ast(valid_ast)

    # Depth 6 must fail
    too_deep = {"not": valid_ast}
    with pytest.raises(ValueError, match="depth"):
        validate_condition_ast(too_deep)

    # Strict integer on gt/gte/lt/lte (bool or float rejected)
    with pytest.raises(ValueError, match="integer"):
        validate_condition_ast({"fact": "event.amount", "op": "gt", "value": True})
    with pytest.raises(ValueError, match="integer"):
        validate_condition_ast({"fact": "event.amount", "op": "lte", "value": 10.5})

    # Empty lists & groups are valid
    validate_condition_ast({"all": []})
    validate_condition_ast({"any": []})
    validate_condition_ast({"fact": "event.merchant.country", "op": "not_in", "value": []})

    # freeze=true on non-DECLINE is normalized to False
    raw = json.dumps({
        "compiled_rules": [
            {
                "id": "R-1",
                "when": {"fact": "event.amount", "op": "gte", "value": 100},
                "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                "stop": False,
            }
        ]
    })
    normalized = validate_and_normalize_compiled_batch(raw, [{"id": "R-1"}])
    assert normalized["R-1"]["freeze"] is False


@pytest.mark.asyncio
async def test_compiler_batch_retry_cache_and_disabled_skip() -> None:
    night0 = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    r2_rules = night0["deliveries"][4]["event"]["rules"]

    calls = 0

    async def flaky_then_valid_llm(messages: list[dict[str, str]], _correction: str | None) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Invalid AST on purpose (depth/bad operator) to verify 1 fast retry
            return json.dumps({
                "compiled_rules": [
                    {
                        "id": "R-ATO-02",
                        "when": {"fact": "event.amount", "op": "bad_op", "value": 10},
                        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                        "stop": True,
                    }
                ]
            })
        assert "bad_op" in messages[-1]["content"]
        return json.dumps({
            "compiled_rules": [
                {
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
                    "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                    "stop": True,
                },
                {
                    "id": "R-ATO-03",
                    "when": {
                        "all": [
                            {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                        ]
                    },
                    "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
                    "stop": False,
                },
            ]
        })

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
    compiler = RuleCompiler(settings=settings, llm_caller=flaky_then_valid_llm)

    # Add a disabled rule to verify it is skipped
    ruleset_with_disabled = {
        "version": r2_rules["version"],
        "default": r2_rules["default"],
        "rules": r2_rules["rules"] + [
            {"id": "R-DISABLED", "priority": 99, "enabled": False, "text": "impossible nonsense"}
        ],
    }

    compiled = await compiler.compile_ruleset(ruleset_with_disabled)
    assert calls == 2
    assert len(compiled.rules) == 2

    # Second compilation with same texts (even different IDs/priorities) hits global SHA-256 cache (0 LLM calls)
    retagged = {
        "version": "R-3",
        "default": r2_rules["default"],
        "rules": [
            {"id": "R-NEW-ID", "priority": 5, "enabled": True, "text": r2_rules["rules"][0]["text"]}
        ],
    }
    compiled_cached = await compiler.compile_ruleset(retagged)
    assert calls == 2
    assert compiled_cached.rules[0].id == "R-NEW-ID"
    assert compiled_cached.rules[0].priority == 5


@pytest.mark.asyncio
async def test_422_compilation_failed_session_start_and_rules_update() -> None:
    should_fail = True

    async def toggle_llm(_messages: list[dict[str, str]], _correction: str | None) -> str:
        if should_fail:
            return "not json at all"
        return json.dumps({
            "compiled_rules": [
                {
                    "id": "R-1",
                    "when": {"fact": "event.amount", "op": "gte", "value": 500},
                    "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
                    "stop": True,
                }
            ]
        })

    settings = Settings(
        llm_provider="gemini",
        llm_api_key="test-key",
        llm_model="gemini-2.5-flash",
        llm_base_url=None,
        compiler_total_timeout_s=2.0,
        compiler_call_timeout_s=1.0,
        compiler_max_retries=1,
        log_level="WARNING",
    )
    manager = SessionManager(compiler=RuleCompiler(settings=settings, llm_caller=toggle_llm))
    app = create_app(manager=manager)

    start_ev = {
        "session_id": "S-422",
        "seq": 1,
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "type": "SESSION_START",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": 1500,
            "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [{"id": "R-1", "priority": 10, "enabled": True, "text": "broken"}],
            },
        },
    }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Failed SESSION_START -> 422, consumes seq 1, session stays alive with default ruleset
        r1 = await client.post("/decide", json=start_ev)
        assert r1.status_code == 422
        assert r1.json() == {"error": "COMPILATION_FAILED"}

        # Duplicate of failed SESSION_START -> cached 422
        r1_dup = await client.post("/decide", json=start_ev)
        assert r1_dup.status_code == 422
        assert r1_dup.json() == {"error": "COMPILATION_FAILED"}

        # seq 2 money event runs against empty rules -> gets ruleset.default (APPROVE)
        bill_ev = {
            "session_id": "S-422",
            "seq": 2,
            "ts": "2026-12-10T22:01:00+06:00",
            "received_at": "2026-12-10T22:01:00+06:00",
            "type": "BILL_PAY",
            "customer": {
                "id": "C-1",
                "segment": "GENERAL",
                "age_band": "26-35",
                "account_age_days": 10,
                "last_active_days": 0,
                "avg_monthly_out": 1000,
                "home_geo": "Dhaka",
            },
            "account_id": "A-1",
            "amount": 1000,
            "biller_category": "GAS",
        }
        r2 = await client.post("/decide", json=bill_ev)
        assert r2.status_code == 200
        assert r2.json()["decision"] == "APPROVE"

        # seq 3: valid RULES_UPDATE installs R-1 (HOLD >= 500)
        should_fail = False
        ru_ok = {
            "session_id": "S-422",
            "seq": 3,
            "ts": "2026-12-10T22:02:00+06:00",
            "received_at": "2026-12-10T22:02:00+06:00",
            "type": "RULES_UPDATE",
            "rules": {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [{"id": "R-1", "priority": 10, "enabled": True, "text": "hold >= 500"}],
            },
        }
        assert (await client.post("/decide", json=ru_ok)).status_code == 200

        # seq 4: failing RULES_UPDATE -> 422, previous R-2 ruleset stays in force!
        should_fail = True
        ru_fail = {
            "session_id": "S-422",
            "seq": 4,
            "ts": "2026-12-10T22:03:00+06:00",
            "received_at": "2026-12-10T22:03:00+06:00",
            "type": "RULES_UPDATE",
            "rules": {
                "version": "R-3",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [{"id": "R-2", "priority": 10, "enabled": True, "text": "broken 2"}],
            },
        }
        r4 = await client.post("/decide", json=ru_fail)
        assert r4.status_code == 422

        # seq 5: bill pay still evaluated against R-2 (HOLD)!
        bill_ev5 = dict(bill_ev)
        bill_ev5["seq"] = 5
        bill_ev5["ts"] = "2026-12-10T22:04:00+06:00"
        bill_ev5["received_at"] = "2026-12-10T22:04:00+06:00"
        r5 = await client.post("/decide", json=bill_ev5)
        assert r5.status_code == 200
        assert r5.json()["decision"] == "HOLD"
        assert r5.json()["matched_rules"] == ["R-1"]

    await manager.shutdown()
