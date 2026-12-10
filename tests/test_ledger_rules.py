"""Comprehensive tests for bank ledger mechanics, strict AST semantics, NFC Bangla, and all features."""

from __future__ import annotations

import json
import unicodedata
from typing import Any

import pytest

from app.facts_features import FEATURE_REGISTRY, KNOWN_EVENT_FIELDS, BUILTIN_FACTS
from app.ledger import BankLedger
from app.rule_engine import CompiledRule, CompiledRuleset


def _cust(cid: str = "C-1", avg: int = 10000, home_geo: str = "Dhaka") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 2,
        "avg_monthly_out": avg,
        "home_geo": home_geo,
    }


def _transfer(
    seq: int,
    ts: str,
    account_id: str = "A-1",
    amount: int = 1000,
    rail: str = "NPSB",
    cp_acc: str = "X-1",
    first_seen: str | None = None,
    memo: str | None = "test",
    include_memo: bool = True,
    cid: str = "C-1",
    geo: str = "Dhaka",
    device_id: str = "D-1",
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": "S-LEDGER",
        "seq": seq,
        "ts": ts,
        "received_at": ts,
        "type": "TRANSFER",
        "customer": _cust(cid=cid),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_acc,
            "bank": "Test Bank",
            "name": "Payee",
            "first_seen": first_seen,
        },
    }
    if include_memo:
        ev["memo"] = memo
    return ev


def test_keyword_table_counts() -> None:
    assert len(BUILTIN_FACTS) == 8
    assert len(FEATURE_REGISTRY) == 49
    assert len(KNOWN_EVENT_FIELDS) == 36


def test_hold_capacity_freeze_money_in_internal_and_analyst_verdicts() -> None:
    hold_rule = CompiledRule(
        id="R-HOLD-ALL",
        priority=10,
        enabled=True,
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
        freeze=False,
        stop=False,
    )
    freeze_rule = CompiledRule(
        id="R-FREEZE-BIG",
        priority=5,
        enabled=True,
        when={"fact": "event.amount", "op": "gte", "value": 50000},
        decision="DECLINE",
        reason="ACCOUNT_TAKEOVER",
        freeze=True,
        stop=True,
    )
    ruleset = CompiledRuleset.from_rules(
        version="R-1",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=[hold_rule, freeze_rule],
    )
    ledger = BankLedger(
        accounts={"A-1": 100000, "A-2": 5000},
        hold_capacity_per_hour=2,
        ruleset=ruleset,
    )

    # seq 1: INTERNAL transfer HOLD -> reserves 2000 from A-1, A-2 still 5000 (holds_used=1)
    res1 = ledger.apply_event(
        _transfer(1, "2026-12-10T23:10:00+06:00", account_id="A-1", amount=2000, rail="INTERNAL", cp_acc="A-2")
    )
    assert res1["decision"] == "HOLD"
    assert res1["balance_after"] == 98000
    assert ledger.accounts["A-2"] == 5000

    # seq 2: INTERNAL transfer HOLD -> reserves 3000 from A-1 (holds_used=2)
    res2 = ledger.apply_event(
        _transfer(2, "2026-12-10T23:15:00+06:00", account_id="A-1", amount=3000, rail="INTERNAL", cp_acc="A-2")
    )
    assert res2["decision"] == "HOLD"
    assert res2["balance_after"] == 95000

    # seq 3: Analyst says LEGIT on seq 1 -> A-2 gets +2000 (7000); A-1 stays 95000; capacity NOT refunded!
    v1 = ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 3,
        "ts": "2026-12-10T23:16:00+06:00",
        "received_at": "2026-12-10T23:16:00+06:00",
        "type": "ANALYST_VERDICT",
        "ref_seq": 1,
        "verdict": "LEGIT",
    })
    assert v1["decision"] == "ACK"
    assert ledger.accounts["A-1"] == 95000
    assert ledger.accounts["A-2"] == 7000

    # seq 4: 3rd HOLD in 23:xx hour -> HOLD_CAPACITY_EXCEEDED, becomes APPROVE, matched_rules preserved!
    res4 = ledger.apply_event(
        _transfer(4, "2026-12-10T23:20:00+06:00", account_id="A-1", amount=1000, rail="NPSB", cp_acc="X-77")
    )
    assert res4["decision"] == "APPROVE"
    assert res4["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert res4["matched_rules"] == ["R-HOLD-ALL"]
    assert res4["balance_after"] == 94000

    # seq 5: Analyst says FRAUD on seq 2 (open INTERNAL hold) -> refunds A-1 (+3000 -> 97000), A-2 unchanged
    # AND seq 6: Analyst says FRAUD on seq 4 (APPROVE'd TRANSFER to X-77) -> zero money effect, sets confirmed_fraud!
    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 5,
        "ts": "2026-12-10T23:21:00+06:00",
        "received_at": "2026-12-10T23:21:00+06:00",
        "type": "ANALYST_VERDICT",
        "ref_seq": 2,
        "verdict": "FRAUD",
    })
    assert ledger.accounts["A-1"] == 97000
    assert ledger.accounts["A-2"] == 7000

    # Repeated verdict on seq 2 has zero effect
    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 6,
        "ts": "2026-12-10T23:22:00+06:00",
        "received_at": "2026-12-10T23:22:00+06:00",
        "type": "ANALYST_VERDICT",
        "ref_seq": 2,
        "verdict": "FRAUD",
    })
    assert ledger.accounts["A-1"] == 97000

    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 7,
        "ts": "2026-12-10T23:23:00+06:00",
        "received_at": "2026-12-10T23:23:00+06:00",
        "type": "ANALYST_VERDICT",
        "ref_seq": 4,
        "verdict": "FRAUD",
    })
    assert ledger.accounts["A-1"] == 97000
    assert "X-77" in ledger.confirmed_fraud_payees
    assert "A-2" in ledger.confirmed_fraud_payees

    # seq 8: Next hour 2026-12-11T00 has fresh hold capacity!
    res8 = ledger.apply_event(
        _transfer(8, "2026-12-11T00:05:00+06:00", account_id="A-1", amount=1000, rail="NPSB", cp_acc="X-77")
    )
    assert res8["decision"] == "HOLD"
    assert res8["balance_after"] == 96000

    # seq 9: Freeze rule triggers on amount >= 50000
    res9 = ledger.apply_event(
        _transfer(9, "2026-12-11T00:10:00+06:00", account_id="A-1", amount=50000, rail="NPSB", cp_acc="X-88")
    )
    assert res9["decision"] == "DECLINE"
    assert res9["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
    assert res9["balance_after"] == 96000

    # seq 10: Money-out on frozen account declined at step 2 with ACCOUNT_FROZEN (facts omitted)
    res10 = ledger.apply_event(
        _transfer(10, "2026-12-11T00:12:00+06:00", account_id="A-1", amount=100, rail="NPSB", cp_acc="X-88")
    )
    assert res10["decision"] == "DECLINE"
    assert res10["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert res10["matched_rules"] == []
    assert "facts" not in res10

    # seq 11: Money-in (SALARY_CREDIT) still credits frozen account!
    res11 = ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 11,
        "ts": "2026-12-11T00:15:00+06:00",
        "received_at": "2026-12-11T00:15:00+06:00",
        "type": "SALARY_CREDIT",
        "customer": _cust(),
        "account_id": "A-1",
        "amount": 25000,
        "source": "ACME Corp",
    })
    assert res11["decision"] == "APPROVE"
    assert res11["balance_after"] == 121000


def test_strict_types_missing_facts_bangla_nfc_and_facts_filtering() -> None:
    # Build rules covering:
    # 1. Strict type mismatch: counterparty.is_new eq 1 -> False; neq 1 -> False; not(eq 1) -> True
    # 2. Unknown keyword: unknown.risk_score -> missing (null), omitted from facts
    # 3. Bangla NFC contains_any (NFD input vs NFC rule value)
    # 4. Disabled rule fact (f.bills_20m) MUST NOT appear in facts
    # 5. event.* fields MUST NOT appear in facts
    # 6. >32-bit integer arithmetic
    bangla_nfc = unicodedata.normalize("NFC", "বিনিয়োগ")
    bangla_nfd = unicodedata.normalize("NFD", "বিনিয়োগ লাভ")

    rules = [
        CompiledRule(
            id="R-TYPE-EQ",
            priority=1,
            enabled=True,
            when={"fact": "counterparty.is_new", "op": "eq", "value": 1},
            decision="DECLINE",
            reason="ACCOUNT_TAKEOVER",
            freeze=False,
            stop=False,
        ),
        CompiledRule(
            id="R-TYPE-NEQ",
            priority=2,
            enabled=True,
            when={"fact": "counterparty.is_new", "op": "neq", "value": 1},
            decision="DECLINE",
            reason="ACCOUNT_TAKEOVER",
            freeze=False,
            stop=False,
        ),
        CompiledRule(
            id="R-UNKNOWN-NEQ",
            priority=3,
            enabled=True,
            when={"fact": "unknown.risk_score", "op": "neq", "value": 50},
            decision="DECLINE",
            reason="MULE_ACTIVITY",
            freeze=False,
            stop=False,
        ),
        CompiledRule(
            id="R-UNKNOWN-NOT-IN",
            priority=4,
            enabled=True,
            when={"fact": "unknown.risk_score", "op": "not_in", "value": [10, 20]},
            decision="DECLINE",
            reason="MULE_ACTIVITY",
            freeze=False,
            stop=False,
        ),
        CompiledRule(
            id="R-NOT-EQ-1",
            priority=5,
            enabled=True,
            when={"not": {"fact": "counterparty.is_new", "op": "eq", "value": 1}},
            decision="HOLD",
            reason="SOCIAL_ENGINEERING_SCAM",
            freeze=False,
            stop=False,
        ),
        CompiledRule(
            id="R-BANGLA-NFC",
            priority=6,
            enabled=True,
            when={"fact": "event.memo", "op": "contains_any", "value": [bangla_nfc]},
            decision="DECLINE",
            reason="SOCIAL_ENGINEERING_SCAM",
            freeze=False,
            stop=False,
        ),
        CompiledRule(
            id="R-BIG-INT",
            priority=7,
            enabled=True,
            when={"fact": "account.balance", "op": "gte", "value": 5_000_000_000},
            decision="APPROVE",
            reason="NONE",
            freeze=False,
            stop=False,
        ),
        CompiledRule(
            id="R-DISABLED",
            priority=8,
            enabled=False,
            when={"fact": "f.bills_20m", "op": "gte", "value": 0},
            decision="DECLINE",
            reason="CARD_TESTING",
            freeze=False,
            stop=False,
        ),
    ]
    ruleset = CompiledRuleset.from_rules("R-STRICT", "APPROVE", "NONE", rules)
    ledger = BankLedger(
        accounts={"A-1": 10_000_000_000},
        hold_capacity_per_hour=5,
        ruleset=ruleset,
    )

    res = ledger.apply_event(
        _transfer(
            1,
            "2026-12-10T22:10:00+06:00",
            amount=5_000_000_001,
            first_seen=None,
            memo=bangla_nfd,
        )
    )
    # Matched: R-NOT-EQ-1 (HOLD, SOCIAL_ENGINEERING_SCAM), R-BANGLA-NFC (DECLINE, SOCIAL_ENGINEERING_SCAM), R-BIG-INT (APPROVE, NONE)
    # Highest severity = DECLINE; reason deduplicated = ["SOCIAL_ENGINEERING_SCAM"]
    assert res["decision"] == "DECLINE"
    assert res["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]
    assert res["matched_rules"] == ["R-NOT-EQ-1", "R-BANGLA-NFC", "R-BIG-INT"]
    # facts must ONLY contain counterparty.is_new and account.balance (NOT event.memo, NOT unknown.risk_score, NOT disabled f.bills_20m)
    assert res["facts"] == {
        "account.balance": 10_000_000_000,
        "counterparty.is_new": True,
    }


def test_latest_event_null_memo_and_all_6_include_current_features() -> None:
    # Rule reads: f.last_memo, f.agents_90m, f.card_max_120m, f.card_max_30m,
    # f.cp_senders_30m, f.out_sum_30m_inc, f.out_sum_30m, f.senders_15m,
    # f.senders_to_cp_60m, f.payers_60m
    watched_features = [
        "f.last_memo",
        "f.agents_90m",
        "f.card_max_120m",
        "f.card_max_30m",
        "f.cp_senders_30m",
        "f.out_sum_30m_inc",
        "f.out_sum_30m",
        "f.senders_15m",
        "f.senders_to_cp_60m",
        "f.payers_60m",
    ]
    rule = CompiledRule(
        id="R-OBS",
        priority=10,
        enabled=True,
        when={"all": [{"fact": f, "op": "is_missing"} for f in watched_features]},
        decision="APPROVE",
        reason="NONE",
        freeze=False,
        stop=False,
    )
    ruleset = CompiledRuleset.from_rules("R-FEAT", "APPROVE", "NONE", [rule])
    ledger = BankLedger(
        accounts={"A-1": 100000, "A-2": 100000},
        hold_capacity_per_hour=5,
        ruleset=ruleset,
    )

    # 1. A-1 transfer to X-CP1 with memo "first"
    ledger.apply_event(
        _transfer(1, "2026-12-10T22:00:00+06:00", account_id="A-1", amount=1000, cp_acc="X-CP1", memo="first")
    )
    # 2. A-1 transfer to X-CP2 with NO memo (absent) -> latest transfer has no memo!
    ledger.apply_event(
        _transfer(2, "2026-12-10T22:05:00+06:00", account_id="A-1", amount=2000, cp_acc="X-CP2", include_memo=False)
    )
    # 3. A-2 transfer to X-CP1 at 22:10 -> checks f.last_memo (for A-2: None), f.cp_senders_30m (includes A-2 + A-1 = 2),
    # f.senders_15m (A-2 + A-1 = 2), f.senders_to_cp_60m (A-2 + A-1 = 2), f.payers_60m (excludes A-2 -> 1),
    # f.out_sum_30m_inc (A-2's 3000), f.out_sum_30m (0 for A-2)
    res3 = ledger.apply_event(
        _transfer(3, "2026-12-10T22:10:00+06:00", account_id="A-2", amount=3000, cp_acc="X-CP1", cid="C-2")
    )
    assert res3["facts"]["f.cp_senders_30m"] == 2
    assert res3["facts"]["f.senders_15m"] == 2
    assert res3["facts"]["f.senders_to_cp_60m"] == 2
    assert res3["facts"]["f.payers_60m"] == 1
    assert res3["facts"]["f.out_sum_30m_inc"] == 3000
    assert res3["facts"]["f.out_sum_30m"] == 0

    # 4. A-1 transfer at 22:12 -> f.last_memo MUST be None (latest earlier A-1 transfer at seq 2 lacked memo!),
    # f.out_sum_30m = 1000 + 2000 = 3000, f.out_sum_30m_inc = 3000 + 500 = 3500
    res4 = ledger.apply_event(
        _transfer(4, "2026-12-10T22:12:00+06:00", account_id="A-1", amount=500, cp_acc="X-CP3")
    )
    assert res4["facts"]["f.last_memo"] is None
    assert res4["facts"]["f.out_sum_30m"] == 3000
    assert res4["facts"]["f.out_sum_30m_inc"] == 3500

    # 5. A-1 MFS_CASHOUT -> f.agents_90m includes current agent ("AG-1" -> 1), card_max_120m is None (not CARD_TXN),
    # f.cp_senders_30m is None (missing key counterparty.account_id!)
    res5 = ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 5,
        "ts": "2026-12-10T22:15:00+06:00",
        "received_at": "2026-12-10T22:15:00+06:00",
        "type": "MFS_CASHOUT",
        "customer": _cust(),
        "account_id": "A-1",
        "amount": 400,
        "agent_id": "AG-1",
        "geo": "Dhaka",
    })
    assert res5["facts"]["f.agents_90m"] == 1
    assert res5["facts"]["f.card_max_120m"] is None
    assert res5["facts"]["f.cp_senders_30m"] is None

    # 6. A-1 CARD_TXN -> f.card_max_120m includes current (800), f.card_max_30m excludes current (None)
    res6 = ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 6,
        "ts": "2026-12-10T22:20:00+06:00",
        "received_at": "2026-12-10T22:20:00+06:00",
        "type": "CARD_TXN",
        "customer": _cust(),
        "account_id": "A-1",
        "amount": 800,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "POS",
    })
    assert res6["facts"]["f.card_max_120m"] == 800
    assert res6["facts"]["f.card_max_30m"] is None


def test_builtin_facts_and_priority_tie_break() -> None:
    rules = [
        CompiledRule(
            id="R-B",
            priority=10,
            enabled=True,
            when={"fact": "txn.geo_is_home", "op": "eq", "value": False},
            decision="HOLD",
            reason="ACCOUNT_TAKEOVER",
            freeze=False,
            stop=False,
        ),
        CompiledRule(
            id="R-A",
            priority=10,
            enabled=True,
            when={"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 10},
            decision="HOLD",
            reason="SOCIAL_ENGINEERING_SCAM",
            freeze=False,
            stop=False,
        ),
    ]
    ruleset = CompiledRuleset.from_rules("R-PRIO", "APPROVE", "NONE", rules)
    ledger = BankLedger(
        accounts={"A-1": 50000},
        hold_capacity_per_hour=5,
        ruleset=ruleset,
    )

    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 1,
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "type": "BENEFICIARY_ADD",
        "customer": _cust(),
        "beneficiary": {"account_id": "X-NEW", "bank": "EBL", "name": "New Ben"},
    })

    # Also read remaining built-in facts via a rule or inspect directly
    rules2 = list(ruleset.rules) + [
        CompiledRule(
            id="R-C",
            priority=20,
            enabled=True,
            when={
                "all": [
                    {"fact": "txn.hour", "op": "eq", "value": 22},
                    {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 50},
                    {"fact": "counterparty.first_seen_days", "op": "eq", "value": 5},
                    {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": False},
                ]
            },
            decision="APPROVE",
            reason="NONE",
            freeze=False,
            stop=False,
        )
    ]
    ledger.ruleset = CompiledRuleset.from_rules("R-PRIO", "APPROVE", "NONE", rules2)

    res = ledger.apply_event(
        _transfer(
            2,
            "2026-12-10T22:05:30+06:00",
            account_id="A-1",
            amount=5000,
            cp_acc="X-NEW",
            first_seen="2026-12-05",
            geo="Chattogram",
        )
    )
    # R-A evaluates before R-B because same priority 10, "R-A" < "R-B"
    assert res["matched_rules"] == ["R-A", "R-B", "R-C"]
    assert res["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM", "ACCOUNT_TAKEOVER"]
    assert res["facts"]["txn.hour"] == 22
    assert res["facts"]["txn.geo_is_home"] is False
    assert res["facts"]["txn.amount_pct_of_monthly_avg"] == 50
    assert res["facts"]["counterparty.first_seen_days"] == 5
    assert res["facts"]["counterparty.confirmed_fraud"] is False
    assert res["facts"]["counterparty.mins_since_beneficiary_add"] == 5


def test_remaining_feature_kinds_and_filters() -> None:
    watched = [
        "f.cust_amt_60m",
        "f.dev_big_60m",
        "f.dev_fail_30m",
        "f.dev_people_60m",
        "f.devices_60m",
        "f.out_new_sum_90m",
        "f.small_card_10m",
        "f.last_out_memo",
        "f.last_reset_method",
        "f.new_device",
        "f.mins_since_device_change",
        "f.mins_since_fail",
        "f.mins_since_login",
        "f.mins_since_out",
        "f.mins_since_reset",
        "f.tr_max_60m",
        "f.cash_max_45m",
    ]
    rule = CompiledRule(
        id="R-ALL",
        priority=1,
        enabled=True,
        when={"all": [{"fact": f, "op": "is_missing"} for f in watched]},
        decision="APPROVE",
        reason="NONE",
        freeze=False,
        stop=False,
    )
    ledger = BankLedger(
        accounts={"A-1": 200000, "A-2": 200000},
        hold_capacity_per_hour=5,
        ruleset=CompiledRuleset.from_rules("R-FEAT2", "APPROVE", "NONE", [rule]),
    )

    # seq 1: failed login by C-1 on D-1
    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 1,
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "type": "LOGIN",
        "customer": _cust("C-1"),
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": False,
    })
    # seq 2: success login by C-2 on D-1 (tests f.dev_people_60m = 2)
    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 2,
        "ts": "2026-12-10T22:02:00+06:00",
        "received_at": "2026-12-10T22:02:00+06:00",
        "type": "LOGIN",
        "customer": _cust("C-2"),
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": True,
    })
    # seq 3: success login by C-1 on D-2 (tests f.devices_60m = 2)
    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 3,
        "ts": "2026-12-10T22:03:00+06:00",
        "received_at": "2026-12-10T22:03:00+06:00",
        "type": "LOGIN",
        "customer": _cust("C-1"),
        "device_id": "D-2",
        "geo": "Dhaka",
        "success": True,
    })
    # seq 4: PASSWORD_RESET by C-1
    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 4,
        "ts": "2026-12-10T22:04:00+06:00",
        "received_at": "2026-12-10T22:04:00+06:00",
        "type": "PASSWORD_RESET",
        "customer": _cust("C-1"),
        "device_id": "D-1",
        "method": "CALL_CENTER",
    })
    # seq 5: DEVICE_CHANGE by C-1
    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 5,
        "ts": "2026-12-10T22:05:00+06:00",
        "received_at": "2026-12-10T22:05:00+06:00",
        "type": "DEVICE_CHANGE",
        "customer": _cust("C-1"),
        "old_device_id": "D-1",
        "new_device_id": "D-NEW",
    })
    # seq 6: TRANSFER 12000 from A-1 (new cp) on D-1
    ledger.apply_event(
        _transfer(6, "2026-12-10T22:06:00+06:00", account_id="A-1", amount=12000, first_seen=None, memo="tr-memo", device_id="D-1")
    )
    # seq 7: MFS_CASHOUT 15000 from A-1 on D-1 without memo (latest out memo -> None!)
    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 7,
        "ts": "2026-12-10T22:07:00+06:00",
        "received_at": "2026-12-10T22:07:00+06:00",
        "type": "MFS_CASHOUT",
        "customer": _cust("C-1"),
        "account_id": "A-1",
        "amount": 15000,
        "agent_id": "AG-1",
        "geo": "Dhaka",
    })
    # seq 8: small CARD_TXN (amount=100) on CARD-1
    ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 8,
        "ts": "2026-12-10T22:08:00+06:00",
        "received_at": "2026-12-10T22:08:00+06:00",
        "type": "CARD_TXN",
        "customer": _cust("C-1"),
        "account_id": "A-1",
        "amount": 100,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "POS",
    })

    # seq 9: TRANSFER by C-1 on D-1 at 22:10 -> verify all features!
    res = ledger.apply_event(
        _transfer(9, "2026-12-10T22:10:00+06:00", account_id="A-1", amount=5000, first_seen="2026-12-01", device_id="D-1")
    )
    facts = res["facts"]
    assert facts["f.cust_amt_60m"] == 12000
    assert facts["f.dev_big_60m"] == 1  # seq 6 (12000 on D-1); seq 7 has no device_id!
    assert facts["f.dev_fail_30m"] == 1
    assert facts["f.dev_people_60m"] == 2
    assert facts["f.devices_60m"] == 2
    assert facts["f.out_new_sum_90m"] == 12000
    assert facts["f.small_card_10m"] is None  # TRANSFER has no card_id!
    assert facts["f.last_out_memo"] is None  # seq 7 MFS_CASHOUT had no memo!
    assert facts["f.last_reset_method"] == "CALL_CENTER"
    assert facts["f.new_device"] == "D-NEW"
    assert facts["f.mins_since_device_change"] == 5
    assert facts["f.mins_since_fail"] == 10
    assert facts["f.mins_since_login"] == 7
    assert facts["f.mins_since_out"] == 2
    assert facts["f.mins_since_reset"] == 6
    assert facts["f.tr_max_60m"] == 12000
    assert facts["f.cash_max_45m"] == 15000

    # seq 10: CARD_TXN on CARD-1 at 22:11 -> verify f.small_card_10m == 1
    res_card = ledger.apply_event({
        "session_id": "S-LEDGER",
        "seq": 10,
        "ts": "2026-12-10T22:11:00+06:00",
        "received_at": "2026-12-10T22:11:00+06:00",
        "type": "CARD_TXN",
        "customer": _cust("C-1"),
        "account_id": "A-1",
        "amount": 500,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "ONLINE",
    })
    assert res_card["facts"]["f.small_card_10m"] == 1

