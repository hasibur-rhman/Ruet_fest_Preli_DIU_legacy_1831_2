"""Bank ledger and exact 7-step decision pipeline for a Night Watch session."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from app.facts_features import History, HistoryEntry
from app.rule_engine import CompiledRuleset, evaluate_ruleset
from app.validation import MONEY_IN_TYPES, MONEY_OUT_TYPES, timestamp_to_epoch_seconds


@dataclass(frozen=True)
class OpenHold:
    """An unresolved HOLD reservation awaiting an ANALYST_VERDICT."""

    seq: int
    account_id: str
    amount: int
    is_internal: bool
    receiver_account_id: str | None


def _format_fact_value(val: Any) -> str:
    if val is None:
        return "null"
    if type(val) is bool:
        return "true" if val else "false"
    if type(val) is str:
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def _build_explanation(
    decision: str,
    reason_codes: list[str],
    matched_rules: list[str],
    facts: dict[str, Any],
) -> str:
    source = ", ".join(matched_rules) if matched_rules else "DEFAULT"
    reasons = ", ".join(reason_codes)
    if facts:
        fact_parts = ", ".join(f"{k}={_format_fact_value(v)}" for k, v in facts.items())
        return f"{decision} by {source} ({reasons}); facts: {fact_parts}."
    return f"{decision} by {source} ({reasons})."


@dataclass
class BankLedger:
    """Isolated per-session ledger, holds, freezes, confirmed fraud payees, and history."""

    accounts: dict[str, int]
    hold_capacity_per_hour: int
    ruleset: CompiledRuleset
    frozen_accounts: set[str] = field(default_factory=set)
    holds_used: dict[str, int] = field(default_factory=dict)
    open_holds: dict[int, OpenHold] = field(default_factory=dict)
    transfer_payees_by_seq: dict[int, str] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    history: History = field(default_factory=History)

    def apply_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Process a validated, ordered event through the 7-step pipeline."""
        seq = event["seq"]
        etype = event["type"]
        curr_ts_epoch = timestamp_to_epoch_seconds(event["ts"])

        # Non-money events
        if etype not in MONEY_IN_TYPES and etype not in MONEY_OUT_TYPES:
            if etype == "ANALYST_VERDICT":
                self._handle_analyst_verdict(event)
            self.history.append(HistoryEntry(seq=seq, ts_epoch=curr_ts_epoch, event=event))
            return {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        account_id = event["account_id"]
        amount = event["amount"]

        # Step 1: Money coming in (always credited, even into a frozen account)
        if etype in MONEY_IN_TYPES:
            self.accounts[account_id] += amount
            balance_after = self.accounts[account_id]
            self.history.append(HistoryEntry(seq=seq, ts_epoch=curr_ts_epoch, event=event))
            return {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": balance_after,
                "explanation": f"APPROVE {etype} of {amount} credited to {account_id}; balance_after={balance_after}.",
            }

        # Money-out event: track TRANSFER payee for potential future ANALYST_VERDICT
        if etype == "TRANSFER":
            self.transfer_payees_by_seq[seq] = event["counterparty"]["account_id"]

        # Step 2: Frozen account
        if account_id in self.frozen_accounts:
            balance_after = self.accounts[account_id]
            self.history.append(HistoryEntry(seq=seq, ts_epoch=curr_ts_epoch, event=event))
            return {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": balance_after,
                "explanation": f"DECLINE {etype} on {account_id}: ACCOUNT_FROZEN; balance_after={balance_after}.",
            }

        # Step 3: Insufficient funds
        if self.accounts[account_id] < amount:
            balance_after = self.accounts[account_id]
            self.history.append(HistoryEntry(seq=seq, ts_epoch=curr_ts_epoch, event=event))
            return {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": balance_after,
                "explanation": (
                    f"DECLINE {etype} on {account_id}: INSUFFICIENT_FUNDS "
                    f"(available={balance_after}, amount={amount})."
                ),
            }

        # Step 4: Rule engine (computed against history BEFORE appending current event)
        eval_res = evaluate_ruleset(
            ruleset=self.ruleset,
            event=event,
            curr_ts_epoch=curr_ts_epoch,
            account_balance=self.accounts[account_id],
            confirmed_fraud_payees=self.confirmed_fraud_payees,
            history=self.history,
        )

        decision = eval_res.decision
        reason_codes = list(eval_res.reason_codes)
        matched_rules = list(eval_res.matched_rules)
        facts = eval_res.facts

        # Step 5: Hold capacity (Dhaka clock hour bucket YYYY-MM-DDTHH)
        hour_bucket = event["ts"][:13]
        if decision == "HOLD" and self.holds_used.get(hour_bucket, 0) >= self.hold_capacity_per_hour:
            decision = "APPROVE"
            reason_codes = ["HOLD_CAPACITY_EXCEEDED"]

        # Step 6: Freeze
        if decision == "DECLINE" and eval_res.should_freeze:
            actions: list[dict[str, str]] = [{"type": "FREEZE", "account_id": account_id}]
            self.frozen_accounts.add(account_id)
        else:
            actions = []

        # Step 7: Apply money effect and store history
        if decision == "APPROVE":
            self.accounts[account_id] -= amount
            if etype == "TRANSFER" and event["rail"] == "INTERNAL":
                self.accounts[event["counterparty"]["account_id"]] += amount
        elif decision == "HOLD":
            self.accounts[account_id] -= amount
            self.holds_used[hour_bucket] = self.holds_used.get(hour_bucket, 0) + 1
            is_internal = etype == "TRANSFER" and event["rail"] == "INTERNAL"
            receiver_id = event["counterparty"]["account_id"] if is_internal else None
            self.open_holds[seq] = OpenHold(
                seq=seq,
                account_id=account_id,
                amount=amount,
                is_internal=is_internal,
                receiver_account_id=receiver_id,
            )

        balance_after = self.accounts[account_id]
        explanation = _build_explanation(decision, reason_codes, matched_rules, facts)
        self.history.append(HistoryEntry(seq=seq, ts_epoch=curr_ts_epoch, event=event))

        return {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": balance_after,
            "facts": facts,
            "explanation": explanation,
        }

    def _handle_analyst_verdict(self, event: dict[str, Any]) -> None:
        ref_seq = event["ref_seq"]
        verdict = event["verdict"]

        hold = self.open_holds.pop(ref_seq, None)
        if hold is not None:
            if verdict == "FRAUD":
                self.accounts[hold.account_id] += hold.amount
            elif verdict == "LEGIT":
                if hold.is_internal and hold.receiver_account_id is not None:
                    self.accounts[hold.receiver_account_id] += hold.amount

        if verdict == "FRAUD" and ref_seq in self.transfer_payees_by_seq:
            self.confirmed_fraud_payees.add(self.transfer_payees_by_seq[ref_seq])
