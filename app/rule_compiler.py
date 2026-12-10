"""Async NL-to-AST rule compiler with global SHA-256 cache, structured JSON output, and retry."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from typing import Any, Awaitable, Callable

from app.config import Settings, get_settings
from app.rag import KeywordRetriever, _split_rows
from app.rule_engine import (
    VALID_DECISIONS,
    VALID_OPERATORS,
    VALID_REASONS,
    CompiledRule,
    CompiledRuleset,
)
from app.validation import is_strict_bool, is_strict_int

logger = logging.getLogger(__name__)


class CompilationFailedError(Exception):
    """Raised when a ruleset cannot be compiled within budget/retries."""


SYSTEM_PROMPT = """You are a deterministic compiler that translates Night Watch banking fraud rules from natural English into an exact JSON AST.

Output ONLY a single JSON object with this exact shape:
{
  "compiled_rules": [
    {
      "id": "<exact rule id>",
      "when": <condition AST>,
      "then": {
        "decision": "APPROVE" | "HOLD" | "DECLINE",
        "reason": "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE",
        "freeze": true | false
      },
      "stop": true | false
    }
  ]
}

=== AST GRAMMAR ===
A condition node is EXACTLY ONE of:
1. {"all": [<condition>, ...]}   (empty list [] means always true)
2. {"any": [<condition>, ...]}   (empty list [] means always false)
3. {"not": <condition>}
4. {"fact": "<keyword>", "op": "<operator>", "value": <value>}

Allowed operators:
- "eq", "neq": exact JSON type equality / inequality (strings case-sensitive, no trimming; booleans != integers).
- "gt", "gte", "lt", "lte": integer comparison (value MUST be a JSON integer).
- "in", "not_in": value MUST be a JSON array (even for 1 element, or [] for empty list).
- "contains_any": value MUST be a JSON array of strings (case-insensitive NFC substring match).
- "is_missing": true iff fact is missing or null (set "value": null).

=== CONVENTIONS (§1.7) ===
- Boundaries:
  - "X or more", "at least X" -> "gte" with integer X
  - "X or less", "no more than X" -> "lte" with integer X
  - "more than X" -> "gt" with integer X
  - "less than X" -> "lt" with integer X
- Negation & inequality:
  - "is not equal to", "is something other than" -> "neq"
  - "is one of" -> "in"
  - "is none of" -> "not_in" (even for a single element like 'is none of these: "BD"' -> not_in ["BD"])
  - "contains any of these, ignoring case" -> "contains_any"
  - "is missing or null" -> "is_missing" with "value": null
  - "it is not the case that ..." -> {"not": <whole covered group>}
- Empty lists / groups:
  - "one of an empty list of values..." -> {"fact": ..., "op": "in", "value": []}
  - "none of an empty list of values..." -> {"fact": ..., "op": "not_in", "value": []}
  - "all of an empty list of conditions..." -> {"all": []}
  - "any of an empty list of conditions..." -> {"any": []}
- Grouping:
  - "both ... and ...", "all of these: ...", "N things come together: ..." -> {"all": [...]}
  - "either ... or ...", "any one of these: ..." -> {"any": [...]}
- Types:
  - Booleans are JSON true / false; null is JSON null.
  - If the text explicitly specifies a mismatched type, preserve it literally: "the number 1" -> JSON int 1 (even on boolean facts); "the string \"7000\"" -> JSON string "7000".
- Enum mappings:
  - event.type: "login" -> "LOGIN", "device change" -> "DEVICE_CHANGE", "SIM swap" -> "SIM_SWAP", "password reset" -> "PASSWORD_RESET", "beneficiary add" -> "BENEFICIARY_ADD", "transfer" -> "TRANSFER", "MFS cash-out" -> "MFS_CASHOUT", "card payment" -> "CARD_TXN", "bill payment" -> "BILL_PAY", "salary credit" -> "SALARY_CREDIT", "incoming remittance" -> "REMITTANCE_IN", "analyst verdict" -> "ANALYST_VERDICT"
  - event.rail: "NPSB", "BEFTN", "RTGS", "INTERNAL" (e.g. "sent by RTGS" -> "RTGS", "internal transfer" -> "INTERNAL")
  - event.entry_mode: "ONLINE", "POS"
  - event.verdict: "FRAUD", "LEGIT"
  - event.customer.segment: "STUDENT", "SALARIED", "BUSINESS", "ELDERLY" ("elderly customers"), "EXPAT_FAMILY", "GENERAL"
  - event.customer.age_band: "18-25", "26-35", "36-45", "46-59", "60+" ("aged 60 or more")
- Unknown Fact Directive:
  - If a rule mentions ANY metric, risk score, or window NOT explicitly defined in the Keyword Table below, NEVER map it to a "closest" feature — emit "unknown.<snake_case_slug>" so the engine evaluates it as missing.
- Outcomes:
  - decision: "approve" -> "APPROVE", "hold" -> "HOLD", "decline" -> "DECLINE"
  - reason: "account takeover" -> "ACCOUNT_TAKEOVER", "mule activity" -> "MULE_ACTIVITY", "social engineering scam" -> "SOCIAL_ENGINEERING_SCAM", "card testing" -> "CARD_TESTING", "dormant reactivation" -> "DORMANT_REACTIVATION", "no fraud reason" -> "NONE"
  - freeze: true ONLY if "freeze the account" appears AND decision is "DECLINE"; otherwise false.
  - stop: "don't check any further rules" -> true; "keep checking the rest" -> false.

=== COMPLETE KEYWORD TABLE (§2) ===
Event fields (read from current event):
- event.type: event type
- event.amount: amount in whole Taka (money events)
- event.account_id: customer's account at Byte City Bank (money events)
- event.customer.id: customer id
- event.customer.segment: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL
- event.customer.age_band: 18-25, 26-35, 36-45, 46-59, 60+
- event.customer.account_age_days: days since account opened
- event.customer.last_active_days: days since last activity before tonight
- event.customer.avg_monthly_out: average monthly outgoing amount in Taka
- event.customer.home_geo: usual city or district
- event.geo: city/district where event was made (TRANSFER, MFS_CASHOUT, LOGIN)
- event.device_id: device used (TRANSFER, LOGIN, PASSWORD_RESET)
- event.rail: NPSB, BEFTN, RTGS, INTERNAL (TRANSFER)
- event.memo: free text written on TRANSFER or MFS_CASHOUT
- event.counterparty.account_id: payee account (TRANSFER)
- event.counterparty.bank: payee bank (TRANSFER)
- event.counterparty.name: payee name (TRANSFER)
- event.counterparty.first_seen: date customer first paid payee or null (TRANSFER)
- event.agent_id: MFS agent who paid cash out (MFS_CASHOUT)
- event.card_id: card used (CARD_TXN)
- event.merchant.id: merchant id (CARD_TXN)
- event.merchant.category: merchant category e.g. GROCERY (CARD_TXN)
- event.merchant.country: merchant country e.g. BD (CARD_TXN)
- event.entry_mode: ONLINE or POS (CARD_TXN)
- event.biller_category: bill type e.g. ELECTRICITY (BILL_PAY)
- event.source: salary payer (SALARY_CREDIT)
- event.source_country: remittance origin country (REMITTANCE_IN)
- event.success: whether login succeeded, boolean (LOGIN)
- event.old_device_id: device before change (DEVICE_CHANGE)
- event.new_device_id: device after change (DEVICE_CHANGE)
- event.method: password reset method e.g. SMS_OTP, CALL_CENTER (PASSWORD_RESET)
- event.beneficiary.account_id: saved payee account (BENEFICIARY_ADD)
- event.beneficiary.bank: saved payee bank (BENEFICIARY_ADD)
- event.beneficiary.name: saved payee name (BENEFICIARY_ADD)
- event.ref_seq: seq of earlier event for verdict (ANALYST_VERDICT)
- event.verdict: FRAUD or LEGIT (ANALYST_VERDICT)

Built-in facts:
- account.balance: available balance of account_id just before this event (money-out only)
- txn.hour: Dhaka clock hour 0-23 (money-out only)
- txn.geo_is_home: whether geo == customer.home_geo (money-out with geo only)
- txn.amount_pct_of_monthly_avg: floor(amount * 100 / max(1, avg_monthly_out)) (money-out only)
- counterparty.is_new: first_seen is null, boolean (TRANSFER only)
- counterparty.first_seen_days: days on Dhaka calendar since first_seen, int (TRANSFER only)
- counterparty.confirmed_fraud: analyst confirmed payee as fraudster, boolean (TRANSFER only)
- counterparty.mins_since_beneficiary_add: full minutes since customer last added this payee as beneficiary (TRANSFER only)

Features (ONLY these exact 49 keywords exist; pay close attention to window, key, filter, and include-current vs exclude-current):
- f.agents_90m: distinct event.agent_id among MFS_CASHOUT of same account_id in 90m; INCLUDES current event; 0 if none.
- f.bills_20m: count of BILL_PAY of same account_id in 20m; excludes current; 0 if none.
- f.card_30m: count of CARD_TXN of same card_id in 30m; excludes current; 0 if none.
- f.card_cnt_5m: count of CARD_TXN of same card_id in 5m; excludes current; 0 if none.
- f.card_count_10m: count of CARD_TXN of same card_id in 10m; excludes current; 0 if none.
- f.card_max_120m: max event.amount of CARD_TXN of same card_id in 120m; INCLUDES current event; missing if none.
- f.card_max_30m: max event.amount of CARD_TXN of same card_id in 30m; excludes current; missing if none.
- f.card_txn_15m: count of CARD_TXN of same card_id in 15m; excludes current; 0 if none.
- f.cash_count_60m: count of MFS_CASHOUT of same customer.id in 60m; excludes current; 0 if none.
- f.cash_max_45m: max event.amount of MFS_CASHOUT of same account_id in 45m; excludes current; missing if none.
- f.cashouts_10m: count of MFS_CASHOUT of same account_id in 10m; excludes current; 0 if none.
- f.cp_senders_30m: distinct event.account_id among TRANSFER of same counterparty.account_id in 30m; INCLUDES current event; 0 if none.
- f.cust_amt_60m: sum of event.amount over TRANSFER or LOGIN of same customer.id in 60m (skips events without amount); excludes current; 0 if none.
- f.dev_big_60m: count of TRANSFER or MFS_CASHOUT of same device_id with amount >= 10000 in 60m; excludes current; 0 if none.
- f.dev_fail_30m: count of LOGIN of same device_id with success == false in 30m; excludes current; 0 if none.
- f.dev_people_60m: distinct customer.id among LOGIN or TRANSFER of same device_id in 60m; excludes current; 0 if none.
- f.devices_60m: distinct device_id among LOGIN of same customer.id in 60m; excludes current; 0 if none.
- f.failed_25m: count of LOGIN of same customer.id with success == false in 25m; excludes current; 0 if none.
- f.failed_logins_20m: count of LOGIN of same customer.id with success == false in 20m; excludes current; 0 if none.
- f.failed_logins_30m: count of LOGIN of same customer.id with success == false in 30m; excludes current; 0 if none.
- f.failed_logins_45m: count of LOGIN of same customer.id with success == false in 45m; excludes current; 0 if none.
- f.failed_logins_60m: count of LOGIN of same customer.id with success == false in 60m; excludes current; 0 if none.
- f.last_memo: event.memo of latest earlier TRANSFER of same account_id; missing if none or no memo.
- f.last_out_memo: event.memo of latest earlier TRANSFER or MFS_CASHOUT of same account_id; missing if none or no memo.
- f.last_reset_method: event.method of latest earlier PASSWORD_RESET of same customer.id; missing if none or no method.
- f.mins_since_device_change: full minutes since latest earlier DEVICE_CHANGE of same customer.id; missing if none.
- f.mins_since_fail: full minutes since latest earlier LOGIN with success == false of same customer.id; missing if none.
- f.mins_since_login: full minutes since latest earlier LOGIN with success == true of same customer.id; missing if none.
- f.mins_since_out: full minutes since latest earlier outgoing payment (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id; missing if none.
- f.mins_since_reset: full minutes since latest earlier PASSWORD_RESET of same customer.id; missing if none.
- f.mins_since_sim_swap: full minutes since latest earlier SIM_SWAP of same customer.id; missing if none.
- f.new_device: event.new_device_id of latest earlier DEVICE_CHANGE of same customer.id; missing if none or no new_device_id.
- f.out_cnt_60m: count of outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 60m; excludes current; 0 if none.
- f.out_count_10m: count of outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 10m; excludes current; 0 if none.
- f.out_count_15m: count of outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 15m; excludes current; 0 if none.
- f.out_count_20m: count of outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 20m; excludes current; 0 if none.
- f.out_count_25m: count of outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 25m; excludes current; 0 if none.
- f.out_count_30m: count of outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 30m; excludes current; 0 if none.
- f.out_new_sum_90m: sum of amount over earlier TRANSFERs of same account_id where counterparty.first_seen is missing or null in 90m; excludes current; 0 if none.
- f.out_sum_30m_inc: sum of amount over outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 30m; INCLUDES current event; 0 if none.
- f.out_sum_15m: sum of amount over outgoing payments of same account_id in 15m; excludes current; 0 if none.
- f.out_sum_30m: sum of amount over outgoing payments of same account_id in 30m; excludes current; 0 if none.
- f.out_sum_60m: sum of amount over outgoing payments of same account_id in 60m; excludes current; 0 if none.
- f.out_sum_90m: sum of amount over outgoing payments of same account_id in 90m; excludes current; 0 if none.
- f.payers_60m: distinct event.account_id among earlier TRANSFERs of same counterparty.account_id in 60m; EXCLUDES current event; 0 if none.
- f.senders_15m: distinct event.account_id among TRANSFERs of same counterparty.account_id in 15m; INCLUDES current event; 0 if none.
- f.senders_to_cp_60m: distinct event.account_id among TRANSFERs of same counterparty.account_id in 60m; INCLUDES current event; 0 if none.
- f.small_card_10m: count of CARD_TXN of same card_id with amount <= 100 in 10m; excludes current; 0 if none.
- f.tr_max_60m: max amount among earlier TRANSFERs of same account_id in 60m; excludes current; missing if none.

=== FEW-SHOT EXAMPLES (§1.7) ===
Example 1 (R-ATO-02 variant A):
Input:
{"id": "R-ATO-02", "text": "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."}
Output entry:
{
  "id": "R-ATO-02",
  "when": {
    "all": [
      {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
      {"fact": "counterparty.is_new", "op": "eq", "value": true},
      {"any": [
        {"fact": "event.amount", "op": "gte", "value": 50000},
        {"fact": "f.out_count_10m", "op": "gte", "value": 1}
      ]}
    ]
  },
  "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true},
  "stop": true
}

Example 2 (R-ATO-02 variant B + R-ATO-03):
Input:
[
  {"id": "R-ATO-02", "text": "Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules."},
  {"id": "R-ATO-03", "text": "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."}
]
Output entries:
[
  {
    "id": "R-ATO-02",
    "when": {
      "all": [
        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
        {"fact": "counterparty.is_new", "op": "eq", "value": true},
        {"any": [
          {"fact": "event.amount", "op": "gte", "value": 50000},
          {"fact": "f.out_count_10m", "op": "gte", "value": 1}
        ]}
      ]
    },
    "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true},
    "stop": true
  },
  {
    "id": "R-ATO-03",
    "when": {
      "all": [
        {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}
      ]
    },
    "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": false},
    "stop": false
  }
]"""



def _section(start: str, end: str) -> str:
    return SYSTEM_PROMPT[SYSTEM_PROMPT.index(start) : SYSTEM_PROMPT.index(end)]


_CORE_PROMPT = SYSTEM_PROMPT[: SYSTEM_PROMPT.index("=== COMPLETE KEYWORD TABLE")]
_EVENT_ROWS = _split_rows(_section("Event fields (read", "Built-in facts:"))
_BUILTIN_ROWS = _split_rows(_section("Built-in facts:", "Features (ONLY"))
_FEATURE_ROWS = _split_rows(_section("Features (ONLY", "=== FEW-SHOT"))
_FEWSHOT_1 = _section("=== FEW-SHOT", "Example 2")
_RETRIEVER = KeywordRetriever(_EVENT_ROWS, _BUILTIN_ROWS, _FEATURE_ROWS)
ALL_KEYWORDS: frozenset[str] = frozenset(_EVENT_ROWS) | frozenset(_BUILTIN_ROWS) | frozenset(_FEATURE_ROWS)


def build_rag_prompt(rule_texts: list[str]) -> tuple[str, frozenset[str]]:
    """System prompt holding only the keyword rows retrieved for these texts (+ the rows sent)."""
    events, features = _RETRIEVER.retrieve(rule_texts)
    lines = [
        _CORE_PROMPT,
        "=== RETRIEVED KEYWORD TABLE (§2, the rows relevant to these rules) ===",
        "If a phrase matches none of these rows, it names something the table does not define: "
        "emit \"unknown.<snake_case_slug>\".",
        "Event fields (read from current event):",
        *(_EVENT_ROWS[k] for k in events),
        "",
        "Built-in facts:",
        *_BUILTIN_ROWS.values(),
        "",
        "Features (pay close attention to window, key, filter, and include-current vs exclude-current):",
        *(_FEATURE_ROWS[k] for k in features),
        "",
        _FEWSHOT_1,
    ]
    return "\n".join(lines), frozenset(events) | frozenset(_BUILTIN_ROWS) | frozenset(features)


def _ast_facts(node: Any) -> set[str]:
    if type(node) is not dict:
        return set()
    if "fact" in node:
        return {node["fact"]} if type(node["fact"]) is str else set()
    out: set[str] = set()
    for key in ("all", "any"):
        for child in node.get(key) or []:
            out |= _ast_facts(child)
    if "not" in node:
        out |= _ast_facts(node["not"])
    return out


def _default_reasoning_effort(model: str) -> str | None:
    if "gpt-oss" in model:
        return "low"
    if "qwen3" in model:
        return "none"
    return None


def validate_condition_ast(node: Any, depth: int = 1) -> None:
    """Validate an AST condition node strictly; raise ValueError on any invalid structure."""
    if depth > 5:
        raise ValueError(f"AST nesting depth exceeds 5 at depth {depth}")
    if type(node) is not dict:
        raise ValueError("Condition node must be a JSON object")

    keys = set(node.keys())
    if keys == {"all"}:
        children = node["all"]
        if type(children) is not list:
            raise ValueError("'all' must be a list")
        for child in children:
            validate_condition_ast(child, depth + 1)
        return

    if keys == {"any"}:
        children = node["any"]
        if type(children) is not list:
            raise ValueError("'any' must be a list")
        for child in children:
            validate_condition_ast(child, depth + 1)
        return

    if keys == {"not"}:
        validate_condition_ast(node["not"], depth + 1)
        return

    if "fact" in node and "op" in node:
        allowed_leaf_keys = {"fact", "op", "value"}
        extra = keys - allowed_leaf_keys
        if extra:
            raise ValueError(f"Unexpected leaf keys: {sorted(extra)}")
        fact = node["fact"]
        op = node["op"]
        if type(fact) is not str or not fact:
            raise ValueError("'fact' must be a non-empty string")
        if type(op) is not str or op not in VALID_OPERATORS:
            raise ValueError(f"Invalid operator: {op!r}")

        if op == "is_missing":
            return

        if "value" not in node:
            raise ValueError(f"Operator {op!r} requires 'value'")
        val = node["value"]

        if op in ("gt", "gte", "lt", "lte"):
            if not is_strict_int(val):
                raise ValueError(f"Operator {op!r} requires strict integer value, got {val!r}")
        elif op in ("in", "not_in"):
            if type(val) is not list:
                raise ValueError(f"Operator {op!r} requires list value")
        elif op == "contains_any":
            if type(val) is not list or not all(type(x) is str for x in val):
                raise ValueError("Operator 'contains_any' requires list of strings")
        elif op in ("eq", "neq"):
            if val is not None and type(val) not in (str, int, bool):
                raise ValueError(f"Operator {op!r} requires primitive JSON value, got {type(val).__name__}")
        return

    raise ValueError(f"Invalid condition node keys: {sorted(keys)}")


def validate_and_normalize_compiled_batch(
    raw_json_str: str,
    expected_rules: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Parse and validate LLM output against requested rule IDs."""
    try:
        parsed = json.loads(raw_json_str)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON from LLM: {exc}") from exc

    if type(parsed) is not dict or "compiled_rules" not in parsed:
        raise ValueError("Top-level JSON must be an object containing 'compiled_rules'")

    items = parsed["compiled_rules"]
    if type(items) is not list:
        raise ValueError("'compiled_rules' must be a list")

    expected_ids = [r["id"] for r in expected_rules]
    by_id: dict[str, dict[str, Any]] = {}

    for item in items:
        if type(item) is not dict:
            raise ValueError("Each compiled rule must be a JSON object")
        rid = item.get("id")
        if type(rid) is not str or rid not in expected_ids:
            raise ValueError(f"Unexpected or missing rule id: {rid!r}")
        if rid in by_id:
            raise ValueError(f"Duplicate compiled rule id: {rid!r}")

        when = item.get("when")
        validate_condition_ast(when, depth=1)

        then = item.get("then")
        if type(then) is not dict:
            raise ValueError(f"Rule {rid}: 'then' must be an object")
        decision = then.get("decision")
        reason = then.get("reason")
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Rule {rid}: invalid decision {decision!r}")
        if reason not in VALID_REASONS:
            raise ValueError(f"Rule {rid}: invalid reason {reason!r}")

        raw_freeze = then.get("freeze", False)
        if not is_strict_bool(raw_freeze):
            raise ValueError(f"Rule {rid}: 'freeze' must be a boolean")
        freeze = raw_freeze if decision == "DECLINE" else False

        stop = item.get("stop")
        if not is_strict_bool(stop):
            raise ValueError(f"Rule {rid}: 'stop' must be a boolean")

        by_id[rid] = {
            "when": when,
            "decision": decision,
            "reason": reason,
            "freeze": freeze,
            "stop": stop,
        }

    missing = [rid for rid in expected_ids if rid not in by_id]
    if missing:
        raise ValueError(f"Missing compiled rules for ids: {missing}")

    return by_id


LLMCallable = Callable[[list[dict[str, str]], str | None], Awaitable[str]]


class RuleCompiler:
    """Compiles spoken-English rulesets into deterministic ASTs with global SHA-256 cache."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_caller: LLMCallable | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._cache: dict[str, dict[str, Any]] = {}
        self._custom_llm_caller = llm_caller
        self._gemini_client: Any = None
        self._openai_client: Any = None
        self._blocked_until: dict[str, float] = {}  # model -> monotonic time its 429 clears

    @property
    def models(self) -> list[str]:
        return [self.settings.llm_model, *self.settings.llm_fallback_models]

    def _reasoning_effort(self, model: str) -> str | None:
        raw = self.settings.llm_reasoning_effort
        if raw and "=" in raw:
            pairs = dict(p.split("=", 1) for p in raw.split(",") if "=" in p)
            return pairs.get(model) or _default_reasoning_effort(model)
        return raw or _default_reasoning_effort(model)

    @staticmethod
    def hash_rule_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _get_gemini_client(self) -> Any:
        if self._gemini_client is None:
            from google import genai

            self._gemini_client = genai.Client(api_key=self.settings.llm_api_key)
        return self._gemini_client

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            from openai import AsyncOpenAI

            # No SDK-level retries: a 429 must move on to the next model at once, not sleep.
            kwargs: dict[str, Any] = {"api_key": self.settings.llm_api_key, "max_retries": 0}
            if self.settings.llm_base_url:
                kwargs["base_url"] = self.settings.llm_base_url
            self._openai_client = AsyncOpenAI(**kwargs)
        return self._openai_client

    async def _call_llm(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        if not self.settings.llm_api_key and self._custom_llm_caller is None:
            raise CompilationFailedError("LLM_API_KEY is not configured")

        if self._custom_llm_caller is not None:
            correction = messages[-1]["content"] if len(messages) > 2 else None
            return await self._custom_llm_caller(messages, correction)

        provider = self.settings.llm_provider
        if provider == "gemini":
            from google.genai import types

            client = self._get_gemini_client()
            user_text = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
            config = types.GenerateContentConfig(
                system_instruction=messages[0]["content"],
                temperature=0.0,
                response_mime_type="application/json",
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            )
            resp = await client.aio.models.generate_content(
                model=model or self.settings.llm_model,
                contents=user_text,
                config=config,
            )
            return resp.text or ""

        # OpenAI / OpenRouter / Groq compatible
        client = self._get_openai_client()
        model = model or self.settings.llm_model
        effort = self._reasoning_effort(model)
        n_rules = max(1, messages[1]["content"].count('"id"'))
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            response_format={"type": "json_object"},
            max_completion_tokens=1000 + 400 * n_rules,
            extra_body={"reasoning_effort": effort} if effort else None,
        )
        return resp.choices[0].message.content or ""

    async def compile_ruleset(self, ruleset_dict: dict[str, Any]) -> CompiledRuleset:
        """Compile all enabled rules in a ruleset within the configured timeout budget."""
        version = ruleset_dict["version"]
        default_obj = ruleset_dict["default"]
        default_decision = default_obj["decision"]
        default_reason = default_obj["reason"]
        raw_rules: list[dict[str, Any]] = ruleset_dict["rules"]

        enabled_rules = [r for r in raw_rules if r.get("enabled") is True]
        uncached: list[dict[str, Any]] = []
        rule_hashes: dict[str, str] = {}
        pending_hashes: set[str] = set()

        for r in enabled_rules:
            h = self.hash_rule_text(r["text"])
            rule_hashes[r["id"]] = h
            # Skip cached texts and texts (or ids) already queued in this batch.
            if h not in self._cache and h not in pending_hashes and not any(
                u["id"] == r["id"] for u in uncached
            ):
                pending_hashes.add(h)
                uncached.append(r)

        if uncached:
            await self._compile_uncached_batch(uncached, rule_hashes)

        compiled_list: list[CompiledRule] = []
        for r in enabled_rules:
            template = self._cache[rule_hashes[r["id"]]]
            compiled_list.append(
                CompiledRule(
                    id=r["id"],
                    priority=r["priority"],
                    enabled=True,
                    when=template["when"],
                    decision=template["decision"],
                    reason=template["reason"],
                    freeze=template["freeze"],
                    stop=template["stop"],
                )
            )

        return CompiledRuleset.from_rules(
            version=version,
            default_decision=default_decision,
            default_reason=default_reason,
            rules=compiled_list,
        )

    async def _attempt(
        self, messages: list[dict[str, str]], uncached: list[dict[str, Any]], start: int
    ) -> tuple[str, dict[str, dict[str, Any]]]:
        """Call models[start:] in order, skipping rate-limited ones; validate the answer.

        If every model is rate-limited, sleep until the first one frees up and try again;
        the caller's wait_for() bounds the total time spent here.
        """
        models = self.models
        order = models[start:] + models[:start]
        while True:
            for model in order:
                if self._blocked_until.get(model, 0.0) > time.monotonic():
                    continue
                try:
                    raw = await self._call_llm(messages, model)
                except Exception as exc:  # noqa: BLE001
                    if getattr(exc, "status_code", None) != 429:
                        raise
                    retry_after = 5.0
                    try:
                        retry_after = float(exc.response.headers.get("retry-after", retry_after))  # type: ignore[attr-defined]
                    except (AttributeError, TypeError, ValueError):
                        pass
                    self._blocked_until[model] = time.monotonic() + retry_after
                    logger.warning("Model %s rate-limited for %.1fs; trying next", model, retry_after)
                    continue
                try:
                    return raw, validate_and_normalize_compiled_batch(raw, uncached)
                except ValueError as exc:
                    exc.raw_response = raw  # type: ignore[attr-defined]  # fed back on retry
                    raise
            wait = min(self._blocked_until.get(m, 0.0) for m in order) - time.monotonic()
            logger.warning("All LLM models rate-limited; waiting %.1fs", max(wait, 0.0))
            await asyncio.sleep(max(wait, 0.05))

    async def _hedged_attempt(
        self, messages: list[dict[str, str]], uncached: list[dict[str, Any]]
    ) -> tuple[str, dict[str, dict[str, Any]]]:
        """Call the primary model; if it is slow, race the hedge model and keep the first valid answer."""
        hedge = self.settings.llm_hedge_delay_s > 0 and len(self.models) > 1
        if not hedge or self._custom_llm_caller is not None:
            return await self._attempt(messages, uncached, 0)

        tasks = {asyncio.create_task(self._attempt(messages, uncached, 0))}
        try:
            done, _ = await asyncio.wait(tasks, timeout=self.settings.llm_hedge_delay_s)
            if not done or next(iter(done)).exception() is not None:
                logger.info("Primary model slow or failed; hedging with %s", self.models[1])
                tasks.add(asyncio.create_task(self._attempt(messages, uncached, 1)))
            last_exc: BaseException | None = None
            pending = tasks
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    if t.exception() is None:
                        return t.result()
                    last_exc = t.exception()
            assert last_exc is not None
            raise last_exc
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    async def _escalate_misses(
        self,
        compiled_by_id: dict[str, dict[str, Any]],
        uncached: list[dict[str, Any]],
        offered: frozenset[str],
        deadline: float,
    ) -> None:
        """Re-check, with the full keyword table, rules that read a keyword retrieval did not offer.

        A rule may legitimately name something undefined (-> unknown.*), but it may also mean
        retrieval missed the right row; the full-table pass settles which. Best effort only:
        on any failure or lack of time the RAG answer stands.
        """
        suspects = [
            r for r in uncached
            if any(f not in offered for f in _ast_facts(compiled_by_id[r["id"]]["when"]))
        ]
        remaining = deadline - time.monotonic()
        if not suspects or remaining < 1.0:
            return
        payload = [{"id": r["id"], "text": r["text"]} for r in suspects]
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Compile each rule in this JSON array into the exact Night Watch AST JSON.\n"
             + json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            _raw, fixed = await asyncio.wait_for(self._attempt(messages, suspects, 0), timeout=remaining)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Full-table escalation failed, keeping RAG result: %s", exc)
            return
        compiled_by_id.update(fixed)

    async def _compile_uncached_batch(
        self,
        uncached: list[dict[str, Any]],
        rule_hashes: dict[str, str],
    ) -> None:
        payload = [{"id": r["id"], "text": r["text"]} for r in uncached]
        user_msg = (
            "Compile each rule in this JSON array into the exact Night Watch AST JSON.\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        if self.settings.rag_enabled:
            system_prompt, offered = build_rag_prompt([r["text"] for r in uncached])
        else:
            system_prompt, offered = SYSTEM_PROMPT, ALL_KEYWORDS
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

        deadline = time.monotonic() + self.settings.compiler_total_timeout_s
        last_error: str | None = None

        for attempt in range(self.settings.compiler_max_retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                break
            call_timeout = min(self.settings.compiler_call_timeout_s, remaining)
            raw_resp: str | None = None
            try:
                raw_resp, compiled_by_id = await asyncio.wait_for(
                    self._hedged_attempt(messages, uncached), timeout=call_timeout
                )
                if offered is not ALL_KEYWORDS:
                    await self._escalate_misses(compiled_by_id, uncached, offered, deadline)
                for r in uncached:
                    self._cache[rule_hashes[r["id"]]] = compiled_by_id[r["id"]]
                return
            except CompilationFailedError:
                raise
            except (asyncio.TimeoutError, Exception) as exc:
                last_error = str(exc) or type(exc).__name__
                raw_resp = raw_resp or getattr(exc, "raw_response", None)
                logger.warning("Rule compilation attempt %d failed: %s", attempt + 1, last_error)
                if attempt < self.settings.compiler_max_retries:
                    messages.append({"role": "assistant", "content": raw_resp or "{}"})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Validation failed with error: {last_error}. "
                            "Fix the AST and return ONLY valid JSON matching the schema."
                        ),
                    })

        raise CompilationFailedError(last_error or "Rule compilation timed out")
