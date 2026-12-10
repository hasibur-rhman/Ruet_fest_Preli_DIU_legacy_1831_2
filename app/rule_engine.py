"""Strict typed AST rule evaluator and enabled-rule facts collector."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

from app.facts_features import (
    KNOWN_EVENT_FIELDS,
    KNOWN_FACTS_AND_FEATURES,
    History,
    compute_fact_or_feature,
)
from app.validation import is_strict_int

DECISION_SEVERITY: dict[str, int] = {
    "APPROVE": 1,
    "HOLD": 2,
    "DECLINE": 3,
}

VALID_OPERATORS: frozenset[str] = frozenset({
    "eq",
    "neq",
    "gt",
    "gte",
    "lt",
    "lte",
    "in",
    "not_in",
    "contains_any",
    "is_missing",
})

VALID_DECISIONS: frozenset[str] = frozenset({"APPROVE", "HOLD", "DECLINE"})
VALID_REASONS: frozenset[str] = frozenset({
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
})


@dataclass(frozen=True)
class CompiledRule:
    """A compiled fraud rule ready for deterministic AST evaluation."""

    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool


@dataclass(frozen=True)
class CompiledRuleset:
    """A compiled ruleset sorted in evaluation order (priority ASC, id ASC)."""

    version: str
    default_decision: str
    default_reason: str
    rules: tuple[CompiledRule, ...]

    @classmethod
    def from_rules(
        cls,
        version: str,
        default_decision: str,
        default_reason: str,
        rules: list[CompiledRule],
    ) -> CompiledRuleset:
        sorted_rules = tuple(sorted(rules, key=lambda r: (r.priority, r.id)))
        return cls(
            version=version,
            default_decision=default_decision,
            default_reason=default_reason,
            rules=sorted_rules,
        )

    @cached_property
    def enabled_rules(self) -> tuple[CompiledRule, ...]:
        return tuple(r for r in self.rules if r.enabled)

    @cached_property
    def referenced_keywords(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """(sorted facts/features reported in `facts`, other referenced keywords)."""
        facts: set[str] = set()
        all_keys: set[str] = set()
        for rule in self.enabled_rules:
            _collect_ast_keywords(rule.when, facts, all_keys)
        return tuple(sorted(facts)), tuple(sorted(all_keys - facts))


@dataclass(frozen=True)
class RuleEvalResult:
    """Outcome of step 4 (rule engine) for a money-out event."""

    decision: str
    reason_codes: list[str]
    matched_rules: list[str]
    should_freeze: bool
    facts: dict[str, Any]


def _collect_ast_keywords(node: dict[str, Any], out_facts: set[str], out_all_keys: set[str]) -> None:
    if "fact" in node:
        kw = node["fact"]
        if isinstance(kw, str):
            out_all_keys.add(kw)
            if kw in KNOWN_FACTS_AND_FEATURES:
                out_facts.add(kw)
        return
    if "all" in node:
        for child in node["all"]:
            _collect_ast_keywords(child, out_facts, out_all_keys)
        return
    if "any" in node:
        for child in node["any"]:
            _collect_ast_keywords(child, out_facts, out_all_keys)
        return
    if "not" in node:
        _collect_ast_keywords(node["not"], out_facts, out_all_keys)


@lru_cache(maxsize=4096)
def _nfc_lower(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def _strict_json_eq(a: Any, b: Any) -> bool:
    """Exact JSON equality where bool and int are distinct types."""
    return type(a) is type(b) and a == b


def eval_condition(node: dict[str, Any], values: dict[str, Any]) -> bool:
    """Evaluate a compiled AST condition node against resolved fact values."""
    if "all" in node:
        return all(eval_condition(child, values) for child in node["all"])
    if "any" in node:
        return any(eval_condition(child, values) for child in node["any"])
    if "not" in node:
        return not eval_condition(node["not"], values)

    fact_name = node["fact"]
    op = node["op"]
    target = node.get("value")
    fact_val = values.get(fact_name)

    if op == "is_missing":
        return fact_val is None

    # Every operator except is_missing is False when fact is missing/null
    if fact_val is None:
        return False

    if op == "eq":
        return _strict_json_eq(fact_val, target)

    if op == "neq":
        if type(fact_val) is not type(target):
            return False
        return fact_val != target

    if op in ("gt", "gte", "lt", "lte"):
        if not (is_strict_int(fact_val) and is_strict_int(target)):
            return False
        if op == "gt":
            return fact_val > target
        if op == "gte":
            return fact_val >= target
        if op == "lt":
            return fact_val < target
        return fact_val <= target

    if op == "in":
        if type(target) is not list:
            return False
        return any(_strict_json_eq(fact_val, elem) for elem in target)

    if op == "not_in":
        if type(target) is not list:
            return False
        return not any(_strict_json_eq(fact_val, elem) for elem in target)

    if op == "contains_any":
        if type(fact_val) is not str or type(target) is not list:
            return False
        norm_fact = _nfc_lower(fact_val)
        return any(type(elem) is str and _nfc_lower(elem) in norm_fact for elem in target)

    return False


def evaluate_ruleset(
    ruleset: CompiledRuleset,
    event: dict[str, Any],
    curr_ts_epoch: int,
    account_balance: int | None,
    confirmed_fraud_payees: set[str],
    history: History,
) -> RuleEvalResult:
    """Compute required facts/features and evaluate all enabled rules in order."""
    enabled_rules = ruleset.enabled_rules
    fact_keywords, other_keywords = ruleset.referenced_keywords

    def compute(kw: str) -> Any:
        return compute_fact_or_feature(
            kw, event, curr_ts_epoch, account_balance, confirmed_fraud_payees, history
        )

    # `facts` in the response holds only built-in facts + §2 features (sorted);
    # event.* fields resolve for evaluation, unknown keywords evaluate as missing.
    facts_output: dict[str, Any] = {kw: compute(kw) for kw in fact_keywords}
    eval_values: dict[str, Any] = dict(facts_output)
    for kw in other_keywords:
        eval_values[kw] = compute(kw) if kw in KNOWN_EVENT_FIELDS else None

    matched_rules: list[str] = []
    matched_objs: list[CompiledRule] = []

    for rule in enabled_rules:
        if eval_condition(rule.when, eval_values):
            matched_rules.append(rule.id)
            matched_objs.append(rule)
            if rule.stop:
                break

    if not matched_objs:
        return RuleEvalResult(
            decision=ruleset.default_decision,
            reason_codes=[ruleset.default_reason],
            matched_rules=[],
            should_freeze=False,
            facts=facts_output,
        )

    best_decision = max(
        (r.decision for r in matched_objs),
        key=lambda d: DECISION_SEVERITY[d],
    )

    reason_codes: list[str] = []
    seen_reasons: set[str] = set()
    for r in matched_objs:
        if r.reason != "NONE" and r.reason not in seen_reasons:
            seen_reasons.add(r.reason)
            reason_codes.append(r.reason)
    if not reason_codes:
        reason_codes = ["NONE"]

    should_freeze = best_decision == "DECLINE" and any(
        r.freeze for r in matched_objs if r.decision == "DECLINE"
    )

    return RuleEvalResult(
        decision=best_decision,
        reason_codes=reason_codes,
        matched_rules=matched_rules,
        should_freeze=should_freeze,
        facts=facts_output,
    )
