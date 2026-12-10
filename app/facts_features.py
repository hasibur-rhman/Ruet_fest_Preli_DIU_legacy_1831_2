"""Built-in facts and declarative registry of all 49 features from Rule Language §2."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

from app.validation import (
    MONEY_OUT_TYPES,
    is_strict_int,
    timestamp_to_epoch_seconds,
)

# All 36 event.* keywords defined in Rule Language §2
KNOWN_EVENT_FIELDS: frozenset[str] = frozenset({
    "event.type",
    "event.amount",
    "event.account_id",
    "event.customer.id",
    "event.customer.segment",
    "event.customer.age_band",
    "event.customer.account_age_days",
    "event.customer.last_active_days",
    "event.customer.avg_monthly_out",
    "event.customer.home_geo",
    "event.geo",
    "event.device_id",
    "event.rail",
    "event.memo",
    "event.counterparty.account_id",
    "event.counterparty.bank",
    "event.counterparty.name",
    "event.counterparty.first_seen",
    "event.agent_id",
    "event.card_id",
    "event.merchant.id",
    "event.merchant.category",
    "event.merchant.country",
    "event.entry_mode",
    "event.biller_category",
    "event.source",
    "event.source_country",
    "event.success",
    "event.old_device_id",
    "event.new_device_id",
    "event.method",
    "event.beneficiary.account_id",
    "event.beneficiary.bank",
    "event.beneficiary.name",
    "event.ref_seq",
    "event.verdict",
})

# All 8 built-in facts defined in Rule Language §2
BUILTIN_FACTS: frozenset[str] = frozenset({
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
})


def _get_nested(obj: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = obj
    for part in path:
        if type(cur) is not dict or part not in cur:
            return None
        cur = cur[part]
    return cur


def resolve_event_field(event: dict[str, Any], keyword: str) -> Any:
    """Resolve an event.<path> keyword if it is in §2 Keyword Table, else None."""
    if keyword not in KNOWN_EVENT_FIELDS:
        return None
    parts = tuple(keyword.split(".")[1:])
    return _get_nested(event, parts)


@dataclass(frozen=True)
class HistoryEntry:
    """A processed, valid, non-duplicate event stored in chronological seq order."""

    seq: int
    ts_epoch: int
    event: dict[str, Any]


@dataclass(frozen=True)
class FeatureSpec:
    """Declarative specification of a feature in Rule Language §2."""

    name: str
    kind: str  # "count", "sum", "max", "distinct", "latest_field", "mins_since"
    event_types: frozenset[str]
    key_path: tuple[str, ...]
    window_minutes: int | None = None
    include_current: bool = False
    target_path: tuple[str, ...] | None = None
    filter_fn: Callable[[dict[str, Any]], bool] | None = None
    default: Any = None


def _is_failed_login(ev: dict[str, Any]) -> bool:
    return ev.get("success") is False


def _is_successful_login(ev: dict[str, Any]) -> bool:
    return ev.get("success") is True


def _amount_gte_10000(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return is_strict_int(amt) and amt >= 10000


def _amount_lte_100(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return is_strict_int(amt) and amt <= 100


def _cp_first_seen_missing(ev: dict[str, Any]) -> bool:
    cp = ev.get("counterparty")
    if type(cp) is not dict:
        return True
    return cp.get("first_seen") is None


_KEY_ACCOUNT = ("account_id",)
_KEY_CUSTOMER = ("customer", "id")
_KEY_CARD = ("card_id",)
_KEY_DEVICE = ("device_id",)
_KEY_CP_ACCOUNT = ("counterparty", "account_id")

_TYPES_TRANSFER = frozenset({"TRANSFER"})
_TYPES_MFS = frozenset({"MFS_CASHOUT"})
_TYPES_CARD = frozenset({"CARD_TXN"})
_TYPES_BILL = frozenset({"BILL_PAY"})
_TYPES_LOGIN = frozenset({"LOGIN"})
_TYPES_DEV_CHANGE = frozenset({"DEVICE_CHANGE"})
_TYPES_PWD_RESET = frozenset({"PASSWORD_RESET"})
_TYPES_SIM_SWAP = frozenset({"SIM_SWAP"})
_TYPES_MONEY_OUT = MONEY_OUT_TYPES


def _build_feature_registry() -> dict[str, FeatureSpec]:
    specs: list[FeatureSpec] = [
        # --- 6 features that INCLUDE the current event ---
        FeatureSpec(
            name="f.agents_90m",
            kind="distinct",
            event_types=_TYPES_MFS,
            key_path=_KEY_ACCOUNT,
            window_minutes=90,
            include_current=True,
            target_path=("agent_id",),
            default=0,
        ),
        FeatureSpec(
            name="f.card_max_120m",
            kind="max",
            event_types=_TYPES_CARD,
            key_path=_KEY_CARD,
            window_minutes=120,
            include_current=True,
            target_path=("amount",),
            default=None,
        ),
        FeatureSpec(
            name="f.cp_senders_30m",
            kind="distinct",
            event_types=_TYPES_TRANSFER,
            key_path=_KEY_CP_ACCOUNT,
            window_minutes=30,
            include_current=True,
            target_path=("account_id",),
            default=0,
        ),
        FeatureSpec(
            name="f.out_sum_30m_inc",
            kind="sum",
            event_types=_TYPES_MONEY_OUT,
            key_path=_KEY_ACCOUNT,
            window_minutes=30,
            include_current=True,
            target_path=("amount",),
            default=0,
        ),
        FeatureSpec(
            name="f.senders_15m",
            kind="distinct",
            event_types=_TYPES_TRANSFER,
            key_path=_KEY_CP_ACCOUNT,
            window_minutes=15,
            include_current=True,
            target_path=("account_id",),
            default=0,
        ),
        FeatureSpec(
            name="f.senders_to_cp_60m",
            kind="distinct",
            event_types=_TYPES_TRANSFER,
            key_path=_KEY_CP_ACCOUNT,
            window_minutes=60,
            include_current=True,
            target_path=("account_id",),
            default=0,
        ),
        # --- 43 features that EXCLUDE the current event ---
        FeatureSpec(
            name="f.bills_20m",
            kind="count",
            event_types=_TYPES_BILL,
            key_path=_KEY_ACCOUNT,
            window_minutes=20,
            default=0,
        ),
        FeatureSpec(
            name="f.card_30m",
            kind="count",
            event_types=_TYPES_CARD,
            key_path=_KEY_CARD,
            window_minutes=30,
            default=0,
        ),
        FeatureSpec(
            name="f.card_cnt_5m",
            kind="count",
            event_types=_TYPES_CARD,
            key_path=_KEY_CARD,
            window_minutes=5,
            default=0,
        ),
        FeatureSpec(
            name="f.card_count_10m",
            kind="count",
            event_types=_TYPES_CARD,
            key_path=_KEY_CARD,
            window_minutes=10,
            default=0,
        ),
        FeatureSpec(
            name="f.card_max_30m",
            kind="max",
            event_types=_TYPES_CARD,
            key_path=_KEY_CARD,
            window_minutes=30,
            target_path=("amount",),
            default=None,
        ),
        FeatureSpec(
            name="f.card_txn_15m",
            kind="count",
            event_types=_TYPES_CARD,
            key_path=_KEY_CARD,
            window_minutes=15,
            default=0,
        ),
        FeatureSpec(
            name="f.cash_count_60m",
            kind="count",
            event_types=_TYPES_MFS,
            key_path=_KEY_CUSTOMER,
            window_minutes=60,
            default=0,
        ),
        FeatureSpec(
            name="f.cash_max_45m",
            kind="max",
            event_types=_TYPES_MFS,
            key_path=_KEY_ACCOUNT,
            window_minutes=45,
            target_path=("amount",),
            default=None,
        ),
        FeatureSpec(
            name="f.cashouts_10m",
            kind="count",
            event_types=_TYPES_MFS,
            key_path=_KEY_ACCOUNT,
            window_minutes=10,
            default=0,
        ),
        FeatureSpec(
            name="f.cust_amt_60m",
            kind="sum",
            event_types=frozenset({"TRANSFER", "LOGIN"}),
            key_path=_KEY_CUSTOMER,
            window_minutes=60,
            target_path=("amount",),
            default=0,
        ),
        FeatureSpec(
            name="f.dev_big_60m",
            kind="count",
            event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
            key_path=_KEY_DEVICE,
            window_minutes=60,
            filter_fn=_amount_gte_10000,
            default=0,
        ),
        FeatureSpec(
            name="f.dev_fail_30m",
            kind="count",
            event_types=_TYPES_LOGIN,
            key_path=_KEY_DEVICE,
            window_minutes=30,
            filter_fn=_is_failed_login,
            default=0,
        ),
        FeatureSpec(
            name="f.dev_people_60m",
            kind="distinct",
            event_types=frozenset({"LOGIN", "TRANSFER"}),
            key_path=_KEY_DEVICE,
            window_minutes=60,
            target_path=_KEY_CUSTOMER,
            default=0,
        ),
        FeatureSpec(
            name="f.devices_60m",
            kind="distinct",
            event_types=_TYPES_LOGIN,
            key_path=_KEY_CUSTOMER,
            window_minutes=60,
            target_path=("device_id",),
            default=0,
        ),
        FeatureSpec(
            name="f.failed_25m",
            kind="count",
            event_types=_TYPES_LOGIN,
            key_path=_KEY_CUSTOMER,
            window_minutes=25,
            filter_fn=_is_failed_login,
            default=0,
        ),
        *(
            FeatureSpec(
                name=f"f.failed_logins_{n}m",
                kind="count",
                event_types=_TYPES_LOGIN,
                key_path=_KEY_CUSTOMER,
                window_minutes=n,
                filter_fn=_is_failed_login,
                default=0,
            )
            for n in (20, 30, 45, 60)
        ),
        FeatureSpec(
            name="f.last_memo",
            kind="latest_field",
            event_types=_TYPES_TRANSFER,
            key_path=_KEY_ACCOUNT,
            target_path=("memo",),
            default=None,
        ),
        FeatureSpec(
            name="f.last_out_memo",
            kind="latest_field",
            event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
            key_path=_KEY_ACCOUNT,
            target_path=("memo",),
            default=None,
        ),
        FeatureSpec(
            name="f.last_reset_method",
            kind="latest_field",
            event_types=_TYPES_PWD_RESET,
            key_path=_KEY_CUSTOMER,
            target_path=("method",),
            default=None,
        ),
        FeatureSpec(
            name="f.mins_since_device_change",
            kind="mins_since",
            event_types=_TYPES_DEV_CHANGE,
            key_path=_KEY_CUSTOMER,
            default=None,
        ),
        FeatureSpec(
            name="f.mins_since_fail",
            kind="mins_since",
            event_types=_TYPES_LOGIN,
            key_path=_KEY_CUSTOMER,
            filter_fn=_is_failed_login,
            default=None,
        ),
        FeatureSpec(
            name="f.mins_since_login",
            kind="mins_since",
            event_types=_TYPES_LOGIN,
            key_path=_KEY_CUSTOMER,
            filter_fn=_is_successful_login,
            default=None,
        ),
        FeatureSpec(
            name="f.mins_since_out",
            kind="mins_since",
            event_types=_TYPES_MONEY_OUT,
            key_path=_KEY_ACCOUNT,
            default=None,
        ),
        FeatureSpec(
            name="f.mins_since_reset",
            kind="mins_since",
            event_types=_TYPES_PWD_RESET,
            key_path=_KEY_CUSTOMER,
            default=None,
        ),
        FeatureSpec(
            name="f.mins_since_sim_swap",
            kind="mins_since",
            event_types=_TYPES_SIM_SWAP,
            key_path=_KEY_CUSTOMER,
            default=None,
        ),
        FeatureSpec(
            name="f.new_device",
            kind="latest_field",
            event_types=_TYPES_DEV_CHANGE,
            key_path=_KEY_CUSTOMER,
            target_path=("new_device_id",),
            default=None,
        ),
        FeatureSpec(
            name="f.out_cnt_60m",
            kind="count",
            event_types=_TYPES_MONEY_OUT,
            key_path=_KEY_ACCOUNT,
            window_minutes=60,
            default=0,
        ),
        *(
            FeatureSpec(
                name=f"f.out_count_{n}m",
                kind="count",
                event_types=_TYPES_MONEY_OUT,
                key_path=_KEY_ACCOUNT,
                window_minutes=n,
                default=0,
            )
            for n in (10, 15, 20, 25, 30)
        ),
        FeatureSpec(
            name="f.out_new_sum_90m",
            kind="sum",
            event_types=_TYPES_TRANSFER,
            key_path=_KEY_ACCOUNT,
            window_minutes=90,
            target_path=("amount",),
            filter_fn=_cp_first_seen_missing,
            default=0,
        ),
        *(
            FeatureSpec(
                name=f"f.out_sum_{n}m",
                kind="sum",
                event_types=_TYPES_MONEY_OUT,
                key_path=_KEY_ACCOUNT,
                window_minutes=n,
                target_path=("amount",),
                default=0,
            )
            for n in (15, 30, 60, 90)
        ),
        FeatureSpec(
            name="f.payers_60m",
            kind="distinct",
            event_types=_TYPES_TRANSFER,
            key_path=_KEY_CP_ACCOUNT,
            window_minutes=60,
            target_path=("account_id",),
            default=0,
        ),
        FeatureSpec(
            name="f.small_card_10m",
            kind="count",
            event_types=_TYPES_CARD,
            key_path=_KEY_CARD,
            window_minutes=10,
            filter_fn=_amount_lte_100,
            default=0,
        ),
        FeatureSpec(
            name="f.tr_max_60m",
            kind="max",
            event_types=_TYPES_TRANSFER,
            key_path=_KEY_ACCOUNT,
            window_minutes=60,
            target_path=("amount",),
            default=None,
        ),
    ]
    # Note: f.out_sum_30m_inc appeared once in the include_current block; deduplicate safely
    registry: dict[str, FeatureSpec] = {}
    for spec in specs:
        registry[spec.name] = spec
    return registry


FEATURE_REGISTRY: dict[str, FeatureSpec] = _build_feature_registry()
KNOWN_FEATURES: frozenset[str] = frozenset(FEATURE_REGISTRY.keys())
KNOWN_FACTS_AND_FEATURES: frozenset[str] = BUILTIN_FACTS | KNOWN_FEATURES


def compute_builtin_fact(
    name: str,
    event: dict[str, Any],
    curr_ts_epoch: int,
    account_balance: int | None,
    confirmed_fraud_payees: set[str],
    history: list[HistoryEntry],
) -> Any:
    """Compute one of the 8 built-in facts for the current event."""
    etype = event.get("type")
    is_money_out = etype in MONEY_OUT_TYPES

    if name == "account.balance":
        return account_balance if is_money_out else None

    if name == "txn.hour":
        if not is_money_out:
            return None
        return int(event["ts"][11:13])

    if name == "txn.geo_is_home":
        if not is_money_out or "geo" not in event or event["geo"] is None:
            return None
        home_geo = _get_nested(event, ("customer", "home_geo"))
        if home_geo is None:
            return None
        return event["geo"] == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        if not is_money_out:
            return None
        amount = event["amount"]
        avg_monthly_out = event["customer"]["avg_monthly_out"]
        return (amount * 100) // max(1, avg_monthly_out)

    if name == "counterparty.is_new":
        if etype != "TRANSFER":
            return None
        return event["counterparty"]["first_seen"] is None

    if name == "counterparty.first_seen_days":
        if etype != "TRANSFER":
            return None
        first_seen = event["counterparty"]["first_seen"]
        if first_seen is None:
            return None
        event_date = date.fromisoformat(event["ts"][:10])
        first_date = date.fromisoformat(first_seen)
        return (event_date - first_date).days

    if name == "counterparty.confirmed_fraud":
        if etype != "TRANSFER":
            return None
        return event["counterparty"]["account_id"] in confirmed_fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        if etype != "TRANSFER":
            return None
        cust_id = event["customer"]["id"]
        cp_acc_id = event["counterparty"]["account_id"]
        for entry in reversed(history):
            ev = entry.event
            if ev.get("type") != "BENEFICIARY_ADD":
                continue
            if _get_nested(ev, ("customer", "id")) == cust_id and _get_nested(
                ev, ("beneficiary", "account_id")
            ) == cp_acc_id:
                return (curr_ts_epoch - entry.ts_epoch) // 60
        return None

    return None


def compute_feature(
    spec: FeatureSpec,
    event: dict[str, Any],
    curr_ts_epoch: int,
    history: list[HistoryEntry],
) -> Any:
    """Compute a single §2 feature according to §1.6 semantics."""
    curr_key = _get_nested(event, spec.key_path)
    if curr_key is None:
        return None
    curr_key_typed = (type(curr_key), curr_key)

    if spec.kind == "latest_field":
        assert spec.target_path is not None
        for entry in reversed(history):
            ev = entry.event
            if ev.get("type") not in spec.event_types:
                continue
            if spec.filter_fn is not None and not spec.filter_fn(ev):
                continue
            pk = _get_nested(ev, spec.key_path)
            if pk is None or (type(pk), pk) != curr_key_typed:
                continue
            return _get_nested(ev, spec.target_path)
        return None

    if spec.kind == "mins_since":
        for entry in reversed(history):
            ev = entry.event
            if ev.get("type") not in spec.event_types:
                continue
            if spec.filter_fn is not None and not spec.filter_fn(ev):
                continue
            pk = _get_nested(ev, spec.key_path)
            if pk is None or (type(pk), pk) != curr_key_typed:
                continue
            return (curr_ts_epoch - entry.ts_epoch) // 60
        return None

    assert spec.window_minutes is not None
    win_start = curr_ts_epoch - spec.window_minutes * 60

    def _iter_matching():
        for entry in history:
            if entry.ts_epoch < win_start or entry.ts_epoch > curr_ts_epoch:
                continue
            ev = entry.event
            if ev.get("type") not in spec.event_types:
                continue
            if spec.filter_fn is not None and not spec.filter_fn(ev):
                continue
            pk = _get_nested(ev, spec.key_path)
            if pk is None or (type(pk), pk) != curr_key_typed:
                continue
            yield ev
        if spec.include_current:
            if event.get("type") in spec.event_types:
                if spec.filter_fn is None or spec.filter_fn(event):
                    yield event

    if spec.kind == "count":
        return sum(1 for _ in _iter_matching())

    if spec.kind == "sum":
        assert spec.target_path is not None
        total = 0
        for ev in _iter_matching():
            val = _get_nested(ev, spec.target_path)
            if is_strict_int(val):
                total += val
        return total

    if spec.kind == "max":
        assert spec.target_path is not None
        best: int | None = None
        for ev in _iter_matching():
            val = _get_nested(ev, spec.target_path)
            if is_strict_int(val):
                if best is None or val > best:
                    best = val
        return best

    if spec.kind == "distinct":
        assert spec.target_path is not None
        seen: set[tuple[type, Any]] = set()
        for ev in _iter_matching():
            val = _get_nested(ev, spec.target_path)
            if val is not None:
                seen.add((type(val), val))
        return len(seen)

    return None


def compute_fact_or_feature(
    keyword: str,
    event: dict[str, Any],
    curr_ts_epoch: int,
    account_balance: int | None,
    confirmed_fraud_payees: set[str],
    history: list[HistoryEntry],
) -> Any:
    """Compute a fact or feature value for the rule engine or facts payload."""
    if keyword in BUILTIN_FACTS:
        return compute_builtin_fact(
            keyword,
            event,
            curr_ts_epoch,
            account_balance,
            confirmed_fraud_payees,
            history,
        )
    spec = FEATURE_REGISTRY.get(keyword)
    if spec is not None:
        return compute_feature(spec, event, curr_ts_epoch, history)
    if keyword in KNOWN_EVENT_FIELDS:
        return resolve_event_field(event, keyword)
    return None
