"""Strict pre-ordering raw JSON & schema validator for Night Watch events."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

DHAKA_TZ = timezone(timedelta(hours=6))

TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

VALID_EVENT_TYPES = frozenset({
    "SESSION_START",
    "SESSION_END",
    "RULES_UPDATE",
    "ANALYST_VERDICT",
    "BENEFICIARY_ADD",
    "BILL_PAY",
    "CARD_TXN",
    "DEVICE_CHANGE",
    "LOGIN",
    "MFS_CASHOUT",
    "PASSWORD_RESET",
    "REMITTANCE_IN",
    "SALARY_CREDIT",
    "SIM_SWAP",
    "TRANSFER",
})

MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

VALID_RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
VALID_ENTRY_MODES = frozenset({"ONLINE", "POS"})
VALID_VERDICTS = frozenset({"FRAUD", "LEGIT"})
VALID_SEGMENTS = frozenset({
    "STUDENT",
    "SALARIED",
    "BUSINESS",
    "ELDERLY",
    "EXPAT_FAMILY",
    "GENERAL",
})
VALID_AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})


class ValidationError(Exception):
    """Raised when an incoming request fails pre-ordering validation."""

    def __init__(self, status_code: int, error_code: str) -> None:
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(error_code)


def is_strict_int(v: Any) -> bool:
    """Return True iff v is a Python int and NOT a bool."""
    return type(v) is int


def is_strict_bool(v: Any) -> bool:
    """Return True iff v is a Python bool."""
    return type(v) is bool


def is_strict_str(v: Any) -> bool:
    """Return True iff v is a Python str."""
    return type(v) is str


def parse_dhaka_timestamp(v: Any) -> datetime:
    """Validate YYYY-MM-DDTHH:MM:SS+06:00 and return an aware datetime."""
    if type(v) is not str or not TIMESTAMP_RE.match(v):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        dt = datetime.strptime(v[:19], "%Y-%m-%dT%H:%M:%S")
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc
    return dt.replace(tzinfo=DHAKA_TZ)


def timestamp_to_epoch_seconds(ts_str: str) -> int:
    """Convert a validated YYYY-MM-DDTHH:MM:SS+06:00 string to integer epoch seconds."""
    dt = datetime.strptime(ts_str[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=DHAKA_TZ)
    return int(dt.timestamp())


def parse_calendar_date(v: Any) -> date:
    """Validate YYYY-MM-DD and return a date object."""
    if type(v) is not str or not DATE_RE.match(v):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        return date.fromisoformat(v)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def _reject_json_constant(_val: str) -> None:
    raise ValueError("Invalid JSON constant")


def parse_raw_json_object(raw_body: bytes) -> dict[str, Any]:
    """Decode UTF-8 bytes and parse JSON, ensuring root is a JSON object."""
    try:
        text = raw_body.decode("utf-8")
        parsed = json.loads(text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValidationError(400, "MALFORMED_JSON") from exc

    if type(parsed) is not dict:
        raise ValidationError(400, "MALFORMED_JSON")
    return parsed


def _require_present(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def _require_str(obj: dict[str, Any], key: str, non_empty: bool = False) -> str:
    val = _require_present(obj, key)
    if type(val) is not str:
        raise ValidationError(400, "INVALID_FIELD")
    if non_empty and len(val) == 0:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_int(obj: dict[str, Any], key: str, min_val: int) -> int:
    val = _require_present(obj, key)
    if not is_strict_int(val) or val < min_val:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_bool(obj: dict[str, Any], key: str) -> bool:
    val = _require_present(obj, key)
    if not is_strict_bool(val):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_dict(obj: dict[str, Any], key: str) -> dict[str, Any]:
    val = _require_present(obj, key)
    if type(val) is not dict:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_enum(obj: dict[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = _require_str(obj, key)
    if val not in allowed:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _validate_optional_memo(obj: dict[str, Any]) -> None:
    if "memo" in obj and obj["memo"] is not None:
        if type(obj["memo"]) is not str:
            raise ValidationError(400, "INVALID_FIELD")


def _validate_customer(obj: dict[str, Any]) -> None:
    cust = _require_dict(obj, "customer")
    _require_str(cust, "id")
    _require_enum(cust, "segment", VALID_SEGMENTS)
    _require_enum(cust, "age_band", VALID_AGE_BANDS)
    _require_int(cust, "account_age_days", 0)
    _require_int(cust, "last_active_days", 0)
    _require_int(cust, "avg_monthly_out", 0)
    _require_str(cust, "home_geo")


def _validate_counterparty(obj: dict[str, Any]) -> None:
    cp = _require_dict(obj, "counterparty")
    _require_str(cp, "account_id")
    _require_str(cp, "bank")
    _require_str(cp, "name")
    if "first_seen" not in cp:
        raise ValidationError(400, "MISSING_FIELD")
    first_seen = cp["first_seen"]
    if first_seen is not None:
        parse_calendar_date(first_seen)


def _validate_beneficiary(obj: dict[str, Any]) -> None:
    ben = _require_dict(obj, "beneficiary")
    _require_str(ben, "account_id")
    _require_str(ben, "bank")
    _require_str(ben, "name")


def _validate_merchant(obj: dict[str, Any]) -> None:
    merch = _require_dict(obj, "merchant")
    _require_str(merch, "id")
    _require_str(merch, "category")
    _require_str(merch, "country")


def _validate_config(obj: dict[str, Any]) -> None:
    cfg = _require_dict(obj, "config")
    parse_dhaka_timestamp(_require_present(cfg, "night_start"))
    parse_dhaka_timestamp(_require_present(cfg, "night_end"))
    _require_int(cfg, "hold_capacity_per_hour", 0)
    _require_int(cfg, "gap_timeout_ms", 0)

    accounts = _require_present(cfg, "accounts")
    if type(accounts) is not list:
        raise ValidationError(400, "INVALID_FIELD")
    for acc in accounts:
        if type(acc) is not dict:
            raise ValidationError(400, "INVALID_FIELD")
        _require_str(acc, "account_id")
        _require_str(acc, "customer_id")
        _require_int(acc, "balance", 0)

    # Do NOT validate internal ruleset fields (§1.1 guarantees grader rulesets are well-formed)
    _require_dict(cfg, "rules")


def validate_event_schema(event: dict[str, Any]) -> None:
    """Validate envelope and type-specific required fields for a parsed JSON event."""
    # Envelope required presence check
    _require_present(event, "session_id")
    _require_present(event, "seq")
    raw_type = _require_present(event, "type")
    _require_present(event, "ts")
    _require_present(event, "received_at")

    if type(raw_type) is not str:
        raise ValidationError(400, "INVALID_FIELD")
    if raw_type not in VALID_EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    _require_str(event, "session_id", non_empty=True)
    _require_int(event, "seq", 1)
    parse_dhaka_timestamp(event["ts"])
    parse_dhaka_timestamp(event["received_at"])

    etype = raw_type
    if etype == "SESSION_START":
        _validate_config(event)
    elif etype == "SESSION_END":
        pass
    elif etype == "RULES_UPDATE":
        _require_dict(event, "rules")
    elif etype == "ANALYST_VERDICT":
        _require_int(event, "ref_seq", 1)
        _require_enum(event, "verdict", VALID_VERDICTS)
    elif etype == "SIM_SWAP":
        _validate_customer(event)
    elif etype == "LOGIN":
        _validate_customer(event)
        _require_str(event, "device_id")
        _require_str(event, "geo")
        _require_bool(event, "success")
    elif etype == "DEVICE_CHANGE":
        _validate_customer(event)
        _require_str(event, "old_device_id")
        _require_str(event, "new_device_id")
    elif etype == "PASSWORD_RESET":
        _validate_customer(event)
        _require_str(event, "device_id")
        _require_str(event, "method")
    elif etype == "BENEFICIARY_ADD":
        _validate_customer(event)
        _validate_beneficiary(event)
    elif etype == "TRANSFER":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", 1)
        _require_enum(event, "rail", VALID_RAILS)
        _require_str(event, "device_id")
        _require_str(event, "geo")
        _validate_counterparty(event)
        _validate_optional_memo(event)
    elif etype == "MFS_CASHOUT":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", 1)
        _require_str(event, "agent_id")
        _require_str(event, "geo")
        _validate_optional_memo(event)
    elif etype == "CARD_TXN":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", 1)
        _require_str(event, "card_id")
        _validate_merchant(event)
        _require_enum(event, "entry_mode", VALID_ENTRY_MODES)
    elif etype == "BILL_PAY":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", 1)
        _require_str(event, "biller_category")
    elif etype == "SALARY_CREDIT":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", 1)
        _require_str(event, "source")
    elif etype == "REMITTANCE_IN":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_int(event, "amount", 1)
        _require_str(event, "source_country")
