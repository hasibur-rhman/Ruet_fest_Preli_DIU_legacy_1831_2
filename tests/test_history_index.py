"""Indexed History must match a brute-force scan of the full history for every feature."""

from __future__ import annotations

import random
from typing import Any

import pytest

from app.facts_features import (
    FEATURE_REGISTRY,
    History,
    HistoryEntry,
    _get_nested,
    compute_feature,
)
from app.validation import ValidationError, parse_dhaka_timestamp, timestamp_to_epoch_seconds


def _brute_force(spec: Any, event: dict[str, Any], now: int, entries: list[HistoryEntry]) -> Any:
    """Straight linear scan implementing §1.6 semantics (the pre-index algorithm)."""
    key = _get_nested(event, spec.key_path)
    if key is None:
        return None

    def matches(ev: dict[str, Any]) -> bool:
        pk = _get_nested(ev, spec.key_path)
        return (
            ev.get("type") in spec.event_types
            and (spec.filter_fn is None or spec.filter_fn(ev))
            and pk is not None
            and (type(pk), pk) == (type(key), key)
        )

    if spec.kind in ("latest_field", "mins_since"):
        for e in reversed(entries):
            if matches(e.event):
                if spec.kind == "mins_since":
                    return (now - e.ts_epoch) // 60
                return _get_nested(e.event, spec.target_path)
        return None

    start = now - spec.window_minutes * 60
    evs = [e.event for e in entries if start <= e.ts_epoch <= now and matches(e.event)]
    if spec.include_current and event["type"] in spec.event_types:
        if spec.filter_fn is None or spec.filter_fn(event):
            evs.append(event)
    vals = [_get_nested(ev, spec.target_path) for ev in evs] if spec.target_path else []
    if spec.kind == "count":
        return len(evs)
    if spec.kind == "distinct":
        return len({(type(v), v) for v in vals if v is not None})
    ints = [v for v in vals if type(v) is int]
    if spec.kind == "sum":
        return sum(ints)
    return max(ints) if ints else None


def _random_event(r: random.Random, seq: int, ts_epoch: int) -> dict[str, Any]:
    etype = r.choice(
        ["TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "LOGIN", "DEVICE_CHANGE",
         "PASSWORD_RESET", "SIM_SWAP"]
    )
    ev: dict[str, Any] = {
        "seq": seq,
        "type": etype,
        "customer": {"id": r.choice(["C-1", "C-2"])},
        "account_id": r.choice(["A-1", "A-2"]),
        "amount": r.choice([50, 100, 9999, 10000, 20000]),
        "device_id": r.choice(["D-1", "D-2"]),
        "card_id": r.choice(["K-1", "K-2"]),
        "agent_id": r.choice(["G-1", "G-2", "G-3"]),
        "success": r.random() < 0.5,
        "method": r.choice(["SMS_OTP", "CALL_CENTER"]),
        "new_device_id": r.choice(["D-1", "D-3"]),
        "counterparty": {
            "account_id": r.choice(["X-1", "X-2"]),
            "first_seen": r.choice([None, "2026-01-01"]),
        },
    }
    if r.random() < 0.6:
        ev["memo"] = r.choice(["rent", "urgent", None])
    return ev


@pytest.mark.parametrize("seed", range(5))
def test_indexed_features_match_brute_force(seed: int) -> None:
    r = random.Random(seed)
    history = History()
    clock = 0
    for seq in range(1, 400):
        clock += r.choice([10, 60, 240])
        # ~15% of events carry a timestamp earlier than their predecessor.
        ts_epoch = clock - (r.randint(1, 900) if r.random() < 0.15 else 0)
        event = _random_event(r, seq, ts_epoch)
        for spec in FEATURE_REGISTRY.values():
            expected = _brute_force(spec, event, ts_epoch, history.entries)
            got = compute_feature(spec, event, ts_epoch, history)
            assert got == expected and type(got) is type(expected), (spec.name, seq)
        history.append(HistoryEntry(seq=seq, ts_epoch=ts_epoch, event=event))


def test_timestamp_parsing() -> None:
    assert timestamp_to_epoch_seconds("2026-10-01T22:00:00+06:00") == 1790870400
    assert parse_dhaka_timestamp("2026-10-01T22:00:00+06:00").utcoffset().total_seconds() == 6 * 3600
    for bad in ("2026-02-30T22:00:00+06:00", "2026-10-01T24:00:00+06:00",
                "٢٠٢٦-10-01T22:00:00+06:00", "2026-10-01T22:00:00Z"):
        with pytest.raises(ValidationError):
            parse_dhaka_timestamp(bad)
