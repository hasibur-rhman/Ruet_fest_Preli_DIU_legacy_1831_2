#!/usr/bin/env python3
"""Live HTTPS smoke verifier for Night Watch API (health + Night 0 OOO replay + 30-request burst)."""

from __future__ import annotations

import asyncio
import copy
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "tests" / "Night_Watch_Night_0.json"


def _assert_matches(actual_status: int, actual_body: dict[str, Any], expected: dict[str, Any], seq: int) -> None:
    if actual_status != expected["status"]:
        raise AssertionError(f"seq {seq}: expected status {expected['status']}, got {actual_status}: {actual_body}")
    exp = expected["body"]
    for key in ("decision", "reason_codes", "matched_rules", "actions"):
        if actual_body.get(key) != exp.get(key):
            raise AssertionError(f"seq {seq}: mismatch on {key}: got {actual_body.get(key)!r}, expected {exp.get(key)!r}")
    if "balance_after" in exp and actual_body.get("balance_after") != exp["balance_after"]:
        raise AssertionError(
            f"seq {seq}: balance_after got {actual_body.get('balance_after')}, expected {exp['balance_after']}"
        )
    if "facts" in exp and actual_body.get("facts") != exp["facts"]:
        raise AssertionError(f"seq {seq}: facts got {actual_body.get('facts')}, expected {exp['facts']}")


async def verify_live(base_url: str) -> None:
    base_url = base_url.rstrip("/")
    night0 = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))

    async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
        # 1. Health check
        health = await client.get("/health")
        if health.status_code != 200 or health.json() != {"status": "ok"}:
            raise AssertionError(f"/health failed: {health.status_code} {health.text}")
        print("[PASS] GET /health -> 200 {'status': 'ok'}")

        # 2. Night 0 OOO replay with unique session_id
        n0_session = f"SMOKE-N0-{uuid.uuid4().hex[:8]}"
        deliveries = copy.deepcopy(night0["deliveries"])
        for d in deliveries:
            d["event"]["session_id"] = n0_session
        by_seq = {d["event"]["seq"]: d for d in deliveries}

        for seq in (1, 2):
            resp = await client.post("/decide", json=by_seq[seq]["event"])
            _assert_matches(resp.status_code, resp.json(), by_seq[seq], seq)

        async def post_delayed(seq: int, delay_s: float) -> tuple[int, httpx.Response]:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            return seq, await client.post("/decide", json=by_seq[seq]["event"])

        ooo_res = await asyncio.gather(post_delayed(4, 0.0), post_delayed(3, 0.03))
        for seq, resp in ooo_res:
            _assert_matches(resp.status_code, resp.json(), by_seq[seq], seq)

        for seq in (5, 6, 7):
            resp = await client.post("/decide", json=by_seq[seq]["event"])
            _assert_matches(resp.status_code, resp.json(), by_seq[seq], seq)

        print(f"[PASS] Night 0 OOO replay ({n0_session}) matched all 7 deliveries exactly")

        # 3. 30-request concurrency burst
        burst_session = f"SMOKE-BURST-{uuid.uuid4().hex[:8]}"
        start_ev = {
            "session_id": burst_session,
            "seq": 1,
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "type": "SESSION_START",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 1500,
                "accounts": [{"account_id": "A-100", "customer_id": "C-100", "balance": 10000}],
                "rules": {
                    "version": "R-1",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [],
                },
            },
        }
        r_start = await client.post("/decide", json=start_ev)
        if r_start.status_code != 200:
            raise AssertionError(f"Burst SESSION_START failed: {r_start.status_code} {r_start.text}")

        def make_bill(seq: int) -> dict[str, Any]:
            return {
                "session_id": burst_session,
                "seq": seq,
                "ts": f"2026-12-10T22:00:{seq:02d}+06:00",
                "received_at": f"2026-12-10T22:00:{seq:02d}+06:00",
                "type": "BILL_PAY",
                "customer": {
                    "id": "C-100",
                    "segment": "GENERAL",
                    "age_band": "26-35",
                    "account_age_days": 100,
                    "last_active_days": 1,
                    "avg_monthly_out": 10000,
                    "home_geo": "Dhaka",
                },
                "account_id": "A-100",
                "amount": 1000,
                "biller_category": "UTILITY",
            }

        seqs = list(range(2, 32))
        burst_resps = await asyncio.gather(*(client.post("/decide", json=make_bill(s)) for s in reversed(seqs)))
        by_s = {s: r.json() for s, r in zip(reversed(seqs), burst_resps)}
        for s in seqs:
            body = by_s[s]
            if s <= 11:
                assert body["decision"] == "APPROVE" and body["balance_after"] == 10000 - (s - 1) * 1000
            else:
                assert body["decision"] == "DECLINE" and body["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert body["balance_after"] == 0

        print(f"[PASS] 30-request concurrency burst ({burst_session}) serialized with zero overdrafts")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <BASE_URL>", file=sys.stderr)
        return 2
    asyncio.run(verify_live(sys.argv[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
