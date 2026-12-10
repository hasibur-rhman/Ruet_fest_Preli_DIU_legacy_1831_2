"""Per-session isolated ordering, 1500ms gap timer, idempotency, and 409 conflict handling."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from app.ledger import BankLedger
from app.rule_compiler import CompilationFailedError, RuleCompiler
from app.rule_engine import CompiledRuleset
from app.validation import MONEY_TYPES


def canonical_serialize(obj: dict[str, Any]) -> str:
    """Serialize JSON object deterministically (key-order independent, strict types preserved)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@dataclass
class PendingSlot:
    """An out-of-order event waiting for an earlier seq or gap timeout."""

    event: dict[str, Any]
    canonical: str
    future: asyncio.Future[tuple[int, dict[str, Any]]]


@dataclass
class SessionState:
    """Completely isolated per-night state protected by an async lock."""

    session_id: str
    gap_timeout_ms: int
    ledger: BankLedger
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    next_seq: int = 1
    processed: dict[int, tuple[str, int, dict[str, Any]]] = field(default_factory=dict)
    skipped_seqs: set[int] = field(default_factory=set)
    pending: dict[int, PendingSlot] = field(default_factory=dict)
    gap_timer: asyncio.Task[None] | None = None
    gap_timer_token: int = 0


class SessionManager:
    """Manages isolated SessionState actors for all active and completed nights."""

    def __init__(self, compiler: RuleCompiler | None = None) -> None:
        self.compiler = compiler or RuleCompiler()
        self.sessions: dict[str, SessionState] = {}

    async def shutdown(self) -> None:
        """Cancel all pending gap timers and fail-safe clean up on server shutdown."""
        for session in self.sessions.values():
            async with session.lock:
                self._cancel_gap_timer(session)
                for slot in session.pending.values():
                    if not slot.future.done():
                        slot.future.cancel()
                session.pending.clear()

    def _cancel_gap_timer(self, session: SessionState) -> None:
        session.gap_timer_token += 1
        if session.gap_timer is not None and not session.gap_timer.done():
            session.gap_timer.cancel()
        session.gap_timer = None

    def _start_gap_timer(self, session: SessionState) -> None:
        if session.gap_timer is not None and not session.gap_timer.done():
            return
        session.gap_timer_token += 1
        token = session.gap_timer_token
        timeout_s = session.gap_timeout_ms / 1000.0
        session.gap_timer = asyncio.create_task(self._gap_timeout_worker(session, timeout_s, token))

    async def _gap_timeout_worker(
        self,
        session: SessionState,
        timeout_s: float,
        token: int,
    ) -> None:
        try:
            await asyncio.sleep(timeout_s)
        except asyncio.CancelledError:
            return

        async with session.lock:
            if session.gap_timer_token != token:
                return
            session.gap_timer = None
            if not session.pending:
                return

            min_seq = min(session.pending.keys())
            for s in range(session.next_seq, min_seq):
                session.skipped_seqs.add(s)
            session.next_seq = min_seq

            await self._drain_pending(session)
            if session.pending:
                self._start_gap_timer(session)

    async def _drain_pending(self, session: SessionState) -> None:
        while session.next_seq in session.pending:
            slot = session.pending.pop(session.next_seq)
            status, body = await self._execute_one(session, slot.event)
            session.processed[session.next_seq] = (slot.canonical, status, body)
            if not slot.future.done():
                slot.future.set_result((status, body))
            session.next_seq += 1

    async def _execute_one(
        self,
        session: SessionState,
        event: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        etype = event["type"]
        if etype in ("SESSION_START", "RULES_UPDATE"):
            ruleset_dict = (
                event["config"]["rules"] if etype == "SESSION_START" else event["rules"]
            )
            try:
                compiled = await self.compiler.compile_ruleset(ruleset_dict)
                session.ledger.ruleset = compiled
            except CompilationFailedError:
                return 422, {"error": "COMPILATION_FAILED"}

        body = session.ledger.apply_event(event)
        return 200, body

    @staticmethod
    def _create_session_from_start(event: dict[str, Any]) -> SessionState:
        cfg = event["config"]
        accounts = {acc["account_id"]: acc["balance"] for acc in cfg["accounts"]}
        rules_meta = cfg["rules"]
        default_obj = rules_meta["default"]
        fallback_ruleset = CompiledRuleset.from_rules(
            version=rules_meta["version"],
            default_decision=default_obj["decision"],
            default_reason=default_obj["reason"],
            rules=[],
        )
        ledger = BankLedger(
            accounts=accounts,
            hold_capacity_per_hour=cfg["hold_capacity_per_hour"],
            ruleset=fallback_ruleset,
        )
        return SessionState(
            session_id=event["session_id"],
            gap_timeout_ms=cfg["gap_timeout_ms"],
            ledger=ledger,
        )

    async def handle_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Route a schema-validated event through session checks, ordering, and execution."""
        session_id = event["session_id"]
        seq = event["seq"]
        etype = event["type"]

        session = self.sessions.get(session_id)
        if session is None:
            if etype != "SESSION_START":
                return 400, {"error": "UNKNOWN_SESSION"}
            session = self._create_session_from_start(event)
            self.sessions[session_id] = session

        wait_future: asyncio.Future[tuple[int, dict[str, Any]]] | None = None

        async with session.lock:
            # Pre-ordering account validation (400 must never consume seq or alter state)
            if etype in MONEY_TYPES:
                if event["account_id"] not in session.ledger.accounts:
                    return 400, {"error": "UNKNOWN_ACCOUNT"}
                if etype == "TRANSFER" and event["rail"] == "INTERNAL":
                    if event["counterparty"]["account_id"] not in session.ledger.accounts:
                        return 400, {"error": "UNKNOWN_ACCOUNT"}

            canon = canonical_serialize(event)

            # 1. Idempotency check against processed events
            if seq in session.processed:
                cached_canon, cached_status, cached_body = session.processed[seq]
                if canon == cached_canon:
                    return cached_status, cached_body
                return 409, {"error": "PAYLOAD_MISMATCH"}

            # 2. Stale / skipped sequence check
            if seq in session.skipped_seqs or seq < session.next_seq:
                return 409, {"error": "STALE_SEQ"}

            # 3. Currently buffered out-of-order check
            if seq in session.pending:
                slot = session.pending[seq]
                if canon == slot.canonical:
                    wait_future = slot.future
                else:
                    return 409, {"error": "PAYLOAD_MISMATCH"}

            # 4. In-order execution + drain loop
            elif seq == session.next_seq:
                self._cancel_gap_timer(session)
                status, body = await self._execute_one(session, event)
                session.processed[seq] = (canon, status, body)
                session.next_seq += 1

                await self._drain_pending(session)
                if session.pending:
                    self._start_gap_timer(session)
                return status, body

            # 5. Out-of-order buffering
            else:
                loop = asyncio.get_running_loop()
                wait_future = loop.create_future()
                session.pending[seq] = PendingSlot(
                    event=event,
                    canonical=canon,
                    future=wait_future,
                )
                self._start_gap_timer(session)

        assert wait_future is not None
        return await wait_future
