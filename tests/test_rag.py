"""RAG retrieval must offer every keyword the official Night 0 compilations use."""

from __future__ import annotations

import json
from pathlib import Path

from app.rule_compiler import ALL_KEYWORDS, SYSTEM_PROMPT, build_rag_prompt

NIGHT_0 = json.loads((Path(__file__).parent / "Night_Watch_Night_0.json").read_text(encoding="utf-8"))


def test_rag_prompt_offers_needed_keywords_and_is_smaller() -> None:
    r1 = NIGHT_0["deliveries"][0]["event"]["config"]["rules"]["rules"]
    r2 = NIGHT_0["deliveries"][4]["event"]["rules"]["rules"]
    for rules, needed in (
        (r1, {"f.mins_since_sim_swap", "counterparty.is_new", "event.amount", "f.out_count_10m"}),
        (r2, {"f.mins_since_sim_swap", "counterparty.is_new", "event.amount", "f.out_count_10m",
              "f.failed_logins_45m"}),
    ):
        prompt, offered = build_rag_prompt([r["text"] for r in rules])
        assert needed <= offered
        assert offered <= ALL_KEYWORDS
        assert len(prompt) < 0.7 * len(SYSTEM_PROMPT)
        # whole families are offered so windows can be told apart
        assert {"f.out_count_15m", "f.out_count_30m", "f.out_cnt_60m"} <= offered


def test_rag_family_expansion_keeps_include_current_variant() -> None:
    _, offered = build_rag_prompt(
        ["If the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) "
         "from the same account in the 30 minutes before this one, counting this one, is 90000 or more, "
         "hold it as mule activity, and keep checking the rest."]
    )
    assert {"f.out_sum_30m", "f.out_sum_30m_inc"} <= offered
