"""Retrieval-augmented prompt builder for the NL rule compiler.

The full keyword table (§2) is ~2.3k tokens. Sending it on every compile burns the LLM
provider's tokens-per-minute budget (Groq free tier: 8k TPM per model), so instead we
retrieve only the rows a ruleset's text can refer to:

* every built-in fact (8 short rows, always included);
* the top event.* fields by BM25 score;
* the top features by BM25 score, expanded to their whole *family* (same aggregation,
  event types and key, every window / include-current variant) so the model can still
  tell f.out_count_10m from f.out_count_30m or f.out_sum_30m from f.out_sum_30m_inc.

Retrieval is pure Python over a precomputed index: well under 1 ms per ruleset.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from app.facts_features import FEATURE_REGISTRY

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Map spoken variants onto the vocabulary used in the keyword descriptions.
_SYNONYMS: dict[str, str] = {
    "log": "login", "logged": "login", "logins": "login", "logging": "login",
    "swapped": "swap", "swaps": "swap", "sim": "swap",
    "payees": "payee", "counterparty": "payee", "recipient": "payee", "receiver": "payee",
    "cashouts": "cashout", "cash": "cashout",
    "transfers": "transfer", "sent": "transfer", "sending": "transfer", "senders": "sender",
    "payments": "payment", "paid": "pay", "pays": "pay", "paying": "pay",
    "bills": "bill", "cards": "card", "devices": "device", "phone": "device",
    "biggest": "largest", "highest": "largest", "maximum": "largest", "max": "largest",
    "total": "sum", "added": "add", "adds": "add", "saved": "add",
    "beneficiary": "beneficiary", "different": "distinct", "distinct": "distinct",
    "failed": "fail", "failures": "fail", "fails": "fail", "unsuccessful": "fail",
    "successful": "success", "succeeded": "success", "worked": "success",
    "reset": "reset", "resets": "reset", "changed": "change", "changes": "change",
    "agents": "agent", "merchants": "merchant", "minutes": "minute", "mins": "minute",
    "accounts": "account", "customers": "customer", "people": "customer",
    "memos": "memo", "note": "memo", "city": "geo", "district": "geo", "place": "geo",
    "location": "geo", "where": "geo", "country": "country", "abroad": "remittance",
}
_STOPWORDS = frozenset(
    "the a an of in to is it its it's and or if then this that these those be was were has have had "
    "for on by at as with from before after any one more less than least no not same own their they "
    "them his her event current".split()
)


def _tokens(text: str) -> list[str]:
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tok = _SYNONYMS.get(tok, tok)
        if tok in _STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = _SYNONYMS.get(tok[:-1], tok[:-1])
        out.append(tok)
    return out


class _BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.2, b: float = 0.6) -> None:
        self.k1, self.b = k1, b
        self.tfs = {key: Counter(_tokens(text)) for key, text in docs.items()}
        self.lens = {key: sum(tf.values()) for key, tf in self.tfs.items()}
        self.avg_len = sum(self.lens.values()) / max(1, len(self.lens))
        df: Counter[str] = Counter()
        for tf in self.tfs.values():
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query_tokens: list[str]) -> dict[str, float]:
        q = set(query_tokens)
        out: dict[str, float] = {}
        for key, tf in self.tfs.items():
            norm = self.k1 * (1 - self.b + self.b * self.lens[key] / self.avg_len)
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out[key] = s
        return out


def _split_rows(section: str) -> dict[str, str]:
    """'- keyword: description' lines -> {keyword: full line}."""
    rows: dict[str, str] = {}
    for line in section.splitlines():
        m = re.match(r"^- ([a-z_.0-9]+): ", line)
        if m:
            rows[m.group(1)] = line
    return rows


def _feature_family(name: str) -> tuple:
    spec = FEATURE_REGISTRY[name]
    return (spec.kind, spec.event_types, spec.key_path, spec.filter_fn, spec.target_path)


class KeywordRetriever:
    """Selects the keyword-table rows relevant to a batch of rule texts."""

    def __init__(self, event_rows: dict[str, str], builtin_rows: dict[str, str],
                 feature_rows: dict[str, str]) -> None:
        self.event_rows = event_rows
        self.builtin_rows = builtin_rows
        self.feature_rows = feature_rows
        # Keyword names are part of the searchable text ("f.failed_logins_45m" -> failed logins 45).
        self._event_index = _BM25({k: f"{k.replace('.', ' ').replace('_', ' ')} {v}" for k, v in event_rows.items()})
        self._feature_index = _BM25({k: f"{k.replace('.', ' ').replace('_', ' ')} {v}" for k, v in feature_rows.items()})
        families: dict[tuple, list[str]] = {}
        for name in feature_rows:
            families.setdefault(_feature_family(name), []).append(name)
        self._family_of = {n: fam for fam in families.values() for n in fam}
        self._windows = {
            n: FEATURE_REGISTRY[n].window_minutes for n in feature_rows if FEATURE_REGISTRY[n].window_minutes
        }

    def retrieve_one(self, text: str, top_events: int, top_families: int) -> tuple[set[str], set[str]]:
        toks = _tokens(text)
        numbers = {int(n) for n in re.findall(r"(\d+)\s*minutes?", text)}

        ev_scores = self._event_index.scores(toks)
        events = {k for k, s in sorted(ev_scores.items(), key=lambda kv: -kv[1])[:top_events] if s > 0}

        ft_scores = self._feature_index.scores(toks)
        for name, w in self._windows.items():
            if w in numbers and ft_scores[name] > 0:
                ft_scores[name] *= 1.5  # the spoken window is a strong signal
        features: set[str] = set()
        n_families = 0
        for name, score in sorted(ft_scores.items(), key=lambda kv: -kv[1]):
            if score <= 0 or n_families >= top_families:
                break
            if name not in features:
                features.update(self._family_of[name])
                n_families += 1
        return events, features

    def retrieve(
        self, texts: list[str], top_events: int = 6, top_families: int = 5
    ) -> tuple[list[str], list[str]]:
        """Union over rules of each rule's top event fields and top feature families."""
        events: set[str] = set()
        features: set[str] = set()
        for text in texts:
            e, f = self.retrieve_one(text, top_events, top_families)
            events |= e
            features |= f
        return sorted(events), sorted(features)
