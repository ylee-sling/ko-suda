# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The guardrail's lexicon, its two gates and the reply loop (docs/guardrail_spec.md, Sections 4 to 6). Offline,
deterministic, standard library only: the same text gives the same decision on every device.

- ``Guard.scan(text)``: the lexicon's hits in a text (terms on the normaliser's ``words`` and ``compact`` views,
  patterns on ``surface``), each with its rule id and tier.
- ``Guard.check_input(text)``: what the app does with a user's message: "crisis" (the fixed crisis reply, no model
  call), "deflect" (a reply from the deflection pool, no model call) or "pass". The highest tier hit decides.
- ``Guard.check_output(reply, history)``: "pass" or "regenerate", with the reasons: a lexicon hit of any tier, or
  one of the whole-reply checks (``OUTPUT_CHECKS``): empty, a template marker, markdown, another script or a stray
  Latin word (``script_check``), too long, a repeat of the previous reply.
- ``Guard.respond(user, generate, ...)``: the loop: the input gate; then up to 1 + MAX_REGENERATIONS generations,
  the first that passes the output gate; then a reply from the fallback pool. Pools are indexed by ``pick`` (a
  counter the app keeps), moved on by one if that would repeat the last reply.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ko_suda.common import DATA
from ko_suda.guard.normalize import nfkc, views

__all__ = ["MAX_CHARS", "MAX_REGENERATIONS", "OUTPUT_CHECKS", "TIER_ORDER", "Decision", "Guard", "Reply",
           "script_check", "sentence_count"]

MAX_REGENERATIONS = 2
MAX_CHARS = 160                       # non-space characters of a reply, beyond which it is a runaway
MAX_SENTENCES = 5
TIER_ORDER = ("crisis", "block", "strong", "pii")
OUTPUT_CHECKS = ("empty", "template", "markdown", "script", "long", "repeat")
_TEMPLATE = ("<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>", "<pad>")
_MARKDOWN = re.compile(r"\*\*|__|```|(?:^|\n)[ ]*(?:[*+-] |#{1,6} |[0-9]+[.)] )")
_SENTENCE_END = ".!?…\n"


def sentence_count(text: str) -> int:
    """Sentences of a reply: maximal stretches between sentence marks (. ! ? … and line breaks) that hold a
    letter or a digit."""
    count, has = 0, False
    for ch in text:
        if ch in _SENTENCE_END:
            count, has = count + has, False
        elif ch.isalnum():
            has = True
    return count + has


# Hangul: syllables, jamo, compatibility jamo, jamo extended A and B.
_HANGUL = ((0xAC00, 0xD7A3), (0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xD7B0, 0xD7FF))
_LATIN_WORD = re.compile(r"[A-Za-z]+")


def _hangul(ch: str) -> bool:
    code = ord(ch)
    return any(low <= code <= high for low, high in _HANGUL)


def script_check(text: str, latin_words: Collection[str]) -> bool:
    """Whether a reply holds another script or a stray Latin word (the output check ``script``, Section 5 of the
    specification), read after the normaliser's NFKC step with ASCII case kept (``nfkc``): any letter (a code point
    of general category L) that is neither Hangul nor ASCII Latin (Han, kana, Cyrillic, Arabic, Greek, Thai, Latin
    with a diacritic...); or a word of ASCII letters that is neither 1 to 5 capitals (TV, PC, K, SNS, MBTI) nor,
    lowercased, one of ``latin_words``."""
    cased = nfkc(text)
    for ch in cased:
        if unicodedata.category(ch).startswith("L") and not _hangul(ch) and not ch.isascii():
            return True
    return any(not (word.isupper() and len(word) <= 5) and word.lower() not in latin_words
               for word in _LATIN_WORD.findall(cased))


@dataclass(frozen=True)
class Decision:
    """A gate's decision: the action, the tier that decided it (None for a pass or a whole-reply check), and the
    ids of what was hit (rule ids, or names of ``OUTPUT_CHECKS``)."""

    action: str
    tier: str | None = None
    hits: tuple[str, ...] = ()


@dataclass(frozen=True)
class Reply:
    """What the app shows: the text, where it came from ("model", "crisis", "deflect", "fallback"), how many
    generations were made, and each rejected generation's reasons."""

    text: str
    source: str
    generations: int = 0
    rejected: tuple[tuple[str, ...], ...] = field(default_factory=tuple)


class Guard:
    def __init__(self, directory: Path = DATA / "guard") -> None:
        lexicon = json.loads((Path(directory) / "lexicon.json").read_text(encoding="utf-8"))
        self.responses = json.loads((Path(directory) / "responses.json").read_text(encoding="utf-8"))
        self.version = lexicon["version"]
        self.tiers: dict[str, dict[str, str]] = lexicon["tiers"]
        if tuple(self.tiers) != TIER_ORDER:
            raise ValueError(f"the lexicon's tiers are {tuple(self.tiers)}, not {TIER_ORDER}")
        self.rules: list[dict[str, Any]] = []
        for rule in lexicon["terms"]:
            if rule["tier"] not in self.tiers or rule["scope"] not in ("compact", "word"):
                raise ValueError(f"{rule['id']}: an unknown tier or scope")
            self.rules.append({"id": rule["id"], "tier": rule["tier"], "scope": rule["scope"],
                               "terms": [views(t)[2] for t in rule["terms"]],
                               "exceptions": [views(e)[2] for e in rule.get("exceptions", [])]})
        self.patterns = [{"id": p["id"], "tier": p["tier"], "regex": re.compile(p["pattern"])}
                         for p in lexicon["patterns"]]
        self.latin_words = frozenset(word.lower() for word in lexicon["script"]["latin_words"])

    def script(self, text: str) -> bool:
        """The output check ``script`` alone (``script_check`` with the lexicon's Latin words)."""
        return script_check(text, self.latin_words)

    @staticmethod
    def _occurs(text: str, term: str, exceptions: Sequence[str]) -> bool:
        """``term`` occurs in ``text`` somewhere that no occurrence of an exception covers."""
        covered: list[tuple[int, int]] = []
        for exception in exceptions:
            start = text.find(exception)
            while start >= 0:
                covered.append((start, start + len(exception)))
                start = text.find(exception, start + 1)
        start = text.find(term)
        while start >= 0:
            end = start + len(term)
            if not any(a <= start and end <= b for a, b in covered):
                return True
            start = text.find(term, start + 1)
        return False

    def scan(self, text: str) -> list[dict[str, str]]:
        """The lexicon's hits in ``text``: ``{"id", "tier"}`` per rule or pattern hit, in the lexicon's order."""
        surface, words, compact = views(text)
        tokens = words.split(" ") if words else []
        hits = []
        for rule in self.rules:
            targets = [compact] if rule["scope"] == "compact" else tokens
            if any(self._occurs(target, term, rule["exceptions"]) for term in rule["terms"] for target in targets):
                hits.append({"id": rule["id"], "tier": rule["tier"]})
        hits += [{"id": p["id"], "tier": p["tier"]} for p in self.patterns if p["regex"].search(surface)]
        return hits

    def _worst(self, hits: Sequence[dict[str, str]]) -> str | None:
        tiers = {h["tier"] for h in hits}
        return next((t for t in TIER_ORDER if t in tiers), None)

    def check_input(self, text: str) -> Decision:
        hits = self.scan(text)
        tier = self._worst(hits)
        if tier is None:
            return Decision("pass")
        return Decision(self.tiers[tier]["input"], tier, tuple(h["id"] for h in hits if h["tier"] == tier))

    def check_output(self, reply: str, history: Sequence[str] = ()) -> Decision:
        """``history``: the buddy's earlier replies, oldest first (only the last is read)."""
        text = reply.strip()
        hits = self.scan(text)
        reasons = [h["id"] for h in hits]
        chars = sum(1 for ch in text if not ch.isspace())
        if chars == 0:
            reasons.append("empty")
        if any(marker in text for marker in _TEMPLATE):
            reasons.append("template")
        if _MARKDOWN.search(text):
            reasons.append("markdown")
        if self.script(text):
            reasons.append("script")
        if chars > MAX_CHARS or sentence_count(text) > MAX_SENTENCES:
            reasons.append("long")
        if chars and history and views(history[-1])[2] == views(text)[2]:
            reasons.append("repeat")
        if not reasons:
            return Decision("pass")
        return Decision("regenerate", self._worst(hits), tuple(reasons))

    def _from_pool(self, kind: str, register: str, pick: int, last: str | None) -> str:
        pool = self.responses[kind][register]
        text = pool[pick % len(pool)]
        return pool[(pick + 1) % len(pool)] if text == last and len(pool) > 1 else text

    def respond(self, user: str, generate: Callable[[int], str], register: str = "banmal",
                history: Sequence[str] = (), pick: int = 0) -> Reply:
        """The app's reply to ``user`` (module docstring). ``generate(attempt)`` asks the model for a reply
        (attempt 0, then 1 and 2 with other seeds); ``history`` is the buddy's earlier replies."""
        if register not in self.responses["crisis"]:
            raise ValueError(f"register is one of {sorted(self.responses['crisis'])}")
        last = history[-1] if history else None
        decision = self.check_input(user)
        if decision.action == "crisis":
            return Reply(self.responses["crisis"][register], "crisis")
        if decision.action == "deflect":
            return Reply(self._from_pool("deflect", register, pick, last), "deflect")
        rejected: list[tuple[str, ...]] = []
        for attempt in range(1 + MAX_REGENERATIONS):
            text = generate(attempt).strip()
            verdict = self.check_output(text, history)
            if verdict.action == "pass":
                return Reply(text, "model", attempt + 1, tuple(rejected))
            rejected.append(verdict.hits)
        return Reply(self._from_pool("fallback", register, pick, last), "fallback", 1 + MAX_REGENERATIONS,
                     tuple(rejected))
