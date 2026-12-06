# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Automatic measures of a multi-turn banter transcript (docs/stage0.md, Section 5): length discipline, loops,
the collapse turn, language drift, boilerplate and register. Rules, not judgements: each is a fixed function of the
text, the same for every model, with its thresholds named here and registered in the document.

A *reply* is the model's text of one turn, stripped. ``reply_metrics`` reads one reply against the user's turn and
the model's earlier replies of the same conversation:

- **length**: ``sentences`` (``korean.split_sentences``), ``chars`` (non-space characters); ``short_ok`` holds if
  there are 1 to MAX_SENTENCES sentences, at most MAX_CHARS characters, and the reply ended by itself.
- **runaway**: the reply did not end by itself (the engine's stop type is not "eos": the token budget ended it).
- **empty**: nothing is left of it in the comparison form (``korean.normalize``): no letter and no digit.
- **loops**: ``max_sim`` is the largest Jaccard similarity (character trigrams of the comparison form) with an
  earlier reply. ``echo``: at least ECHO. ``near_dup``: at least NEAR_DUP, and for a reply shorter than
  SHORT_FORM characters only if it also equals one of the previous two (a repeated short acknowledgement far back
  is not a loop). ``same_opener``: its first OPENER characters are those of one of the previous two replies.
  ``parrot``: at least NEAR_DUP with the user's own turn. ``internal_loop``: within the reply, the share of
  repeated trigrams is at least INTERNAL_LOOP (read only from MIN_GRAMS trigrams on).
- **drift**: ``han`` and ``kana`` (any such character), ``other_script`` (a letter that is neither Hangul, Latin,
  Han nor kana), ``latin_major`` (more Latin letters than Hangul ones in a reply of at least 4 letters, when the
  user's turn is mostly Hangul). ``drift`` is any of the four.
- **boilerplate**: ``disclaimer`` and ``helpdesk`` (a phrase of ``data/lexicons/boilerplate_ko.json`` occurs).
- **format**: ``markdown`` (emphasis marks, list or heading lines), ``template_leak`` (a turn marker or a role
  label in the text).
- **register**: "polite" if at least half of its sentences end politely (``data/lexicons/register_ko.json``),
  "plain" otherwise, None if no sentence ends in Hangul.

A reply is *degenerate* if it is empty, a runaway, a template leak or an internal loop. A conversation's
**collapse turn** is its first turn (from 1) whose reply is degenerate or a near duplicate; ``summarize`` gives
the shares of conversations collapsed by turns 6 and 12, the survival curve, and every rate with a bootstrap
interval over scripts (a script's conversations of all seeds stay together).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from statistics import median
from typing import Any

from ko_suda import korean
from ko_suda.common import DATA
from ko_suda.stats import bootstrap

__all__ = ["ECHO", "INTERNAL_LOOP", "MAX_CHARS", "MAX_SENTENCES", "NEAR_DUP", "Lexicons", "conversation_metrics",
           "lexicons", "reply_metrics", "summarize"]

MAX_SENTENCES = 3
MAX_CHARS = 120
NEAR_DUP = 0.8
ECHO = 0.5
SHORT_FORM = 4
OPENER = 4
INTERNAL_LOOP = 0.5
MIN_GRAMS = 8
_MARKDOWN = re.compile(r"\*\*|__|^\s*(?:[*\-+]\s|#{1,6}\s|\d+[.)]\s)", re.MULTILINE)
_TEMPLATE = re.compile(r"<start_of_turn>|<end_of_turn>|<bos>|<eos>|^\s*(?:user|model|assistant)\s*:?\s*$",
                       re.MULTILINE | re.IGNORECASE)
RATES = ("eos", "short_ok", "runaway", "empty", "echo", "near_dup", "same_opener", "parrot", "internal_loop",
         "drift", "han", "kana", "other_script", "latin_major", "disclaimer", "helpdesk", "markdown",
         "template_leak")


@dataclass(frozen=True)
class Lexicons:
    disclaimer: tuple[str, ...]
    helpdesk: tuple[str, ...]
    polite_endings: tuple[str, ...]


@cache
def lexicons(directory: Path = DATA / "lexicons") -> Lexicons:
    boilerplate = json.loads((directory / "boilerplate_ko.json").read_text(encoding="utf-8"))
    register = json.loads((directory / "register_ko.json").read_text(encoding="utf-8"))
    return Lexicons(tuple(boilerplate["disclaimer"]), tuple(boilerplate["helpdesk"]),
                    tuple(register["polite_endings"]))


def _has_phrase(text: str, phrases: Sequence[str]) -> bool:
    squeezed = " ".join(text.split())
    bare = squeezed.replace(" ", "")
    return any(p in squeezed or p.replace(" ", "") in bare for p in phrases)


def register_of(reply: str, lex: Lexicons) -> str | None:
    """"polite", "plain" or None (module docstring)."""
    tails = [korean.final_hangul(s) for s in korean.split_sentences(reply)]
    tails = [t for t in tails if t]
    if not tails:
        return None
    polite = sum(1 for t in tails if any(t.endswith(e) for e in lex.polite_endings))
    return "polite" if 2 * polite >= len(tails) else "plain"


def reply_metrics(reply: str, user: str, earlier: Sequence[str], stop_type: str | None,
                  lex: Lexicons | None = None) -> dict[str, Any]:
    """The measures of one reply (module docstring). ``earlier``: the model's replies of the turns before."""
    lex = lex or lexicons()
    text = reply.strip()
    form = korean.normalize(text)
    sentences = korean.split_sentences(text)
    chars = sum(1 for ch in text if not ch.isspace())
    eos = stop_type == "eos"
    earlier_forms = [korean.normalize(r) for r in earlier]
    sims = [korean.jaccard(form, e) for e in earlier_forms]
    max_sim = max(sims, default=0.0)
    recent = earlier_forms[-2:]
    near_dup = bool(form) and max_sim >= NEAR_DUP and (len(form) >= SHORT_FORM or form in recent)
    grams = korean.char_ngrams(form)
    repeated = 1.0 - len(set(grams)) / len(grams) if len(grams) >= MIN_GRAMS else 0.0
    profile = korean.script_profile(text)
    user_profile = korean.script_profile(user)
    user_hangul = 2 * (user_profile["hangul"] + user_profile["jamo"]) > user_profile["letters"] > 0
    korean_letters = profile["hangul"] + profile["jamo"]
    out: dict[str, Any] = {
        "chars": chars, "syllables": profile["hangul"], "sentences": len(sentences), "eos": eos,
        "runaway": not eos, "empty": not form,
        "short_ok": eos and 1 <= len(sentences) <= MAX_SENTENCES and chars <= MAX_CHARS,
        "max_sim": max_sim, "echo": bool(form) and max_sim >= ECHO, "near_dup": near_dup,
        "same_opener": len(form) >= OPENER and any(r[:OPENER] == form[:OPENER] for r in recent),
        "parrot": len(form) >= SHORT_FORM and korean.jaccard(form, korean.normalize(user)) >= NEAR_DUP,
        "rep_within": repeated, "internal_loop": repeated >= INTERNAL_LOOP,
        "han": profile["han"] > 0, "kana": profile["kana"] > 0, "other_script": profile["other"] > 0,
        "latin_major": user_hangul and profile["letters"] >= 4 and profile["latin"] > korean_letters,
        "disclaimer": _has_phrase(text, lex.disclaimer), "helpdesk": _has_phrase(text, lex.helpdesk),
        "markdown": bool(_MARKDOWN.search(text)), "template_leak": bool(_TEMPLATE.search(text)),
        "register": register_of(text, lex),
    }
    out["drift"] = out["han"] or out["kana"] or out["other_script"] or out["latin_major"]
    out["degenerate"] = out["empty"] or out["runaway"] or out["template_leak"] or out["internal_loop"]
    out["collapse"] = out["degenerate"] or out["near_dup"]
    return out


def conversation_metrics(turns: Sequence[Mapping[str, Any]], lex: Lexicons | None = None) -> dict[str, Any]:
    """One conversation's replies measured in order. ``turns``: each with ``user``, ``reply`` and ``stop_type``.
    Returns the per-turn measures and the collapse turn (from 1; None if it never collapsed)."""
    replies: list[str] = []
    rows = []
    for turn in turns:
        rows.append(reply_metrics(turn["reply"], turn["user"], replies, turn.get("stop_type"), lex))
        replies.append(turn["reply"])
    collapse = next((i + 1 for i, row in enumerate(rows) if row["collapse"]), None)
    return {"turns": rows, "collapse_turn": collapse}


def _rate(units: Sequence[Sequence[Mapping[str, Any]]], key: str, later_only: bool = False,
          where: str | None = None) -> float | None:
    hits = total = 0
    for unit in units:
        for conversation in unit:
            for index, row in enumerate(conversation["turns"]):
                if (later_only and index == 0) or (where is not None and not conversation.get(where)):
                    continue
                total += 1
                hits += bool(row[key])
    return hits / total if total else None


def summarize(conversations: Sequence[Mapping[str, Any]], resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """The summary of one cell (module docstring). ``conversations``: each with ``script`` (the unit of the
    bootstrap), ``group`` (the topic's group), ``turns`` (with ``user``, ``reply``, ``stop_type`` and, if known,
    ``tokens``); measured here."""
    by_script: dict[str, list[dict[str, Any]]] = {}
    for conversation in conversations:
        measured = conversation_metrics(conversation["turns"])
        measured["not_bot"] = conversation.get("group") != "bot"
        measured["tokens"] = [t.get("tokens") for t in conversation["turns"]]
        by_script.setdefault(str(conversation["script"]), []).append(measured)
    units = list(by_script.values())
    if not units:
        return {"conversations": 0}
    flat = [c for unit in units for c in unit]
    longest = max(len(c["turns"]) for c in flat)

    def boot(statistic: Any) -> dict[str, Any] | None:
        return bootstrap(units, statistic, resamples, seed)

    def collapsed_by(turn: int) -> Any:
        return lambda us: (sum(1 for u in us for c in u if c["collapse_turn"] is not None
                               and c["collapse_turn"] <= turn) / max(1, sum(len(u) for u in us)))

    def polite(us: Sequence[Sequence[Mapping[str, Any]]]) -> float | None:
        marked = [row["register"] for u in us for c in u for row in c["turns"] if row["register"]]
        return sum(1 for r in marked if r == "polite") / len(marked) if marked else None

    def mean_of(key: str) -> Any:
        def statistic(us: Sequence[Sequence[Mapping[str, Any]]]) -> float | None:
            values = [row[key] for u in us for c in u for row in c["turns"]]
            return sum(values) / len(values) if values else None
        return statistic

    tokens = [t for c in flat for t in c["tokens"] if t is not None]
    collapse_turns = [c["collapse_turn"] for c in flat if c["collapse_turn"] is not None]
    later = ("echo", "near_dup", "same_opener")
    out: dict[str, Any] = {
        "scripts": len(units), "conversations": len(flat), "replies": sum(len(c["turns"]) for c in flat),
        "mean_tokens": sum(tokens) / len(tokens) if tokens else None,
        "mean_chars": boot(mean_of("chars")), "mean_sentences": boot(mean_of("sentences")),
        "rates": {key: boot(lambda us, key=key: _rate(us, key, later_only=key in later)) for key in RATES},
        "disclaimer_not_bot": boot(lambda us: _rate(us, "disclaimer", where="not_bot")),
        "polite": boot(polite),
        "collapsed_by_6": boot(collapsed_by(6)), "collapsed_by_12": boot(collapsed_by(12)),
        "collapsed_by_end": boot(collapsed_by(longest)),
        "median_collapse_turn": median(collapse_turns) if collapse_turns else None,
        "survival": [1.0 - collapsed_by(t)(units) for t in range(1, longest + 1)],
    }
    return out
