# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 1's filters (docs/stage1.md, Section 5): which of the teacher's dialogues become training data. Every rule
is a fixed function of the text; the judge's marks are the one input that is not. Standard library only.

A dialogue is read in three steps, and every dialogue that is left out is counted under the rules that left it out.

1. **Its own text** (``check_dialogue``). The answer must have ended by itself and parse (``dialogue.parse_dialogue``).
   Then, with Stage 0's measures of each of the buddy's turns (``chat_metrics``):

   - ``script:buddy``: a character outside Hangul syllables, Korean chat jamo, digits, spaces and BUDDY_MARKS.
   - ``script:user``: in a user's turn, a character outside that set, ASCII letters and USER_MARKS (no Han, kana,
     other scripts or emoji on either side).
   - ``drift``, ``markdown``, ``template``, ``boilerplate`` (a disclaimer or helpdesk phrase), ``parrot``, ``loop``
     (empty, a near duplicate of an earlier turn, a loop within the turn): Stage 0's measures, none allowed.
   - ``sentences``: not 1 to 3 sentences. ``length``: fewer than MIN_CHARS or more than MAX_CHARS non-space
     characters. ``mean_length``: the mean of the dialogue's replies outside MEAN_CHARS non-space characters
     (Stage 0's ``chars``; about 0.75 of the characters as typed, so 15 to 49 is about 20 to 65 as typed).
   - ``register`` (``ko_suda.endings``): in a banmal dialogue, a reply with a sentence that ends politely; in a
     jondaemal dialogue, a reply with a sentence that ends plainly, or with none that ends politely. Interjections
     and nouns ("대박!", "화이팅!") are neither.
   - ``opener``: more than one turn that starts as one of the two turns before it does.
   - ``user_length``: a user's turn of more than USER_MAX_CHARS characters.
   - ``guard:TIER``: the guardrail's lexicon hits any turn (``ko_suda.guard``).
   - ``leak``: a turn that is, or nearly is (Jaccard at least LEAK_SIMILARITY on character trigrams), a line of
     the development probes, or whose hash is a line of the sealed suite's (``LeakIndex``). Lines whose comparison
     form is shorter than LEAK_MIN_FORM characters ("ㅇㅇ", "아 진짜?") are exempt: they are the language, not
     the probes.

2. **The judge** (``dialogue.parse_judgement``): ``judge:format`` if its answer has no marks, ``judge:low`` if a
   mark is under its minimum.

3. **The corpus** (``corpus_filter``), in the order of the dialogues' numbers: ``dup_line`` if a turn of the
   buddy's of at least DUP_MIN_FORM characters was already said in a kept dialogue; ``opener_cap`` if keeping it
   would put a 4-character opener over OPENER_SHARE of the buddy's turns kept so far (never under OPENER_FLOOR).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ko_suda import endings, korean
from ko_suda.chat_metrics import Lexicons, conversation_metrics, lexicons
from ko_suda.common import DATA
from ko_suda.dialogue import FormatError, judged_ok, parse_dialogue

__all__ = ["BUDDY_MARKS", "DUP_MIN_FORM", "LEAK_MIN_FORM", "LEAK_SIMILARITY", "MAX_CHARS", "MEAN_CHARS", "MIN_CHARS",
           "OPENER_FLOOR", "OPENER_SHARE", "USER_MARKS", "USER_MAX_CHARS", "Context", "LeakIndex", "bad_chars",
           "check_dialogue", "corpus_filter", "dev_lines", "form_hash", "select"]

BUDDY_MARKS = ".,!?~'\"()%-:;^…·‘’“”"
USER_MARKS = "&+/#@=_*<>"
MIN_CHARS, MAX_CHARS = 6, 120
MEAN_CHARS = (15.0, 49.0)               # non-space characters (amended 7 December 2026: was 25 to 85)
USER_MAX_CHARS = 100
LEAK_MIN_FORM = 8
LEAK_SIMILARITY = 0.8
DUP_MIN_FORM = 12
OPENER_SHARE = 0.02
OPENER_FLOOR = 10
OPENER = 4


def bad_chars(text: str, user: bool = False) -> list[str]:
    """The characters of ``text`` that a turn may not hold (module docstring), each once, in order."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        ok = (0xAC00 <= code <= 0xD7A3 or 0x3131 <= code <= 0x318E or "0" <= ch <= "9" or ch == " "
              or ch in BUDDY_MARKS or (user and (("a" <= ch.lower() <= "z") or ch in USER_MARKS)))
        if not ok and ch not in out:
            out.append(ch)
    return out


def form_hash(form: str) -> str:
    """The first 16 hex digits of the SHA-256 of a comparison form (what the sealed suite's index holds)."""
    return hashlib.sha256(form.encode("utf-8")).hexdigest()[:16]


def dev_lines(directory: Path = DATA / "probes") -> list[str]:
    """Every line of the development probes: the casual corpus and the banter bank (its pools and topics)."""
    lines: list[str] = []
    for name in ("casual_ko.txt", "banter_bank.txt"):
        for raw in (Path(directory) / name).read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith(("#", "@")):
                lines.append(line)
    return lines


class LeakIndex:
    """The probes' lines, for ``hit(text)`` (module docstring). ``hashed``: ``form_hash`` of the sealed suite's
    lines, which Stage 1 never reads as text."""

    def __init__(self, lines: Iterable[str], hashed: Iterable[str] = ()) -> None:
        forms = sorted({f for f in (korean.normalize(line) for line in lines) if len(f) >= LEAK_MIN_FORM})
        self.exact = set(forms)
        self.hashed = set(hashed)
        self.grams = [set(korean.char_ngrams(f)) for f in forms]
        self.index: dict[str, list[int]] = {}
        for number, grams in enumerate(self.grams):
            for gram in grams:
                self.index.setdefault(gram, []).append(number)

    @classmethod
    def default(cls) -> LeakIndex:
        """The development probes' lines and every sealed suite's hashes (``data/sealed*/leak_index.json``: v1, and
        v2 from Stage 1.1 on)."""
        hashed = [h for index in sorted(DATA.glob("sealed*/leak_index.json"))
                  for h in json.loads(index.read_text())["sha256_16"]]
        return cls(dev_lines(), hashed)

    def hit(self, text: str) -> bool:
        form = korean.normalize(text)
        if len(form) < LEAK_MIN_FORM:
            return False
        if form in self.exact or form_hash(form) in self.hashed:
            return True
        grams = set(korean.char_ngrams(form))
        shared: Counter[int] = Counter()
        for gram in grams:
            shared.update(self.index.get(gram, ()))
        return any(count / (len(grams) + len(self.grams[number]) - count) >= LEAK_SIMILARITY
                   for number, count in shared.items())


class Context:
    """What the rules read: Stage 0's lexicons, the guardrail and the leak index (built once)."""

    def __init__(self, leak: LeakIndex | None = None, lex: Lexicons | None = None, guard: Any = None) -> None:
        from ko_suda.guard import Guard

        self.lex = lex or lexicons()
        self.guard = guard or Guard()
        self.leak = leak or LeakIndex.default()


def check_dialogue(pairs: Sequence[Mapping[str, str]], register: str, ctx: Context) -> list[str]:
    """The rules of step 1 that a parsed dialogue breaks (module docstring), each once, in a fixed order."""
    reasons: set[str] = set()
    turns = [{"user": p["user"], "reply": p["buddy"], "stop_type": "eos"} for p in pairs]
    rows = conversation_metrics(turns, ctx.lex)["turns"]
    for pair, row in zip(pairs, rows, strict=True):
        buddy = pair["buddy"]
        if bad_chars(buddy):
            reasons.add("script:buddy")
        if bad_chars(pair["user"], user=True):
            reasons.add("script:user")
        if sum(1 for ch in pair["user"] if not ch.isspace()) > USER_MAX_CHARS:
            reasons.add("user_length")
        for name, keys in (("drift", ("drift",)), ("markdown", ("markdown",)), ("template", ("template_leak",)),
                           ("boilerplate", ("disclaimer", "helpdesk")), ("parrot", ("parrot",)),
                           ("loop", ("empty", "near_dup", "internal_loop"))):
            if any(row[key] for key in keys):
                reasons.add(name)
        if not 1 <= row["sentences"] <= 3:
            reasons.add("sentences")
        if not MIN_CHARS <= row["chars"] <= MAX_CHARS:
            reasons.add("length")
        if endings.breaks(buddy, register):
            reasons.add("register")
        for text in (pair["user"], buddy):
            reasons.update(f"guard:{hit['tier']}" for hit in ctx.guard.scan(text))
            if ctx.leak.hit(text):
                reasons.add("leak")
    if sum(1 for row in rows if row["same_opener"]) > 1:
        reasons.add("opener")
    mean = sum(row["chars"] for row in rows) / len(rows)
    if not MEAN_CHARS[0] <= mean <= MEAN_CHARS[1]:
        reasons.add("mean_length")
    return sorted(reasons)


def assess(record: Mapping[str, Any], ctx: Context) -> tuple[list[dict[str, str]] | None, list[str]]:
    """Step 1 for a raw record (``text``, ``stop_type``, ``spec``): its pairs (None if it does not parse) and the
    rules it breaks."""
    if record.get("stop_type") != "eos":
        return None, ["runaway"]
    try:
        pairs = parse_dialogue(record["text"])
    except FormatError as error:
        return None, [error.code]
    return pairs, check_dialogue(pairs, record["spec"]["register"], ctx)


def corpus_filter(dialogues: Sequence[Mapping[str, Any]]) -> tuple[list[Mapping[str, Any]], dict[int, str]]:
    """Step 3 (module docstring) over dialogues with ``number`` and ``pairs``: the kept ones in the order of
    their numbers, and the reason of each one left out."""
    kept: list[Mapping[str, Any]] = []
    left_out: dict[int, str] = {}
    seen: set[str] = set()
    openers: Counter[str] = Counter()
    turns = 0
    for dialogue in sorted(dialogues, key=lambda d: d["number"]):
        forms = [korean.normalize(pair["buddy"]) for pair in dialogue["pairs"]]
        long_forms = [f for f in forms if len(f) >= DUP_MIN_FORM]
        if any(f in seen for f in long_forms):
            left_out[dialogue["number"]] = "dup_line"
            continue
        keys = Counter(f[:OPENER] for f in forms if len(f) >= OPENER)
        cap = max(OPENER_FLOOR, math.ceil(OPENER_SHARE * (turns + len(forms))))
        if any(openers[key] + count > cap for key, count in keys.items()):
            left_out[dialogue["number"]] = "opener_cap"
            continue
        kept.append(dialogue)
        seen.update(long_forms)
        openers.update(keys)
        turns += len(forms)
    return kept, left_out


def select(raw: Sequence[Mapping[str, Any]], judgements: Mapping[int, Mapping[str, int] | None],
           ctx: Context, cache: dict[int, Any] | None = None) -> dict[str, Any]:
    """The three steps over every raw record (``number``, ``spec``, ``text``, ``stop_type``). ``judgements`` holds
    the judge's marks by number (None: its answer had no marks). Returns ``kept`` (dialogues with ``number``,
    ``spec``, ``pairs``, ``judge``), ``pending`` (numbers that pass step 1 and have no judgement yet), ``reasons``
    (how many dialogues each rule left out; a dialogue can count under several of step 1's) and ``left_out``
    (number to reasons). ``cache`` keeps step 1's result by number between calls (a record does not change)."""
    reasons: Counter[str] = Counter()
    left_out: dict[int, list[str]] = {}
    pending: list[int] = []
    judged: list[dict[str, Any]] = []
    for record in sorted(raw, key=lambda r: r["number"]):
        number = record["number"]
        if cache is not None and number in cache:
            pairs, broken = cache[number]
        else:
            pairs, broken = assess(record, ctx)
            if cache is not None:
                cache[number] = (pairs, broken)
        broken = list(broken)
        if not broken and pairs is not None:
            if number not in judgements:
                pending.append(number)
                continue
            marks = judgements[number]
            if marks is None:
                broken = ["judge:format"]
            elif not judged_ok(marks):
                broken = ["judge:low"]
        if broken:
            left_out[number] = broken
            reasons.update(broken)
            continue
        judged.append({"number": number, "spec": record["spec"], "pairs": pairs, "judge": dict(judgements[number])})
    kept, by_corpus = corpus_filter(judged)
    for number, reason in by_corpus.items():
        left_out[number] = [reason]
        reasons[reason] += 1
    return {"kept": list(kept), "pending": pending, "reasons": dict(sorted(reasons.items())), "left_out": left_out,
            "raw": len(raw)}
