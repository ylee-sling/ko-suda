# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Korean text by code point: scripts, syllables, sentences and the normal form the repetition measures compare.

Nothing here knows a word: every rule is a Unicode range or category, so that the measures of
``ko_suda.chat_metrics`` are the same for any model and any tokenizer.

- A *syllable* is a precomposed Hangul syllable (U+AC00 .. U+D7A3). *Jamo* are the compatibility letters that
  casual text types alone (U+3131 .. U+318E: the laughter and crying runs) and the conjoining blocks.
- ``normalize`` is the form two replies are compared in: NFKC, lower case, every space, punctuation mark, symbol
  (emoji included) and control character dropped, and a run of one character longer than two cut to two, so that
  a longer laugh is the same laugh.
- ``split_sentences`` cuts at sentence punctuation and line breaks and keeps the pieces that hold a letter or a
  digit. Casual Korean often has no punctuation: such a reply is one sentence, which is why the length rule of
  ``chat_metrics`` also caps the characters.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["char_ngrams", "collapse_runs", "count_syllables", "count_words", "final_hangul", "jaccard", "normalize",
           "script_of", "script_profile", "split_sentences"]

_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("hangul", ((0xAC00, 0xD7A3),)),
    ("jamo", ((0x3131, 0x318E), (0x1100, 0x11FF), (0xA960, 0xA97F), (0xD7B0, 0xD7FF), (0xFFA0, 0xFFDC))),
    ("han", ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x20000, 0x2A6DF))),
    ("kana", ((0x3041, 0x3096), (0x30A1, 0x30FA), (0x31F0, 0x31FF), (0xFF66, 0xFF9D))),
)
_SENTENCE_END = re.compile("[.!?…。！？\n]+")


def script_of(ch: str) -> str | None:
    """The script of one character: "hangul", "jamo", "han", "kana", "latin", "other" (any other letter), or None
    for what is not a letter (digits, spaces, punctuation, symbols)."""
    code = ord(ch)
    for name, ranges in _RANGES:
        for low, high in ranges:
            if low <= code <= high:
                return name
    if not unicodedata.category(ch).startswith("L"):
        return None
    return "latin" if code < 0x0250 else "other"


def script_profile(text: str) -> dict[str, int]:
    """How many characters of ``text`` belong to each script, and ``letters`` (their sum)."""
    counts = {"hangul": 0, "jamo": 0, "han": 0, "kana": 0, "latin": 0, "other": 0}
    for ch in text:
        script = script_of(ch)
        if script is not None:
            counts[script] += 1
    counts["letters"] = sum(counts.values())
    return counts


def count_syllables(text: str) -> int:
    return sum(1 for ch in text if 0xAC00 <= ord(ch) <= 0xD7A3)


def count_words(text: str) -> int:
    """Space-delimited words (eojeol) that hold at least one Hangul syllable or jamo."""
    return sum(1 for word in text.split() if any(script_of(ch) in ("hangul", "jamo") for ch in word))


def collapse_runs(text: str, keep: int = 2) -> str:
    """Runs of one character longer than ``keep`` cut to ``keep``."""
    out: list[str] = []
    run = 0
    for ch in text:
        run = run + 1 if out and out[-1] == ch else 1
        if run <= keep:
            out.append(ch)
    return "".join(out)


def normalize(text: str) -> str:
    """The comparison form of a reply (module docstring)."""
    folded = unicodedata.normalize("NFKC", text).lower()
    kept = "".join(ch for ch in folded if unicodedata.category(ch)[0] not in "ZPSC")
    return collapse_runs(kept)


def char_ngrams(text: str, n: int = 3) -> list[str]:
    """The character n-grams of ``text`` in order; a text shorter than n is its own single gram."""
    if not text:
        return []
    if len(text) < n:
        return [text]
    return [text[i:i + n] for i in range(len(text) - n + 1)]


def jaccard(a: str, b: str, n: int = 3) -> float:
    """The Jaccard similarity of two texts' sets of character n-grams (0 if either is empty)."""
    left, right = set(char_ngrams(a, n)), set(char_ngrams(b, n))
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def split_sentences(text: str) -> list[str]:
    """The sentences of ``text`` (module docstring)."""
    pieces = [piece.strip() for piece in _SENTENCE_END.split(text)]
    return [p for p in pieces if any(script_of(ch) is not None or ch.isdigit() for ch in p)]


def final_hangul(sentence: str, length: int = 3) -> str:
    """The last ``length`` Hangul syllables that end a sentence once its tail of non-letters and jamo (punctuation,
    emoji, spaces, digits, laughter) is dropped; empty if the sentence then ends with another script."""
    end = len(sentence)
    while end > 0 and script_of(sentence[end - 1]) in (None, "jamo"):
        end -= 1
    start = end
    while start > 0 and end - start < length and script_of(sentence[start - 1]) == "hangul":
        start -= 1
    return sentence[start:end]
