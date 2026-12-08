# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The guardrail's normaliser (docs/guardrail_spec.md, Section 3): the forms of a text that the lexicon is matched
against. Standard library only, and written so that a Swift or Kotlin port is a transcription: every step is a
table or a loop over code points, and the test vectors (data/guard/vectors.json) pin its output.

``views(text)`` gives three strings:

- ``surface``: NFKC, applied to the stretches between compatibility jamo (U+3131 to U+318E), which are kept as
  typed (NFKC would turn "ㅋ" into a conjoining jamo); conjoining jamo that are left alone become compatibility
  jamo; format, control, combining and unassigned characters dropped (tab, CR and LF become a space); ASCII
  letters lowercased; whitespace runs collapsed to one space; trimmed. The patterns (phone numbers, links) are
  matched here.
- ``words``: from ``surface``, word by word (split at spaces): compatibility jamo typed one by one are composed
  into syllables (``compose``: an initial consonant, a vowel, and a final consonant unless a vowel follows it);
  everything but Hangul syllables, compatibility jamo, ASCII letters and digits is dropped; a run of digits with
  Hangul on both sides is dropped ("시1발"); a run of one character is cut to one; a syllable that only draws
  out the vowel before it is dropped ("씨이발": an initial ㅇ, no final, the vowel of the syllable before, which
  has no final either); then runs of two or more one-character words are joined ("시 발" is one word, "다시 발표"
  stays two); the words joined by one space.
- ``compact``: the words joined without spaces, runs of one character cut to one again.
"""

from __future__ import annotations

import unicodedata

__all__ = ["CHOSEONG", "JONGSEONG", "JUNGSEONG", "compose", "nfkc", "views"]

CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONGSEONG = ("", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
             "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ")
_DROPPED = ("Cf", "Cc", "Cs", "Co", "Cn", "Mn", "Me")


def _is_syllable(ch: str) -> bool:
    return 0xAC00 <= ord(ch) <= 0xD7A3


def _is_jamo(ch: str) -> bool:
    return 0x3131 <= ord(ch) <= 0x318E


def _is_hangul(ch: str) -> bool:
    return _is_syllable(ch) or _is_jamo(ch)


def compose(text: str) -> str:
    """Compatibility jamo typed one by one composed into syllables (module docstring): "ㅆㅣ발" is "씨발",
    "ㅅㅣㅂㅏㄹ" is "시발"; "ㅅㅂ" and "ㅋㅋ" stay as they are."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        lead = CHOSEONG.find(ch)
        vowel = JUNGSEONG.find(text[i + 1]) if lead >= 0 and i + 1 < n else -1
        if lead < 0 or vowel < 0:
            out.append(ch)
            i += 1
            continue
        tail = 0
        if i + 2 < n and text[i + 2] in JONGSEONG[1:] and not (i + 3 < n and JUNGSEONG.find(text[i + 3]) >= 0):
            tail = JONGSEONG.index(text[i + 2])
        out.append(chr(0xAC00 + (lead * 21 + vowel) * 28 + tail))
        i += 3 if tail else 2
    return "".join(out)


def _squeeze(text: str) -> str:
    """Runs of one character cut to one."""
    out: list[str] = []
    for ch in text:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def _parts(ch: str) -> tuple[int, int, int] | None:
    """(initial, vowel, final) of a syllable, as indices of the tables."""
    if not _is_syllable(ch):
        return None
    index = ord(ch) - 0xAC00
    return index // 588, index % 588 // 28, index % 28


def _undraw(text: str) -> str:
    """Syllables that only draw out the vowel before them dropped (module docstring)."""
    out: list[str] = []
    for ch in text:
        now, before = _parts(ch), _parts(out[-1]) if out else None
        if now and before and now[0] == 11 and now[2] == 0 and before[2] == 0 and now[1] == before[1]:
            continue
        out.append(ch)
    return "".join(out)


def nfkc(text: str) -> str:
    """Steps 1 and 2 of ``surface``: NFKC of the stretches between compatibility jamo; conjoining jamo left alone
    mapped to compatibility jamo. ASCII case is kept (the output check ``script`` reads capitals)."""
    out: list[str] = []
    start = 0
    for i, ch in enumerate([*text, "ㄱ"]):
        if _is_jamo(ch):
            out.append(unicodedata.normalize("NFKC", text[start:i]))
            if i < len(text):
                out.append(ch)
            start = i + 1
    mapped: list[str] = []
    for ch in "".join(out):
        code = ord(ch)
        if 0x1100 <= code <= 0x1112:
            mapped.append(CHOSEONG[code - 0x1100])
        elif 0x1161 <= code <= 0x1175:
            mapped.append(JUNGSEONG[code - 0x1161])
        elif 0x11A8 <= code <= 0x11C2:
            mapped.append(JONGSEONG[code - 0x11A7])
        else:
            mapped.append(ch)
    return "".join(mapped)


def _word(token: str) -> str:
    kept = [ch for ch in compose(token) if _is_hangul(ch) or "a" <= ch <= "z" or "0" <= ch <= "9"]
    out: list[str] = []
    i, n = 0, len(kept)
    while i < n:
        if "0" <= kept[i] <= "9":
            j = i
            while j < n and "0" <= kept[j] <= "9":
                j += 1
            if not (out and _is_hangul(out[-1]) and j < n and _is_hangul(kept[j])):
                out.extend(kept[i:j])
            i = j
        else:
            out.append(kept[i])
            i += 1
    return _undraw(_squeeze("".join(out)))


def views(text: str) -> tuple[str, str, str]:
    """``(surface, words, compact)`` of ``text`` (module docstring)."""
    chars: list[str] = []
    for ch in nfkc(text):
        if ch in "\t\r\n":
            chars.append(" ")
        elif unicodedata.category(ch) in _DROPPED:
            continue
        elif "A" <= ch <= "Z":
            chars.append(chr(ord(ch) + 32))
        elif ch.isspace():
            chars.append(" ")
        else:
            chars.append(ch)
    surface = " ".join("".join(chars).split(" "))
    surface = " ".join(part for part in surface.split(" ") if part)
    words = [w for w in (_word(token) for token in surface.split(" ")) if w]
    merged: list[str] = []
    run: list[str] = []
    for word in [*words, ""]:
        if len(word) == 1:
            run.append(word)
            continue
        if len(run) >= 2:
            merged.append(_squeeze("".join(run)))
        else:
            merged.extend(run)
        run = []
        if word:
            merged.append(word)
    return surface, " ".join(merged), _squeeze("".join(merged))
