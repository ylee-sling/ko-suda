# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Korean text by code point (ko_suda/korean.py), against values worked out by hand."""

from __future__ import annotations

import unicodedata

from ko_suda import korean


def test_scripts_by_code_point() -> None:
    expected = {"가": "hangul", "힣": "hangul", "ㅋ": "jamo", "ㅠ": "jamo", "漢": "han", "あ": "kana", "カ": "kana",
                "a": "latin", "É": "latin", "я": "other", "ก": "other", "1": None, " ": None, "?": None, "😊": None,
                "~": None}
    assert {ch: korean.script_of(ch) for ch in expected} == expected


def test_profile_counts_each_script() -> None:
    profile = korean.script_profile("안녕 ㅋㅋ hello 你好 かな 123!")
    assert profile == {"hangul": 2, "jamo": 2, "han": 2, "kana": 2, "latin": 5, "other": 0, "letters": 13}


def test_syllables_and_words() -> None:
    assert korean.count_syllables("안녕 ㅋㅋ abc 123") == 2
    assert korean.count_words("오늘 뭐 해? ㅋㅋ ok 123") == 4
    assert korean.count_words("") == 0


def test_runs_are_cut_to_two() -> None:
    assert korean.collapse_runs("ㅋㅋㅋㅋㅋ 아아아 ab") == "ㅋㅋ 아아 ab"
    assert korean.collapse_runs("aaaa", keep=3) == "aaa"
    assert korean.collapse_runs("") == ""


def test_normal_form_drops_spaces_punctuation_and_symbols() -> None:
    laugh = unicodedata.normalize("NFKC", "ㅋㅋ")              # NFKC turns compatibility jamo into conjoining jamo
    assert korean.normalize("ㅋㅋㅋㅋ 진짜?! 😊 OK~") == laugh + "진짜ok"
    assert korean.normalize("ㅋㅋㅋㅋㅋㅋㅋ") == korean.normalize("ㅋㅋㅋ")       # a longer laugh is the same laugh
    assert korean.normalize("ｏｋ　！") == "ok"                    # full-width forms fold
    assert korean.normalize("... 😊 !!") == ""


def test_ngrams_and_jaccard() -> None:
    assert korean.char_ngrams("abcd") == ["abc", "bcd"]
    assert korean.char_ngrams("ab") == ["ab"]
    assert korean.char_ngrams("") == []
    assert korean.jaccard("abcd", "bcde") == 1 / 3               # {abc, bcd} and {bcd, cde}
    assert korean.jaccard("abcd", "abcd") == 1.0
    assert korean.jaccard("", "abcd") == 0.0
    assert korean.jaccard("ab", "ab") == 1.0                     # a short text is its own gram


def test_sentences_are_cut_at_punctuation_and_line_breaks() -> None:
    assert korean.split_sentences("안녕! 뭐 해? ㅋㅋ\n나는 집이야...") == ["안녕", "뭐 해", "ㅋㅋ", "나는 집이야"]
    assert korean.split_sentences("좋아 😊. 😊") == ["좋아 😊"]            # a piece without a letter is dropped
    assert korean.split_sentences("점심 뭐 먹지 고민되네") == ["점심 뭐 먹지 고민되네"]
    assert korean.split_sentences("3시. 7") == ["3시", "7"]
    assert korean.split_sentences("") == []


def test_final_hangul_skips_the_tail() -> None:
    assert korean.final_hangul("그랬어요 ㅋㅋ!!") == "랬어요"
    assert korean.final_hangul("버스 472") == "버스"
    assert korean.final_hangul("OK") == ""
    assert korean.final_hangul("좋아 lol") == ""
    assert korean.final_hangul("네", length=3) == "네"
