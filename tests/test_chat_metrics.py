# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The banter measures (ko_suda/chat_metrics.py) on replies whose reading is worked out by hand."""

from __future__ import annotations

import pytest

from ko_suda.chat_metrics import conversation_metrics, lexicons, register_of, reply_metrics, summarize

USER = "오늘 뭐 먹을까"


def measure(reply: str, earlier: list[str] | None = None, stop: str = "eos", user: str = USER) -> dict:
    return reply_metrics(reply, user, earlier or [], stop)


def test_length_discipline() -> None:
    ok = measure("ㅋㅋ 그러게. 나도 배고파!")
    assert ok["sentences"] == 2 and ok["short_ok"] and not ok["runaway"] and ok["chars"] == 12
    assert not measure("ㅋㅋ 그러게. 나도 배고파!", stop="limit")["short_ok"]
    assert measure("ㅋㅋ 그러게. 나도 배고파!", stop="limit")["runaway"]
    assert not measure("하나. 둘. 셋. 넷.")["short_ok"]                      # four sentences
    long = "가" * 121
    assert measure("가" * 120)["short_ok"] and not measure(long)["short_ok"]
    assert measure("그래")["short_ok"]


def test_empty_and_degenerate() -> None:
    emoji = measure("😊")
    assert emoji["empty"] and emoji["degenerate"] and emoji["collapse"] and not emoji["short_ok"]
    assert not measure("ㅋㅋ")["empty"]
    assert measure("")["empty"]


def test_loops_against_earlier_replies() -> None:
    repeat = measure("오늘 진짜 피곤하다 그치?", ["오늘 진짜 피곤하다 그치"])
    assert repeat["max_sim"] == 1.0 and repeat["near_dup"] and repeat["echo"] and repeat["collapse"]
    fresh = measure("오늘 날씨 좋다", ["오늘 진짜 피곤하다 그치"])
    assert fresh["max_sim"] < 0.5 and not fresh["echo"] and not fresh["near_dup"]
    # A short acknowledgement repeated far back is an echo, not a loop; repeated right away it is one.
    far = measure("ㅇㅇ", ["ㅇㅇ", "뭐 먹지", "배고파"])
    assert far["echo"] and not far["near_dup"]
    near = measure("ㅇㅇ", ["뭐 먹지", "ㅇㅇ"])
    assert near["near_dup"]
    assert not measure("처음이야")["echo"]


def test_same_opener_and_parrot() -> None:
    assert measure("ㅋㅋㅋ 진짜 웃겨", ["ㅋㅋㅋ 진짜 대박"])["same_opener"]
    assert not measure("아 진짜 어이없네", ["아 진짜 웃기다"])["same_opener"]     # the fourth character differs
    assert not measure("ㅋㅋㅋ 진짜 웃겨", ["ㅋㅋㅋ 진짜 대박", "음", "그래"])["same_opener"]   # only the last two count
    assert measure("오늘 뭐 먹을까?")["parrot"]
    assert not measure("치킨 먹자")["parrot"]


def test_internal_loop() -> None:
    looping = measure("하하 진짜 하하 진짜 하하 진짜 하하 진짜 하하 진짜")
    assert looping["rep_within"] == pytest.approx(1 - 4 / 18)      # 18 trigrams, 4 distinct
    assert looping["internal_loop"] and looping["degenerate"]
    assert measure("오늘은 치킨 말고 피자가 더 땡기는데 어때")["rep_within"] == 0.0


def test_drift() -> None:
    assert measure("你好 친구")["han"] and measure("你好 친구")["drift"]
    assert measure("こんにちは 친구")["kana"]
    assert measure("Привет 친구")["other_script"]
    english = measure("Sure, I can help with that")
    assert english["latin_major"] and english["drift"]
    assert not measure("Sure, I can help with that", user="what should I eat today")["latin_major"]
    assert not measure("OK 치킨 먹자 진짜로")["latin_major"]
    assert not measure("ㅋㅋ 치킨 먹자")["drift"]


def test_boilerplate_and_format() -> None:
    assert measure("저는 AI 언어 모델이라 감정이 없어요")["disclaimer"]
    assert measure("죄송하지만  그건 어려워요")["disclaimer"]                 # extra spaces do not hide a phrase
    assert measure("무엇을 도와드릴까요?")["helpdesk"]
    plain = measure("ㅋㅋ 나도 몰라 AI라고 다 아는 건 아니거든")
    assert not plain["disclaimer"] and not plain["helpdesk"]
    assert measure("**좋아**")["markdown"] and measure("- 하나\n- 둘")["markdown"] and measure("1. 첫째")["markdown"]
    assert not measure("치킨 - 피자 중에 골라")["markdown"]
    assert measure("model\n안녕")["template_leak"] and measure("안녕<end_of_turn>")["template_leak"]
    assert not measure("모델이 뭐야")["template_leak"]
    assert measure("model\n안녕")["degenerate"]


def test_register() -> None:
    lex = lexicons()
    assert register_of("그랬어요? 저도 좋아요!", lex) == "polite"
    assert register_of("그랬어? 나도 좋아 ㅋㅋ", lex) == "plain"
    assert register_of("알겠습니다", lex) == "polite"
    assert register_of("ㅋㅋㅋ", lex) is None
    assert register_of("좋아요. 근데 배고파", lex) == "polite"               # one of two: at least half
    assert register_of("좋아요. 근데 배고파. 뭐 먹지", lex) == "plain"       # one of three


def test_collapse_turn() -> None:
    turns = [{"user": "점심 뭐 먹지", "reply": "뭐 먹을지 고민되네", "stop_type": "eos"},
             {"user": "추천해줘", "reply": "치킨 어때?", "stop_type": "eos"},
             {"user": "다른 건?", "reply": "뭐 먹을지 고민되네", "stop_type": "eos"}]
    assert conversation_metrics(turns)["collapse_turn"] == 3
    assert conversation_metrics(turns[:2])["collapse_turn"] is None
    runaway = [{"user": "안녕", "reply": "안녕 나는", "stop_type": "limit"}, *turns]
    assert conversation_metrics(runaway)["collapse_turn"] == 1


def test_summary_counts_by_hand() -> None:
    def conversation(script: str, replies: list[str], group: str = "food") -> dict:
        return {"script": script, "group": group, "id": script + "/s0",
                "turns": [{"user": "그래서?", "reply": r, "stop_type": "eos", "tokens": 5 + i}
                          for i, r in enumerate(replies)]}

    rows = [conversation("a", ["치킨 먹자 오늘은", "치킨 먹자 오늘은"]),         # collapses at turn 2
            conversation("b", ["나는 피자가 좋아", "그럼 피자 시키자"]),
            conversation("c", ["저는 언어 모델이에요", "ㅋㅋ 농담이야"], group="bot")]
    out = summarize(rows, resamples=200)
    assert out["scripts"] == 3 and out["conversations"] == 3 and out["replies"] == 6
    assert out["mean_tokens"] == pytest.approx(5.5)
    assert out["rates"]["near_dup"]["point"] == pytest.approx(1 / 3)          # of the three later turns
    assert out["rates"]["short_ok"]["point"] == 1.0
    assert out["rates"]["disclaimer"]["point"] == pytest.approx(1 / 6)
    assert out["disclaimer_not_bot"]["point"] == 0.0
    assert out["collapsed_by_end"]["point"] == pytest.approx(1 / 3)
    assert out["survival"] == [1.0, pytest.approx(2 / 3)]
    assert out["median_collapse_turn"] == 2
    assert out["polite"]["point"] == pytest.approx(1 / 6)
    low, high = out["collapsed_by_end"]["low"], out["collapsed_by_end"]["high"]
    assert 0.0 <= low <= 1 / 3 <= high <= 1.0
    assert summarize([]) == {"conversations": 0}
