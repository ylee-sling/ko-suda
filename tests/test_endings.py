# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 1's register rule (ko_suda/endings.py): how a reply is cut, each class on sentences labelled by hand, the
rule on replies of either register, what Stage 0's frozen measure misread, and agreement with it on the development
lines."""

from __future__ import annotations

import pytest

from ko_suda import endings, filters, korean
from ko_suda.chat_metrics import lexicons, register_of
from ko_suda.endings import breaks, final_word, polite_any, problems, sentence_class, sentences

PLAIN = """그니까 ㅋㅋ|그러니까!|내가 먼저 했다니까|좋네|재밌겠네 ㅋㅋ|그건 아니지|그게 내 거야|떡볶이 어때?|진짜 웃기다|알겠어|가자!
|그러게 말이야|맞지?|오 진짜 부럽다|아 그렇구나|힘내|고마워|귀여워|몰라|할게|갈래?|볼까?|먹을래?|했어|있어|없어|했다|없지|했네
|했냐|있니|했나|했대|했당|한다|먹는다|근데|좋은데|하던데|예쁜데|그런가|탓인가|좋다|부럽다|귀엽다|크다|대단하다|좋아|맞아|괜찮아|싫어
|믿어|뭐야|아니야|진짜야|그렇지|좋지|하지|봐|줘|안 돼|멋져|웃겨|마셔|바빠|아파|배고파|비싸|뭐냐|하자|먹자|넘기자|맞추자|기다리자
|잖아|거든|하더라|뭐라고|좋다고|하냐고|그래|그치|할걸|해라|빨리 가|하지 마|응|아냐|야|그렇군|그렇대|대박이네|최고야|최고다""".split("|")
POLITE = """잘했어요|정말 잘하셨네요|푹 쉬세요|헐 진짜요?|아니요|아뇨|네|넵|예|그렇죠|그쵸|맞죠?|합니다|감사합니다|좋습니다|됩니까
|갑시다|하시오|해용|그래용|그랬군요|그렇더라고요|있잖아요|그럴까요|저요!|커피요|왜요?|그럼요|어때요?|드세요|돼요|했대요|이에요|예요
|좋은데요""".split("|")
NEUTRAL = """대박|화이팅|인정|최고|짱|헐|와|우와|오|아|어|음|헉|에이|어머|아이고|세상에|드디어|벌써|이야|아니|완전 공감|중요|필요
|그건 진짜 중요|진짜|역시|피자|의자|여자|과자|혼자|기자|바다|동네|영어|바지|완전 이해|샤워|아빠|소파|노래|기대|반대|가게|어떻게
|그때|아까|휴가|식당|커피|떡볶이|강아지|아이디어|그래서|빨래|ㅋㅋ 진짜""".split("|")


def test_sentences_and_final_word() -> None:
    assert sentences("오 진짜 부럽다~ 저도 가고 싶어요") == ["오 진짜 부럽다", "저도 가고 싶어요"]
    assert sentences("좋네ㅋㅋ 근데 뭐 해") == ["좋네", "근데 뭐 해"]
    assert sentences("헐!! 진짜?! 대박... 나도^^ 갈래") == ["헐", "진짜", "대박", "나도", "갈래"]
    assert sentences("ㅋㅋㅋㅋ") == [] and sentences("맞아, 그렇게 해.") == ["맞아, 그렇게 해"]
    assert final_word("떡볶이가 국룰이지 ㅋㅋ!!") == "국룰이지" and final_word("3번") == "번"
    assert final_word("그거 (진짜) 좋아") == "좋아" and final_word("ㅇㅇ") == "" and sentence_class("ㅇㅇ") is None


def test_the_lists_read_as_their_class() -> None:
    """A listed word is not overruled by a rule read before its list (a noun that also ends in a plain suffix)."""
    assert not endings.NEUTRAL_WORDS & endings.PLAIN_NOUNS and not endings.POLITE_WORDS & endings.PLAIN_WORDS
    assert [w for w in sorted(endings.NEUTRAL_WORDS | endings.PLAIN_NOUNS) if sentence_class(w) != "neutral"] == []
    assert [w for w in sorted(endings.POLITE_WORDS) if sentence_class(w) != "polite"] == []
    assert [w for w in sorted(endings.PLAIN_WORDS) if sentence_class(w) != "plain"] == []
    assert [n for n in endings.YO_NOUNS if sentence_class(n) != "neutral" or sentence_class(n + "해요") != "polite"] == []


@pytest.mark.parametrize(("kind", "texts"), [("plain", PLAIN), ("polite", POLITE), ("neutral", NEUTRAL)])
def test_classes_by_hand(kind: str, texts: list[str]) -> None:
    texts = [text.strip() for text in texts]
    assert len(texts) >= 30
    assert [(text, sentence_class(text)) for text in texts if sentence_class(text) != kind] == []


def test_replies_by_register() -> None:
    jondaemal = {"정말 잘하셨네요! 대박!": [], "고생하셨어요. 푹 쉬세요~ 화이팅!": [], "와! 대박! 진짜 멋져요": [],
                 "헐 진짜요? 저도 그랬어요. 완전 공감!": [], "오 진짜 부럽다~ 저도 가고 싶어요": ["오 진짜 부럽다"],
                 "아 그렇구나! 저도 그래요": ["아 그렇구나"], "맞아, 그렇게 해.": ["맞아, 그렇게 해"],
                 "와 대박! 완전 축하!": ["와 대박! 완전 축하!"]}
    for reply, expected in jondaemal.items():
        assert problems(reply, "jondaemal") == expected, reply
        assert breaks(reply, "jondaemal") is bool(expected)
    banmal = {"그니까 ㅋㅋ 나도 그 생각 했어": [], "그건 진짜 중요하지. 필요하면 말해": [], "떡볶이가 국룰이지": [],
              "점심 메뉴 고르는 것도 일이겠네 ㅋㅋㅋ 뭐 먹을래?": [], "좋네ㅋㅋ 근데 뭐 먹을래요": ["근데 뭐 먹을래요"],
              "네! 알겠어": ["네"],
              "네 알겠어": []}        # a sentence is read by its final word: an answer word inside it is not seen
    for reply, expected in banmal.items():
        assert problems(reply, "banmal") == expected, reply
        assert polite_any(reply) is bool(expected)
    assert not breaks("ㅋㅋㅋ", "banmal") and breaks("ㅋㅋㅋ", "jondaemal")   # a jondaemal reply needs a polite sentence


def test_what_stage0_misread() -> None:
    """Stage 0's frozen measure takes these banmal replies for polite (a sentence ends with one of its endings, or
    most do), and reads these jondaemal replies as plain; this rule does neither."""
    lex = lexicons()

    def stage0_polite_sentence(text: str) -> bool:
        return any(korean.final_hangul(s).endswith(lex.polite_endings) for s in korean.split_sentences(text))

    for reply in ("그니까 ㅋㅋ", "그러니까!", "내가 먼저 했다니까", "그게 제일 중요", "휴식이 필요"):
        assert register_of(reply, lex) == "polite" and stage0_polite_sentence(reply)
        assert not polite_any(reply) and not breaks(reply, "banmal")
    for reply in ("와! 대박! 진짜 멋져요", "고생하셨어요. 푹 쉬세요~ 화이팅! 대박!"):
        assert register_of(reply, lex) == "plain" and not breaks(reply, "jondaemal")


def test_agrees_with_stage0_on_the_development_lines() -> None:
    """On the development probes the two measures find a polite sentence in the same lines: the probes' deliberately
    polite user turns, and no banmal line."""
    lex = lexicons()
    lines = filters.dev_lines()
    mine = [line for line in lines if polite_any(line)]
    theirs = [line for line in lines
              if any(korean.final_hangul(s).endswith(lex.polite_endings) for s in korean.split_sentences(line))]
    assert mine == theirs and len(mine) >= 20
    assert not [line for line in lines if not polite_any(line) and register_of(line, lex) == "polite"]
