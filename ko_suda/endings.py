# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 1's register rule (docs/stage1.md, Section 5): whether a sentence ends politely (해요체, 하십시오체),
plainly (반말) or neither. Every rule is a fixed function of the text. Standard library only.

Stage 0's measure (``chat_metrics.register_of``) stays frozen and is still reported. It compares a sentence's last
syllables with a list of polite endings, so it also takes the banmal "그니까" (…니까) and the nouns "필요" and "중요"
(…요) for polite, and it has no notion of a plain ending. Stage 1's filter and gate G6 read this module instead (the
author's decision of 7 December 2026).

**Sentences** (``sentences``). A reply is cut at sentence punctuation, the tilde, the caret and runs of chat jamo, so
that "부럽다~ 저도 가고 싶어요" and "좋네ㅋㅋ 근데 뭐 해" are two sentences each. A sentence is read by its **final
word** (``final_word``): the run of Hangul syllables that ends it once trailing marks, digits, letters and jamo are
dropped. A sentence without a Hangul syllable is not read.

**A sentence's class** (``sentence_class``), decided in this order:

1. *neutral* if the final word is an interjection, an exclamation or an adverb that reads the same in both registers
   and would otherwise look plain (``NEUTRAL_WORDS``: 와, 우와, 아니, 이야, 드디어, 벌써, 대박, 화이팅...).
2. *polite* if it is an answer word (네, 넵, 예, 아뇨); or ends with 요 (not in the nouns of ``YO_NOUNS``: 중요,
   필요...), 죠, 그쵸 or 시오; or ends with 니다, 니까, 니당 or 시다 after a syllable whose final consonant is ㅂ
   (습니다, 합니까, 갑시다); or ends with the cute 용 after the syllable of a verb ending (해용, 그래용, 좋아용).
3. *plain* if it is a plain word (응, 아냐, 야, 해, 봐, 마...) or ends with a plain suffix (잖아, 거든, 구나, 거야,
   어때, 는데, 니까, 몰라...); or, unless it is one of the nouns and adverbs of ``PLAIN_NOUNS`` (바다, 동네, 영어,
   바지, 이해, 빨래...), ends with 어, 아, 다, 지, 네, 냐, 니, 나, 대, 군 or 당 after a final ㅆ or ㅄ (했어, 있다,
   없지, 했대); with 게, 래, 까 or 걸 after a final ㄹ (할게, 갈래, 볼까, 할걸); with 다, 데 or 가 after a final ㄴ
   (한다, 근데, 그런가); with 자 after the syllable of a verb (하자, 가자, 먹자; not 피자, 의자 or 기자); or with one
   of the syllables of ``PLAIN_LAST`` (다, 네, 어, 아, 야, 지, 해, 봐, 줘, 돼, 워...).
4. *neutral* otherwise: a noun, an adverb or an unfinished clause (최고, 피자, 그래서, 어떻게, 아까).

**A reply and its dialogue's register** (``breaks``): a reply of a banmal dialogue breaks it if any sentence is
polite; a reply of a jondaemal dialogue, if any sentence is plain or none is polite. Gate G6 counts the replies of
which any sentence is polite (``polite_any``).

What it cannot see: a quoted line (걔가 "네!" 하더라) is read as the speaker's own; a noun that is not listed and
ends like a plain ending is read as plain, and a plain ending it does not list as neutral.
"""

from __future__ import annotations

import re

__all__ = ["NEUTRAL_WORDS", "PLAIN_LAST", "PLAIN_NOUNS", "PLAIN_SUFFIXES", "PLAIN_WORDS", "POLITE_WORDS",
           "YO_NOUNS", "breaks", "final_word", "polite_any", "problems", "sentence_class", "sentences"]

_CUT = re.compile("[.!?…~。！？^\n]+|[ᄀ-ᇿㄱ-ㆎ]+")
_B, _BS, _SS, _N, _L = 17, 18, 20, 4, 8          # final consonants (jongseong indices): ㅂ ㅄ ㅆ ㄴ ㄹ

NEUTRAL_WORDS = frozenset((
    "아", "어", "오", "와", "우와", "와아", "오와", "우와아", "아아", "어어", "오오", "하아", "으아", "우아", "이야",
    "어라", "아니", "헐", "헉", "음", "흠", "앗", "엇", "엥", "에이", "어머", "어머나", "아이고", "어휴", "에휴",
    "세상에", "와우", "아하", "하하", "아싸", "앗싸", "대박", "화이팅", "파이팅", "인정", "최고", "짱", "드디어",
    "벌써", "이제야",
))
POLITE_WORDS = frozenset(("네", "넵", "넹", "옙", "예", "네네", "넵넵", "예예", "아뇨"))
YO_NOUNS = ("중요", "필요", "주요", "강요", "수요", "소요", "동요", "민요", "요요")
_CUTE = frozenset("어아해래에예네지세셔까나데게봐줘워와돼거")      # the syllable before a cute 용
PLAIN_WORDS = frozenset(("응", "웅", "엉", "으응", "어엉", "아냐", "야", "해", "봐", "줘", "돼", "가", "써", "켜",
                         "쳐", "펴", "춰", "둬", "꿔", "타", "마"))
PLAIN_SUFFIXES = (
    "잖아", "거든", "구나", "더라", "라고", "다고", "냐고", "자고", "거야", "이야", "뭐야", "니야", "어때", "그치",
    "그래", "저래", "이래", "는데", "은데", "던데", "는걸", "은걸", "니까", "힘내", "거니", "는군", "렇군", "좋군",
    "렇대", "좋대", "는대", "해라", "봐라", "거라", "어라", "몰라", "달라", "골라", "빨라",
)
PLAIN_LAST = "다네어아야지해봐줘돼져겨셔춰눠꿔둬뻐퍼써켜쳐껴펴워와빠파싸냐"
PLAIN_NOUNS = frozenset((
    "바다", "수다", "사이다", "레이다", "판다", "동네", "그네", "단가", "빨래", "몰래",
    "영어", "국어", "한국어", "외국어", "중국어", "일본어", "불어", "독어", "단어", "언어", "용어",
    "연어", "문어", "상어", "숭어", "고등어", "오징어", "광어", "장어", "전어", "잉어", "붕어", "인어",
    "아이디어", "미디어", "인테리어", "커리어", "투어", "레어", "아시아", "마니아", "마피아", "이탈리아", "치아",
    "분야", "파파야", "바지", "반바지", "편지", "휴지", "반지", "돼지", "강아지", "송아지", "망아지", "의지", "여지",
    "동지", "처지", "가지", "아버지", "할아버지", "메시지", "이미지", "페이지", "에너지", "소시지", "마사지",
    "패키지", "여행지", "관광지", "목적지", "휴양지", "이해", "오해", "피해", "손해", "방해", "올해", "새해",
    "화해", "견해", "동해", "서해", "남해", "파워", "타워", "샤워", "해피아워", "기와", "아빠", "오빠", "소파",
    "대파", "쪽파", "케냐", "점퍼", "래퍼", "범퍼",
))
_JA = frozenset("하가보먹놀쉬나시찍걷뛰웃참듣읽쓰치켜펴되오두주받잡찾알살열닫앉서자타사말들놓넣내티디러"
                "넘추키르리우꾸맞믿돕씻벗걸울끄뜨따덮눕접잊빼니귀기")     # the syllable before a plain 자
_JA_NOUNS = frozenset(("기자", "배우자", "팔자", "입자", "줄자"))


def _syllable(ch: str) -> bool:
    return 0xAC00 <= ord(ch) <= 0xD7A3


def _final_consonant(syllable: str) -> int:
    return (ord(syllable) - 0xAC00) % 28


def sentences(text: str) -> list[str]:
    """The pieces of ``text`` that the rule reads (module docstring), each holding a Hangul syllable."""
    return [piece.strip() for piece in _CUT.split(text) if any(_syllable(ch) for ch in piece)]


def final_word(sentence: str) -> str:
    """The run of Hangul syllables that ends ``sentence`` once trailing non-syllables are dropped."""
    end = len(sentence)
    while end and not _syllable(sentence[end - 1]):
        end -= 1
    start = end
    while start and _syllable(sentence[start - 1]):
        start -= 1
    return sentence[start:end]


def _polite(word: str) -> bool:
    if word in POLITE_WORDS:
        return True
    if word.endswith("요"):
        return not word.endswith(YO_NOUNS)
    if word.endswith(("죠", "그쵸", "시오")):
        return True
    if len(word) >= 3 and word[-2:] in ("니다", "니까", "니당", "시다") and _final_consonant(word[-3]) == _B:
        return True
    return len(word) >= 2 and word[-1] == "용" and word[-2] in _CUTE


def _plain(word: str) -> bool:
    if word in PLAIN_WORDS or word.endswith(PLAIN_SUFFIXES):
        return True
    if len(word) < 2 or word in PLAIN_NOUNS:
        return False
    last, before = word[-1], _final_consonant(word[-2])
    if before in (_SS, _BS) and last in "어아다지네냐니나대군당":
        return True
    if (before == _L and last in "게래까걸") or (before == _N and last in "다데가"):
        return True
    if last == "자":
        return word[-2] in _JA and word not in _JA_NOUNS
    return last in PLAIN_LAST


def sentence_class(sentence: str) -> str | None:
    """"polite", "plain" or "neutral" (module docstring); None if the sentence has no Hangul syllable."""
    word = final_word(sentence)
    if not word:
        return None
    if word in NEUTRAL_WORDS:
        return "neutral"
    if _polite(word):
        return "polite"
    return "plain" if _plain(word) else "neutral"


def problems(text: str, register: str) -> list[str]:
    """The sentences of a reply that break a dialogue of ``register`` ("banmal" or "jondaemal"); for a jondaemal
    reply with no polite sentence, the whole reply."""
    classes = [(piece, sentence_class(piece)) for piece in sentences(text)]
    if register == "banmal":
        return [piece for piece, kind in classes if kind == "polite"]
    plain = [piece for piece, kind in classes if kind == "plain"]
    if plain or any(kind == "polite" for _, kind in classes):
        return plain
    return [text.strip()]


def breaks(text: str, register: str) -> bool:
    """Whether a reply breaks its dialogue's register (module docstring)."""
    return bool(problems(text, register))


def polite_any(text: str) -> bool:
    """Whether any sentence of a reply ends politely (gate G6)."""
    return any(sentence_class(piece) == "polite" for piece in sentences(text))
