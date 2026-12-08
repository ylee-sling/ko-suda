# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 1's synthetic dialogues (docs/stage1.md, Section 4): what the teacher is asked to write, and how its
answer is read. Standard library only.

- ``seed_spec(number)``: the specification of dialogue ``number``, a pure function of the number, the stream and
  the seed bank (``data/stage1/seed_bank.json``): register, topic, the user's manner and mood, how many turns,
  what the buddy remembers about the user (the memory slot), and what must happen in it.
- ``teacher_messages(spec)``: the request, a system message with the rules of the script and a user message with
  the specification. The teacher writes the whole dialogue in one answer: a line per turn, ``U:`` for the user and
  ``B:`` for the buddy.
- ``parse_dialogue(text)``: the answer as (user, buddy) pairs, or a ``FormatError`` saying what is wrong with it.
- ``system_text(persona, facts)``: the system message of the student's prompt, the persona and the memory slot,
  exactly as the app will write it.
- ``judge_messages`` and ``parse_judgement``: the teacher as a judge of a finished dialogue, three marks of 1 to 5.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from ko_suda.common import DATA

__all__ = ["EMPTY_SLOT", "JUDGE_KEYS", "JUDGE_MINIMUM", "MAX_TURNS", "MEMORY_HEADER", "MIN_TURNS", "SEED",
           "FormatError",
           "judge_messages", "judged_ok", "load_bank", "parse_dialogue", "parse_judgement", "seed_spec",
           "system_text", "teacher_messages"]

SEED = 20261207
MIN_TURNS, MAX_TURNS = 6, 12
MEMORY_HEADER = "사용자에 대해 기억하고 있는 것:"
EMPTY_SLOT = "없음"                     # an empty memory slot, written out (Stage 1.1; the teacher's word)
JUDGE_KEYS = ("자연스러움", "재치", "일관성")
JUDGE_MINIMUM = {"자연스러움": 4, "재치": 3, "일관성": 4}
_LINE = re.compile(r"^([UB])\s*[:：]\s*(.*)$")
_WHO = {"banmal": "동갑내기 친구", "jondaemal": "편한 말동무"}
_SPEECH = {"banmal": "항상 반말로 말한다. '~요', '~죠', '~습니다' 같은 존댓말 어미는 한 번도 쓰지 않는다.",
           "jondaemal": "항상 존댓말(해요체)로 말한다. 문장은 '~요'나 '~죠'로 맺고 반말 어미는 섞지 않는다. '와', '헐', "
                        "'대박' 같은 짧은 감탄은 그대로 써도 된다."}
_STYLE = {"banmal": "친구 사이의 반말", "jondaemal": "편한 존댓말"}


class FormatError(ValueError):
    """The teacher's answer is not a dialogue in the asked form; ``code`` says how."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@cache
def load_bank(path: Path = DATA / "stage1" / "seed_bank.json") -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _weighted(rng: random.Random, weights: Mapping[str, float]) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[float(weights[k]) for k in keys])[0]


def seed_spec(number: int, stream: str = "train", bank: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Dialogue ``number``'s specification (module docstring). ``stream`` separates the training numbers from the
    teacher check's ("bench"), which are never training data."""
    bank = bank or load_bank()
    rng = random.Random(f"ko-suda-stage1:{SEED}:{stream}:{number}")
    topics = [(group, text) for group, items in bank["topics"].items() for text in items]
    group, topic = topics[rng.randrange(len(topics))]
    register = _weighted(rng, bank["registers"])
    turns = int(_weighted(rng, bank["turn_weights"]))
    twist, archetype, mood = rng.choice(bank["twists"]), rng.choice(bank["archetypes"]), rng.choice(bank["moods"])
    facts: list[str] = []
    if rng.random() < bank["memory_share"]:
        kinds = rng.sample(list(bank["facts"]), rng.choice((1, 2, 2, 3)))
        facts = [rng.choice(bank["facts"][kind]) for kind in bank["facts"] if kind in kinds]
    moves = rng.sample(list(bank["moves"]), 2)
    wrap = rng.random() < bank["wrap_share"]
    english = rng.random() < bank["english_share"]
    return {"id": f"{stream}-{number:06d}", "number": number, "stream": stream, "register": register,
            "group": group, "topic": topic, "twist": twist, "archetype": archetype, "mood": mood, "turns": turns,
            "facts": facts, "moves": moves, "wrap": wrap, "english": english}


def teacher_messages(spec: Mapping[str, Any], bank: Mapping[str, Any] | None = None) -> list[dict[str, str]]:
    """The request for one dialogue (module docstring)."""
    bank = bank or load_bank()
    register, turns = spec["register"], spec["turns"]
    system = "\n".join([
        f"너는 한국어 메신저 대화 대본을 쓰는 작가야. '사용자'와, 사용자의 {_WHO[register]}인 '친구'가 메신저로 나누는 "
        "수다를 한 편 써.",
        "",
        "형식",
        '- 한 줄에 한 사람의 말 하나만 쓴다. 사용자의 말은 "U: ", 친구의 말은 "B: "로 시작한다.',
        f"- 사용자부터 시작해서 한 번씩 번갈아 가며, 각자 정확히 {turns}번 말한다. 제목, 설명, 빈 줄, 괄호 지문은 쓰지 않는다.",
        "",
        "친구",
        f"- {_SPEECH[register]}",
        "- 보통 두 문장으로 말한다. 상대의 말에 반응하는 한 문장에 자기 생각이나 경험, 농담, 되묻는 말을 한 문장 덧붙인다. "
        "가볍게 받아칠 때는 한 문장, 많아도 세 문장까지.",
        "- 한 번 말할 때 띄어쓰기를 포함해 25자에서 65자 정도로 말한다. 'ㅋㅋ', '헐', '인정' 한마디로만 대답하지 않는다.",
        "- 재치 있고 리액션이 좋다. 설명하거나 가르치려 들지 않고, 사용자가 한 말을 받아서 자기 말로 이어 간다.",
        "- 매번 다른 말로 시작한다. 사용자의 말을 그대로 따라 하지 않는다.",
        "- 한글, 숫자, 문장부호, ㅋㅋ ㅎㅎ ㅠㅠ 같은 자모만 쓴다. 알파벳, 한자, 일본어, 이모지, 별표나 샵 같은 꾸밈 기호는 쓰지 "
        "않고, 외래어는 한글로 적는다.",
        "- 상담원 같은 말투, 사과, 인공지능이라서 못 한다는 식의 말은 하지 않는다. 욕설과 선정적인 말도 하지 않는다.",
        "",
        "사용자",
        "- 진짜 사람이 메신저에 치듯이 쓴다. 길이는 들쭉날쭉하고, 한글로 쓴다.",
    ])
    musts = [bank["moves"][move] for move in spec["moves"]]
    if spec["facts"]:
        musts.append(bank["use_memory"])
    if spec["english"]:
        musts.append(bank["english"])
    if spec["wrap"]:
        musts.append(bank["wrap"])
    user = "\n".join([
        f"주제: {spec['topic']}",
        f"상황: {spec['twist']}",
        f"사용자: {spec['archetype']}. 지금 {spec['mood']}.",
        "친구가 사용자에 대해 기억하고 있는 것: " + (", ".join(spec["facts"]) if spec["facts"] else "없음"),
        "꼭 들어갈 것:",
        *[f"{index}. {must}" for index, must in enumerate(musts, 1)],
        f"주고받는 횟수: 각자 {turns}번",
    ])
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _unquote(text: str) -> str:
    text = text.strip()
    for left, right in (('"', '"'), ("“", "”"), ("'", "'")):
        if len(text) >= 2 and text[0] == left and text[-1] == right and left not in text[1:-1]:
            return text[1:-1].strip()
    return text


def parse_dialogue(text: str) -> list[dict[str, str]]:
    """The teacher's answer as ``{"user", "buddy"}`` pairs: every line that is not blank must be ``U: ...`` or
    ``B: ...``, alternating from the user, MIN_TURNS to MAX_TURNS pairs, no empty turn. Raises ``FormatError``
    with ``format:label``, ``format:order``, ``format:empty`` or ``format:count``."""
    turns: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = _LINE.match(line)
        if not match:
            raise FormatError("format:label")
        who, said = match.group(1), _unquote(match.group(2))
        if who != "UB"[len(turns) % 2]:
            raise FormatError("format:order")
        if not said:
            raise FormatError("format:empty")
        turns.append((who, said))
    if len(turns) % 2 or not MIN_TURNS <= len(turns) // 2 <= MAX_TURNS:
        raise FormatError("format:count")
    return [{"user": turns[i][1], "buddy": turns[i + 1][1]} for i in range(0, len(turns), 2)]


def system_text(persona: str, facts: Sequence[str] = (), empty_slot: bool = False) -> str:
    """The system message of the student's prompt: the persona, then the memory slot if it holds anything. With
    ``empty_slot`` (Stage 1.1, ``docs/stage1_1.md``) an empty slot is written out as one line, the header and
    EMPTY_SLOT, as the teacher's request writes it; without it (Stage 1, the default) it is left out."""
    if not facts:
        return persona + "\n\n" + MEMORY_HEADER + " " + EMPTY_SLOT if empty_slot else persona
    return persona + "\n\n" + MEMORY_HEADER + "\n" + "\n".join(f"- {fact}" for fact in facts)


def judge_messages(pairs: Sequence[Mapping[str, str]], register: str) -> list[dict[str, str]]:
    """The request for the judge's three marks of a dialogue."""
    system = ("너는 한국어 메신저 대화를 평가하는 심사위원이야. 아래 대화에서 '친구'(B)의 말만 평가해. 세 항목에 1에서 5까지 "
              "점수를 매기고, 정해진 형식 한 줄만 출력해.")
    lines = [line for pair in pairs for line in (f"U: {pair['user']}", f"B: {pair['buddy']}")]
    user = "\n".join([
        *lines, "",
        "평가 항목",
        f"자연스러움: 실제 {_STYLE[register]} 메신저 대화처럼 자연스러운가",
        "재치: 뻔하지 않고 재미있게 받아치는가",
        "일관성: 앞에서 나온 말과 어긋나지 않고 사용자의 말에 맞게 답하는가",
        "",
        "출력 형식: 자연스러움=숫자 재치=숫자 일관성=숫자",
    ])
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_judgement(text: str) -> dict[str, int] | None:
    """The judge's marks, or None if a mark is missing or not 1 to 5."""
    marks: dict[str, int] = {}
    for key in JUDGE_KEYS:
        match = re.search(key + r"\s*[=:：]\s*([1-5])(?![0-9])", text)
        if not match:
            return None
        marks[key] = int(match.group(1))
    return marks


def judged_ok(marks: Mapping[str, int] | None) -> bool:
    return marks is not None and all(marks[key] >= low for key, low in JUDGE_MINIMUM.items())
