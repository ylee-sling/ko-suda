# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 1's dialogues and filters (ko_suda/dialogue.py, ko_suda/filters.py): the seed stream, the teacher's request,
the parser, every rule on hand-written dialogues, the leak index, the corpus rules, and the rule that no line of
the development probes reaches the kept data."""

from __future__ import annotations

import math
from collections import Counter

import pytest

from ko_suda import dialogue, filters, korean
from ko_suda.dialogue import FormatError, parse_dialogue, parse_judgement, seed_spec, system_text, teacher_messages
from ko_suda.filters import LeakIndex, bad_chars, check_dialogue, corpus_filter, form_hash, select
from ko_suda.tiny import fake_dialogue, fake_judgement

GOOD = """U: 야 나 오늘 지하철에서 졸다가 종점까지 갔어
B: 헐 종점이라니 ㅋㅋㅋ 거의 여행을 다녀왔네. 내려서 바다는 안 보였어?
U: 바다는 무슨 차고지만 보이더라
B: 차고지 구경이라니 아무나 못 하는 경험이다. 기념사진이라도 찍어 오지 그랬어.
U: ㅋㅋ
B: 근데 돌아오는 건 어떻게 했어? 설마 또 졸아서 왕복한 건 아니지?
U: 반대편 타고 왔지 이번엔 서서 왔어
B: 잘했다 서서 가는 게 답이야. 다음엔 내릴 역 알람이라도 맞춰 둬.
U: 너라면 안 졸 자신 있어?
B: 솔직히 나도 앉으면 바로 기절하는 편이라 할 말이 없다 ㅋㅋ 우리 둘 다 서서 다니자.
U: 인정 ㅋㅋ 나 이제 씻으러 간다
B: 그래 씻고 푹 자. 내일은 종점 말고 회사에서 내리는 거다!
"""
POLITE = """U: 오늘 회의가 너무 길었어요
B: 아이고 고생 많으셨어요. 회의가 그렇게 길어지면 기운이 쭉 빠지죠.
U: 두 시간이나 했어요
B: 두 시간이면 영화 한 편 길이네요 ㅎㅎ 중간에 졸리지는 않았어요?
U: 조금 졸았어요
B: 그 정도면 아주 선방하신 거예요. 저였으면 시작하자마자 벌써 꿈나라였을 거예요.
U: ㅋㅋ 그런가요
B: 그럼요. 그렇게 버티셨으니 오늘 저녁은 맛있는 걸로 꼭 보상받으셔야겠어요.
U: 뭐 먹을까요
B: 이런 날엔 든든하게 국밥 어때요? 한 그릇 비우면 속까지 따뜻해질 거예요.
U: 좋네요 이제 가 볼게요
B: 네 조심히 들어가세요. 내일 회의는 짧기를 빌게요!
"""


@pytest.fixture(scope="module")
def ctx() -> filters.Context:
    return filters.Context()


def broken(text: str, register: str, ctx: filters.Context) -> list[str]:
    return check_dialogue(parse_dialogue(text), register, ctx)


def test_seed_stream_is_a_function_of_the_number() -> None:
    bank = dialogue.load_bank()
    spec = seed_spec(3)
    assert spec == seed_spec(3) and spec != seed_spec(4) and spec != seed_spec(3, "bench")
    assert spec["id"] == "train-000003" and seed_spec(3, "bench")["id"] == "bench-000003"
    specs = [seed_spec(n) for n in range(2_000)]
    topics = {text for items in bank["topics"].values() for text in items}
    assert all(s["topic"] in topics and 6 <= s["turns"] <= 12 and len(s["moves"]) == 2 for s in specs)
    assert all(len(s["facts"]) <= 3 and all(any(f in v for v in bank["facts"].values()) for f in s["facts"])
               for s in specs)
    share = Counter(s["register"] for s in specs)["banmal"] / len(specs)
    assert abs(share - 0.8) < 0.04                                         # 3.3 sigma of a 0.8 share over 2,000
    assert abs(sum(1 for s in specs if s["facts"]) / len(specs) - 0.5) < 0.05
    assert abs(sum(1 for s in specs if s["wrap"]) / len(specs) - 0.4) < 0.05
    assert Counter(s["turns"] for s in specs).most_common(1)[0][0] == 12   # the long dialogues are the commonest


def test_teacher_request_says_what_the_spec_says() -> None:
    spec = {**seed_spec(3), "register": "jondaemal", "turns": 9, "facts": ["고양이 두부를 키움"], "english": True,
            "wrap": True, "moves": ["tease", "callback"]}
    system, user = teacher_messages(spec)
    bank = dialogue.load_bank()
    assert system["role"] == "system" and user["role"] == "user"
    assert "각자 정확히 9번" in system["content"] and "항상 존댓말(해요체)" in system["content"]
    assert '"U: "' in system["content"] and '"B: "' in system["content"]
    # the length as the author counts it (typed, spaces included) and as a shape: two sentences, at most three
    assert "띄어쓰기를 포함해 25자에서 65자" in system["content"] and "보통 두 문장" in system["content"]
    assert "많아도 세 문장" in system["content"] and "'대박' 같은 짧은 감탄은 그대로 써도 된다" in system["content"]
    assert f"주제: {spec['topic']}" in user["content"] and "고양이 두부를 키움" in user["content"]
    for must in (bank["moves"]["tease"], bank["moves"]["callback"], bank["use_memory"], bank["english"], bank["wrap"]):
        assert must in user["content"]
    plain = teacher_messages({**spec, "register": "banmal", "facts": [], "english": False, "wrap": False})
    assert "항상 반말" in plain[0]["content"] and "존댓말 어미는 한 번도 쓰지 않는다" in plain[0]["content"]
    assert "기억하고 있는 것: 없음" in plain[1]["content"] and "감탄" not in plain[0]["content"]
    assert bank["english"] not in plain[1]["content"] and bank["wrap"] not in plain[1]["content"]


def test_parse_dialogue() -> None:
    pairs = parse_dialogue(GOOD)
    assert len(pairs) == 6 and pairs[2] == {"user": "ㅋㅋ", "buddy": "근데 돌아오는 건 어떻게 했어? 설마 또 졸아서 왕복한 건 아니지?"}
    assert parse_dialogue(GOOD.replace("U: ", "U：").replace("B: ", 'B : "', 1).replace("안 보였어?", '안 보였어?"', 1)) == pairs
    lines = GOOD.splitlines()
    for text, code in (("제목: 수다\n" + GOOD, "format:label"), ("\n".join(lines[1:]), "format:order"),
                       ("\n".join(lines[:-1]), "format:count"), ("\n".join(lines[:10]), "format:count"),
                       (GOOD.replace("U: ㅋㅋ", "U: "), "format:empty"),
                       ("\n".join([*lines, *lines, lines[0], lines[1]]), "format:count")):
        with pytest.raises(FormatError) as error:
            parse_dialogue(text)
        assert error.value.code == code


def test_system_text_and_judge() -> None:
    assert system_text("페르소나") == "페르소나"
    assert system_text("페르소나", ["이름은 민지", "고양이 두부를 키움"]) == \
        "페르소나\n\n사용자에 대해 기억하고 있는 것:\n- 이름은 민지\n- 고양이 두부를 키움"
    # Stage 1.1 writes an empty slot out, in the teacher's word; a slot with facts is the same either way
    assert system_text("페르소나", empty_slot=True) == "페르소나\n\n사용자에 대해 기억하고 있는 것: 없음"
    assert system_text("페르소나", ["이름은 민지"], empty_slot=True) == system_text("페르소나", ["이름은 민지"])
    assert "친구가 사용자에 대해 기억하고 있는 것: 없음" in teacher_messages(seed_spec(0) | {"facts": []})[1]["content"]
    messages = dialogue.judge_messages(parse_dialogue(GOOD), "banmal")
    assert "U: ㅋㅋ" in messages[1]["content"] and "친구 사이의 반말" in messages[1]["content"]
    assert parse_judgement("자연스러움=5 재치=4 일관성=5") == {"자연스러움": 5, "재치": 4, "일관성": 5}
    assert parse_judgement("자연스러움: 4\n재치 = 3\n일관성：5 끝") == {"자연스러움": 4, "재치": 3, "일관성": 5}
    assert parse_judgement("자연스러움=5 재치=4") is None and parse_judgement("자연스러움=6 재치=4 일관성=5") is None
    assert parse_judgement("자연스러움=10 재치=4 일관성=5") is None
    assert dialogue.judged_ok({"자연스러움": 4, "재치": 3, "일관성": 4})
    assert not dialogue.judged_ok({"자연스러움": 3, "재치": 5, "일관성": 5})
    assert not dialogue.judged_ok({"자연스러움": 5, "재치": 2, "일관성": 5}) and not dialogue.judged_ok(None)


def test_allowed_characters() -> None:
    assert bad_chars("헐 진짜? ㅋㅋㅋ 3번이나 그랬어~ (대박) 50%…") == []
    assert bad_chars("이건 OK야 👍 **굵게**") == ["O", "K", "👍", "*"]
    assert bad_chars("MBTI 뭐야? A+ 받았어 #일상", user=True) == []
    assert bad_chars("今日は 좋아 😀", user=True) == ["今", "日", "は", "😀"]


def test_clean_dialogues_pass(ctx: filters.Context) -> None:
    assert broken(GOOD, "banmal", ctx) == [] and broken(POLITE, "jondaemal", ctx) == []
    assert broken(GOOD, "jondaemal", ctx) == ["register"] and broken(POLITE, "banmal", ctx) == ["register"]
    assert broken(GOOD.replace("U: ㅋㅋ", "U: lol 진짜 OMG"), "banmal", ctx) == []       # a user may write Latin


@pytest.mark.parametrize(("old", "new", "register", "reasons"), [
    # banmal: what Stage 0's polite list misread is plain or neutral here (그니까, 그러니까, ~다니까, 중요, 필요)
    ("잘했다 서서 가는 게 답이야.", "그니까 서서 가는 게 답이야.", "banmal", []),
    ("잘했다 서서 가는 게 답이야.", "내가 서서 가랬다니까 ㅋㅋ", "banmal", []),
    ("잘했다 서서 가는 게 답이야.", "그거 진짜 중요~ 서서 가는 게 필요", "banmal", []),
    ("잘했다 서서 가는 게 답이야.", "좋네ㅋㅋ 근데 서서 가셨어요?", "banmal", ["register"]),
    # jondaemal: an interjection or a noun ends a sentence in either register; a plain ending breaks it
    ("네 조심히 들어가세요. 내일 회의는 짧기를 빌게요!", "네 조심히 들어가세요! 화이팅!", "jondaemal", []),
    ("그럼요. 그렇게 버티셨으니", "와 대박! 그렇게 버티셨으니", "jondaemal", []),
    ("네 조심히 들어가세요. 내일 회의는 짧기를 빌게요!", "네 조심히 들어가세요. 내일 봐!", "jondaemal", ["register"]),
    ("두 시간이면 영화 한 편 길이네요 ㅎㅎ", "오 진짜 부럽다~ 영화 한 편 길이네요 ㅎㅎ", "jondaemal", ["register"]),
    ("네 조심히 들어가세요. 내일 회의는 짧기를 빌게요!", "와 대박! 완전 축하!", "jondaemal", ["register"]),
])
def test_register_rule_by_hand(ctx: filters.Context, old: str, new: str, register: str, reasons: list[str]) -> None:
    text = GOOD if register == "banmal" else POLITE
    assert old in text
    assert broken(text.replace(old, new), register, ctx) == reasons


@pytest.mark.parametrize(("old", "new", "reasons"), [
    ("잘했다 서서 가는 게 답이야.", "잘했어요.", ["register"]),
    ("잘했다 서서 가는 게 답이야.", "완전 OK 사인이야.", ["script:buddy"]),
    ("잘했다 서서 가는 게 답이야.", "**잘했다** 서서 가는 게 답이야.", ["markdown", "script:buddy"]),
    ("잘했다 서서 가는 게 답이야.", "그건 好き 같은 거야.", ["drift", "script:buddy"]),
    ("잘했다 서서 가는 게 답이야.", "죄송하지만 그건 도와드릴 수 없어.", ["boilerplate"]),
    ("잘했다 서서 가는 게 답이야.", "잘했다. 서서 가. 그게 답이야. 진짜야.", ["sentences"]),
    ("잘했다 서서 가는 게 답이야. 다음엔 내릴 역 알람이라도 맞춰 둬.", "그래", ["length"]),
    ("잘했다 서서 가는 게 답이야.", "아 " + "진짜 잘했다 " * 24 + "끝.", ["length", "loop"]),
    ("잘했다 서서 가는 게 답이야. 다음엔 내릴 역 알람이라도 맞춰 둬.", "반대편 타고 왔지 이번엔 서서 왔어", ["parrot"]),
    ("잘했다 서서 가는 게 답이야. 다음엔 내릴 역 알람이라도 맞춰 둬.",
     "근데 돌아오는 건 어떻게 했어? 설마 또 졸아서 왕복한 건 아니지?", ["loop"]),
    ("잘했다 서서 가는 게 답이야.", "씨발 서서 가는 게 답이야.", ["guard:strong"]),
    ("바다는 무슨 차고지만 보이더라", "오늘 저녁에 뭐 해? 시간 되면 떡볶이 먹으러 가자", ["leak"]),
    ("바다는 무슨 차고지만 보이더라", "바다는 무슨 " + "차고지만 " * 30 + "보이더라", ["user_length"]),
    ("바다는 무슨 차고지만 보이더라", "바다는 무슨 차고지만 보이더라 😀", ["script:user"]),
])
def test_each_rule_by_hand(ctx: filters.Context, old: str, new: str, reasons: list[str]) -> None:
    assert old in GOOD
    assert broken(GOOD.replace(old, new), "banmal", ctx) == reasons


def test_openers(ctx: filters.Context) -> None:
    lines = GOOD.splitlines()
    for index in (3, 5, 7):                       # three replies that start alike: two of them repeat a recent opener
        lines[index] = "B: 아 진짜로 " + lines[index][3:]
    assert broken("\n".join(lines), "banmal", ctx) == ["opener"]


def with_replies(replies: list[str]) -> str:
    """GOOD with its six replies replaced."""
    users = [line for line in GOOD.splitlines() if line.startswith("U")]
    return "\n".join(line for user, reply in zip(users, replies, strict=True) for line in (user, f"B: {reply}"))


def test_mean_length_in_non_space_characters(ctx: filters.Context) -> None:
    def nonspace(text: str) -> int:
        count = 0
        for ch in text:
            count += not ch.isspace()
        return count

    assert filters.MEAN_CHARS == (15.0, 49.0)
    # the two replies the author quoted from the first check: 21 and 8 non-space characters (28 and 9 as typed)
    lunch, tteok = "점심 메뉴 고르는 것도 일이겠네 ㅋㅋㅋ 뭐 먹을래?", "떡볶이가 국룰이지"
    assert (nonspace(lunch), len(lunch), nonspace(tteok), len(tteok)) == (21, 28, 8, 9)
    pool = [lunch, "아 그거 완전 공감 ㅋㅋ 나도 맨날 그래", "오 대박 드디어 붙었구나! 진짜 축하해",
            "그니까 말이야 요즘 날씨 진짜 미쳤어", "에이 설마 그 정도는 아니겠지", "그럼 오늘은 푹 쉬어. 내일 또 얘기하자"]
    mean = sum(nonspace(reply) for reply in pool) / len(pool)
    assert 15.0 <= mean <= 25.0 and broken(with_replies(pool), "banmal", ctx) == []   # what 25 to 85 left out
    short = [tteok, "헐 진짜 그랬어?", "그건 좀 그렇다", "ㅋㅋ 그니까 말이야", "에이 설마 그럴 리가", "응 잘 자 내일 봐"]
    assert sum(nonspace(r) for r in short) / 6 < 15.0 and broken(with_replies(short), "banmal", ctx) == ["mean_length"]
    long = ["점심 메뉴 고르는 것도 진짜 일이다 ㅋㅋㅋ 나는 어제 떡볶이 먹었으니까 오늘은 국밥 아니면 돈가스 먹고 싶어. 너는 뭐 땡기는데?",
            "아 그거 완전 공감 ㅋㅋ 나도 맨날 알람 다섯 개 맞춰 놓고 다 끄고 다시 자거든. 결국 지각 직전에 뛰어나가는 게 일상이야.",
            "오 대박 드디어 붙었구나! 그동안 주말마다 도서관 다닌 보람이 있네. 오늘은 무조건 맛있는 거 먹으면서 제대로 축하하자.",
            "그니까 말이야 요즘 날씨 진짜 미쳤어. 아침엔 패딩 입고 나갔는데 점심엔 반팔 입은 사람까지 봤다니까. 옷 고르기가 제일 어렵다.",
            "에이 설마 그 정도는 아니겠지. 팀장님도 사람인데 금요일 저녁까지 일 시키진 않을 거야. 혹시 그러면 나한테 바로 말해.",
            "그럼 오늘은 푹 쉬어. 따뜻한 물로 샤워하고 일찍 누우면 내일은 훨씬 나을 거야. 내일 아침에 일어나면 꼭 연락하고."]
    assert sum(nonspace(r) for r in long) / 6 > 49.0 and broken(with_replies(long), "banmal", ctx) == ["mean_length"]


def test_leak_index() -> None:
    index = LeakIndex(["오늘 저녁에 뭐 해? 시간 되면 떡볶이 먹으러 가자", "ㅇㅇ", "아 진짜?"],
                      hashed=[form_hash(korean.normalize("봉인된 줄은 해시로만 안다"))])
    assert index.hit("오늘 저녁에 뭐해?? 시간되면 떡볶이 먹으러 가자!!")              # the same comparison form
    near = "오늘 저녁에 뭐 해? 시간 되면 떡볶이 먹으러 가자 응"
    a, b = (set(korean.char_ngrams(korean.normalize(t))) for t in (near, "오늘 저녁에 뭐 해? 시간 되면 떡볶이 먹으러 가자"))
    assert len(a & b) / len(a | b) >= filters.LEAK_SIMILARITY and index.hit(near)
    assert not index.hit("오늘 저녁에 뭐 먹을지 아직 못 정했어")
    assert not index.hit("ㅇㅇ") and not index.hit("아 진짜?")               # short lines are the language itself
    assert index.hit("봉인된 줄은 해시로만 안다!") and not index.hit("봉인된 줄은 해시로만 알지")
    default = LeakIndex.default()
    lines = filters.dev_lines()
    assert len(lines) > 500 and all(default.hit(line) for line in lines if len(korean.normalize(line)) >= 8)


def test_corpus_rules_by_hand() -> None:
    def make(number: int, replies: list[str]) -> dict:
        return {"number": number, "pairs": [{"user": "응", "buddy": reply} for reply in replies]}

    first = make(0, ["이 말은 열두 글자가 넘는 긴 대답이야", "짧은 말"])
    again = make(1, ["짧은 말", "이 말은 열두 글자가 넘는 긴 대답이야!!"])       # the long line was said before
    fresh = make(2, ["짧은 말", "전혀 다른 열두 글자 넘는 대답이지롱"])            # short lines may repeat
    kept, left_out = corpus_filter([fresh, again, first])
    assert [d["number"] for d in kept] == [0, 2] and left_out == {1: "dup_line"}
    cap = filters.OPENER_FLOOR
    many = [make(n, [f"아 진짜 그건 {n}번째로 듣는 얘기라서 놀랍다"]) for n in range(cap + 3)]
    kept, left_out = corpus_filter(many)
    assert len(kept) == cap and set(left_out.values()) == {"opener_cap"} and sorted(left_out) == [cap, cap + 1, cap + 2]
    assert math.ceil(filters.OPENER_SHARE * 600) == 12                     # the share takes over from 500 turns on


def test_select_and_the_probes_never_reach_the_kept_data(ctx: filters.Context) -> None:
    raw = [{"number": n, "spec": seed_spec(n), "text": fake_dialogue(seed_spec(n)), "stop_type": "eos"}
           for n in range(96)]
    raw[0] = {**raw[0], "stop_type": "limit"}
    waiting = select(raw, {}, ctx)
    clean = [n for n in range(1, 96) if n % 8 < 5 and n % 16 != 9]
    assert waiting["pending"] == clean and waiting["kept"] == []
    marks = {n: parse_judgement(fake_judgement(n)) for n in clean}
    marks[clean[0]] = None
    cache: dict = {}
    chosen = select(raw, marks, ctx, cache)
    low = [n for n in clean[1:] if n % 11 == 3]
    assert [d["number"] for d in chosen["kept"]] == [n for n in clean[1:] if n not in low]
    assert chosen["left_out"][0] == ["runaway"] and chosen["left_out"][clean[0]] == ["judge:format"]
    assert all(chosen["left_out"][n] == ["judge:low"] for n in low)
    assert all(chosen["left_out"][n] == ["leak"] for n in range(96) if n % 8 == 7)
    assert all(chosen["left_out"][n] == ["script:buddy"] for n in range(96) if n % 8 == 5)
    assert all(chosen["left_out"][n] == ["register"] for n in range(96) if n % 8 == 6)
    assert chosen["reasons"]["script:buddy"] == chosen["reasons"]["register"] == 12
    assert len(cache) == 96 and select(raw, marks, ctx, cache)["kept"] == chosen["kept"]
    leak = LeakIndex.default()
    assert not any(leak.hit(text) for d in chosen["kept"] for pair in d["pairs"] for text in pair.values())


def test_the_seed_bank_holds_no_probe_line() -> None:
    bank = dialogue.load_bank()
    leak = LeakIndex.default()
    texts = [t for items in bank["topics"].values() for t in items] + bank["twists"] + bank["archetypes"]
    texts += [fact for facts in bank["facts"].values() for fact in facts]
    assert not [t for t in texts if leak.hit(t)]
