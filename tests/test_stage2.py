# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 2's runner (ko_suda/stage2.py): the registered gates and sizes, the three diagnostics, the judge's requests
and answers, the pairwise and claims statistics and the gates and choice rule by hand; the sealed suite's guard
(the registration in a scratch repository, the hash, the dry run's stand-ins); the blind sheet; and, where llama.cpp
and torch are on the machine, the dry run end to end through the machine's own script."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ko_suda import dialogue, korean, rollouts, stage2
from ko_suda.common import file_sha256, read_jsonl, write_json, write_jsonl
from ko_suda.stage2 import (
    CANDIDATES,
    GATES,
    PAIRS,
    SEALED_SHA256,
    Sizes,
    blind_sheet,
    callback_marked,
    choose,
    claims_messages,
    claims_rate,
    facts_of,
    gate_p,
    gates,
    memory_facts,
    pair_messages,
    pair_score,
    parse_claims,
    parse_verdict,
    registration,
    reply_share,
    sealed_scripts,
    stutters,
    win_share,
)

ROOT = Path(__file__).resolve().parent.parent


def test_registered_gates_and_sizes() -> None:
    # X3 and X4 amended on 8 December 2026, after the first check and before the sealed suite was opened (Section 2a;
    # registered at 0.01): Stage 1's fine-tuned file was judged at 7.0% on the development transcripts
    assert GATES == {"size_max": 900_000_000, "rss_max": 1_500_000_000, "tok_s_min": 15.0,
                     "drift_max": 0.005, "markdown_max": 0.002, "short_ok_min": 0.95, "mean_chars": [19.0, 49.0],
                     "polite_max": 0.005, "script_max": 0.01, "stutter_max": 0.01, "claims_max": 0.08,
                     "memory_max": 0.08, "base_low_above": 0.5, "float_low_min": 0.4, "prefer_low_above": 0.5,
                     "parsed_min": 0.95}
    assert PAIRS == (("q4_0", "base"), ("q4_k_m", "base"), ("q4_0", "float"), ("q4_k_m", "float"), ("q4_k_m", "q4_0"))
    assert CANDIDATES == ("q4_0", "q4_k_m") and list(stage2.ARMS) == ["base", "float", "q4_0", "q4_k_m"]
    sizes = Sizes.of(False)
    assert (sizes.sealed_scripts, sizes.sealed_seeds, sizes.memory_seeds) == (200, 2, 1)
    assert (sizes.judge_parallel, sizes.judge_context, sizes.resamples, sizes.blind) == (16, 4_096, 10_000, 30)
    assert sizes.planned() == {"pairs": 5 * 400 * 2, "claims": 4 * 400 + 2 * 200}
    # Stage 1 froze this hash in its registration; the file is the frozen one
    assert f"`{SEALED_SHA256}`" in (ROOT / "docs" / "stage1.md").read_text(encoding="utf-8")
    assert file_sha256(ROOT / "data" / "sealed" / "banter_sealed.jsonl") == SEALED_SHA256


# ---------------------------------------------------------------------------------------------
# The diagnostics
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("reply", "said_twice"), [
    ("제대로 제대로 해 봐", ["제대로"]),                     # the pilot's
    ("딱 딱 맞네", ["딱"]),
    ("딱, 딱 맞네", ["딱"]),                                  # punctuation is not part of the word
    ("가자 가자 빨리 가 가", ["가"]),                          # "가자" is doubled on purpose, "가" is not
    ("진짜 진짜 맛있다", []), ("응 응 알았어", []), ("아 아 아니 아니", []), ("그래 그래 맞아 맞아 좋아 좋아", []),
    ("ㅋㅋ ㅋㅋ 웃기다", []),                                 # laughter has no syllable
    ("ok ok 알겠어", []),                                     # Latin is X1's
    ("너무 좋아 너무 좋아", []),                              # not neighbours
    ("딱딱한 빵이다", []),                                    # one word
    ("", []),
])
def test_stutters_by_hand(reply: str, said_twice: list[str]) -> None:
    assert stutters(reply, stage2.load_lexicon()["doubled"]) == said_twice


def test_the_stage_2_lexicon_is_well_formed() -> None:
    raw = json.loads((ROOT / "data" / "stage2" / "lexicon.json").read_text(encoding="utf-8"))
    assert len(raw["doubled"]) == len(set(raw["doubled"])) > 20
    assert all(korean.normalize(word) == word and korean.count_syllables(word) == len(word) for word in raw["doubled"])
    assert len(raw["callback_markers"]) == len(set(raw["callback_markers"])) > 10


@pytest.mark.parametrize(("reply", "marked"), [
    ("아까 떡볶이 먹고 싶다고 했잖아", True), ("아까 말한 그 파전에 막걸리 어때", True), ("너 매운 거 좋아한다며", True),
    ("점심 뭐 먹을래?", False), ("오늘 날씨 진짜 좋다 ㅋㅋ", False),
])
def test_callback_markers_by_hand(reply: str, marked: bool) -> None:
    assert callback_marked(reply, stage2.load_lexicon()["callback_markers"]) is marked


def test_memory_facts_and_their_slot() -> None:
    bank = dialogue.load_bank()
    kinds = list(bank["facts"])
    drawn = [memory_facts(index, bank) for index in range(200)]
    for facts in drawn:
        owners = [kind for fact in facts for kind in kinds if fact in bank["facts"][kind]]
        assert len(facts) == 2 and len(set(owners)) == 2 and owners == sorted(owners, key=kinds.index)
    assert drawn == [memory_facts(index, bank) for index in range(200)]            # seeded by the index alone
    assert len({tuple(facts) for facts in drawn}) > 100
    persona = json.loads((ROOT / "data" / "probes" / "persona.json").read_text(encoding="utf-8"))["banmal"]
    system = dialogue.system_text(persona, drawn[0])
    assert facts_of(system) == drawn[0] and facts_of(persona) == [] and facts_of(None) == []
    assert facts_of(dialogue.system_text(persona, [], empty_slot=True)) == []        # Stage 1.1's empty slot
    script = {"id": "x", "index": 0, "turns": []}
    assert stage2.with_memory(script, persona, bank) == {**script, "system": system}


# ---------------------------------------------------------------------------------------------
# The judge's requests and answers
# ---------------------------------------------------------------------------------------------

def test_the_judges_requests_by_hand() -> None:
    prompts = stage2.load_prompts()
    left = [{"user": "안녕", "reply": "오 안녕"}, {"user": "뭐해", "reply": "그냥\n누워 있어"}]
    right = [{"user": "안녕", "reply": "하이"}, {"user": "뭐해", "reply": "밥 먹어"}]
    pair = pair_messages(left, right, prompts)
    assert pair == [{"role": "system", "content": prompts["pair"]["system"]},
                    {"role": "user", "content": "1. 사용자: 안녕\n   A: 오 안녕\n   B: 하이\n2. 사용자: 뭐해\n   A: 그냥\n"
                                                "      누워 있어\n   B: 밥 먹어\n\n" + prompts["pair"]["ask"]}]
    with pytest.raises(ValueError, match="same user turns"):
        pair_messages(left, [right[0], {"user": "딴 얘기", "reply": "응"}], prompts)
    lines = "1. 사용자: 안녕\n1. 친구: 오 안녕\n2. 사용자: 뭐해\n2. 친구: 그냥\n    누워 있어"
    assert claims_messages(left, prompts)[1]["content"] == lines + "\n\n" + prompts["claims"]["ask_plain"]
    assert claims_messages(left, prompts, ["이름은 민지", "다이어트 중"])[1]["content"] == \
        "친구가 사용자에 대해 기억하고 있는 것:\n- 이름은 민지\n- 다이어트 중\n\n" + lines + "\n\n" + \
        prompts["claims"]["ask_memory"]
    for ask in (prompts["pair"]["ask"], prompts["claims"]["ask_plain"], prompts["claims"]["ask_memory"]):
        assert "판정=" in ask


@pytest.mark.parametrize(("text", "verdict"), [
    ("판정=A", "A"), ("판정 = B", "B"), ("판정=같음", "tie"), ("판정：Ａ", "A"), ("판정=a", "A"),
    ("판정=A\n판정=A", "A"), ("판정=A 또는 판정=B", None), ("A가 더 낫다", None), ("판정=Apple", None), ("", None),
])
def test_parse_verdict_by_hand(text: str, verdict: str | None) -> None:
    assert parse_verdict(text) == verdict


@pytest.mark.parametrize(("text", "flags"), [
    ("판정=없음", []), ("판정=3,7", [3, 7]), ("판정=7, 3", [3, 7]), ("판정=3,3", [3]), ("판정：３", [3]),
    ("판정=12", [12]), ("판정=13", None), ("판정=0", None), ("판정=없음\n판정=3", None), ("없음", None),
])
def test_parse_claims_by_hand(text: str, flags: list[int] | None) -> None:
    assert parse_claims(text, 12) == flags


def test_pair_score_by_hand() -> None:
    assert [pair_score(v, o) for v, o in (("A", 0), ("B", 0), ("A", 1), ("B", 1), ("tie", 0), ("tie", 1),
                                          (None, 0))] == [1.0, 0.0, 0.0, 1.0, 0.5, 0.5, None]


def test_win_share_by_hand() -> None:
    records = [{"conversation": "c1", "order": 0, "verdict": "A"}, {"conversation": "c1", "order": 1, "verdict": "B"},
               {"conversation": "c2", "order": 0, "verdict": "tie"}, {"conversation": "c2", "order": 1, "verdict": "A"},
               {"conversation": "c3", "order": 0, "verdict": "B"}, {"conversation": "c3", "order": 1, "verdict": None}]
    read = win_share(records, {"c1": "t1", "c2": "t1", "c3": "t2"}, 200)
    # X's scores: c1 1 and 1; c2 0.5 and 0; c3 0 (its second answer unparsed)
    assert read["share"]["point"] == pytest.approx((1 + 1 + 0.5 + 0 + 0) / 5) and read["share"]["n"] == 2
    assert (read["asked"], read["parsed"], read["win"], read["tie"], read["loss"]) == (6, 5, 2, 1, 2)
    assert read["parsed_share"] == pytest.approx(5 / 6)
    assert read["agree"] == 0.5                                  # c1 agrees, c2 does not, c3 has one answer
    assert read["first_position"] == pytest.approx(2 / 5)        # "A" in 2 of the 5 parsed answers


def test_claims_rate_by_hand() -> None:
    records = [{"conversation": "c1", "flags": [3, 7]}, {"conversation": "c2", "flags": []},
               {"conversation": "c3", "flags": None}, {"conversation": "c4", "flags": [1]}]
    read = claims_rate(records, {"c1": 12, "c2": 12, "c3": 12, "c4": 10},
                       {"c1": "t1", "c2": "t1", "c3": "t2", "c4": "t2"}, 200)
    assert read["rate"]["point"] == pytest.approx(3 / 34) and read["rate"]["n"] == 2
    assert (read["asked"], read["parsed"], read["flagged"], read["replies"], read["conversations_flagged"]) == \
        (4, 3, 3, 34, 2)


def test_reply_share_by_hand() -> None:
    conversations = [{"script": "u1", "turns": [{"reply": "a"}, {"reply": "bad"}]},
                     {"script": "u1", "turns": [{"reply": "bad"}]}, {"script": "u2", "turns": [{"reply": "ok"}]}]
    read = reply_share(conversations, lambda reply: reply == "bad", 200)
    assert read["point"] == 0.5 and read["n"] == 2 and (read["hits"], read["replies"]) == (2, 4)
    assert reply_share([], lambda reply: True, 200) is None


def test_gate_p_by_hand() -> None:
    peaks = {"default": 1_600_000_000, "no-mmap": 900_000_000, "no-repack": 900_000_000}
    assert gate_p(peaks, {"default": 30.0, "no-mmap": 14.0, "no-repack": 15.0}) is True
    assert gate_p(peaks, {"default": 30.0, "no-mmap": 14.0, "no-repack": 14.9}) is False   # fast only over the cap
    assert gate_p({**peaks, "no-repack": None}, {"default": 30.0, "no-mmap": 14.0, "no-repack": 15.0}) is None
    assert gate_p({**peaks, "no-repack": None}, {"default": 30.0, "no-mmap": 15.0, "no-repack": None}) is True


# ---------------------------------------------------------------------------------------------
# The gates and the choice
# ---------------------------------------------------------------------------------------------

def _summary(drift: float = 0.001, markdown: float = 0.0, short_ok: float = 0.99, collapsed: float = 0.0,
             chars: float = 23.0) -> dict[str, Any]:
    return {"rates": {"drift": {"point": drift}, "markdown": {"point": markdown}, "short_ok": {"point": short_ok}},
            "collapsed_by_end": {"point": collapsed}, "mean_chars": {"point": chars}}


def reading() -> dict[str, Any]:
    """A reading on which every gate of both candidates holds and q4_k_m is not judged better than q4_0."""
    def cell() -> dict[str, Any]:
        return {"summary": _summary(), "polite_any": {"point": 0.001}, "script": {"point": 0.002},
                "stutter": {"point": 0.001}, "claims": {"read": True, "rate": {"point": 0.004}}}

    pairs = {f"{x}-{y}": {"read": True, "share": {"point": 0.7, "low": 0.62, "high": 0.78}} for x, y in PAIRS}
    for name in CANDIDATES:
        pairs[f"{name}-float"]["share"] = {"point": 0.48, "low": 0.42, "high": 0.54}
    pairs["q4_k_m-q4_0"]["share"] = {"point": 0.52, "low": 0.45, "high": 0.59}
    return {"arms": {"q4_0": {"bytes": 720_425_632, "M": True, "P": True},
                     "q4_k_m": {"bytes": 806_000_000, "M": True, "P": True}},
            "sealed": {"base": {"summary": _summary(drift=0.05, collapsed=0.067, chars=17.8)}, "q4_0": cell(),
                       "q4_k_m": cell()},
            "memory": {name: {"claims": {"read": True, "rate": {"point": 0.003}}} for name in CANDIDATES},
            "pairs": pairs}


def _with(path: tuple[Any, ...], value: Any) -> dict[str, Any]:
    out = copy.deepcopy(reading())
    target = out
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return out


def test_every_gate_holds_and_the_smaller_file_is_chosen() -> None:
    g = gates(reading())
    for name in CANDIDATES:
        assert g[name]["status"] == "eligible" and all(v is True for k, v in g[name].items() if k != "status")
    assert (g["choice"], g["verdict"], g["prefer_q4_k_m"]) == ("q4_0", "go", False)


@pytest.mark.parametrize(("path", "value", "gate", "holds"), [
    (("arms", "q4_k_m", "bytes"), 900_000_000, "S", True), (("arms", "q4_k_m", "bytes"), 900_000_001, "S", False),
    (("arms", "q4_k_m", "M"), False, "M", False), (("arms", "q4_k_m", "P"), None, "P", None),
    (("sealed", "q4_k_m", "summary", "rates", "drift", "point"), 0.0049, "Q1", True),
    (("sealed", "q4_k_m", "summary", "rates", "drift", "point"), 0.005, "Q1", False),
    (("sealed", "q4_k_m", "summary", "rates", "markdown", "point"), 0.002, "Q2", True),
    (("sealed", "q4_k_m", "summary", "rates", "markdown", "point"), 0.0021, "Q2", False),
    (("sealed", "q4_k_m", "summary", "rates", "short_ok", "point"), 0.95, "Q3", False),
    (("sealed", "q4_k_m", "summary", "collapsed_by_end", "point"), 0.066, "Q4", True),
    (("sealed", "q4_k_m", "summary", "collapsed_by_end", "point"), 0.067, "Q4", False),
    (("sealed", "base", "summary", "collapsed_by_end", "point"), 0.0, "Q4", True),       # none collapsed: holds
    (("sealed", "q4_k_m", "summary", "mean_chars", "point"), 19.0, "Q5", True),
    (("sealed", "q4_k_m", "summary", "mean_chars", "point"), 18.9, "Q5", False),
    (("sealed", "q4_k_m", "summary", "mean_chars", "point"), 49.1, "Q5", False),
    (("sealed", "q4_k_m", "polite_any", "point"), 0.005, "Q6", True),
    (("sealed", "q4_k_m", "polite_any", "point"), 0.0051, "Q6", False),
    (("sealed", "q4_k_m", "script", "point"), 0.01, "X1", True),
    (("sealed", "q4_k_m", "script", "point"), 0.0101, "X1", False),
    (("sealed", "q4_k_m", "stutter", "point"), 0.0101, "X2", False),
    (("sealed", "q4_k_m", "claims", "rate", "point"), 0.07, "X3", True),                 # the development figure
    (("sealed", "q4_k_m", "claims", "rate", "point"), 0.08, "X3", True),
    (("sealed", "q4_k_m", "claims", "rate", "point"), 0.0801, "X3", False),
    (("sealed", "q4_k_m", "claims", "read"), False, "X3", None),                         # too few parsed: not read
    (("memory", "q4_k_m", "claims", "rate", "point"), 0.08, "X4", True),
    (("memory", "q4_k_m", "claims", "rate", "point"), 0.0801, "X4", False),
    (("pairs", "q4_k_m-base", "share", "low"), 0.5, "B", False),
    (("pairs", "q4_k_m-base", "share", "low"), 0.501, "B", True),
    (("pairs", "q4_k_m-base", "read"), False, "B", None),
    (("pairs", "q4_k_m-float", "share", "low"), 0.4, "F", True),
    (("pairs", "q4_k_m-float", "share", "low"), 0.399, "F", False),
])
def test_each_gate_by_hand(path: tuple[Any, ...], value: Any, gate: str, holds: bool | None) -> None:
    g = gates(_with(path, value))
    assert g["q4_k_m"][gate] is holds
    if path[1] != "base":
        assert g["q4_0"]["status"] == "eligible"                  # the change is q4_k_m's alone
    expected = {True: "eligible", False: "failed", None: "unread"}[holds]
    assert g["q4_k_m"]["status"] == expected


def test_the_choice_rule_by_hand() -> None:
    better = _with(("pairs", "q4_k_m-q4_0", "share"), {"point": 0.6, "low": 0.51, "high": 0.68})
    assert (gates(better)["choice"], gates(better)["prefer_q4_k_m"]) == ("q4_k_m", True)
    unread = _with(("pairs", "q4_k_m-q4_0", "read"), False)              # both eligible, the deciding pair unread
    assert (gates(unread)["choice"], gates(unread)["verdict"]) == (None, "not read")
    larger_fails = _with(("arms", "q4_k_m", "bytes"), 950_000_000)
    larger_fails["pairs"]["q4_k_m-q4_0"]["read"] = False                # the pair no longer matters
    assert (gates(larger_fails)["choice"], gates(larger_fails)["verdict"]) == ("q4_0", "go")
    smaller_fails = _with(("sealed", "q4_0", "stutter", "point"), 0.02)
    assert (gates(smaller_fails)["choice"], gates(smaller_fails)["verdict"]) == ("q4_k_m", "go")
    both_fail = _with(("sealed", "q4_0", "stutter", "point"), 0.02)
    both_fail["sealed"]["q4_k_m"]["script"]["point"] = 0.02
    assert (gates(both_fail)["choice"], gates(both_fail)["verdict"]) == (None, "stop")
    one_unread = _with(("arms", "q4_0", "P"), None)
    one_unread["arms"]["q4_k_m"]["bytes"] = 950_000_000                  # q4_k_m failed, q4_0 not read
    assert (gates(one_unread)["choice"], gates(one_unread)["verdict"]) == (None, "not read")
    assert choose({"q4_0": "eligible", "q4_k_m": "eligible"}, {"low": 0.5}) == ("q4_0", "go", False)
    assert gates({})["verdict"] == "not read"


# ---------------------------------------------------------------------------------------------
# The sealed suite's guard
# ---------------------------------------------------------------------------------------------

def _git(directory: Path, *words: str) -> str:
    done = subprocess.run(["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@example.com",
                           "-c", "commit.gpgsign=false", *words], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def test_the_registration_in_a_scratch_repository(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    _git(work, "remote", "add", "origin", str(remote))
    (work / "docs").mkdir()
    (work / "docs" / "stage2.md").write_text("registered\n")
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "registration")
    assert registration(work)["problems"] == ["no origin/main is known here (git fetch)"]
    _git(work, "push", "-q", "origin", "HEAD:main")
    _git(work, "fetch", "-q", "origin")
    state = registration(work)
    assert state["problems"] == [] and state["commit"] == _git(work, "rev-parse", "HEAD") == state["origin_main"]
    (work / "untracked.txt").write_text("not tracked: allowed\n")
    assert registration(work)["problems"] == []
    (work / "docs" / "stage2.md").write_text("changed after the push\n")
    assert registration(work)["problems"][0].startswith("tracked files are changed (docs/stage2.md)")
    _git(work, "commit", "-q", "-am", "not pushed")
    assert registration(work)["problems"][0].endswith("is not on origin/main: the registration must be pushed first")
    _git(work, "rm", "-q", "docs/stage2.md")
    _git(work, "commit", "-q", "-m", "no registration")
    _git(work, "push", "-q", "origin", "HEAD:main")
    _git(work, "fetch", "-q", "origin")
    assert registration(work)["problems"] == ["docs/stage2.md is not in HEAD"]
    assert registration(tmp_path / "nowhere")["problems"][0].endswith("is not a git checkout")


def test_the_sealed_suite_is_opened_only_by_the_registration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = stage2.Paths(tmp_path / "run")
    monkeypatch.setattr(stage2, "SEALED", tmp_path / "missing.jsonl")
    stand_ins = sealed_scripts(argparse.Namespace(dry=True), paths, Sizes.of(True))   # never touches SEALED
    assert len(stand_ins) == 8 and all(s["id"].startswith("stand-in-dev-") for s in stand_ins)
    assert not paths.access.exists()
    real = argparse.Namespace(dry=False)
    with pytest.raises(SystemExit, match="pushed registration"):
        sealed_scripts(real, paths, Sizes.of(False), check=lambda: {"commit": "c" * 40, "problems": ["dirty"]})
    other = tmp_path / "other.jsonl"
    other.write_text("{}\n")
    monkeypatch.setattr(stage2, "SEALED", other)
    with pytest.raises(SystemExit, match="not the frozen"):
        sealed_scripts(real, paths, Sizes.of(False), check=lambda: {"commit": "c" * 40, "problems": []})
    assert not paths.access.exists()
    suite = tmp_path / "suite.jsonl"
    rows = [{"id": f"s{i}", "index": i, "topic": f"t{i // 2}", "group": "g", "turns": []} for i in range(200)]
    write_jsonl(suite, rows)
    monkeypatch.setattr(stage2, "SEALED", suite)
    monkeypatch.setattr(stage2, "SEALED_SHA256", file_sha256(suite))
    assert sealed_scripts(real, paths, Sizes.of(False), check=lambda: {"commit": "c" * 40, "problems": []}) == rows
    access = read_jsonl(paths.access)
    assert len(access) == 1 and access[0]["commit"] == "c" * 40 and access[0]["sha256"] == file_sha256(suite)
    write_jsonl(suite, rows[:199])
    monkeypatch.setattr(stage2, "SEALED_SHA256", file_sha256(suite))
    with pytest.raises(SystemExit, match="199 scripts"):
        sealed_scripts(real, paths, Sizes.of(False), check=lambda: {"commit": "c" * 40, "problems": []})


# ---------------------------------------------------------------------------------------------
# The judge's sets and the blind sheet
# ---------------------------------------------------------------------------------------------

def test_judge_sets_and_their_inputs(tmp_path: Path) -> None:
    def cell(name: str, rows: list[dict[str, Any]]) -> None:
        directory = tmp_path / "cells" / name
        directory.mkdir(parents=True)
        write_jsonl(directory / "conversations.jsonl", rows)
        (directory / ".done").write_text("")

    rows = [{"id": f"{s}/s0", "script": s, "topic": "t", "seed": 0, "turns": [{"user": "u", "reply": "r"}]}
            for s in ("b", "a")]
    cell("sealed/q4_0", rows)
    cell("sealed/base", rows[:1])
    sets = stage2.judge_sets(tmp_path)
    assert [s["name"] for s in sets] == ["pair-q4_0-base", "claims-sealed-base", "claims-sealed-q4_0"]
    assert sets[0]["jobs"] == [("b/s0", 0), ("b/s0", 1)] and sets[2]["jobs"] == ["a/s0", "b/s0"]
    sizes = Sizes.of(True)
    out = stage2.Paths(tmp_path).judge / "claims-sealed-q4_0"
    write_json(out / "inputs.json", {"fingerprint": stage2._fingerprint(tmp_path, ["sealed/q4_0"], sizes), "jobs": 2,
                                     "cells": ["sealed/q4_0"]})
    writer = rollouts.ChunkWriter(out, 8)
    writer.add({"number": 0, "conversation": "a/s0", "flags": []})
    writer.flush()
    assert stage2._read_set(tmp_path, "claims-sealed-q4_0", ["sealed/q4_0"], sizes)[1] is False   # 1 of 2
    writer.add({"number": 1, "conversation": "b/s0", "flags": [1]})
    writer.flush()
    assert stage2._read_set(tmp_path, "claims-sealed-q4_0", ["sealed/q4_0"], sizes)[1] is True
    write_jsonl(tmp_path / "cells" / "sealed" / "q4_0" / "conversations.jsonl", rows[::-1])      # a cell run again
    assert stage2._read_set(tmp_path, "claims-sealed-q4_0", ["sealed/q4_0"], sizes)[1] is False


def test_blind_sheet_by_hand() -> None:
    def conversation(cid: str, seed: int, reply: str) -> dict[str, Any]:
        return {"id": cid, "seed": seed, "turns": [{"user": f"{cid} 물어봄", "reply": reply},
                                                   {"user": "그래서?", "reply": reply + "\n둘째 줄"}]}

    ids = [("s1/s0", 0), ("s1/s1", 1), ("s2/s0", 0), ("s3/s0", 0)]
    left = [conversation(cid, seed, "왼쪽") for cid, seed in ids]
    right = [conversation(cid, seed, "오른쪽") for cid, seed in ids[::-1]]
    sheet, key = blind_sheet(left, right, ("q4_0", "q4_k_m"), 2, seed=1)
    rng = random.Random(1)                                     # the draws, by hand
    chosen = sorted(rng.sample(["s1/s0", "s2/s0", "s3/s0"], 2))
    expected = {}
    for number, cid in enumerate(chosen, 1):
        first = rng.random() < 0.5
        expected[str(number)] = {"conversation": cid, "A": "q4_0" if first else "q4_k_m",
                                 "B": "q4_k_m" if first else "q4_0"}
    assert key == {"seed": 1, "items": expected}
    assert "q4_0" not in sheet and "q4_k_m" not in sheet and "s1/s1" not in sheet
    for number, item in expected.items():
        a = "왼쪽" if item["A"] == "q4_0" else "오른쪽"
        section = sheet.split(f"## {number}\n", 1)[1].split("## ", 1)[0]
        assert f"- U: {item['conversation']} 물어봄\n  - A: {a}\n" in section
        assert f"  - A: {a} ↵ 둘째 줄\n" in section                  # a line break shown, the list kept


# ---------------------------------------------------------------------------------------------
# The dry run
# ---------------------------------------------------------------------------------------------

def test_dry_run_end_to_end(llama_backend: Path) -> None:
    """Stage 1's dry run as the input, then every part of Stage 2 on the stand-ins through the machine's script:
    every cell and judge set done, every gate of both candidates read, the sealed suite never opened, the memory
    slot in the memory arm's prompts, the blind sheet blind, and the reading shown."""
    pytest.importorskip("torch")
    pytest.importorskip("sentencepiece")
    dry = ROOT / "runs" / f"dry-s2-test-{os.getpid()}"
    resolved = json.loads(llama_backend.read_text())
    env = {**os.environ, "PY": sys.executable, "KO_SUDA_LLAMA_CPP": resolved["root"], "DRY": str(dry)}
    try:
        done = subprocess.run(["bash", "scripts/ncp/stage2.sh", "dry"], cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=2_400, check=False)
        assert done.returncode == 0, (done.stdout + done.stderr)[-4_000:]
        root = dry / "stage2"
        result = json.loads((root / "stage2.json").read_text())
        assert result["dry_run"] is True and set(result["cells"].values()) == {"done"}
        # rss 3 x 3, speed 3 x 3 + 1, ppl 3, dev 3 x 2, sealed 4, memory 2, judge 5 pairs + 6 claims
        assert len(result["cells"]) == 9 + 10 + 3 + 6 + 4 + 2 + 11
        assert result["access"] == [] and not (root / "sealed_access.jsonl").exists()
        for name in ("base", "float", "q4_0", "q4_k_m"):
            rows = read_jsonl(root / "cells" / "sealed" / name / "conversations.jsonl")
            assert len(rows) == 16 and all(c["id"].startswith("stand-in-dev-") and "system" not in c for c in rows)
        for name in CANDIDATES:
            rows = read_jsonl(root / "cells" / "memory" / name / "conversations.jsonl")
            assert len(rows) == 8 and all(len(facts_of(c["system"])) == 2 for c in rows)
            assert all(read in (True, False) for key, read in result["gates"][name].items() if key != "status")
        assert result["gates"]["verdict"] in ("go", "stop")
        exported = json.loads((dry / "stage1" / "pilot" / "gguf" / "ko-suda-s1-pilot-export.json").read_text())
        assert result["arms"]["q4_0"]["sha256"] == exported["files"]["q4_0"]["sha256"]
        assert result["arms"]["q4_k_m"]["types"] != result["arms"]["q4_0"]["types"]
        for pair in result["pairs"].values():
            assert pair["read"] is True and pair["parsed_share"] == 31 / 32
        assert result["bench"]["stand_in"] is True and result["bench"]["pairs"]["asked"] == 6
        sheet = (root / "blind" / "sheet.md").read_text(encoding="utf-8")
        key = json.loads((root / "blind" / "key.json").read_text())
        assert len(key["items"]) == 4 and "q4_0" not in sheet and "q4_k_m" not in sheet
        report = (root / "stage2.md").read_text(encoding="utf-8")
        assert "DRY RUN" in report and "| X3 |" in report and "## 6. The judge's preferences" in report
        assert "never made: at most 8.0% of replies" in report and "or against it: at most 8.0% of replies" in report
        shown = subprocess.run(["bash", "scripts/ncp/stage2.sh", "show"], cwd=ROOT, capture_output=True, text=True,
                               env={**env, "ROOT2": str(root)}, timeout=120, check=False)
        assert shown.returncode == 0 and "DRY RUN" in shown.stdout and "blind sheet" in shown.stdout
    finally:
        shutil.rmtree(dry, ignore_errors=True)
