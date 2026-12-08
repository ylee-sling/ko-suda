# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 1.1's diagnostic and filter (ko_suda/callbacks.py, docs/stage1_1.md, Section 4): the stratified sample,
Stage 1's windows drawn again as its builder drew them, the orphans and the excess by hand, the registered rules at
their boundaries, a reading by hand, the overlap with the sealed suite v2 by hashes, and the patch's data with and
without the filter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from ko_suda import callbacks, korean, sft
from ko_suda.callbacks import RULES, excess, orphans, overlap, patch_kept, read_diag, rules, sample, window_jobs
from ko_suda.common import write_json, write_jsonl
from ko_suda.filters import LEAK_MIN_FORM, form_hash


def dialogue(number: int, turns: int, facts: tuple[str, ...] = (), callback: bool = False) -> dict[str, Any]:
    moves = ["react", "callback"] if callback else ["react"]
    return {"number": number, "spec": {"register": "banmal", "facts": list(facts), "moves": moves},
            "pairs": [{"user": f"오늘 {number}번 대화의 {i}번째 이야기야", "buddy": f"그렇구나 {number}번의 {i}번째 대답이야"}
                      for i in range(turns)]}


def records(directory: Path, rows: list[dict[str, Any]]) -> None:
    """A judge set as rollouts.write_numbers leaves it: one finished chunk."""
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(directory / "chunk-00000.jsonl", rows)
    write_json(directory / "chunk-00000.json", {"seconds": 0.0, "records": len(rows)})


def test_registered_rules() -> None:
    assert RULES == {"orphan_excess_min": 0.02, "filter_whole_min": 0.01}
    assert callbacks.DiagSizes() == callbacks.DiagSizes(per_stratum=150, resamples=10_000)
    assert callbacks.SAMPLE_SEED == "ko-suda-stage1_1:diag" and callbacks.WINDOW_SEED == 0


def test_the_sample_is_stratified_and_fixed() -> None:
    kept = ([dialogue(n, 8, ("이름은 민지",), True) for n in range(0, 5)]
            + [dialogue(n, 8, ("이름은 민지",)) for n in range(5, 7)]
            + [dialogue(n, 8, (), True) for n in range(7, 11)]
            + [dialogue(n, 8) for n in range(11, 21)])
    chosen = sample(kept, 3)
    assert chosen == sorted(chosen) and chosen == sample(kept, 3) and chosen != sample(kept, 3, seed="another")
    strata = {name: {d["number"] for d in kept if callbacks.stratum(d["spec"]) == name}
              for name in ("memory/callback", "memory/other", "none/callback", "none/other")}
    assert {name: len(set(chosen) & numbers) for name, numbers in strata.items()} == {
        "memory/callback": 3, "memory/other": 2, "none/callback": 3, "none/other": 3}
    assert sample(kept, 100) == list(range(21))


def test_the_windows_are_stage_1s(tmp_path: Path, tiny_models: dict[str, str]) -> None:
    """The windows the diagnostic judges are those Stage 1's builder trained (seed 0), read back from its rows."""
    kept = [dialogue(n, 6 + n % 7, ("이름은 민지",) * (n % 2)) for n in range(40)]
    sft.build(kept, Path(tiny_models["qat"]) / "tokenizer.model", {"banmal": "너는 친구야."}, tmp_path,
              heldout_per_mille=0)
    built: dict[int, list[tuple[int, int, int]]] = {}
    for line in (tmp_path / "train.jsonl").read_text().splitlines():
        row = json.loads(line)
        built.setdefault(row["number"], []).append((row["first"], row["last"], row["score_from"]))
    split = 0
    for d in kept:
        jobs = window_jobs(d)
        assert jobs == (built[d["number"]] if len(built[d["number"]]) == 2 else [])
        split += bool(jobs)
    assert 0 < split < len(kept)


def test_orphans_by_hand() -> None:
    # turns 0..11; a second window of turns 4..9 that scores turns 7..9 (0-based); the judge numbers turns from 1
    # within what it was shown: the window's 4 and 5 are turns 7 and 8; the whole dialogue's 9 and 2 are 8 and 1
    found = orphans([9, 2], [4, 5], first=4, last=10, score_from=7)
    assert found == {"scored": 3, "window": 2, "whole": 1, "window_only": 1, "whole_only": 0}
    assert orphans([12], [1], first=0, last=12, score_from=0) == {
        "scored": 12, "window": 1, "whole": 1, "window_only": 1, "whole_only": 1}
    assert orphans(None, [1], 0, 6, 0) is None and orphans([1], None, 0, 6, 0) is None


def test_excess_and_rules_by_hand() -> None:
    rows = [{"scored": 3, "window": 2, "whole": 1, "window_only": 1, "whole_only": 0},
            {"scored": 5, "window": 0, "whole": 0, "window_only": 0, "whole_only": 0}]
    found = excess(rows, resamples=200)
    assert found["point"] == pytest.approx((2 + 0 - 1 - 0) / (3 + 5))
    assert found["low"] <= found["point"] <= found["high"]
    assert excess([], 200) is None

    def reading(second: float | None, whole: float | None) -> dict[str, Any]:
        return {"windows": {"excess": None if second is None else {"point": second}},
                "whole": {"all": None if whole is None else {"point": whole}}}

    assert rules(reading(0.02, 0.01)) == {"windows_confirmed": True, "filter": True, "registered": RULES}
    assert rules(reading(0.0199, 0.0099))["windows_confirmed"] is False
    assert rules(reading(0.0199, 0.0099))["filter"] is False
    assert rules(reading(None, None))["windows_confirmed"] is None and rules(reading(None, None))["filter"] is None


def test_a_reading_by_hand(tmp_path: Path) -> None:
    root = tmp_path / "stage1"
    kept = [dialogue(10, 12, (), True), dialogue(11, 12, ("이름은 민지",)), dialogue(12, 6), dialogue(13, 12,
                                                                                                ("이름은 민지",), True)]
    write_jsonl(root / "full" / "data" / "kept.jsonl", kept)
    diag = root / "patch" / "diag"
    write_json(diag / "sample.json", {"numbers": [10, 11, 12, 13]})
    records(diag / "whole", [{"number": 0, "dialogue": 10, "flags": [2]}, {"number": 1, "dialogue": 11, "flags": []},
                             {"number": 2, "dialogue": 12, "flags": None}, {"number": 3, "dialogue": 13, "flags": [12]}])
    windows = [(n, part, *w) for n in (10, 11, 13) for part, w in enumerate(window_jobs(kept[n - 10]))]
    assert [(n, part) for n, part, *_ in windows] == [(10, 0), (10, 1), (11, 0), (11, 1), (13, 0), (13, 1)]
    flagged = {(10, 1): [1], (13, 1): None}                # dialogue 10's second window flags its first turn
    rows = [{"number": i, "dialogue": n, "part": part, "first": first, "last": last, "score_from": score_from,
             "flags": flagged.get((n, part), [])} for i, (n, part, first, last, score_from) in enumerate(windows)]
    records(diag / "windows", rows)
    probe = diag / "cells" / "probe"
    probe.mkdir(parents=True)
    (probe / ".done").write_text("")
    write_jsonl(probe / "conversations.jsonl", [
        {"id": f"dev-{s}/s0", "script": f"dev-{s}", "turns": [{"user": "응", "reply": "그렇구나"}] * 3} for s in (1, 2)])
    records(diag / "probe", [{"number": 0, "conversation": "dev-1/s0", "flags": [1]},
                             {"number": 1, "conversation": "dev-2/s0", "flags": []}])
    stage2 = tmp_path / "stage2"
    write_json(stage2 / "bench.json", {"claims": {"sft": {"rate": {"point": 0.07}, "flagged": 101, "replies": 1440}}})
    reading = read_diag(callbacks.Paths(root), argparse.Namespace(dry=True, stage2=stage2, reference_phase="full"))
    # the whole dialogues: 1 + 0 + 1 flags of 36 replies in the three that parsed
    assert reading["whole"]["parsed"] == 3 and reading["whole"]["all"]["point"] == pytest.approx(2 / 36)
    assert reading["whole"]["none/callback"]["point"] == pytest.approx(1 / 12)
    assert reading["whole"]["memory/other"]["point"] == 0.0 and "none/other" not in reading["whole"]
    # the second windows of dialogues 10 and 11 (13's did not parse): dialogue 10's flag is on its window's first
    # turn, which is scored only if the window scores from its start
    first10, last10, from10 = next((f, la, s) for n, part, f, la, s in windows if (n, part) == (10, 1))
    first11, last11, from11 = next((f, la, s) for n, part, f, la, s in windows if (n, part) == (11, 1))
    scored = (last10 - max(first10, from10)) + (last11 - max(first11, from11))
    in_window = int(first10 >= from10)                    # turn first10 is scored only if from10 <= first10
    assert reading["windows"]["dialogues"] == 2
    assert reading["windows"]["second"] == {"scored": scored, "window": in_window, "whole": 0,
                                            "window_only": in_window, "whole_only": 0}
    # the first windows score turns from the start: dialogue 10's whole-dialogue flag (its turn 2) falls in its first
    # window, which flags nothing; dialogue 13's (its turn 12) falls in neither of its windows' scored turns
    assert reading["windows"]["first"]["whole"] == 1 and reading["windows"]["first"]["window"] == 0
    assert reading["windows"]["first"]["whole_only"] == 1
    assert reading["probe"]["rate"]["point"] == pytest.approx(1 / 6) and reading["probe"]["parsed"] == 2
    assert reading["probe"]["bare_persona"]["point"] == 0.07 and reading["probe"]["bare_persona"]["replies"] == 1440
    assert reading["overlap"]["found"] and reading["overlap"]["shared"] == [] and reading["overlap"]["dialogues"] == []
    assert reading["rules"]["filter"] is True                       # 2/36 >= 1.0%
    # dialogue 12's stratum has no parsed answer: what the filter leaves is not predicted
    assert reading["filter_left"]["predicted"] is None and reading["filter_left"]["minimum"] == 30
    assert reading["filter_left"]["by_stratum"]["none/callback"] == {"dialogues": 1, "flagged_share": 1.0}
    shown = callbacks.render(reading)
    assert "v1.0: Stage 1's full Q4_0 file" in shown and "the filter is taken (whole at least 1.0%): True" in shown


def test_what_the_filter_would_leave_by_hand() -> None:
    kept = [dialogue(n, 6) for n in range(10)] + [dialogue(n, 6, ("이름은 민지",)) for n in range(10, 14)]
    whole = {0: {"flags": [3]}, 1: {"flags": []}, 2: {"flags": None}, 10: {"flags": []}, 11: {"flags": []}}
    found = callbacks.filter_left(kept, [0, 1, 2, 10, 11], whole, dry=False)
    # none/other: 1 of the 2 parsed flagged, so half of its 10 leave; memory/other: none of 2, so its 4 stay
    assert found == {"predicted": 9, "of": 14, "minimum": 17_500, "by_stratum": {
        "memory/other": {"dialogues": 4, "flagged_share": 0.0}, "none/other": {"dialogues": 10, "flagged_share": 0.5}}}


def test_overlap_by_hashes(tmp_path: Path) -> None:
    kept = [dialogue(n, 6) for n in range(4)]
    line = kept[2]["pairs"][3]["buddy"]
    assert len(korean.normalize(line)) >= LEAK_MIN_FORM
    index = tmp_path / "leak_index.json"
    write_json(index, {"sha256_16": [form_hash(korean.normalize(line)), "0" * 16]})
    found = overlap(kept, index)
    assert found["found"] and found["shared"] == [form_hash(korean.normalize(line))] and found["dialogues"] == [2]
    assert found["sealed_lines"] == 2 and overlap(kept, tmp_path / "missing.json") == {
        "index": str(tmp_path / "missing.json"), "found": False}
    # the real v2 index: these lines are not in it
    assert overlap(kept)["found"] is True and overlap(kept)["dialogues"] == []


def test_the_patchs_data(tmp_path: Path) -> None:
    root = tmp_path / "stage1"
    kept = [dialogue(n, 6) for n in range(10)]
    index = tmp_path / "leak_index.json"
    write_json(index, {"sha256_16": [form_hash(korean.normalize(kept[4]["pairs"][0]["user"]))]})
    with pytest.raises(SystemExit, match="the diagnostic runs before the patch"):
        patch_kept(root, kept, index)
    reading = root / "patch" / "diag" / "diag.json"
    write_json(reading, {"rules": {"windows_confirmed": True, "filter": None, "registered": RULES}})
    with pytest.raises(SystemExit, match="rule on the filter is not read"):
        patch_kept(root, kept, index)
    # the filter not taken: only the dialogue that holds a line of v2 is left out
    write_json(reading, {"rules": {"windows_confirmed": False, "filter": False, "registered": RULES}})
    left, decided = patch_kept(root, kept, index)
    assert [d["number"] for d in left] == [0, 1, 2, 3, 5, 6, 7, 8, 9]
    assert (decided["taken"], decided["left_out"], decided["sealed_v2"]["left_out"]) == (False, 0, 1)
    with pytest.raises(SystemExit, match="checked against the sealed suite v2"):
        patch_kept(root, kept, tmp_path / "missing.json")
    # the filter taken: it must be complete; then its flagged dialogues are left out, an unparsed answer stays in
    write_json(reading, {"rules": {"windows_confirmed": True, "filter": True, "registered": RULES}})
    with pytest.raises(SystemExit, match="has not run"):
        patch_kept(root, kept, index)
    filtered = root / "patch" / "filter"
    write_json(filtered / "inputs.json", {"jobs": 10})
    flags: dict[int, list[int] | None] = {1: [2], 6: [1, 4], 8: None}
    records(filtered, [{"number": i, "dialogue": n, "flags": flags.get(n, [])} for i, n in enumerate(range(9))])
    with pytest.raises(SystemExit, match="not complete"):
        patch_kept(root, kept, index)
    records(filtered, [{"number": i, "dialogue": n, "flags": flags.get(n, [])} for i, n in enumerate(range(10))])
    left, decided = patch_kept(root, kept, index)
    assert [d["number"] for d in left] == [0, 2, 3, 5, 7, 8, 9]
    assert (decided["taken"], decided["left_out"], decided["unparsed"]) == (True, 2, 1)
    assert decided["sealed_v2"]["left_out"] == 1 and decided["rules"]["filter"] is True
