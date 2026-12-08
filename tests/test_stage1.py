# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 1's runner (ko_suda/stage1.py): the registered sizes and gates by hand, the paired differences by hand, the
teacher's licence rule against a stand-in Hub, and, where llama.cpp and torch are on the machine, the dry run end to
end through the machine's own script."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from ko_suda import filters, hub, stage1
from ko_suda.stage1 import GATES, Sizes, gates

ROOT = Path(__file__).resolve().parent.parent


def test_registered_sizes() -> None:
    pilot, full = Sizes.of("pilot", False), Sizes.of("full", False)
    assert (pilot.keep_target, pilot.keep_minimum, pilot.gen_hours) == (6_000, 5_000, 10.0)
    assert (full.keep_target, full.keep_minimum, full.gen_hours) == (24_000, 20_000, 36.0)
    assert (pilot.epochs, pilot.rank, pilot.alpha, pilot.lr, pilot.batch_size) == (3.0, 16, 32.0, 2e-4, 16)
    assert (pilot.parallel, pilot.slot_context, pilot.n_predict, pilot.micro_tokens) == (16, 4_096, 1_536, 4_096)
    assert full.epochs == pilot.epochs and full.rank == pilot.rank and Sizes.of("pilot", True).keep_target == 24
    # amended on 7 December 2026, before the pilot: G5 in non-space characters (about 25 to 65 as typed), apart
    # from the data's own band (about 20 to 65 as typed)
    assert GATES == {"drift_max": 0.005, "markdown_max": 0.002, "short_ok_min": 0.95, "polite_max": 0.005,
                     "mean_chars": [19.0, 49.0]}
    assert filters.MEAN_CHARS == (15.0, 49.0)
    assert stage1.TEACHER_REPO == "google/gemma-4-26B-A4B-it-qat-q4_0-gguf" and stage1.BASE_VARIANT == "qat-q4_0"


def test_the_patch_phase() -> None:
    """Stage 1.1's patch (docs/stage1_1.md, D2 and D3): the full run's sizes with whole dialogues, the empty slot
    written out and 10 dialogues a batch; its data from the full run."""
    full, patch = Sizes.of("full", False), Sizes.of("patch", False)
    changed = {k: v for k, v in asdict(patch).items() if asdict(full)[k] != v}
    # amended after the diagnostic (8 December 2026): D1 withdrawn, gate D at 17,500
    assert changed == {"batch_size": 10, "policy": "whole", "keep_minimum": 17_500}
    assert (full.policy, full.empty_slot, Sizes.of("pilot", False).policy) == ("windows", False, "windows")
    dry = Sizes.of("patch", True)
    assert (dry.batch_size, dry.policy, dry.empty_slot, dry.keep_target, dry.keep_minimum) == (5, "whole", False, 40,
                                                                                               30)
    assert stage1.PHASES == ("pilot", "full", "patch") and stage1.DATA_FROM == {"patch": "full"}
    assert stage1.system_for(patch, "너는 친구야.") == stage1.system_for(full, "너는 친구야.") == "너는 친구야."
    written = replace(patch, empty_slot=True)                     # the mechanism, kept for a later registration
    assert stage1.system_for(written, "너는 친구야.") == "너는 친구야.\n\n사용자에 대해 기억하고 있는 것: 없음"
    assert stage1.system_for(written, "너는 친구야.", ["이름은 민지"]) == stage1.system_for(full, "너는 친구야.",
                                                                                       ["이름은 민지"])


def test_the_patch_writes_no_dialogue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The patch's gen takes the full run's kept dialogues through ko_suda.callbacks.patch_kept (here the filter is
    not taken and no line of the sealed suite v2 is held), records where they came from, stops before training
    under gate D's number, and Stage 1's reading says what it used."""
    from ko_suda.common import read_jsonl, write_json, write_jsonl

    kept = [{"number": n, "spec": {"register": "banmal", "group": "food", "facts": [], "moves": ["react"]},
             "pairs": [{"user": f"오늘 {n}번째 얘기 들어볼래", "buddy": f"응 {n}번째 얘기 좋아"}] * 6} for n in range(5)]
    write_jsonl(tmp_path / "full" / "data" / "kept.jsonl", kept)
    write_json(tmp_path / "patch" / "diag" / "diag.json", {"rules": {"windows_confirmed": True, "filter": False}})
    args = argparse.Namespace(root=tmp_path, phase="patch", dry=False)
    for _ in range(2):                                            # not complete: tried again, and stopped again
        with pytest.raises(SystemExit, match="under the 17500 gate D asks"):
            stage1.gen(args)
    chosen = json.loads((tmp_path / "patch" / "data" / "selection.json").read_text())
    assert (chosen["complete"], chosen["source_kept"], chosen["kept"]) == (False, 5, 5)
    registered = Sizes.of
    monkeypatch.setattr(stage1.Sizes, "of", staticmethod(lambda phase, dry: replace(registered(phase, dry),
                                                                                    keep_minimum=5)))
    assert stage1.gen(args) == 0
    assert read_jsonl(tmp_path / "patch" / "data" / "kept.jsonl") == kept
    chosen = json.loads((tmp_path / "patch" / "data" / "selection.json").read_text())
    assert (chosen["complete"], chosen["source_kept"], chosen["kept"]) == (True, 5, 5)
    assert chosen["filter"]["taken"] is False and chosen["filter"]["sealed_v2"]["left_out"] == 0
    assert chosen["source"] == str(tmp_path / "full" / "data" / "kept.jsonl") and chosen["sizes"]["policy"] == "whole"
    assert stage1.gen(args) == 0                                  # done: left as it is
    result = stage1.read_stage1(tmp_path, "patch", False)
    assert result["gates"]["D"] is True
    report = stage1.render(result)
    assert "No dialogue was written: 5 kept dialogues of" in report
    assert "(the diagnostic's rule did not take the filter): 5 used." in report


def reading(**changes: Any) -> dict[str, Any]:
    """A reading on which every gate holds, with ``changes`` to the fine-tuned file's deploy cell. ``polite`` is
    Stage 0's register measure, reported only; ``polite_any`` is G6's."""
    def cell(drift: float, markdown: float, short_ok: float, collapsed: float, chars: float, polite: float,
             polite_any: float) -> dict[str, Any]:
        return {"rates": {"drift": {"point": drift}, "markdown": {"point": markdown}, "short_ok": {"point": short_ok}},
                "collapsed_by_end": {"point": collapsed}, "mean_chars": {"point": chars}, "polite": {"point": polite},
                "polite_any": {"point": polite_any}}

    tuned = dict(drift=0.004, markdown=0.002, short_ok=0.951, collapsed=0.05, chars=30.0, polite=0.02,
                 polite_any=0.005)
    tuned.update({k: v for k, v in changes.items() if k in tuned})
    out: dict[str, Any] = {
        "sizes": {"keep_minimum": 5_000}, "data": {"kept": changes.get("kept", 5_000)},
        "sft": {"engine_parity": {"examples": 32, "identical": changes.get("identical", 32)}},
        "export": {"blocks": {"equal_share": changes.get("blocks", 1.0)},
                   "files": {"q4_0": {"bytes": changes.get("bytes", 720_400_000)}}},
        "banter": {"base": {"deploy": cell(0.052, 0.009, 0.9, 0.058, 16.5, 0.012, 0.012)},
                   "sft": {"deploy": cell(**tuned)}}}
    for missing in changes.get("missing", ()):
        out.pop(missing) if missing in out else out["banter"].pop(missing)
    return out


def test_gates_by_hand() -> None:
    assert gates(reading()) == {"D": True, "E": True, "G1": True, "G2": True, "G3": True, "G4": True, "G5": True,
                                "G6": True, "verdict": "go"}
    for changes, gate in (({"kept": 4_999}, "D"), ({"identical": 31}, "E"), ({"blocks": 0.999}, "E"),
                          ({"bytes": 900_000_001}, "E"), ({"drift": 0.005}, "G1"), ({"markdown": 0.0021}, "G2"),
                          ({"short_ok": 0.95}, "G3"), ({"collapsed": 0.058}, "G4"), ({"chars": 18.9}, "G5"),
                          ({"chars": 49.1}, "G5"), ({"polite_any": 0.0051}, "G6")):
        result = gates(reading(**changes))
        assert result[gate] is False and result["verdict"] == "stop", changes
        assert [k for k, v in result.items() if v is False] == [gate], changes
    assert gates(reading(bytes=900_000_000, chars=19.0))["verdict"] == "go"
    assert gates(reading(chars=49.0, polite=0.5))["verdict"] == "go"      # Stage 0's measure gates nothing
    unread = gates(reading(missing=["sft"]))                # the examples were not built: E cannot be read
    assert unread["E"] is None and unread["verdict"] == "not read"
    no_cells = gates(reading(missing=["base"]))
    assert no_cells["G1"] is None and no_cells["G4"] is None and no_cells["verdict"] == "not read"
    assert gates(reading(missing=["base"], kept=10))["verdict"] == "stop"   # a failed gate decides without the rest


def test_paired_differences_by_hand() -> None:
    def conversation(script: str, seed: int, replies: list[str]) -> dict[str, Any]:
        return {"id": f"{script}/s{seed}", "script": script, "seed": seed,
                "turns": [{"user": "뭐 해", "reply": reply, "stop_type": "eos"} for reply in replies]}

    base = [conversation("a", 0, ["밥 먹는 중이야", "밥 먹는 중이야"]), conversation("b", 0, ["hello there", "응 그래"])]
    tuned = [conversation("a", 0, ["밥 먹는 중이야 너는?", "이제 다 먹었어"]), conversation("b", 0, ["안녕 반가워", "응 그래"]),
             conversation("c", 0, ["짝이 없는 대화"])]
    paired = stage1._paired(base, tuned, resamples=50)
    # base: script a repeats its reply (collapsed), script b drifts once in 4 replies; the fine-tuned do neither
    assert paired["conversations"] == 2 and paired["scripts"] == 2
    assert paired["collapsed"]["point"] == pytest.approx(0.0 - 0.5)
    assert paired["drift"]["point"] == pytest.approx(0.0 - 0.25)
    chars = lambda rows: sum(sum(1 for ch in t["reply"] if not ch.isspace()) for c in rows for t in c["turns"]) / 4  # noqa: E731
    assert paired["mean_chars"]["point"] == pytest.approx(chars(tuned[:2]) - chars(base))


def test_polite_any_share_by_hand() -> None:
    def conversation(script: str, replies: list[str]) -> dict[str, Any]:
        return {"script": script, "turns": [{"user": "뭐 해", "reply": reply} for reply in replies]}

    rows = [conversation("a", ["그니까 ㅋㅋ", "그거 진짜 중요해"]),               # banmal that Stage 0 misreads: 0 of 2
            conversation("a", ["알겠어요", "응 알겠어"]),                         # 1 of 2
            conversation("b", ["좋네ㅋㅋ 근데 뭐 먹을래요", "ㅋㅋㅋ", "헐 대박"])]  # 1 of 3
    share = stage1.polite_any_share(rows, resamples=50)
    assert share["point"] == pytest.approx(2 / 7) and share["n"] == 2


USERS = ["야 나 오늘 지하철에서 졸다가 종점까지 갔어", "바다는 무슨 차고지만 보이더라", "ㅋㅋ", "반대편 타고 왔지 이번엔 서서 왔어",
         "너라면 안 졸 자신 있어?", "인정 ㅋㅋ 나 이제 씻으러 간다"]


def record(number: int, register: str, replies: list[str]) -> dict[str, Any]:
    text = "\n".join(line for user, reply in zip(USERS, replies, strict=True) for line in (f"U: {user}", f"B: {reply}"))
    return {"number": number, "spec": {"register": register}, "text": text, "stop_type": "eos"}


def test_bench_report_by_hand() -> None:
    usual = ["헐 종점이라니 ㅋㅋㅋ 거의 여행을 다녀왔네. 내려서 바다는 안 보였어?", "차고지 구경이라니 아무나 못 하는 경험이다.",
             "근데 돌아오는 건 어떻게 했어? 설마 또 졸아서 왕복한 건 아니지?", "잘했다 서서 가는 게 답이야.",
             "솔직히 나도 앉으면 바로 기절하는 편이라 할 말이 없다 ㅋㅋ", "그래 씻고 푹 자. 내일은 회사에서 내리는 거다!"]
    middling = ["점심 메뉴 고르는 것도 일이겠네 ㅋㅋㅋ 뭐 먹을래?", "아 그거 완전 공감 ㅋㅋ 나도 맨날 그래",   # mean 15.8
                "오 대박 드디어 붙었구나! 진짜 축하해", "그니까 말이야 요즘 날씨 진짜 미쳤어", "에이 설마 그 정도는 아니겠지",
                "그럼 오늘은 푹 쉬어. 내일 또 얘기하자"]
    short = ["떡볶이가 국룰이지", "헐 진짜 그랬어?", "그건 좀 그렇다", "ㅋㅋ 그니까 말이야", "에이 설마 그럴 리가", "응 잘 자 내일 봐"]
    polite = ["헐 종점이요? 거의 여행 다녀오셨네요.", "차고지 구경은 아무나 못 하죠 ㅋㅋ", "오 진짜 부럽다~ 저도 가 보고 싶어요",
              "그래도 서서 오신 건 정말 잘하셨어요.", "저도 앉기만 하면 바로 졸아요 ㅎㅎ", "푹 쉬세요! 내일은 꼭 회사에서 내리세요."]
    raw = [record(0, "banmal", usual), record(1, "banmal", middling), record(2, "banmal", short),
           record(3, "jondaemal", polite), {**record(4, "banmal", usual), "text": "대본\n" + record(4, "banmal", usual)["text"]}]
    report = stage1.bench_report(raw, {}, filters.Context())

    def nonspace(text: str) -> int:
        return sum(1 for ch in text if not ch.isspace())

    replies = usual + middling + short + polite
    assert report["replies"] == 24
    assert report["reply_chars"]["mean"] == pytest.approx(sum(nonspace(r) for r in replies) / 24)
    assert report["reply_typed"]["mean"] == pytest.approx(sum(len(r) for r in replies) / 24)
    ordered = sorted(nonspace(r) for r in replies)
    assert (report["reply_chars"]["p10"], report["reply_chars"]["p50"], report["reply_chars"]["p90"]) == \
        (ordered[2], ordered[11], ordered[21])                     # nearest rank: ceil(0.1 * 24) = 3rd, 12th, 22nd
    means = [sum(nonspace(r) for r in d) / 6 for d in (usual, middling, short)]
    assert means[1] == pytest.approx(95 / 6) and means[2] < 10.0 and means[0] == pytest.approx(132 / 6)
    # dialogue 1 passes up to a floor of 15, dialogue 0 up to 20, dialogue 2 at none, dialogue 3 (register) never
    assert report["mean_floors"] == {"10": 2, "12.5": 2, "15": 2, "17.5": 1, "20": 1, "25": 0}
    assert report["alone"] == {"format:label": 1, "mean_length": 1, "register": 1}
    assert report["register"] == {"banmal": {"dialogues": 3, "left_out": 0}, "jondaemal": {"dialogues": 1, "left_out": 1}}
    assert report["register_examples"] == [{"number": 3, "register": "jondaemal", "sentence": "오 진짜 부럽다"}]
    # two sentences: replies 1, 3 and 6 of usual, 3 and 6 of middling, 1 and 6 of polite (Stage 0's cut: no tilde)
    assert report["sentences"] == {"1": 17, "2": 7}
    assert report["openers"][0][1] >= 1 and report["kept_chars"] is None    # nothing judged, nothing kept
    judged = {0: {"자연스러움": 5, "재치": 4, "일관성": 5}, 1: {"자연스러움": 4, "재치": 3, "일관성": 4}}
    kept = stage1.bench_report(raw, judged, filters.Context())["kept_chars"]
    assert kept["mean"] == pytest.approx(sum(nonspace(r) for r in usual + middling) / 12)


def test_rules_fingerprint() -> None:
    pilot = Sizes.of("pilot", False)
    assert stage1.rules_sha256(pilot) == stage1.rules_sha256(Sizes.of("pilot", False))
    assert len(stage1.rules_sha256(pilot)) == 16 and stage1.rules_sha256(pilot) != stage1.rules_sha256(
        Sizes.of("pilot", True))


def test_the_teacher_must_be_apache_and_one_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listing = {"asked": "google/teacher", "repo": "google/teacher", "found": True, "sha": "ab" * 20, "gated": False,
               "license": "apache-2.0", "files": {"README.md": {"size": 5}, "teacher_q4_0-it.gguf": {"size": 9},
                                                  "teacher-mmproj.gguf": {"size": 3}}}
    answers = {"info": listing}

    def download(info: dict[str, Any], target: Path, filenames: Any = None, **_: Any) -> str:
        target.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            (target / name).write_bytes(b"x" * 9)
        return "downloaded"

    monkeypatch.setattr(hub, "hub_info", lambda repo: answers["info"])
    monkeypatch.setattr(hub, "download", download)
    monkeypatch.setattr(hub, "verify", lambda target, info, names=None: {n: {"same": True} for n in names})
    args = argparse.Namespace(dry=False, teacher="google/teacher", assets=tmp_path / "assets")
    paths = stage1.Paths(tmp_path / "root", "pilot")
    info = stage1._teacher_file(args, paths)
    assert info["file"] == "teacher_q4_0-it.gguf" and info["bytes"] == 9 and info["license"] == "apache-2.0"
    assert Path(info["gguf"]).exists() and info["commit"] == "ab" * 20
    for change, message in (({"license": "gemma"}, "Apache-2.0 teacher only"), ({"found": False, "errors": ["404"]},
                                                                                  "not found"),
                            ({"files": {"a.gguf": {"size": 1}, "b.gguf": {"size": 1}}}, "exactly one model file")):
        answers["info"] = {**listing, **change}
        with pytest.raises(SystemExit) as error:
            stage1._teacher_file(args, paths)
        assert message in str(error.value)


def test_dry_run_end_to_end(llama_backend: Path) -> None:
    """Every part on the stand-ins through the machine's script: the filters catch the composed defects, the engine
    tokenises the examples' prompts as the builder does, the exported Q4_0 file is Q4_0 of the merged checkpoint,
    every cell is done, and the pilot's dialogues are the first of the full run's."""
    pytest.importorskip("torch")
    pytest.importorskip("sentencepiece")
    dry = ROOT / "runs" / f"dry-s1-test-{os.getpid()}"
    resolved = json.loads(llama_backend.read_text())
    env = {**os.environ, "PY": sys.executable, "KO_SUDA_LLAMA_CPP": resolved["root"], "DRY": str(dry)}
    try:
        done = subprocess.run(["bash", "scripts/ncp/stage1.sh", "dry"], cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=1_800, check=False)
        assert done.returncode == 0, (done.stdout + done.stderr)[-4_000:]
        root = dry / "stage1"
        result = json.loads((root / "pilot" / "stage1.json").read_text())
        assert result["dry_run"] is True and set(result["cells"].values()) == {"done"} and len(result["cells"]) == 6
        data = result["data"]
        assert data["kept"] == 24 and data["stand_in"] is True and data["stopped_by"] == "the number of kept dialogues"
        assert {"leak", "register", "script:buddy", "format:label", "judge:low"} <= set(data["reasons"])
        assert data["raw"] % 32 == 0 and data["kept_all"] >= 24
        kept = [json.loads(line) for line in (root / "pilot" / "data" / "kept.jsonl").read_text().splitlines()]
        assert all(d["number"] % 8 < 5 and d["number"] % 16 != 9 and d["number"] % 11 != 3 for d in kept)
        full = [json.loads(line)["number"] for line in (root / "full" / "data" / "kept.jsonl").read_text().splitlines()]
        assert len(full) == 40 and full[:24] == [d["number"] for d in kept]
        parity = result["sft"]["engine_parity"]
        assert parity["examples"] == parity["identical"] == 4 and result["sft"]["heldout"]["examples"] > 0
        assert result["training"]["step"] == result["training"]["config"]["steps"] > 0
        assert result["export"]["blocks"]["equal_share"] == 1.0 and result["merge"]["merged"] == 28
        assert result["gates"]["D"] is True and result["gates"]["E"] is True
        assert result["gates"]["verdict"] in ("go", "stop")                 # read, whatever a stand-in gives
        for name in ("base", "sft"):
            assert result["banter"][name]["deploy"]["conversations"] == 12
            assert result["banter"][name]["deploy"]["settings_match"] is True
        assert result["paired"]["deploy"]["conversations"] == 12 and result["ppl"]["sft-q4_0"]["kld"] is not None
        bench = result["teacher"]["bench"]
        assert bench["stand_in"] is True and bench["dialogues"] == 4 and bench["parsed"] >= 1
        report = (root / "pilot" / "stage1.md").read_text(encoding="utf-8")
        assert "DRY RUN" in report and "| G4 |" in report and "## 4. Banter" in report
        shown = subprocess.run(["bash", "scripts/ncp/stage1.sh", "show"], cwd=ROOT, capture_output=True, text=True,
                               env={**env, "ROOT1": str(root)}, timeout=120, check=False)
        assert shown.returncode == 0 and "DRY RUN" in shown.stdout
        refused = subprocess.run(["bash", "scripts/ncp/stage1.sh", "fg"], cwd=ROOT, capture_output=True, text=True,
                                 env={**env, "ROOT1": str(root), "PHASE": "full", "REQUIRE_GPU": "0",
                                      "STAGE0": str(dry / "stage0"), "ASSETS": str(dry / "assets")},
                                 timeout=300, check=False)
        if result["gates"]["verdict"] != "go":                              # the full run waits for the pilot's go
            assert refused.returncode != 0 and "only after the pilot's go" in refused.stderr
    finally:
        shutil.rmtree(dry, ignore_errors=True)
