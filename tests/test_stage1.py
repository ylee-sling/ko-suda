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
from pathlib import Path
from typing import Any

import pytest

from ko_suda import hub, stage1
from ko_suda.stage1 import GATES, Sizes, gates

ROOT = Path(__file__).resolve().parent.parent


def test_registered_sizes() -> None:
    pilot, full = Sizes.of("pilot", False), Sizes.of("full", False)
    assert (pilot.keep_target, pilot.keep_minimum, pilot.gen_hours) == (6_000, 5_000, 10.0)
    assert (full.keep_target, full.keep_minimum, full.gen_hours) == (24_000, 20_000, 36.0)
    assert (pilot.epochs, pilot.rank, pilot.alpha, pilot.lr, pilot.batch_size) == (3.0, 16, 32.0, 2e-4, 16)
    assert (pilot.parallel, pilot.slot_context, pilot.n_predict, pilot.micro_tokens) == (16, 4_096, 1_536, 4_096)
    assert full.epochs == pilot.epochs and full.rank == pilot.rank and Sizes.of("pilot", True).keep_target == 24
    assert GATES == {"drift_max": 0.005, "markdown_max": 0.002, "short_ok_min": 0.95, "polite_max": 0.005,
                     "mean_chars": [25.0, 85.0]}
    assert stage1.TEACHER_REPO == "google/gemma-4-26B-A4B-it-qat-q4_0-gguf" and stage1.BASE_VARIANT == "qat-q4_0"


def reading(**changes: Any) -> dict[str, Any]:
    """A reading on which every gate holds, with ``changes`` to the fine-tuned file's deploy cell."""
    def cell(drift: float, markdown: float, short_ok: float, collapsed: float, chars: float, polite: float
             ) -> dict[str, Any]:
        return {"rates": {"drift": {"point": drift}, "markdown": {"point": markdown}, "short_ok": {"point": short_ok}},
                "collapsed_by_end": {"point": collapsed}, "mean_chars": {"point": chars}, "polite": {"point": polite}}

    tuned = dict(drift=0.004, markdown=0.002, short_ok=0.951, collapsed=0.05, chars=40.0, polite=0.005)
    tuned.update({k: v for k, v in changes.items() if k in tuned})
    out: dict[str, Any] = {
        "sizes": {"keep_minimum": 5_000}, "data": {"kept": changes.get("kept", 5_000)},
        "sft": {"engine_parity": {"examples": 32, "identical": changes.get("identical", 32)}},
        "export": {"blocks": {"equal_share": changes.get("blocks", 1.0)},
                   "files": {"q4_0": {"bytes": changes.get("bytes", 720_400_000)}}},
        "banter": {"base": {"deploy": cell(0.052, 0.009, 0.9, 0.058, 16.5, 0.012)}, "sft": {"deploy": cell(**tuned)}}}
    for missing in changes.get("missing", ()):
        out.pop(missing) if missing in out else out["banter"].pop(missing)
    return out


def test_gates_by_hand() -> None:
    assert gates(reading()) == {"D": True, "E": True, "G1": True, "G2": True, "G3": True, "G4": True, "G5": True,
                                "G6": True, "verdict": "go"}
    for changes, gate in (({"kept": 4_999}, "D"), ({"identical": 31}, "E"), ({"blocks": 0.999}, "E"),
                          ({"bytes": 900_000_001}, "E"), ({"drift": 0.005}, "G1"), ({"markdown": 0.0021}, "G2"),
                          ({"short_ok": 0.95}, "G3"), ({"collapsed": 0.058}, "G4"), ({"chars": 24.9}, "G5"),
                          ({"chars": 85.1}, "G5"), ({"polite": 0.0051}, "G6")):
        result = gates(reading(**changes))
        assert result[gate] is False and result["verdict"] == "stop", changes
        assert [k for k, v in result.items() if v is False] == [gate], changes
    assert gates(reading(bytes=900_000_000, chars=25.0))["verdict"] == "go"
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
