# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The sealed suites: v1 (data/sealed; docs/stage1.md, Section 3) and v2 (data/sealed_v2; docs/stage1_1.md,
Section 5). For each, the committed files are the builder's and the suite shares no line with the development
probes; v2 shares no hashed line with v1; the filters know both only as hashes; only Stage 2's runner names a suite
(docs/stage2.md, R12), once, in the path its guard opens; and the registrations name the files they froze."""

from __future__ import annotations

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from ko_suda import korean
from ko_suda.common import file_sha256
from ko_suda.filters import LEAK_MIN_FORM, LeakIndex, dev_lines, form_hash

ROOT = Path(__file__).resolve().parent.parent
SEALED = ROOT / "data" / "sealed"


def builder():
    spec = importlib.util.spec_from_file_location("make_banter_sealed", ROOT / "scripts" / "make_banter_sealed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def suite_lines(make, suite: str) -> tuple[dict[str, list[str]], dict[str, list[str]], list[str]]:
    pools, topics = make.read_bank(make.files(suite)["bank"])
    return pools, topics, [line for group in (pools, topics) for rows in group.values() for line in rows]


@pytest.mark.parametrize("suite", ["v1", "v2"])
def test_the_committed_suite_is_the_builders(suite: str) -> None:
    make = builder()
    pools, topics, _ = suite_lines(make, suite)
    found = make.files(suite)
    scripts = make.build(pools, topics, make.SUITES[suite]["seed"], make.SUITES[suite]["prefix"])
    assert found["suite"].read_text(encoding="utf-8") == make.render(scripts)
    assert found["index"].read_text(encoding="utf-8") == make.leak_index(pools, topics)
    assert make.outputs(suite) == {found["suite"]: make.render(scripts), found["index"]: make.leak_index(pools, topics)}
    assert all(s["id"].startswith(make.SUITES[suite]["prefix"] + "-") for s in scripts)
    assert len(scripts) == 200 and len({s["id"] for s in scripts}) == 200 and len(topics) == 100
    assert Counter(s["topic"] for s in scripts) == Counter({name: 2 for name in topics})
    for script in scripts:
        kinds = [turn["kind"] for turn in script["turns"]]
        assert kinds == list(make.SCHEDULES["ab".index(script["variant"])]) and len(kinds) == 12
        assert [t["text"] for t in script["turns"] if t["kind"].startswith("T")] == topics[script["topic"]]
        moves = [t["text"] for t in script["turns"] if not t["kind"].startswith("T")]
        assert len(moves) == len(set(moves)) == 7 and all(any(m in pool for pool in pools.values()) for m in moves)
    pairs = {(a["turns"][1]["text"], b["turns"][1]["text"]) for a, b in zip(scripts[::2], scripts[1::2], strict=True)}
    assert len(pairs) > 50                                   # the two scripts of a topic do not move alike


def test_v1_is_built_as_it_was() -> None:
    """The registry keeps v1's builder byte for byte: its defaults, seed and prefix are those it was frozen with."""
    make = builder()
    assert (make.BANK, make.OUT, make.INDEX, make.SEED) == (make.files("v1")["bank"], make.files("v1")["suite"],
                                                              make.files("v1")["index"], 20261306)
    pools, topics = make.read_bank()
    assert make.build(pools, topics) == make.build(pools, topics, 20261306, "sealed")
    assert make.SUITES["v2"]["seed"] != make.SUITES["v1"]["seed"]


def test_a_frozen_file_is_never_written_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make = builder()
    for name in ("banter_bank_sealed.txt", "banter_sealed.jsonl", "leak_index.json"):
        (tmp_path / name).write_bytes((ROOT / "data" / "sealed_v2" / name).read_bytes())
    monkeypatch.setitem(make.SUITES, "v2", {**make.SUITES["v2"], "dir": tmp_path})
    monkeypatch.setattr("sys.argv", ["make_banter_sealed.py", "--suite", "v2"])
    assert make.main() == 0                                   # what exists and matches is left as it is
    (tmp_path / "leak_index.json").write_text("{}\n")
    assert make.main() == 1 and (tmp_path / "leak_index.json").read_text() == "{}\n"
    monkeypatch.setattr("sys.argv", ["make_banter_sealed.py", "--check", "--suite", "v2"])
    assert make.main() == 1


@pytest.mark.parametrize("suite", ["v1", "v2"])
def test_the_suite_shares_no_line_with_the_development_probes(suite: str) -> None:
    make = builder()
    pools, topics, lines = suite_lines(make, suite)
    assert len(lines) == len(set(lines)) == 100 * 5 + 6 * 12
    development = LeakIndex(dev_lines())
    assert not [line for line in lines if development.hit(line)]
    sealed = LeakIndex(lines)
    assert not [line for line in dev_lines() if sealed.hit(line)]


def test_v2_shares_no_hashed_line_with_v1() -> None:
    make = builder()
    _, _, lines = suite_lines(make, "v2")
    v1 = set(json.loads((SEALED / "leak_index.json").read_text())["sha256_16"])
    v2 = set(json.loads(make.files("v2")["index"].read_text())["sha256_16"])
    assert not v1 & v2 and len(v2) > 500
    assert not [line for line in lines if len(korean.normalize(line)) >= LEAK_MIN_FORM
                and form_hash(korean.normalize(line)) in v1]


def test_v2_is_in_no_other_file() -> None:
    """No line of v2 that the leak rule hashes is, in its comparison form, a line or a quoted string of any other
    text file of the repository (tests and their fixtures included): the suite still to be opened is nowhere else."""
    make = builder()
    _, _, lines = suite_lines(make, "v2")
    forms = {korean.normalize(line) for line in lines if len(korean.normalize(line)) >= LEAK_MIN_FORM}
    skip = {".git", "runs", ".venv", "__pycache__", "sealed", "sealed_v2"}
    found = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in {".py", ".json", ".jsonl", ".md", ".txt", ".sh"} or \
                skip & set(path.relative_to(ROOT).parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        pieces = set(re.findall(r'"([^"\n]{4,200})"', text)) | set(text.splitlines())
        found += [str(path.relative_to(ROOT)) for piece in pieces if korean.normalize(piece) in forms]
    assert not found


@pytest.mark.parametrize("suite", ["v1", "v2"])
def test_the_filters_know_the_suite_only_as_hashes(suite: str) -> None:
    make = builder()
    _, topics, lines = suite_lines(make, suite)
    hashed = set(json.loads(make.files(suite)["index"].read_text())["sha256_16"])
    long_forms = {korean.normalize(line) for line in lines if len(korean.normalize(line)) >= LEAK_MIN_FORM}
    assert hashed == {form_hash(form) for form in long_forms} and len(hashed) > 500
    index = LeakIndex.default()                               # every suite's index (data/sealed*/leak_index.json)
    assert all(index.hit(line) for line in lines if len(korean.normalize(line)) >= LEAK_MIN_FORM)
    name = {"v1": "bot-name", "v2": "bot-remember"}[suite]
    assert index.hit(topics[name][0] + "!!") and not index.hit(topics[name][0] + " 진짜로")   # exact only


def test_only_stage_2s_runner_names_a_suite() -> None:
    # the filters read leak_index.json alone; no module names a bank, and only Stage 2's runner names the suites'
    # file, once, in the path its guard opens (ko_suda.stage2.sealed_file, read by sealed_scripts)
    runner = ROOT / "ko_suda" / "stage2.py"
    for path in (ROOT / "ko_suda").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "banter_bank_sealed" not in text, path
        assert text.count("banter_sealed") == (1 if path == runner else 0), path
    assert 'return SUITES[suite]["dir"] / "banter_sealed.jsonl"' in runner.read_text(encoding="utf-8")
    assert 'DATA.glob("sealed*/leak_index.json")' in (ROOT / "ko_suda" / "filters.py").read_text(encoding="utf-8")


def test_the_registrations_name_the_frozen_files() -> None:
    from ko_suda.stage2 import SEALED_SHA256, SUITES

    for suite, registration in (("v1", "stage1.md"), ("v2", "stage1_1.md")):
        document = (ROOT / "docs" / registration).read_text(encoding="utf-8")
        for name in ("banter_sealed.jsonl", "banter_bank_sealed.txt", "leak_index.json")[:3 if suite == "v2" else 2]:
            digest = file_sha256(SUITES[suite]["dir"] / name)
            assert re.search(rf"`{re.escape(name)}`[^|\n]*\|[^|\n]*`{digest}`", document), (suite, name)
        assert SUITES[suite]["sha256"] == file_sha256(SUITES[suite]["dir"] / "banter_sealed.jsonl")
    digest = file_sha256(SEALED / "banter_sealed.jsonl")
    assert SEALED_SHA256 == digest and f"`{digest}`" in (ROOT / "docs" / "stage2.md").read_text(encoding="utf-8")
