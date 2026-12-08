# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The sealed suite (data/sealed; docs/stage1.md, Section 3): the committed files are the builder's, the suite
shares no line with the development probes, Stage 1's code knows it only as hashes, only Stage 2's runner names it
(docs/stage2.md, R12), and both registrations name the file they froze."""

from __future__ import annotations

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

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


def test_the_committed_suite_is_the_builders() -> None:
    make = builder()
    pools, topics = make.read_bank()
    scripts = make.build(pools, topics)
    assert (SEALED / "banter_sealed.jsonl").read_text(encoding="utf-8") == make.render(scripts)
    assert (SEALED / "leak_index.json").read_text(encoding="utf-8") == make.leak_index(pools, topics)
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


def test_the_suite_shares_no_line_with_the_development_probes() -> None:
    make = builder()
    pools, topics = make.read_bank()
    lines = [line for group in (pools, topics) for rows in group.values() for line in rows]
    assert len(lines) == len(set(lines)) == 100 * 5 + 6 * 12
    development = LeakIndex(dev_lines())
    assert not [line for line in lines if development.hit(line)]
    sealed = LeakIndex(lines)
    assert not [line for line in dev_lines() if sealed.hit(line)]


def test_stage_1_knows_the_suite_only_as_hashes() -> None:
    make = builder()
    pools, topics = make.read_bank()
    lines = [line for group in (pools, topics) for rows in group.values() for line in rows]
    hashed = set(json.loads((SEALED / "leak_index.json").read_text())["sha256_16"])
    long_forms = {korean.normalize(line) for line in lines if len(korean.normalize(line)) >= LEAK_MIN_FORM}
    assert hashed == {form_hash(form) for form in long_forms} and len(hashed) > 500
    index = LeakIndex.default()
    assert all(index.hit(line) for line in lines if len(korean.normalize(line)) >= LEAK_MIN_FORM)
    assert index.hit(topics["bot-name"][0] + "!!") and not index.hit(topics["bot-name"][0] + " 진짜로")   # exact only
    # the filters read leak_index.json alone; no module names the bank, and only Stage 2's runner names the suite,
    # once, in the path its guard opens (ko_suda.stage2.sealed_scripts)
    runner = ROOT / "ko_suda" / "stage2.py"
    for path in (ROOT / "ko_suda").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "banter_bank_sealed" not in text, path
        assert text.count("banter_sealed") == (1 if path == runner else 0), path
    assert 'SEALED = DATA / "sealed" / "banter_sealed.jsonl"' in runner.read_text(encoding="utf-8")
    assert "leak_index.json" in (ROOT / "ko_suda" / "filters.py").read_text(encoding="utf-8")


def test_the_registrations_name_the_frozen_files() -> None:
    from ko_suda.stage2 import SEALED_SHA256

    document = (ROOT / "docs" / "stage1.md").read_text(encoding="utf-8")
    for name in ("banter_sealed.jsonl", "banter_bank_sealed.txt"):
        digest = file_sha256(SEALED / name)
        assert re.search(rf"`{re.escape(name)}`[^|\n]*\|[^|\n]*`{digest}`", document), name
    digest = file_sha256(SEALED / "banter_sealed.jsonl")
    assert SEALED_SHA256 == digest and f"`{digest}`" in (ROOT / "docs" / "stage2.md").read_text(encoding="utf-8")
