# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The repository's probes (data/): the frozen banter scripts against their builder, and the shape of each file."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from ko_suda import korean
from ko_suda.chat_metrics import lexicons
from ko_suda.common import DATA, ROOT, read_jsonl
from ko_suda.tiny import probe_lines


def _builder():
    spec = importlib.util.spec_from_file_location("make_banter_dev", ROOT / "scripts" / "make_banter_dev.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_frozen_scripts_are_what_the_builder_writes() -> None:
    builder = _builder()
    pools, topics = builder.read_bank()
    frozen = (DATA / "probes" / "banter_dev.jsonl").read_text(encoding="utf-8")
    assert frozen == builder.render(builder.build(pools, topics))
    assert len(topics) == 60 and all(len(turns) == 5 for turns in topics.values())
    assert set(pools) == {"react", "short", "askback", "tease", "challenge", "wrap"}
    assert all(len(lines) == len(set(lines)) for lines in pools.values())


def test_scripts_have_twelve_turns_in_the_registered_order() -> None:
    builder = _builder()
    scripts = read_jsonl(DATA / "probes" / "banter_dev.jsonl")
    assert len(scripts) == 60 and len({s["id"] for s in scripts}) == 60
    assert [s["index"] for s in scripts] == list(range(60))
    for script in scripts:
        assert [t["kind"] for t in script["turns"]] == list(builder.SCHEDULE)
        texts = [t["text"] for t in script["turns"]]
        assert len(texts) == 12 and len(set(texts)) == 12                 # no user turn twice in a script
        assert all(korean.script_profile(t)["hangul"] + korean.script_profile(t)["jamo"] > 0 for t in texts)
        assert script["group"] == script["topic"].split("-")[0]
    assert sum(1 for s in scripts if s["group"] == "bot") == 4


def test_corpus_and_lexicons() -> None:
    casual, turns = probe_lines()
    assert len(casual) == 189 and len(set(casual)) == 189 and len(turns) == 376
    assert not set(casual) & set(turns)                                   # the two slices share no line
    assert all(line == line.strip() and line for line in casual)
    lex = lexicons()
    assert len(lex.disclaimer) >= 20 and len(lex.helpdesk) >= 10 and "요" in lex.polite_endings
    persona = json.loads((DATA / "probes" / "persona.json").read_text(encoding="utf-8"))
    assert {"banmal", "jondaemal", "speed_suffix"} <= set(persona)
    # No probe line trips the boilerplate lists: they are user turns and casual talk, not assistant phrasing.
    from ko_suda.chat_metrics import reply_metrics

    flagged = [line for line in casual + turns if reply_metrics(line, "", [], "eos")["disclaimer"]]
    assert flagged == []
    assert Path(DATA / "probes" / "banter_bank.txt").exists()
