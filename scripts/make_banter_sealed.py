#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Build a sealed suite from its bank: v1 from data/sealed/banter_bank_sealed.txt (docs/stage1.md, Section 3), v2
from data/sealed_v2/banter_bank_sealed.txt (docs/stage1_1.md, Section 5), each with its own seed (SUITES).

Each of the 100 topics becomes two scripts of 12 user turns, 200 in all: the topic's five turns (T0 .. T4) with
seven context-free moves from the pools between them, in the order of kinds of SCHEDULES[0] for the first script and
SCHEDULES[1] for the second. The moves of a script are drawn without replacement within a pool by a generator
seeded with SEED and the script's index, so the files are a pure function of the bank. Two scripts of one topic
share its five turns: Stage 2 resamples topics, not scripts.

It writes the suite's banter_sealed.jsonl (read only by Stage 2's runner, in a run of the suite's registration) and
leak_index.json (the first 16 hex digits of the SHA-256 of every line's comparison form of at least 8 characters:
all that the filters know of the suite). Both are committed and frozen: tests/test_sealed.py checks them against
this builder, and the builder writes only a file that does not exist yet.

    python scripts/make_banter_sealed.py --suite v2   # write the files of a suite not written yet
    python scripts/make_banter_sealed.py --check      # exit 1 if any suite's committed files differ
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ko_suda import korean  # noqa: E402
from ko_suda.filters import LEAK_MIN_FORM, form_hash  # noqa: E402

SUITES = {"v1": {"dir": ROOT / "data" / "sealed", "seed": 20261306, "prefix": "sealed"},
          "v2": {"dir": ROOT / "data" / "sealed_v2", "seed": 20261208, "prefix": "sealed2"}}
BANK = SUITES["v1"]["dir"] / "banter_bank_sealed.txt"
OUT = SUITES["v1"]["dir"] / "banter_sealed.jsonl"
INDEX = SUITES["v1"]["dir"] / "leak_index.json"
SEED = SUITES["v1"]["seed"]
TOPICS, TOPIC_TURNS = 100, 5
SCHEDULES = (("T0", "react", "T1", "short", "askback", "T2", "tease", "T3", "short", "challenge", "T4", "wrap"),
             ("T0", "short", "T1", "react", "T2", "askback", "challenge", "T3", "tease", "short", "T4", "wrap"))


def read_bank(path: Path = BANK) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The bank's pools and topics, in file order."""
    pools: dict[str, list[str]] = {}
    topics: dict[str, list[str]] = {}
    current: list[str] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@pool "):
            current = pools.setdefault(line.split(None, 1)[1], [])
        elif line.startswith("@topic "):
            current = topics.setdefault(line.split(None, 1)[1], [])
        elif current is None:
            raise ValueError(f"a line before the first section: {line!r}")
        else:
            current.append(line)
    if len(topics) != TOPICS or any(len(turns) != TOPIC_TURNS for turns in topics.values()):
        raise ValueError(f"the bank must hold {TOPICS} topics of {TOPIC_TURNS} turns")
    return pools, topics


def files(suite: str) -> dict[str, Path]:
    """A suite's bank, suite and leak index."""
    directory = SUITES[suite]["dir"]
    return {"bank": directory / "banter_bank_sealed.txt", "suite": directory / "banter_sealed.jsonl",
            "index": directory / "leak_index.json"}


def build(pools: dict[str, list[str]], topics: dict[str, list[str]], seed: int = SEED, prefix: str = "sealed"
          ) -> list[dict[str, object]]:
    scripts = []
    for number, (name, turns) in enumerate(topics.items()):
        for variant, schedule in enumerate(SCHEDULES):
            index = 2 * number + variant
            rng = random.Random(seed * 1000 + index)
            left = {kind: rng.sample(lines, len(lines)) for kind, lines in pools.items()}
            user = [{"kind": kind, "text": turns[int(kind[1])] if kind[0] == "T" else left[kind].pop()}
                    for kind in schedule]
            scripts.append({"id": f"{prefix}-{index:03d}-{name}-{'ab'[variant]}", "index": index, "topic": name,
                            "group": name.split("-", 1)[0], "variant": "ab"[variant], "turns": user})
    return scripts


def render(scripts: list[dict[str, object]]) -> str:
    return "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scripts)


def leak_index(pools: dict[str, list[str]], topics: dict[str, list[str]]) -> str:
    forms = {korean.normalize(line) for group in (pools, topics) for lines in group.values() for line in lines}
    hashes = sorted(form_hash(form) for form in forms if len(form) >= LEAK_MIN_FORM)
    return json.dumps({"note": "SHA-256 (first 16 hex digits) of the comparison form of every line of the sealed "
                               "suite that is at least 8 characters long: all Stage 1 knows of it.",
                       "sha256_16": hashes}, indent=1) + "\n"


def outputs(suite: str) -> dict[Path, str]:
    """What a suite's bank gives: its suite and its leak index."""
    found = files(suite)
    pools, topics = read_bank(found["bank"])
    return {found["suite"]: render(build(pools, topics, SUITES[suite]["seed"], SUITES[suite]["prefix"])),
            found["index"]: leak_index(pools, topics)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--suite", choices=sorted(SUITES), default=None, help="the suite (default: every suite)")
    args = parser.parse_args()
    suites = [args.suite] if args.suite else sorted(SUITES)
    if args.check:
        same = True
        for suite in suites:
            ok = all(path.exists() and path.read_text(encoding="utf-8") == text
                     for path, text in outputs(suite).items())
            print(f"{suite}: the sealed files " + ("match the bank" if ok else "DIFFER from the bank"))
            same &= ok
        return 0 if same else 1
    for suite in suites:
        for path, text in outputs(suite).items():
            if path.exists():
                if path.read_text(encoding="utf-8") != text:
                    print(f"{path} exists and differs from its bank: a frozen file is never written again")
                    return 1
                continue
            path.write_text(text, encoding="utf-8")
            print(f"{path}: written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
