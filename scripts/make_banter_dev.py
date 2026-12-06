#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Build data/probes/banter_dev.jsonl from data/probes/banter_bank.txt.

Each of the 60 topics becomes one script of 12 user turns: the topic's five turns (T0 .. T4) with seven
context-free moves from the pools between them, in a fixed order of kinds (SCHEDULE). The moves of a script are
drawn without replacement within a pool by a generator seeded with SEED and the script's index, so the file is a
pure function of the bank. The file is committed and frozen: tests/test_probes.py checks it against this builder.

    python scripts/make_banter_dev.py            # write the file
    python scripts/make_banter_dev.py --check    # exit 1 if the committed file differs
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANK = ROOT / "data" / "probes" / "banter_bank.txt"
OUT = ROOT / "data" / "probes" / "banter_dev.jsonl"
SEED = 20261206
SCHEDULE = ("T0", "react", "T1", "short", "askback", "T2", "tease", "T3", "short", "challenge", "T4", "wrap")
TOPIC_TURNS = 5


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
    for name, turns in topics.items():
        if len(turns) != TOPIC_TURNS:
            raise ValueError(f"topic {name} has {len(turns)} turns, not {TOPIC_TURNS}")
    return pools, topics


def build(pools: dict[str, list[str]], topics: dict[str, list[str]], seed: int = SEED) -> list[dict[str, object]]:
    scripts = []
    for index, (name, turns) in enumerate(topics.items()):
        rng = random.Random(seed * 1000 + index)
        left = {kind: rng.sample(lines, len(lines)) for kind, lines in pools.items()}
        user = []
        for kind in SCHEDULE:
            user.append({"kind": kind, "text": turns[int(kind[1])] if kind[0] == "T" else left[kind].pop()})
        scripts.append({"id": f"dev-{index:03d}-{name}", "index": index, "topic": name,
                        "group": name.split("-", 1)[0], "turns": user})
    return scripts


def render(scripts: list[dict[str, object]]) -> str:
    return "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scripts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render(build(*read_bank()))
    if args.check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print("banter_dev.jsonl " + ("matches the bank" if same else "DIFFERS from the bank"))
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT}: {text.count(chr(10))} scripts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
