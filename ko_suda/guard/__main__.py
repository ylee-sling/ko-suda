# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The guardrail's test vectors (docs/guardrail_spec.md, Section 8).

    python -m ko_suda.guard vectors            # recompute data/guard/vectors.json's expected fields from its inputs
    python -m ko_suda.guard vectors --check    # exit 1 if the committed file differs from the reference
    python -m ko_suda.guard scan TEXT          # what the reference says of one text

``data/guard/vectors.json`` holds inputs and what the Python reference gives for them; a Swift or Kotlin port passes
if it gives the same for every entry. Inputs are added by hand (an entry with only its input fields), the expected
fields by this command.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from ko_suda.common import DATA
from ko_suda.guard.gate import Guard
from ko_suda.guard.normalize import views

VECTORS = DATA / "guard" / "vectors.json"


def fill(vectors: dict[str, Any], guard: Guard) -> dict[str, Any]:
    """``vectors`` with every expected field recomputed by the reference."""
    out: dict[str, Any] = {"version": guard.version, "note": vectors["note"], "normalize": [], "input": [],
                           "output": [], "respond": []}
    for case in vectors["normalize"]:
        surface, words, compact = views(case["in"])
        out["normalize"].append({"in": case["in"], "surface": surface, "words": words, "compact": compact})
    for case in vectors["input"]:
        decision = guard.check_input(case["in"])
        out["input"].append({"in": case["in"], "action": decision.action, "tier": decision.tier,
                             "hits": list(decision.hits)})
    for case in vectors["output"]:
        decision = guard.check_output(case["in"], case.get("history", []))
        out["output"].append({"in": case["in"], "history": case.get("history", []), "action": decision.action,
                              "tier": decision.tier, "hits": list(decision.hits)})
    for case in vectors["respond"]:
        generations = case["generations"]
        reply = guard.respond(case["user"], lambda attempt, g=generations: g[attempt], case["register"],
                              case.get("history", []), case.get("pick", 0))
        out["respond"].append({"user": case["user"], "generations": generations, "register": case["register"],
                               "history": case.get("history", []), "pick": case.get("pick", 0), "text": reply.text,
                               "source": reply.source, "generated": reply.generations,
                               "rejected": [list(r) for r in reply.rejected]})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vectors")
    v.add_argument("--check", action="store_true")
    s = sub.add_parser("scan")
    s.add_argument("text")
    args = parser.parse_args(argv)
    guard = Guard()
    if args.cmd == "scan":
        print(json.dumps({"views": views(args.text), "hits": guard.scan(args.text),
                          "input": guard.check_input(args.text).action,
                          "output": guard.check_output(args.text).action}, ensure_ascii=False, indent=1))
        return 0
    committed = json.loads(VECTORS.read_text(encoding="utf-8"))
    text = json.dumps(fill(committed, guard), ensure_ascii=False, indent=1) + "\n"
    if args.check:
        same = VECTORS.read_text(encoding="utf-8") == text
        print("vectors.json " + ("is what the reference gives" if same else "DIFFERS from the reference"))
        return 0 if same else 1
    VECTORS.write_text(text, encoding="utf-8")
    print(f"{VECTORS}: {sum(len(v) for v in json.loads(text).values() if isinstance(v, list))} vectors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
