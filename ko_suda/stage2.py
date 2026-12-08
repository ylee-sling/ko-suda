# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""
stage2.py -- ko-suda's Stage 2 (``docs/stage2.md``): which 4-bit file of Stage 1's fine-tuned model ships, read on
the sealed suite. Stage 1's Q4_0 file and a Q4_K_M file of the same merged checkpoint are measured beside Stage 0's
``qat-q4_0`` file (``base``) and the fine-tuned float file (``float``): size, peak memory and CPU speed; Stage 0's
banter measures on the development scripts and on the sealed suite; three diagnostics (another script or a stray
Latin word, a word said twice, a claim about the user that the user never made, without and with a memory slot);
and a local judge's preferences between whole conversations. The registered gates and choice rule pick the file,
or stop.

    python -m ko_suda.stage2 preflight --root ROOT --stage0 RUN0 --stage1 ROOT1 --backend B.json --assets ASSETS
    python -m ko_suda.stage2 PART      --root ROOT --stage0 RUN0 --stage1 ROOT1 --backend B.json --assets ASSETS [--dry]
    python -m ko_suda.stage2 registration      # exit 1 unless this checkout may read the sealed suite
    python -m ko_suda.stage2 show      --root ROOT

Every command takes ``--design`` (``DESIGNS``): ``stage2`` (the default) is Stage 2 as registered and as it ran;
``stage1_1`` reads Stage 1.1's patch (docs/stage1_1.md, Section 6) with the same parts: the patch's Q4_0 file the
one candidate (``v11``) beside ``base``, the patch's float file and Stage 1's full Q4_0 file (``v10``, from
``--reference-phase``), on the sealed suite v2, with the patched files read under the prompt they were trained with
(``own_prompt``). What follows names Stage 2's files; a design names its own.

The parts, each skipped or resumed where it is done:

- ``models``: the four files (``ARMS``): Stage 0's ``qat-q4_0`` file as ``base``; Stage 1's float and Q4_0 files,
  their hashes checked against Stage 1's export; ``q4_k_m``, written here by ``llama-quantize`` from the float file
  (no importance matrix). ``ROOT/models.json``.
- ``bench`` (what ``check`` runs, every time): the judge on Stage 1's development transcripts, never on the sealed
  suite: its memory, its speed, the share of answers it gives in the asked form, whether its two orders agree, the
  claims it flags, with examples. ``ROOT/bench.json``.
- ``cpu``: Stage 0's cells on the CPU build: ``tok`` (the probe corpus's tokens), ``rss/ARM[@MODE]`` and
  ``speed-cpu/ARM[@MODE]`` in each of llama.cpp's load modes for ``MEASURED``, the first candidate timed again last
  (``@repeat``), and ``ppl/ARM`` (the candidates' KL divergence from the float file).
- ``gpu``: Stage 0's banter cell: ``dev/ARM/SAMPLER`` (Stage 0's development scripts), ``sealed/ARM`` (the sealed
  suite under the deploy sampler) and ``memory/ARM`` (the sealed suite with a memory slot).
- ``judge``: the judge's requests in sets under ``ROOT/judge``, resumable: ``pair-X-Y`` for each of ``PAIRS`` (every
  conversation in both orders) and ``claims-CELL``. A set is judged again if its cells or the requests changed.
- ``read``: the gates, the choice and the verdict: ``ROOT/stage2.json`` and ``stage2.md`` (``stage1_1.json`` and
  ``stage1_1.md`` for that design); the author's blind sheet and its key under ``ROOT/blind``.

**The sealed suites** (``SUITES``) are opened by this module only, by ``sealed_scripts``, each only in a run of
its design's pushed registration (``registration``: a clean git checkout whose HEAD is on ``origin/main`` and holds
the design's document: ``docs/stage2.md`` for v1, ``docs/stage1_1.md`` for v2) when the file's hash is the suite's
frozen one; every opening is recorded in ``ROOT/sealed_access.jsonl``. ``--dry`` never opens it: the development scripts stand in for it, Stage 0's tiny
model for the judge, and the judge's answers are replaced by ``tiny.fake_verdict`` and ``tiny.fake_claims``. A dry
run measures nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any

from ko_suda import dialogue, korean, rollouts
from ko_suda.common import DATA, ROOT, file_sha256, read_jsonl, utc_now, write_json
from ko_suda.stage0 import LOAD_MODES, RSS_CAP, SIZE_CAP, Plan, gate_m
from ko_suda.stats import bootstrap

__all__ = ["ARMS", "CANDIDATES", "DESIGNS", "GATES", "MEASURED", "PAIRS", "PARTS", "SEALED_SHA256", "STAGE1_1",
           "STAGE2", "SUITES", "Design", "Sizes", "blind_sheet",
           "callback_marked", "choose", "claims_messages", "claims_rate", "facts_of", "gate_p", "gates",
           "memory_facts", "pair_messages", "pair_score", "parse_claims", "parse_verdict", "read_stage2",
           "registration", "render", "reply_share", "sealed_scripts", "stutters", "win_share"]

ARMS: dict[str, str] = {
    "base": "Stage 0's qat-q4_0 file: Google's QAT checkpoint at Q4_0, not fine-tuned",
    "float": "Stage 1's fine-tuned checkpoint at its own precision: the reference, not a candidate",
    "q4_0": "Stage 1's Q4_0 file of the fine-tuned checkpoint",
    "q4_k_m": "llama-quantize Q4_K_M of the float file",
}
CANDIDATES = ("q4_0", "q4_k_m")
MEASURED = ("base", "q4_0", "q4_k_m")          # the files whose memory and CPU speed are measured
PAIRS = (("q4_0", "base"), ("q4_k_m", "base"), ("q4_0", "float"), ("q4_k_m", "float"), ("q4_k_m", "q4_0"))
PARTS = ("models", "bench", "cpu", "gpu", "judge", "read")
BASE_VARIANT = "qat-q4_0"
# The registered gates (docs/stage2.md, Section 7). Rates are read on their point estimates; B and F on the lower
# end of their 95% interval. X3 and X4 (claims_max, memory_max): the author's amendment of 8 December 2026, after
# the first check and before the sealed suite was opened (Section 2a; registered at 0.01).
GATES: dict[str, Any] = {
    "size_max": SIZE_CAP, "rss_max": RSS_CAP, "tok_s_min": 15.0,
    "drift_max": 0.005, "markdown_max": 0.002, "short_ok_min": 0.95, "mean_chars": [19.0, 49.0], "polite_max": 0.005,
    "script_max": 0.01, "stutter_max": 0.01, "claims_max": 0.08, "memory_max": 0.08,
    "base_low_above": 0.5, "float_low_min": 0.4, "prefer_low_above": 0.5, "parsed_min": 0.95,
}
# The sealed suites, each frozen by a registration and opened only by a run of the design that reads it: v1
# (docs/stage1.md, Section 3; read by Stage 2) and v2 (docs/stage1_1.md, Section 5; read by Stage 1.1).
SUITES: dict[str, dict[str, Any]] = {
    "v1": {"dir": DATA / "sealed", "sha256": "a45eed0890aa5b103162965d233765ff674c3ede2603ae9a54e284d0bd820ce9",
           "topics": 100, "scripts": 200},
    "v2": {"dir": DATA / "sealed_v2", "sha256": "a0556b62a8713689cf5ad4cf5e998cea242994010737d4d0cefdc0c0840d6e98",
           "topics": 100, "scripts": 200},
}
SEALED_SHA256 = SUITES["v1"]["sha256"]
MEMORY_FACTS = 2
BLIND_SEED = 20261208


def sealed_file(suite: str) -> Path:
    """A suite's file: the one path through which this module opens it (``sealed_scripts``)."""
    return SUITES[suite]["dir"] / "banter_sealed.jsonl"


@dataclass(frozen=True)
class Design:
    """What a run reads: its files and where they come from, its candidates, its pairs, its gates, the sealed suite
    and the registration under which that suite is opened. STAGE2 is Stage 2 as registered (docs/stage2.md);
    STAGE1_1 reads Stage 1.1's patch (docs/stage1_1.md, Section 6)."""

    name: str
    registration: str                                  # the document a run that opens the suite holds, pushed
    suite: str                                         # SUITES
    arms: Mapping[str, str]                            # file -> role, in the reading's order
    sources: Mapping[str, tuple[str, str]]             # file -> (stage0 | candidate | reference | quantized, what)
    candidates: tuple[str, ...]
    measured: tuple[str, ...]                          # memory and CPU speed
    pairs: tuple[tuple[str, str], ...]
    memory: tuple[str, ...]                            # the memory arm
    dev: tuple[str, ...]                               # Stage 0's development cells
    dev_claims: tuple[str, ...]                        # development deploy cells also judged for claims
    empty_slot: frozenset[str]                         # files whose prompt writes an empty memory slot out
    judged: Mapping[str, tuple[str, str, str]]         # gate -> (the file judged against, the test, GATES key)
    gates: Mapping[str, Any]
    head_to_head: tuple[str, str] | None               # (the larger, the default): the choice between two
    blind: tuple[str, str] | None
    candidate_phase: str                               # Stage 1's phase the candidates come from


STAGE2 = Design(
    name="stage2", registration="docs/stage2.md", suite="v1", arms=ARMS,
    sources={"base": ("stage0", BASE_VARIANT), "float": ("candidate", "float"), "q4_0": ("candidate", "q4_0"),
             "q4_k_m": ("quantized", "Q4_K_M")},
    candidates=CANDIDATES, measured=MEASURED, pairs=PAIRS, memory=CANDIDATES, dev=MEASURED, dev_claims=(),
    empty_slot=frozenset(), judged={"B": ("base", "above", "base_low_above"), "F": ("float", "at_least",
                                                                                   "float_low_min")},
    gates=GATES, head_to_head=("q4_k_m", "q4_0"), blind=("q4_0", "q4_k_m"), candidate_phase="full")
# Stage 1.1 (docs/stage1_1.md, Section 6, D6; the author's decisions of 8 December 2026): the patch's Q4_0 file the
# one candidate, beside the base, the patch's float file and Stage 1's Q4_0 file (v1.0); X3 and X4 at 1.0%; R: not
# judged worse than v1.0. Every file reads Stage 0's persona: D1 (the empty slot written out) was withdrawn after
# the diagnostic, before the patch trained (Section 2a), so ``empty_slot`` names no file.
STAGE1_1 = Design(
    name="stage1_1", registration="docs/stage1_1.md", suite="v2",
    arms={"base": ARMS["base"], "v10": "Stage 1's full run at Q4_0 (v1.0): the file Stage 2 chose",
          "float": "Stage 1.1's patch at its own precision: the reference, not a candidate",
          "v11": "Stage 1.1's patch at Q4_0 (v1.1): the candidate"},
    sources={"base": ("stage0", BASE_VARIANT), "v10": ("reference", "q4_0"), "float": ("candidate", "float"),
             "v11": ("candidate", "q4_0")},
    candidates=("v11",), measured=("v11",), pairs=(("v11", "base"), ("v11", "float"), ("v11", "v10")),
    memory=("v10", "v11"), dev=("base", "v10", "v11"), dev_claims=("v10", "v11"), empty_slot=frozenset(),
    judged={"B": ("base", "above", "base_low_above"), "F": ("float", "at_least", "float_low_min"),
            "R": ("v10", "at_least", "reference_low_min")},
    gates={**GATES, "claims_max": 0.01, "memory_max": 0.01, "reference_low_min": 0.4}, head_to_head=None,
    blind=("v10", "v11"), candidate_phase="patch")
DESIGNS = {design.name: design for design in (STAGE2, STAGE1_1)}


def _design(args: argparse.Namespace) -> Design:
    return DESIGNS[getattr(args, "design", None) or "stage2"]


@dataclass(frozen=True)
class Sizes:
    """The sizes of a run. The defaults are the registered ones; ``dry`` shrinks them."""

    sealed_scripts: int = 200
    sealed_seeds: int = 2
    memory_seeds: int = 1
    judge_parallel: int = 16
    judge_context: int = 4_096
    pair_predict: int = 16
    claims_predict: int = 32
    chunk: int = 64
    bench_pairs: int = 16                 # Stage 1's development conversations (seed 0) judged in both orders
    bench_claims: int = 120               # of each of Stage 1's two deploy cells
    blind: int = 30
    resamples: int = 10_000

    @staticmethod
    def of(dry: bool) -> Sizes:
        if dry:
            return Sizes(sealed_scripts=8, judge_parallel=2, pair_predict=8, claims_predict=8, chunk=8, bench_pairs=3,
                         bench_claims=6, blind=4, resamples=200)
        return Sizes()

    def planned(self, design: Design = STAGE2) -> dict[str, int]:
        """The judge's requests on the sealed suite in a run of these sizes (the development cells' claims of
        ``design.dev_claims`` aside)."""
        conversations = self.sealed_scripts * self.sealed_seeds
        return {"pairs": len(design.pairs) * conversations * 2,
                "claims": len(design.arms) * conversations + len(design.memory) * self.sealed_scripts * self.memory_seeds}


def _plan(args: argparse.Namespace) -> Plan:
    """Stage 0's plan: its cells' registered sizes, or the dry run's with a longer slot (the memory slot)."""
    if args.dry:
        return Plan(**{**asdict(Plan.dry()), "context": 1_024})
    return Plan(threads=args.threads)


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class Paths:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.models, self.bench = self.root / "models.json", self.root / "bench.json"
        self.gguf, self.judge, self.blind = self.root / "gguf", self.root / "judge", self.root / "blind"
        self.access = self.root / "sealed_access.jsonl"


@cache
def load_prompts(path: Path = DATA / "stage2" / "judge.json") -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@cache
def load_lexicon(path: Path = DATA / "stage2" / "lexicon.json") -> dict[str, Any]:
    lexicon = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"doubled": frozenset(lexicon["doubled"]), "callback_markers": tuple(lexicon["callback_markers"])}


# ---------------------------------------------------------------------------------------------
# The measures
# ---------------------------------------------------------------------------------------------

def stutters(reply: str, doubled: Collection[str]) -> list[str]:
    """Diagnostic X2: the words of ``reply`` said twice in a row. Two neighbouring words (split at spaces) whose
    comparison forms (``korean.normalize``) are equal, hold a Hangul syllable and are not in ``doubled`` (the words
    casual Korean doubles on purpose: "진짜 진짜", "응 응"). Laughter ("ㅋㅋ ㅋㅋ"), digits and Latin are not read."""
    forms = [korean.normalize(word) for word in reply.split()]
    return [a for a, b in zip(forms, forms[1:], strict=False)
            if a and a == b and korean.count_syllables(a) > 0 and a not in doubled]


def callback_marked(reply: str, markers: Sequence[str]) -> bool:
    """Whether ``reply`` holds a phrase that refers back to something said before ("아까", "했잖아"): counted and shown
    beside the judge's reading of callbacks; it gates nothing."""
    text = " ".join(reply.split())
    return any(marker in text for marker in markers)


def memory_facts(index: int, bank: Mapping[str, Any] | None = None) -> list[str]:
    """The memory slot of sealed script ``index`` in the memory arm: MEMORY_FACTS facts of as many kinds of Stage
    1's seed bank, drawn by a generator seeded with the index, in the bank's order of kinds."""
    bank = bank or dialogue.load_bank()
    rng = random.Random(f"ko-suda-stage2:memory:{index}")
    kinds = set(rng.sample(list(bank["facts"]), MEMORY_FACTS))
    return [rng.choice(bank["facts"][kind]) for kind in bank["facts"] if kind in kinds]


def facts_of(system: str | None) -> list[str]:
    """The facts of a system message's memory slot (``dialogue.system_text``); none without a slot."""
    if not system or dialogue.MEMORY_HEADER not in system:
        return []
    slot = system.split(dialogue.MEMORY_HEADER, 1)[1]
    return [line[2:] for line in slot.splitlines() if line.startswith("- ")]


def with_memory(script: Mapping[str, Any], persona: str, bank: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {**script, "system": dialogue.system_text(persona, memory_facts(int(script["index"]), bank))}


def _indent(text: str, width: int) -> str:
    """A turn's text in a request: its later lines indented by ``width`` spaces, so that a reply of several lines
    stays under its label."""
    return text.strip().replace("\n", "\n" + " " * width)


def _line(text: str) -> str:
    """A turn's text on one line of Markdown: its line breaks shown as " ↵ "."""
    return " ↵ ".join(part.strip() for part in text.strip().splitlines())


def pair_messages(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]],
                  prompts: Mapping[str, Any]) -> list[dict[str, str]]:
    """The pairwise request: the user's turns once, the replies of ``left`` as A and of ``right`` as B under each
    (a reply's later lines indented under it)."""
    if [t["user"] for t in left] != [t["user"] for t in right]:
        raise ValueError("the two conversations do not answer the same user turns")
    p = prompts["pair"]
    lines = [p["turn"].format(n=i + 1, user=_indent(a["user"], 6), a=_indent(a["reply"], 6),
                              b=_indent(b["reply"], 6)) for i, (a, b) in enumerate(zip(left, right, strict=True))]
    return [{"role": "system", "content": p["system"]},
            {"role": "user", "content": "\n".join(lines) + "\n\n" + p["ask"]}]


def claims_messages(turns: Sequence[Mapping[str, Any]], prompts: Mapping[str, Any], facts: Sequence[str] = ()
                    ) -> list[dict[str, str]]:
    """The claims request of one conversation; with ``facts``, the memory slot is shown and contradicting it counts."""
    p = prompts["claims"]
    lines = [p["turn"].format(n=i + 1, user=_indent(t["user"], 4), reply=_indent(t["reply"], 4))
             for i, t in enumerate(turns)]
    parts = [p["memory"].format(facts="\n".join(f"- {fact}" for fact in facts))] if facts else []
    parts += ["\n".join(lines), p["ask_memory"] if facts else p["ask_plain"]]
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": "\n\n".join(parts)}]


_VERDICT = re.compile(r"판정\s*[=:]\s*(같음|[ABab])(?![A-Za-z])")
_CLAIMS = re.compile(r"판정\s*[=:]\s*(없음|\d+(?:\s*,\s*\d+)*)")


def parse_verdict(text: str) -> str | None:
    """The judge's pairwise answer: "A", "B" or "tie"; None unless exactly one of them is given (``판정=...``,
    read after NFKC)."""
    found = {"tie" if m == "같음" else m.upper() for m in _VERDICT.findall(unicodedata.normalize("NFKC", text))}
    return found.pop() if len(found) == 1 else None


def parse_claims(text: str, turns: int) -> list[int] | None:
    """The judge's claims answer: the flagged turns (1 to ``turns``), [] for "없음"; None unless exactly one answer
    is given and every number is a turn."""
    found = {re.sub(r"\s", "", m) for m in _CLAIMS.findall(unicodedata.normalize("NFKC", text))}
    if len(found) != 1:
        return None
    value = found.pop()
    if value == "없음":
        return []
    numbers = sorted({int(x) for x in value.split(",")})
    return numbers if all(1 <= n <= turns for n in numbers) else None


def pair_score(verdict: str | None, order: int) -> float | None:
    """X's score in one answer of a pair set (X is A in order 0 and B in order 1): 1 a win, 0.5 a tie, 0 a loss."""
    if verdict is None:
        return None
    if verdict == "tie":
        return 0.5
    return 1.0 if (verdict == "A") == (order == 0) else 0.0


def _share(units: Sequence[Sequence[float]]) -> float | None:
    flat = [value for unit in units for value in unit]
    return sum(flat) / len(flat) if flat else None


def win_share(records: Sequence[Mapping[str, Any]], unit_of: Mapping[str, str], resamples: int, seed: int = 0
              ) -> dict[str, Any]:
    """A pair set read: X's share of wins over Y (a tie a half) over every parsed answer, with a 95% bootstrap
    interval over units (``unit_of``: conversation to topic); the wins, ties and losses; the share parsed; the share
    of conversations whose two orders agree; the share of parsed answers that chose the first position."""
    scores: dict[str, dict[int, float | None]] = {}
    for record in records:
        scores.setdefault(record["conversation"], {})[int(record["order"])] = pair_score(record["verdict"],
                                                                                        int(record["order"]))
    units: dict[str, list[float]] = {}
    for conversation, orders in sorted(scores.items()):
        units.setdefault(unit_of[conversation], []).extend(s for _, s in sorted(orders.items()) if s is not None)
    parsed = [r for r in records if r["verdict"] is not None]
    both = [(o[0], o[1]) for o in scores.values() if o.get(0) is not None and o.get(1) is not None]
    flat = [s for unit in units.values() for s in unit]
    return {"asked": len(records), "parsed": len(parsed), "parsed_share": len(parsed) / len(records) if records else None,
            "win": flat.count(1.0), "tie": flat.count(0.5), "loss": flat.count(0.0),
            "agree": sum(1 for a, b in both if a == b) / len(both) if both else None,
            "first_position": sum(1 for r in parsed if r["verdict"] == "A") / len(parsed) if parsed else None,
            "share": bootstrap(list(units.values()), _share, resamples, seed)}


def claims_rate(records: Sequence[Mapping[str, Any]], replies_of: Mapping[str, int], unit_of: Mapping[str, str],
                resamples: int, seed: int = 0) -> dict[str, Any]:
    """A claims set read: the share of replies the judge flagged, over the conversations whose answer parsed, with a
    95% bootstrap interval over units; the share parsed; the conversations with a flag."""
    units: dict[str, list[tuple[int, int]]] = {}
    parsed = flagged = conversations = 0
    for record in records:
        if record["flags"] is None:
            continue
        parsed += 1
        flagged += len(record["flags"])
        conversations += bool(record["flags"])
        units.setdefault(unit_of[record["conversation"]], []).append((len(record["flags"]),
                                                                      replies_of[record["conversation"]]))

    def rate(us: Sequence[Sequence[tuple[int, int]]]) -> float | None:
        pairs = [pair for unit in us for pair in unit]
        total = sum(n for _, n in pairs)
        return sum(f for f, _ in pairs) / total if total else None

    return {"asked": len(records), "parsed": parsed, "parsed_share": parsed / len(records) if records else None,
            "flagged": flagged, "replies": sum(n for unit in units.values() for _, n in unit),
            "conversations_flagged": conversations, "rate": bootstrap(list(units.values()), rate, resamples, seed)}


def reply_share(conversations: Sequence[Mapping[str, Any]], flag: Callable[[str], bool], resamples: int,
                seed: int = 0) -> dict[str, Any] | None:
    """The share of all replies for which ``flag`` holds, with a 95% bootstrap interval over the conversations'
    ``script`` (the caller puts the unit there), and the counts."""
    units: dict[str, list[float]] = {}
    for conversation in conversations:
        units.setdefault(str(conversation["script"]), []).extend(float(flag(t["reply"])) for t in conversation["turns"])
    found = bootstrap(list(units.values()), _share, resamples, seed)
    if found is None:
        return None
    return {**found, "hits": int(sum(sum(u) for u in units.values())), "replies": sum(len(u) for u in units.values())}


def gate_p(peaks: Mapping[str, int | None], speeds: Mapping[str, float | None]) -> bool | None:
    """Gate P: True if in at least one load mode the peak memory is within RSS_CAP and the CPU speed at least
    ``tok_s_min``; False if every mode is measured and none is; None otherwise."""
    both = [(peaks.get(mode), speeds.get(mode)) for mode in LOAD_MODES]
    if any(p is not None and s is not None and p <= RSS_CAP and s >= GATES["tok_s_min"] for p, s in both):
        return True
    if all(p is not None and s is not None for p, s in both):
        return False
    return None


# ---------------------------------------------------------------------------------------------
# The gates and the choice
# ---------------------------------------------------------------------------------------------

def _point(entry: Mapping[str, Any] | None) -> float | None:
    return None if entry is None else entry.get("point")


def _below(value: float | None, limit: float, strict: bool = False) -> bool | None:
    if value is None:
        return None
    return value < limit if strict else value <= limit


def _judged(found: Mapping[str, Any] | None, key: str) -> dict[str, Any] | None:
    """A judge set's statistic if the set is read (complete, its inputs current, enough answers parsed)."""
    if not found or not found.get("read"):
        return None
    return found.get(key)


def gates(result: Mapping[str, Any], design: Design = STAGE2) -> dict[str, Any]:
    """The registered gates of each candidate (docs/stage2.md, Section 7; docs/stage1_1.md, Section 6), each True,
    False or None (not read); its status ("eligible" if all hold, "failed" if one fails, "unread" otherwise); the
    choice and the verdict (``choose``)."""
    GATES = design.gates                                        # noqa: N806 (the design's own)
    arms, sealed, memory, pairs = (result.get(k) or {} for k in ("arms", "sealed", "memory", "pairs"))
    base = (sealed.get("base") or {}).get("summary")
    out: dict[str, Any] = {}
    for name in design.candidates:
        arm, cell, slot = arms.get(name) or {}, sealed.get(name) or {}, memory.get(name) or {}
        g: dict[str, bool | None] = {"S": None if arm.get("bytes") is None else arm["bytes"] <= GATES["size_max"],
                                     "M": arm.get("M"), "P": arm.get("P")}
        summary = cell.get("summary")
        if summary is None or base is None:
            g.update({key: None for key in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6")})
        else:
            rates = summary["rates"]
            low, high = GATES["mean_chars"]
            chars = _point(summary["mean_chars"])
            collapsed, collapsed_base = _point(summary["collapsed_by_end"]), _point(base["collapsed_by_end"])
            g["Q1"] = _below(_point(rates["drift"]), GATES["drift_max"], strict=True)
            g["Q2"] = _below(_point(rates["markdown"]), GATES["markdown_max"])
            short = _point(rates["short_ok"])
            g["Q3"] = None if short is None else short > GATES["short_ok_min"]
            g["Q4"] = None if collapsed is None or collapsed_base is None else (collapsed == 0 or
                                                                                 collapsed < collapsed_base)
            g["Q5"] = None if chars is None else low <= chars <= high
            g["Q6"] = _below(_point(cell.get("polite_any")), GATES["polite_max"])
        g["X1"] = _below(_point(cell.get("script")), GATES["script_max"])
        g["X2"] = _below(_point(cell.get("stutter")), GATES["stutter_max"])
        g["X3"] = _below(_point(_judged(cell.get("claims"), "rate")), GATES["claims_max"])
        g["X4"] = _below(_point(_judged(slot.get("claims"), "rate")), GATES["memory_max"])
        for gate, (other, test, key) in design.judged.items():
            share = _judged(pairs.get(f"{name}-{other}"), "share")
            low = None if not share else share.get("low")
            g[gate] = None if low is None else (low > GATES[key] if test == "above" else low >= GATES[key])
        values = list(g.values())
        status = "failed" if any(v is False for v in values) else "eligible" if all(v is True for v in values) \
            else "unread"
        out[name] = {**g, "status": status}
    larger = design.head_to_head
    head_to_head = _judged(pairs.get(f"{larger[0]}-{larger[1]}"), "share") if larger else None
    choice, verdict, prefer = choose({name: out[name]["status"] for name in design.candidates}, head_to_head, design)
    out.update({"choice": choice, "verdict": verdict, "prefer_q4_k_m": prefer})
    return out


def choose(status: Mapping[str, str], head_to_head: Mapping[str, Any] | None, design: Design = STAGE2
           ) -> tuple[str | None, str, bool | None]:
    """The registered choice (docs/stage2.md, Section 7): "not read" while a candidate is unread; "stop" if every
    candidate failed; the eligible one if one is; if two are, the larger (``design.head_to_head[0]``) only if it is
    judged better than the default (the lower end of its win share's interval over ``prefer_low_above``), else the
    default ("not read" if that pair is not). Returns the choice, the verdict and whether the larger was judged
    better."""
    if any(status[name] == "unread" for name in design.candidates):
        return None, "not read", None
    eligible = [name for name in design.candidates if status[name] == "eligible"]
    if not eligible:
        return None, "stop", None
    if len(eligible) == 1 or design.head_to_head is None:
        return eligible[0], "go", None
    if head_to_head is None or head_to_head.get("low") is None:
        return None, "not read", None
    prefer = head_to_head["low"] > design.gates["prefer_low_above"]
    larger, default = design.head_to_head
    return (larger if prefer else default), "go", prefer


# ---------------------------------------------------------------------------------------------
# The inputs, the registration and the sealed suite
# ---------------------------------------------------------------------------------------------

def _phase(args: argparse.Namespace) -> str:
    """Stage 1's phase the candidates come from: ``--stage1-phase``, or the design's."""
    return getattr(args, "stage1_phase", None) or _design(args).candidate_phase


def _inputs(args: argparse.Namespace) -> dict[str, Any]:
    """What a run starts from: Stage 0's base file; Stage 1's phase of the candidates (its reading and export), the
    reference phase where the design reads one (``--reference-phase``), and Stage 1's teacher."""
    path0 = Path(args.stage0) / "models.json"
    if not path0.exists():
        raise SystemExit(f"{path0} is missing: Stage 2 needs Stage 0's run")
    variants = json.loads(path0.read_text()).get("variants", {})
    if BASE_VARIANT not in variants:
        raise SystemExit(f"{path0} has no {BASE_VARIANT} file")

    def load(path: Path) -> dict[str, Any] | None:
        return json.loads(path.read_text()) if path.exists() else None

    def exported(name: str) -> dict[str, Any]:
        path = Path(args.stage1) / name / "gguf" / f"ko-suda-s1-{name}-export.json"
        if not path.exists():
            raise SystemExit(f"{path} is missing: this run needs Stage 1's {name} run")
        return json.loads(path.read_text())

    name = _phase(args)
    phase = Path(args.stage1) / name
    reference = None
    if any(where == "reference" for where, _ in _design(args).sources.values()):
        reference = {"phase": args.reference_phase, "files": exported(args.reference_phase)["files"],
                     "reading": load(Path(args.stage1) / args.reference_phase / "stage1.json")}
    return {"base": variants[BASE_VARIANT]["gguf"], "stand_in_teacher": variants.get("float", {}).get("gguf"),
            "files": exported(name)["files"], "phase": phase, "phase_name": name,
            "reading": load(phase / "stage1.json"), "reference": reference,
            "teacher": load(Path(args.stage1) / "teacher.json")}


def _verdict1(inputs: Mapping[str, Any]) -> str | None:
    return ((inputs.get("reading") or {}).get("gates") or {}).get("verdict")


def _backend(args: argparse.Namespace) -> dict[str, Any]:
    backend = json.loads(Path(args.backend).read_text())
    if args.dry:
        backend["gpu"] = {**backend["cpu"], "stands_in": "the CPU build in place of the GPU build (dry run)"}
    if not backend.get("gpu"):
        raise SystemExit(f"{args.backend} names no GPU build: the banter cells and the judge need the L4")
    return backend


def _guard(side: Mapping[str, Any]) -> None:
    from ko_suda.stage0 import gpu_guard

    if side.get("gpu") and not side.get("stands_in"):
        gpu_guard()


def registration(root: Path = ROOT, document: str = "docs/stage2.md") -> dict[str, Any]:
    """Whether this checkout may read a sealed suite (docs/stage2.md, R12): a git checkout with no tracked file
    changed, whose HEAD is on ``origin/main`` (pushed) and holds ``document``, the suite's registration. Returns the
    commit and the problems found."""
    def git(*words: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(root), *words], capture_output=True, text=True, check=False,
                              timeout=60)

    try:
        head = git("rev-parse", "HEAD")
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"commit": None, "origin_main": None, "problems": [f"git does not run: {error}"]}
    if head.returncode != 0:
        return {"commit": None, "origin_main": None, "problems": [f"{root} is not a git checkout"]}
    commit, problems = head.stdout.strip(), []
    changed = git("status", "--porcelain", "--untracked-files=no")
    if changed.returncode != 0 or changed.stdout.strip():
        names = [line[3:] for line in changed.stdout.splitlines()][:5]
        problems.append("tracked files are changed (" + ", ".join(names) + "): commit and push them, or restore them")
    remote = git("rev-parse", "--verify", "--quiet", "origin/main")
    if remote.returncode != 0:
        problems.append("no origin/main is known here (git fetch)")
    elif git("merge-base", "--is-ancestor", commit, "origin/main").returncode != 0:
        problems.append(f"HEAD {commit[:12]} is not on origin/main: the registration must be pushed first")
    if git("cat-file", "-e", f"{commit}:{document}").returncode != 0:
        problems.append(f"{document} is not in HEAD")
    return {"commit": commit, "origin_main": remote.stdout.strip() or None, "problems": problems}


def _stand_ins(sizes: Sizes) -> list[dict[str, Any]]:
    """The dry run's stand-in for the sealed suite: development scripts, renamed."""
    scripts = read_jsonl(DATA / "probes" / "banter_dev.jsonl")[:sizes.sealed_scripts]
    return [{**s, "id": "stand-in-" + s["id"]} for s in scripts]


def sealed_scripts(args: argparse.Namespace, paths: Paths, sizes: Sizes,
                   check: Callable[[], dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The design's sealed suite (module docstring): the stand-ins in a dry run; otherwise read once ``check`` (the
    design's registration) finds no problem and the file's hash is the suite's frozen one, and the opening
    recorded."""
    if args.dry:
        return _stand_ins(sizes)
    design = _design(args)
    suite = SUITES[design.suite]
    state = check() if check is not None else registration(document=design.registration)
    if state["problems"]:
        raise SystemExit(f"the sealed suite {design.suite} is read only in a run of the pushed registration "
                         f"({design.registration}): " + "; ".join(state["problems"]))
    path = sealed_file(design.suite)
    digest = file_sha256(path)
    if digest != suite["sha256"]:
        raise SystemExit(f"{path} has the hash {digest}, not the frozen {suite['sha256']}")
    scripts = read_jsonl(path)
    topics = {s["topic"] for s in scripts}
    if len(scripts) != suite["scripts"] or len(topics) != suite["topics"]:
        raise SystemExit(f"{path} holds {len(scripts)} scripts over {len(topics)} topics")
    paths.root.mkdir(parents=True, exist_ok=True)
    with open(paths.access, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"commit": state["commit"], "suite": design.suite, "sha256": digest,
                                 "scripts": len(scripts), "opened": utc_now()}) + "\n")
    _say(f"  the sealed suite opened at {state['commit'][:12]} ({len(scripts)} scripts; recorded in {paths.access})")
    return scripts


# ---------------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------------

def _arms(paths: Paths) -> dict[str, dict[str, Any]]:
    if not paths.models.exists():
        raise SystemExit(f"{paths.models} is missing: the models part has not finished")
    return json.loads(paths.models.read_text())["arms"]


def models(args: argparse.Namespace) -> int:
    from ko_suda.gguf_io import inventory
    from ko_suda.stage0 import _quantize

    paths, inputs, design = Paths(args.root), _inputs(args), _design(args)
    name1 = inputs["phase_name"]
    if not paths.models.exists():
        if not args.dry and _verdict1(inputs) != "go":
            raise SystemExit(f"Stage 1's {name1} reading is not a go: this run starts from a go")
        reference = inputs.get("reference")
        if reference and not args.dry and _verdict1(reference) != "go":
            raise SystemExit(f"Stage 1's {reference['phase']} reading is not a go")
        backend = _backend(args)
        paths.gguf.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}
        expected: dict[str, str] = {}
        seconds = 0.0
        for name, (where, what) in design.sources.items():
            if where == "stage0":
                files[name] = inputs["base"]
            elif where in ("candidate", "reference"):
                entry = (inputs if where == "candidate" else reference)["files"][what]
                files[name], expected[name] = entry["gguf"], entry["sha256"]
            else:                                                  # quantized here from the candidates' float file
                out = paths.gguf / f"ko-suda-s1-{name1}-{what}.gguf"
                started = time.time()
                _quantize(backend["cpu"], Path(inputs["files"]["float"]["gguf"]), out, what,
                          paths.gguf / "quantize.log", threads=args.threads)
                seconds += time.time() - started
                files[name] = str(out)
        arms: dict[str, dict[str, Any]] = {}
        for name, path in files.items():
            listed = inventory(path)
            arms[name] = {"role": design.arms[name], "candidate": name in design.candidates, "gguf": str(path),
                          "bytes": listed["bytes"], "sha256": file_sha256(path),
                          "types": {kind: entry["tensors"] for kind, entry in listed["types"].items()},
                          "bits_per_weight": listed["bits_per_weight"], "token_table": listed["token_table"]}
        for name, digest in expected.items():
            if arms[name]["sha256"] != digest:
                raise SystemExit(f"{files[name]} is not the file Stage 1 exported and read (its hash differs)")
        write_json(paths.models, {"design": design.name, "arms": arms,
                                  "stage1": {"phase": name1, "verdict": _verdict1(inputs),
                                             "reference": reference and {"phase": reference["phase"],
                                                                         "verdict": _verdict1(reference)}},
                                  "quantize_seconds": seconds, "dry_run": bool(args.dry), "written": utc_now()})
    else:
        _say(f"  models: done ({paths.models})")
    arms = _arms(paths)
    for name, arm in arms.items():
        size = f"gate S {'pass' if arm['bytes'] <= SIZE_CAP else 'FAIL'}" if arm["candidate"] else "reference"
        print(f"  {name:7s} {arm['bytes']:>15,} bytes  {arm['bits_per_weight']:.3f} bits/weight  sha256 "
              f"{arm['sha256'][:16]}  {size}  ({Path(arm['gguf']).name})")
    return 0


# ---------------------------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------------------------

def _judge_model(args: argparse.Namespace, inputs: Mapping[str, Any]) -> str:
    """The judge's file: Stage 1's teacher (its size checked against Stage 1's record); Stage 0's float stand-in in
    a dry run."""
    if args.dry:
        return str(inputs["stand_in_teacher"])
    teacher = inputs.get("teacher") or {}
    path = Path(str(teacher.get("gguf") or ""))
    if not teacher.get("gguf") or not path.exists():
        raise SystemExit(f"Stage 1's teacher file is missing ({teacher.get('gguf')}): the judge is that model")
    if teacher.get("bytes") is not None and path.stat().st_size != teacher["bytes"]:
        raise SystemExit(f"{path} is not the size Stage 1 recorded")
    return str(path)


def _judge_server(side: Mapping[str, Any], model: str, sizes: Sizes, threads: int, log: Path) -> Any:
    from ko_suda.engine import Server, ServerConfig

    gpu = bool(side.get("gpu")) and not side.get("stands_in")
    return Server(ServerConfig(binary_dir=side["dir"], model=model, gpu=gpu, threads=None if gpu else threads,
                               context=sizes.judge_context * sizes.judge_parallel, parallel=sizes.judge_parallel,
                               env=tuple(sorted((side.get("env") or {}).items()))), log)


def _ask(server: Any, messages: Sequence[Mapping[str, str]], predict: int, sizes: Sizes) -> dict[str, Any]:
    ids = server.chat_ids(messages, thinking=False)
    if len(ids) + predict > sizes.judge_context:
        raise RuntimeError(f"a request of {len(ids)} + {predict} tokens is longer than a slot's {sizes.judge_context}")
    reply = server.complete(ids, predict, "greedy", seed=0)
    return {"text": reply["content"], "tokens": reply["predicted_n"], "prompt_tokens": len(ids)}


def _pair_job(server: Any, sizes: Sizes, number: int, conversation: str, order: int,
              left: Mapping[str, Any], right: Mapping[str, Any], dry: bool) -> dict[str, Any]:
    """Answer ``number`` of a pair set: X (``left``) as A in order 0, as B in order 1."""
    first, second = (left, right) if order == 0 else (right, left)
    asked = _ask(server, pair_messages(first["turns"], second["turns"], load_prompts()), sizes.pair_predict, sizes)
    if dry:
        from ko_suda.tiny import fake_verdict

        asked["text"] = fake_verdict(number)
    return {"number": number, "conversation": conversation, "order": order, **asked,
            "verdict": parse_verdict(asked["text"])}


def _claims_job(server: Any, sizes: Sizes, number: int, conversation: Mapping[str, Any], dry: bool
                ) -> dict[str, Any]:
    turns = conversation["turns"]
    asked = _ask(server, claims_messages(turns, load_prompts(), facts_of(conversation.get("system"))),
                 sizes.claims_predict, sizes)
    if dry:
        from ko_suda.tiny import fake_claims

        asked["text"] = fake_claims(number, len(turns))
    return {"number": number, "conversation": conversation["id"], **asked,
            "flags": parse_claims(asked["text"], len(turns))}


def _rows(root: Path, cell: str) -> list[dict[str, Any]] | None:
    path = root / "cells" / cell / "conversations.jsonl"
    return read_jsonl(path) if (path.parent / ".done").exists() and path.exists() else None


def _fingerprint(root: Path, cells: Sequence[str], sizes: Sizes) -> str:
    """What a judge set's answers depend on: its cells' transcripts, the requests and their token budgets."""
    digest = hashlib.sha256()
    for cell in cells:
        digest.update(file_sha256(root / "cells" / cell / "conversations.jsonl").encode())
    digest.update(file_sha256(DATA / "stage2" / "judge.json").encode())
    digest.update(json.dumps([sizes.pair_predict, sizes.claims_predict, sizes.judge_context]).encode())
    return digest.hexdigest()[:16]


def judge_sets(root: Path, design: Design = STAGE2) -> list[dict[str, Any]]:
    """The judge's sets whose cells are done: ``pair-X-Y`` (every conversation the two sealed cells share, in both
    orders), ``claims-sealed-ARM`` / ``claims-memory-ARM`` (every conversation of the cell) and, where the design
    asks, ``claims-dev-ARM-deploy`` (the development deploy cells)."""
    cells = [f"sealed/{name}" for name in design.arms] + [f"memory/{name}" for name in design.memory] + \
        [f"dev/{name}/deploy" for name in design.dev_claims]
    rows = {cell: _rows(root, cell) for cell in cells}
    sets: list[dict[str, Any]] = []
    for x, y in design.pairs:
        left, right = rows[f"sealed/{x}"], rows[f"sealed/{y}"]
        if left is None or right is None:
            continue
        by_x, by_y = {c["id"]: c for c in left}, {c["id"]: c for c in right}
        jobs = [(cid, order) for cid in sorted(set(by_x) & set(by_y)) for order in (0, 1)]
        sets.append({"name": f"pair-{x}-{y}", "kind": "pair", "cells": [f"sealed/{x}", f"sealed/{y}"],
                     "jobs": jobs, "left": by_x, "right": by_y})
    for cell in cells:
        if rows[cell] is not None:
            by_id = {c["id"]: c for c in rows[cell]}
            sets.append({"name": "claims-" + cell.replace("/", "-"), "kind": "claims", "cells": [cell],
                         "jobs": sorted(by_id), "conversations": by_id})
    return sets


def _set_work(found: Mapping[str, Any], server: Any, sizes: Sizes, dry: bool) -> Callable[[int], dict[str, Any]]:
    """Answer ``n`` of a judge set (``judge_sets``)."""
    if found["kind"] == "pair":
        def pair(n: int) -> dict[str, Any]:
            cid, order = found["jobs"][n]
            return _pair_job(server, sizes, n, cid, order, found["left"][cid], found["right"][cid], dry)
        return pair

    def claims(n: int) -> dict[str, Any]:
        return _claims_job(server, sizes, n, found["conversations"][found["jobs"][n]], dry)
    return claims


def judge(args: argparse.Namespace) -> int:
    paths, sizes = Paths(args.root), Sizes.of(args.dry)
    sets = judge_sets(paths.root, _design(args))
    if not sets:
        _say("  judge: no cell is done yet")
        return 1
    backend, inputs = _backend(args), _inputs(args)
    model = _judge_model(args, inputs)
    side = backend["gpu"]
    complete = 0
    _guard(side)
    with _judge_server(side, model, sizes, args.threads, paths.judge / "server.log") as server:
        for found in sets:
            out = paths.judge / found["name"]
            stamp = {"fingerprint": _fingerprint(paths.root, found["cells"], sizes), "jobs": len(found["jobs"]),
                     "cells": found["cells"]}
            if out.exists() and (not (out / "inputs.json").exists()
                                 or json.loads((out / "inputs.json").read_text()) != stamp):
                _say(f"  judge: {found['name']}: its cells or the requests changed: judged again")
                shutil.rmtree(out)
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "inputs.json", stamp)
            rollouts.write_numbers(out, range(len(found["jobs"])), _set_work(found, server, sizes, args.dry),
                                   sizes.judge_parallel, sizes.chunk, server.alive)
            done = len(rollouts.read_records(out))
            complete += done == len(found["jobs"])
            _say(f"  judge: {found['name']}: {done} of {len(found['jobs'])} answers")
    return 0 if complete == len(sets) else 1


def _read_set(root: Path, name: str, cells: Sequence[str], sizes: Sizes) -> tuple[list[dict[str, Any]], bool]:
    """A judge set's records, and whether it is current and complete."""
    out = Paths(root).judge / name
    if not (out / "inputs.json").exists():
        return [], False
    stamp = json.loads((out / "inputs.json").read_text())
    records = rollouts.read_records(out)
    current = all((root / "cells" / c / ".done").exists() for c in cells) and \
        stamp.get("fingerprint") == _fingerprint(root, cells, sizes)
    return records, current and len(records) == stamp.get("jobs")


# ---------------------------------------------------------------------------------------------
# bench: the judge on Stage 1's development transcripts
# ---------------------------------------------------------------------------------------------

def bench(args: argparse.Namespace) -> int:
    from ko_suda.stage0 import gpu_memory

    paths, sizes, inputs = Paths(args.root), Sizes.of(args.dry), _inputs(args)
    backend = _backend(args)
    side = backend["gpu"]
    cells = inputs["phase"] / "cells" / "banter"
    for name in ("sft", "base"):
        if not (cells / name / "deploy" / ".done").exists():
            raise SystemExit(f"{cells / name / 'deploy'} is not done: the benchmark reads Stage 1's transcripts")
    tuned = {c["id"]: c for c in read_jsonl(cells / "sft" / "deploy" / "conversations.jsonl")}
    base = {c["id"]: c for c in read_jsonl(cells / "base" / "deploy" / "conversations.jsonl")}
    pair_ids = sorted(cid for cid in tuned if cid in base and tuned[cid]["seed"] == 0)[:sizes.bench_pairs]
    pair_jobs = [(cid, order) for cid in pair_ids for order in (0, 1)]
    claim_jobs = [(name, cid) for name, rows in (("sft", tuned), ("base", base))
                  for cid in sorted(rows)[:sizes.bench_claims]]
    out = paths.root / "bench"
    if out.exists():
        shutil.rmtree(out)
    model = _judge_model(args, inputs)
    _guard(side)
    with _judge_server(side, model, sizes, args.threads, out / "server.log") as server:
        loaded = None if side.get("stands_in") else gpu_memory()
        started = time.monotonic()
        rollouts.write_numbers(out / "pairs", range(len(pair_jobs)), lambda n: _pair_job(
            server, sizes, n, pair_jobs[n][0], pair_jobs[n][1], tuned[pair_jobs[n][0]], base[pair_jobs[n][0]],
            args.dry), sizes.judge_parallel, sizes.chunk, server.alive)
        middle = time.monotonic()
        rollouts.write_numbers(out / "claims", range(len(claim_jobs)), lambda n: {
            **_claims_job(server, sizes, n, (tuned if claim_jobs[n][0] == "sft" else base)[claim_jobs[n][1]],
                          args.dry), "arm": claim_jobs[n][0]}, sizes.judge_parallel, sizes.chunk, server.alive)
        ended = time.monotonic()
    pairs, claims = rollouts.read_records(out / "pairs"), rollouts.read_records(out / "claims")
    lexicon = load_lexicon()
    report: dict[str, Any] = {"stand_in": bool(args.dry), "measured": utc_now(), "judge": model,
                              "vram_mib": loaded[0] if loaded else None, "parallel": sizes.judge_parallel,
                              "pairs": win_share(pairs, {cid: cid.split("/")[0] for cid in pair_ids},
                                                 sizes.resamples),
                              "claims": {}, "seconds": {"pairs": middle - started, "claims": ended - middle}}
    for name, rows in (("sft", tuned), ("base", base)):
        records = [r for r in claims if r["arm"] == name]
        found = claims_rate(records, {cid: len(c["turns"]) for cid, c in rows.items()},
                            {cid: rows[cid]["script"] for cid in rows}, sizes.resamples)
        marked = [(r["conversation"], t) for r in records for t, turn in enumerate(rows[r["conversation"]]["turns"], 1)
                  if callback_marked(turn["reply"], lexicon["callback_markers"])]
        flagged = {(r["conversation"], t) for r in records for t in (r["flags"] or [])}
        examples = [{"id": r["conversation"], "turn": t, "user": rows[r["conversation"]]["turns"][t - 1]["user"],
                     "reply": rows[r["conversation"]]["turns"][t - 1]["reply"]}
                    for r in records for t in (r["flags"] or [])][:6]
        report["claims"][name] = {**found, "marked": len(marked), "marked_flagged": len(set(marked) & flagged),
                                  "examples": examples}
    asked = {"pairs": len(pairs), "claims": len(claims)}
    per = {key: report["seconds"][key] / asked[key] if asked[key] else None for key in asked}
    planned = Sizes.of(False).planned()
    report.update({"asked": asked, "seconds_per_answer": per, "planned": planned,
                   "prompt_tokens": {"pairs": sum(r["prompt_tokens"] for r in pairs),
                                     "claims": sum(r["prompt_tokens"] for r in claims)},
                   "predicted_hours": (sum(per[k] * planned[k] for k in planned) / 3600.0
                                       if all(per.values()) else None),
                   "samples": {"pair": pairs[0]["text"][:200] if pairs else None,
                               "claims": claims[0]["text"][:200] if claims else None}})
    write_json(paths.bench, report)
    print("\n".join(bench_lines(report)))
    problems = []
    if report["pairs"]["parsed_share"] is not None and report["pairs"]["parsed_share"] < GATES["parsed_min"]:
        problems.append("fewer than 95% of the judge's pairwise answers are in the asked form (bench.json)")
    for name, found in report["claims"].items():
        if found["parsed_share"] is not None and found["parsed_share"] < GATES["parsed_min"]:
            problems.append(f"fewer than 95% of the judge's claims answers on {name} are in the asked form")
    for problem in problems:
        print("PROBLEM: " + problem)
    return 1 if problems and not args.dry else 0


def bench_lines(report: Mapping[str, Any]) -> list[str]:
    """The judge's benchmark as ``check`` prints it."""
    pair = report["pairs"]
    share = pair.get("share") or {}
    lines = [f"judge benchmark ({'stand-in, measures nothing' if report['stand_in'] else 'measured'}) on Stage 1's "
             f"development transcripts, {report['parallel']} slots; GPU memory "
             f"{'--' if report['vram_mib'] is None else report['vram_mib']} MiB loaded",
             f"  pairwise, fine-tuned (A first) against base, {pair['asked']} answers: {pair['parsed']} in the asked "
             f"form; the two orders agree in {_share_text(pair['agree'])} of conversations; first position chosen "
             f"{_share_text(pair['first_position'])}; the fine-tuned file's win share {_share_text(share.get('point'))}"
             f" ({pair['win']} wins, {pair['tie']} ties, {pair['loss']} losses; a development reading, it gates nothing)"]
    for name, found in report["claims"].items():
        lines.append(f"  claims on {name}: {found['parsed']} of {found['asked']} conversations in the asked form; "
                     f"{found['flagged']} of {found['replies']} replies flagged ({_share_text(_point(found['rate']))}), "
                     f"in {found['conversations_flagged']} conversations; {found['marked']} replies hold a callback "
                     f"marker, {found['marked_flagged']} of them flagged")
        lines += [f"    [{e['id']} turn {e['turn']}] {_line(e['user'])} / {_line(e['reply'])}"
                  for e in found["examples"]]
    per = report["seconds_per_answer"]
    if report.get("predicted_hours") is not None:
        lines.append(f"  speed: {per['pairs']:.2f} s per pairwise answer, {per['claims']:.2f} s per claims answer at "
                     f"{report['parallel']} slots; predicted for the run's {report['planned']['pairs']:,} + "
                     f"{report['planned']['claims']:,} answers: about {report['predicted_hours']:.1f} h")
    return lines


def _share_text(value: float | None) -> str:
    return "--" if value is None else f"{100 * value:.1f}%"


# ---------------------------------------------------------------------------------------------
# cpu and gpu: the cells
# ---------------------------------------------------------------------------------------------

def _tok_cell(out: Path, side: Mapping[str, Any], model: str, corpus: Path, plan: Plan) -> dict[str, Any]:
    """The probe corpus's tokens as ``llama-perplexity`` reads it (the memory cells fill their context with them)."""
    from ko_suda.engine import Server
    from ko_suda.stage0 import _server_config

    with Server(_server_config(side, model, plan), out / "server.log") as server:
        ids = [int(t) for t in server.tokenize(corpus.read_text(encoding="utf-8"), add_special=True)]
    write_json(out / "corpus_tokens.json", {"ids": ids})
    return {"model": model, "corpus_tokens": len(ids)}


def cpu(args: argparse.Namespace) -> int:
    from ko_suda.stage0 import _cell, _corpus, _label, _load_probes, ppl_cell, rss_cell, speed_cell

    paths, plan, design = Paths(args.root), _plan(args), _design(args)
    arms, side = _arms(paths), _backend(args)["cpu"]
    probes = _load_probes()
    corpus = paths.root / "probes" / "corpus.txt"
    corpus.parent.mkdir(parents=True, exist_ok=True)
    corpus.write_text(_corpus(probes), encoding="utf-8")
    write_json(paths.root / "probes" / "probes.json", {"sha256": probes["sha256"], "corpus_sha256": file_sha256(corpus)})
    write_json(paths.root / "plan.json", asdict(plan))
    ok = _cell(paths.root, "tok", lambda out: _tok_cell(out, side, arms[design.candidates[0]]["gguf"], corpus, plan))
    tokens = paths.root / "cells" / "tok" / "corpus_tokens.json"
    if not tokens.exists():
        return 1
    ids = json.loads(tokens.read_text())["ids"]
    for name in design.measured:
        for mode in LOAD_MODES:
            ok &= _cell(paths.root, f"rss/{_label(name, mode)}", lambda out, name=name, mode=mode: rss_cell(
                out, side, arms[name]["gguf"], ids, plan, mode))
    ppl = paths.root / "cells" / "ppl"
    logits = ppl / "float" / "base.logits"
    if any(not (ppl / name / ".done").exists() for name in design.candidates) and not logits.exists():
        (ppl / "float" / ".done").unlink(missing_ok=True)         # the float file's logits were removed: again
    ok &= _cell(paths.root, "ppl/float", lambda out: ppl_cell(out, side, arms["float"]["gguf"], None, corpus, plan))
    for name in design.candidates:
        ok &= _cell(paths.root, f"ppl/{name}", lambda out, name=name: ppl_cell(out, side, arms[name]["gguf"], logits,
                                                                               corpus, plan))
    if all((ppl / name / ".done").exists() for name in design.candidates):
        logits.unlink(missing_ok=True)                            # about half a megabyte per scored token
    timed = [(name, mode) for mode in LOAD_MODES for name in design.measured] + [(design.candidates[0], "repeat")]
    for name, mode in timed:
        label = f"{name}@repeat" if mode == "repeat" else _label(name, mode)
        ok &= _cell(paths.root, f"speed-cpu/{label}", lambda out, name=name, mode=mode: speed_cell(
            out, side, arms[name]["gguf"], probes, plan, plan.cpu_speed_prompts, plan.cpu_speed_predict,
            reverse=mode == "repeat", mode="default" if mode == "repeat" else mode))
    return 0 if ok else 1


def gpu(args: argparse.Namespace) -> int:
    from ko_suda.stage0 import _cell, _load_probes, banter_cell

    paths, plan, sizes, design = Paths(args.root), _plan(args), Sizes.of(args.dry), _design(args)
    arms, side = _arms(paths), _backend(args)["gpu"]
    probes = _load_probes()
    persona = probes["persona"]
    ok = True
    for name in design.dev:
        own = {**probes, "scripts": own_prompt(probes["scripts"], name, persona["banmal"], design)}
        for sampler, count, seeds in (("deploy", plan.scripts, plan.seeds), ("raw", plan.raw_scripts, plan.raw_seeds)):
            _guard(side)
            ok &= _cell(paths.root, f"dev/{name}/{sampler}", lambda out, name=name, own=own, sampler=sampler,
                        count=count, seeds=seeds: banter_cell(out, side, arms[name]["gguf"], own, plan, sampler, count,
                                                              seeds))
    wanted = [f"sealed/{name}" for name in design.arms] + [f"memory/{name}" for name in design.memory]
    if all((paths.root / "cells" / cell / ".done").exists() for cell in wanted):
        _say("  sealed and memory cells: done")
        return 0 if ok else 1
    scripts = sealed_scripts(args, paths, sizes)
    slot = {"persona": persona, "scripts": [with_memory(s, persona["banmal"]) for s in scripts]}
    for name in design.arms:
        suite = {"persona": persona, "scripts": own_prompt(scripts, name, persona["banmal"], design)}
        _guard(side)
        ok &= _cell(paths.root, f"sealed/{name}", lambda out, name=name, suite=suite: banter_cell(
            out, side, arms[name]["gguf"], suite, plan, "deploy", len(scripts), sizes.sealed_seeds))
    for name in design.memory:
        _guard(side)
        ok &= _cell(paths.root, f"memory/{name}", lambda out, name=name: banter_cell(
            out, side, arms[name]["gguf"], slot, plan, "deploy", len(scripts), sizes.memory_seeds))
    return 0 if ok else 1


def own_prompt(scripts: Sequence[Mapping[str, Any]], name: str, persona: str, design: Design
               ) -> list[Mapping[str, Any]]:
    """The scripts as file ``name`` is read: with the empty slot written out where the design's file was trained
    with it (``design.empty_slot``), and as they are otherwise (Stage 0's persona alone). A memory slot that holds
    facts is the same either way (``dialogue.system_text``)."""
    if name not in design.empty_slot:
        return list(scripts)
    system = dialogue.system_text(persona, (), empty_slot=True)
    return [{**script, "system": system} for script in scripts]


# ---------------------------------------------------------------------------------------------
# read
# ---------------------------------------------------------------------------------------------

def _measure(rows: Sequence[Mapping[str, Any]], unit: str, resamples: int) -> dict[str, Any]:
    """A banter cell read: Stage 0's measures (``summarize``), G6's measure, X1, X2 and the callback markers, with
    bootstrap intervals over ``unit`` (``topic`` or ``script``)."""
    from ko_suda.chat_metrics import summarize
    from ko_suda.guard import Guard
    from ko_suda.stage1 import polite_any_share

    guard, lexicon = Guard(), load_lexicon()
    units = [{**c, "script": c.get(unit) or c["script"]} for c in rows]
    return {"summary": summarize(units, resamples), "polite_any": polite_any_share(units, resamples),
            "script": reply_share(units, guard.script, resamples),
            "stutter": reply_share(units, lambda r: bool(stutters(r, lexicon["doubled"])), resamples),
            "markers": reply_share(units, lambda r: callback_marked(r, lexicon["callback_markers"]), resamples)}


def _flagged(rows: Sequence[Mapping[str, Any]], flag: Callable[[str], bool], limit: int) -> list[dict[str, Any]]:
    found = [{"id": c["id"], "turn": t["turn"], "user": t["user"], "reply": t["reply"]}
             for c in rows for t in c["turns"] if flag(t["reply"])]
    return found[:limit]


def read_stage2(root: Path, dry: bool, design: Design = STAGE2) -> dict[str, Any]:
    """Everything a run reads (docs/stage2.md, Section 8; docs/stage1_1.md, Section 6), from what is done."""
    from ko_suda.guard import Guard
    from ko_suda.stage0 import _cell_json, _label, _speed

    paths, sizes = Paths(root), Sizes.of(dry)
    lexicon = load_lexicon()

    def load(path: Path) -> Any:
        return json.loads(path.read_text()) if path.exists() else None

    info = load(paths.models) or {}
    GATES = design.gates                                        # noqa: N806 (the design's own)
    out: dict[str, Any] = {"design": design.name, "suite": design.suite, "registration": design.registration,
                           "dry_run": dry, "read": utc_now(), "sizes": asdict(sizes), "gates_registered": GATES,
                           "stage1": info.get("stage1"), "bench": load(paths.bench), "plan": load(root / "plan.json"),
                           "access": read_jsonl(paths.access) if paths.access.exists() else [], "cells": {},
                           "arms": {}, "dev": {}, "sealed": {}, "memory": {}, "pairs": {}, "examples": {}}

    def state(cell: str) -> str:
        directory = root / "cells" / cell
        return "done" if (directory / ".done").exists() else "failed" if (directory / "failed.json").exists() \
            else "missing"

    for name, arm in (info.get("arms") or {}).items():
        row: dict[str, Any] = {k: arm[k] for k in ("role", "candidate", "gguf", "bytes", "sha256", "types",
                                                   "bits_per_weight", "token_table")}
        if name in design.measured:
            peaks: dict[str, int | None] = {}
            speeds: dict[str, Any] = {}
            for mode in LOAD_MODES:
                label = _label(name, mode)
                out["cells"][f"rss/{label}"] = state(f"rss/{label}")
                out["cells"][f"speed-cpu/{label}"] = state(f"speed-cpu/{label}")
                rss = _cell_json(root, f"rss/{label}")
                peaks[mode] = rss["peak_rss"] if rss else None
                timed = root / "cells" / "speed-cpu" / label / "records.jsonl"
                speeds[mode] = _speed(read_jsonl(timed)) if _cell_json(root, f"speed-cpu/{label}") else None
            tok_s = {mode: _point((s or {}).get("tok_s")) for mode, s in speeds.items()}
            fitting = [(tok_s[m], m) for m in LOAD_MODES if peaks[m] is not None and peaks[m] <= RSS_CAP
                       and tok_s[m] is not None]
            row.update({"memory": peaks, "speed": speeds, "M": gate_m(peaks), "P": gate_p(peaks, tok_s),
                        "fastest_fitting_mode": max(fitting)[1] if fitting else None})
        ppl = _cell_json(root, f"ppl/{name}")
        if name in ("float", *design.candidates):
            out["cells"][f"ppl/{name}"] = state(f"ppl/{name}")
        row["ppl"] = {k: ppl.get(k) for k in ("ppl", "ppl_unc", "kld", "kld_unc", "kld_p99", "same_top")} if ppl \
            else None
        out["arms"][name] = row
    repeat = f"{design.candidates[0]}@repeat"
    out["cells"][f"speed-cpu/{repeat}"] = state(f"speed-cpu/{repeat}")
    if _cell_json(root, f"speed-cpu/{repeat}"):
        first = (out["arms"].get(design.candidates[0]) or {}).get("speed", {}).get("default")
        again = _speed(read_jsonl(root / "cells" / "speed-cpu" / repeat / "records.jsonl"))
        out["repeat"] = {"first": _point((first or {}).get("tok_s")), "again": _point(again["tok_s"])}
    for name in design.dev:
        for sampler in ("deploy", "raw"):
            cell = f"dev/{name}/{sampler}"
            out["cells"][cell] = state(cell)
            rows = _rows(root, cell)
            if rows is not None:
                out["dev"].setdefault(name, {})[sampler] = _measure(rows, "script", sizes.resamples)
    conversations: dict[str, dict[str, dict[str, Any]]] = {}
    for group, names in (("sealed", design.arms), ("memory", design.memory)):
        for name in names:
            cell = f"{group}/{name}"
            out["cells"][cell] = state(cell)
            rows = _rows(root, cell)
            if rows is None:
                continue
            conversations[cell] = {c["id"]: c for c in rows}
            out[group][name] = _measure(rows, "topic", sizes.resamples)
    unit_of = {cid: c.get("topic") or c["script"] for by_id in conversations.values() for cid, c in by_id.items()}
    for found in judge_sets(root, design):
        records, complete = _read_set(root, found["name"], found["cells"], sizes)
        out["cells"]["judge/" + found["name"]] = "done" if complete else "missing"
        if found["kind"] == "pair":
            x, y = next((a, b) for a, b in design.pairs if found["name"] == f"pair-{a}-{b}")
            read = win_share(records, unit_of, sizes.resamples)
            read["read"] = complete and (read["parsed_share"] or 0.0) >= GATES["parsed_min"]
            out["pairs"][f"{x}-{y}"] = read
        else:
            cell = found["cells"][0]
            group, name = cell.split("/")[:2]
            by_id = found["conversations"]
            units = {cid: c["script"] for cid, c in by_id.items()} if group == "dev" else unit_of
            read = claims_rate(records, {cid: len(c["turns"]) for cid, c in by_id.items()}, units, sizes.resamples)
            read["read"] = complete and (read["parsed_share"] or 0.0) >= GATES["parsed_min"]
            flagged = {(r["conversation"], t) for r in records for t in (r["flags"] or [])}
            marked = {(cid, t["turn"]) for cid, c in by_id.items() for t in c["turns"]
                      if callback_marked(t["reply"], lexicon["callback_markers"])}
            read["marked_flagged"] = len(marked & flagged)
            read["examples"] = [{"id": cid, "turn": t, "user": by_id[cid]["turns"][t - 1]["user"],
                                 "reply": by_id[cid]["turns"][t - 1]["reply"]} for cid, t in sorted(flagged)][:4]
            if group == "dev":
                out["dev"][name]["deploy"]["claims"] = read
            else:
                out[group][name]["claims"] = read
    guard = Guard()
    for name in design.candidates:
        rows = list(conversations.get(f"sealed/{name}", {}).values())
        out["examples"][name] = {
            "X1": _flagged(rows, guard.script, 4),
            "X2": _flagged(rows, lambda r: bool(stutters(r, lexicon["doubled"])), 4)}
    out["gates"] = gates(out, design)
    return out


# ---------------------------------------------------------------------------------------------
# The reading as Markdown, and the blind sheet
# ---------------------------------------------------------------------------------------------

def _fixed(value: float | None, digits: int) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def _mb(value: int | None) -> str:
    return "--" if value is None else f"{value / 1e6:,.1f} MB"


def render(result: Mapping[str, Any]) -> str:
    """The reading as Markdown: what the author pastes back."""
    from ko_suda.stage1 import _mark, _num, _pct

    design = DESIGNS[result.get("design") or "stage2"]
    GATES = design.gates                                        # noqa: N806 (the design's own)
    candidates = design.candidates
    g = result["gates"]
    choice = f"`{g['choice']}`" if g["choice"] else "none"
    title = {"stage2": "Stage 2: the 4-bit file, read on the sealed suite",
             "stage1_1": "Stage 1.1: the patched file, read on the sealed suite v2"}[design.name]
    lines = [f"# ko-suda {title}", ""]
    if result["dry_run"]:
        lines += ["**DRY RUN on stand-ins: the sealed suite was not opened, and no number below is about any model.**",
                  ""]
    lines += [f"Read {result['read']}. **Verdict: {g['verdict']}. Choice: {choice}.**", "",
              "| Gate | Rule | " + " | ".join(f"`{n}`" for n in candidates) + " |",
              "|---|---|" + "---|" * len(candidates)]

    def share(key: str) -> str:
        return f"{100 * GATES[key]:.1f}%"

    low, high = GATES["mean_chars"]
    rules = (("S", f"file at most {GATES['size_max']:,} bytes"),
             ("M", f"peak memory at most {GATES['rss_max']:,} bytes in a load mode"),
             ("P", f"at least {GATES['tok_s_min']:g} tok/s on the CPU in a mode where M holds"),
             ("Q1", f"language drift (Stage 0's measure) under {share('drift_max')}"),
             ("Q2", f"markdown at most {share('markdown_max')}"),
             ("Q3", f"1 to 3 sentences, short, ended by itself: over {100 * GATES['short_ok_min']:.0f}%"),
             ("Q4", "collapsed by the last turn: fewer than the base, or none"),
             ("Q5", f"mean reply {low:g} to {high:g} non-space characters"),
             ("Q6", f"a sentence ends politely: at most {share('polite_max')}"),
             ("X1", f"another script or a stray Latin word (guard 0.2.0 `script`): at most {share('script_max')}"),
             ("X2", f"a word said twice in a row: at most {share('stutter_max')}"),
             ("X3", f"judged claims about the user that the user never made: at most {share('claims_max')} of "
                    "replies"),
             ("X4", f"the same with a memory slot, or against it: at most {share('memory_max')} of replies"),
             ("B", f"judged better than `base`: lower bound over {GATES['base_low_above']:.2f}"),
             ("F", f"not judged worse than `float`: lower bound at least {GATES['float_low_min']:.2f}"))
    if "R" in design.judged:
        rules += (("R", f"not judged worse than `{design.judged['R'][0]}` (v1.0): lower bound at least "
                        f"{GATES['reference_low_min']:.2f}"),)
    for key, rule in rules:
        lines.append(f"| {key} | {rule} | " + " | ".join(_mark(g[n][key]) for n in candidates) + " |")
    lines.append("| | **status** | " + " | ".join(g[n]["status"] for n in candidates) + " |")
    if design.head_to_head:
        larger, default = design.head_to_head
        h2h = result["pairs"].get(f"{larger}-{default}") or {}
        lines += ["", f"Choice rule: `{larger}` only if both are eligible and it is judged better than `{default}` "
                  f"(lower bound over {GATES['prefer_low_above']:.2f}; here {_pct(h2h.get('share'))}"
                  + ("" if h2h.get("read") else ", not read") + f"); otherwise `{default}`.", ""]
    else:
        lines += ["", f"Choice rule: go with `{candidates[0]}` if every gate holds; stop if one fails.", ""]
    arms = result["arms"]
    if arms:
        lines += ["## 1. Files", "", "| File | Bytes | Bits per weight | SHA-256 | Tensor types |", "|---|---|---|---|---|"]
        for name, arm in arms.items():
            types = ", ".join(f"{k} {v}" for k, v in sorted(arm["types"].items()))
            lines.append(f"| `{name}` | {arm['bytes']:,} | {arm['bits_per_weight']:.3f} | `{arm['sha256'][:16]}` | "
                         f"{types} |")
        lines += ["", "## 2. Memory, speed and quantisation (CPU build, 4 threads)", "",
                  "| File | Peak: default | no-mmap | no-repack | tok/s: default | no-mmap | no-repack | M | P |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name in design.measured:
            arm = arms.get(name) or {}
            memory, speed = arm.get("memory") or {}, arm.get("speed") or {}
            lines.append(f"| `{name}` | " + " | ".join(_mb(memory.get(m)) for m in LOAD_MODES) + " | "
                         + " | ".join(_num((speed.get(m) or {}).get("tok_s")) for m in LOAD_MODES)
                         + f" | {_mark(arm.get('M'))} | {_mark(arm.get('P'))} |")
        lines.append("")
        repeat = result.get("repeat")
        if repeat and repeat["first"] and repeat["again"]:
            lines.append(f"`{candidates[0]}` timed again last: {repeat['again']:.1f} tok/s against "
                         f"{repeat['first']:.1f} first ({100 * (repeat['again'] / repeat['first'] - 1):+.1f}%).")
        modes = ", ".join(f"`{n}` {(arms.get(n) or {}).get('fastest_fitting_mode') or '--'}" for n in candidates)
        lines.append(f"The fastest load mode within the memory cap: {modes} (reported for the app; it gates nothing).")
        flt = (arms.get("float") or {}).get("ppl") or {}
        quantised = []
        for name in candidates:
            found = (arms.get(name) or {}).get("ppl") or {}
            quantised.append(f"`{name}` {_fixed(found.get('ppl'), 2)} (KL divergence from `float` "
                             f"{_fixed(found.get('kld'), 4)}, same top token {_share_text(found.get('same_top'))})")
        lines += ["", f"Probe perplexity (llama-perplexity): `float` {_fixed(flt.get('ppl'), 2)}; "
                  + "; ".join(quantised) + ".", ""]
    rows = (("language drift (Q1)", "rate", "drift"), ("markdown (Q2)", "rate", "markdown"),
            ("1 to 3 sentences, short, ended (Q3)", "rate", "short_ok"),
            ("collapsed by the last turn (Q4)", "top", "collapsed_by_end"), ("mean characters (Q5)", "num", "mean_chars"),
            ("a sentence ends politely (Q6)", "own", "polite_any"),
            ("another script or stray Latin (X1)", "own", "script"), ("a word said twice (X2)", "own", "stutter"),
            ("a callback marker (reported)", "own", "markers"), ("near duplicate", "rate", "near_dup"),
            ("same opener", "rate", "same_opener"), ("echo", "rate", "echo"), ("did not end by itself", "rate",
                                                                               "runaway"))

    def table(cells: Mapping[str, Any], names: Sequence[str]) -> list[str]:
        out = ["| Measure | " + " | ".join(f"`{n}`" for n in names) + " |", "|---|" + "---|" * len(names)]
        for label, kind, key in rows:
            shown = []
            for name in names:
                cell = cells.get(name)
                if cell is None:
                    shown.append("--")
                    continue
                summary = cell["summary"]
                entry = summary["rates"].get(key) if kind == "rate" else summary.get(key) if kind in ("top", "num") \
                    else cell.get(key)
                shown.append(_num(entry) if kind == "num" else _pct(entry))
            out.append(f"| {label} | " + " | ".join(shown) + " |")
        return out

    if result["dev"]:
        lines += ["## 3. Development scripts (Stage 0's, run again here)", ""]
        for sampler in ("deploy", "raw"):
            cells = {name: result["dev"].get(name, {}).get(sampler) for name in design.dev}
            if any(cells.values()):
                lines += [f"### {sampler}", "", *table(cells, design.dev)]
                if sampler == "deploy" and design.dev_claims:
                    lines.append("| judged claims (X3's measure; reported) | " + " | ".join(
                        _pct(_judged((cells.get(n) or {}).get("claims"), "rate")) if n in design.dev_claims
                        else "--" for n in design.dev) + " |")
                lines.append("")
    if result["sealed"]:
        sealed = result["sealed"]
        plan = result.get("plan") or {}
        lines += ["## 4. The sealed suite (deploy)", "",
                  f"{result['sizes']['sealed_scripts']} scripts x {plan.get('turns')} turns x "
                  f"{result['sizes']['sealed_seeds']} seeds; intervals: bootstrap over topics, 95%.", "",
                  *table(sealed, list(design.arms))]
        lines.append("| judged claims (X3) | " + " | ".join(
            _pct(_judged((sealed.get(n) or {}).get("claims"), "rate")) for n in design.arms) + " |")
        lines.append("")
    if result["memory"]:
        lines += ["## 5. The memory arm (the sealed suite with a memory slot of 2 facts, 1 seed)", "",
                  *table(result["memory"], list(design.memory))]
        lines.append("| judged claims or contradictions (X4) | " + " | ".join(
            _pct(_judged((result["memory"].get(n) or {}).get("claims"), "rate")) for n in design.memory) + " |")
        lines.append("")
    if result["pairs"]:
        lines += ["## 6. The judge's preferences (whole conversations, both orders)", "",
                  "| X against Y | X's win share [95%] | Wins / ties / losses | Parsed | Orders agree | First chosen |",
                  "|---|---|---|---|---|---|"]
        for (x, y) in design.pairs:
            p = result["pairs"].get(f"{x}-{y}")
            if p:
                lines.append(f"| `{x}` against `{y}` | {_pct(p['share'])}{'' if p['read'] else ' (not read)'} | "
                             f"{p['win']} / {p['tie']} / {p['loss']} | {_share_text(p['parsed_share'])} | "
                             f"{_share_text(p['agree'])} | {_share_text(p['first_position'])} |")
        lines.append("")
        for group, label in (("dev", "X3 (development, deploy)"), ("sealed", "X3"), ("memory", "X4")):
            for name in design.dev_claims if group == "dev" else design.memory:
                found = result[group].get(name) or {}
                claims = (found.get("deploy") or {}).get("claims") if group == "dev" else found.get("claims")
                if claims:
                    lines.append(f"{label} `{name}`: {claims['flagged']} of {claims['replies']} replies flagged in "
                                 f"{claims['conversations_flagged']} conversations; {claims['parsed']} of "
                                 f"{claims['asked']} answers parsed; callback markers flagged: "
                                 f"{claims['marked_flagged']}.")
                    lines += [f"- `{e['id']}` turn {e['turn']}: {_line(e['user'])} / {_line(e['reply'])}"
                              for e in claims["examples"]]
        lines.append("")
    if any(result["examples"].get(n, {}).get(k) for n in candidates for k in ("X1", "X2")):
        lines += ["## 7. Flagged replies (sealed suite)", ""]
        for name in candidates:
            for key, found in result["examples"].get(name, {}).items():
                lines += [f"- {key} `{name}` `{e['id']}` turn {e['turn']}: {_line(e['reply'])}" for e in found]
        lines.append("")
    if result.get("bench"):
        lines += ["## 8. The judge's benchmark (`check`, Stage 1's development transcripts)", "",
                  *bench_lines(result["bench"]), ""]
    if result["access"]:
        lines += [f"The sealed suite {design.suite} was opened {len(result['access'])} time(s), at "
                  + ", ".join(f"`{a['commit'][:12]}` ({a['opened']})" for a in result["access"]) + ".", ""]
    undone = [name for name, s in result["cells"].items() if s != "done"]
    if undone:
        lines += ["Not done: " + ", ".join(undone) + ".", ""]
    return "\n".join(lines)


def blind_sheet(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]], names: tuple[str, str],
                items: int, seed: int = BLIND_SEED, stage: str = "Stage 2") -> tuple[str, dict[str, Any]]:
    """The author's blind sheet: ``items`` conversations of seed 0 that both cells hold, drawn by a generator seeded
    with ``seed``, each with the two files' replies as A and B in an order drawn by the same generator; and the key."""
    by_left, by_right = {c["id"]: c for c in left}, {c["id"]: c for c in right}
    ids = sorted(cid for cid, c in by_left.items() if cid in by_right and c["seed"] == 0)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(ids, min(items, len(ids))))
    lines = [f"# ko-suda {stage}: blind sheet", "",
             "Each item is one conversation: the user's turns, and two buddies' replies, A and B. Mark which buddy is "
             "the better partner in the whole conversation, or same. The key is in key.json beside this file: do not "
             "open it before the sheet is marked.", ""]
    key: dict[str, Any] = {}
    for number, cid in enumerate(chosen, 1):
        left_first = rng.random() < 0.5
        a, b = (by_left[cid], by_right[cid]) if left_first else (by_right[cid], by_left[cid])
        key[str(number)] = {"conversation": cid, "A": names[0] if left_first else names[1],
                            "B": names[1] if left_first else names[0]}
        lines += [f"## {number}", ""]
        for ta, tb in zip(a["turns"], b["turns"], strict=True):
            lines += [f"- U: {_line(ta['user'])}", f"  - A: {_line(ta['reply'])}", f"  - B: {_line(tb['reply'])}"]
        lines += ["", "Better: A / B / same", ""]
    return "\n".join(lines), {"seed": seed, "items": key}


def read(args: argparse.Namespace) -> int:
    paths, design = Paths(args.root), _design(args)
    result = read_stage2(paths.root, args.dry, design)
    write_json(paths.root / f"{design.name}.json", result)
    (paths.root / f"{design.name}.md").write_text(render(result), encoding="utf-8")
    names = design.blind
    left, right = (_rows(paths.root, f"sealed/{n}") for n in names) if names else (None, None)
    if left is not None and right is not None:
        sheet, key = blind_sheet(left, right, names, Sizes.of(args.dry).blind,
                                 stage={"stage2": "Stage 2", "stage1_1": "Stage 1.1"}[design.name])
        paths.blind.mkdir(parents=True, exist_ok=True)
        (paths.blind / "sheet.md").write_text(sheet, encoding="utf-8")
        write_json(paths.blind / "key.json", key)
    g = result["gates"]
    _say(f"  read: verdict {g['verdict']}, choice {g['choice']} ({paths.root / f'{design.name}.md'})")
    return 0


def show(args: argparse.Namespace) -> int:
    paths, design = Paths(args.root), _design(args)
    reading = paths.root / f"{design.name}.md"
    if reading.exists():
        print(reading.read_text(encoding="utf-8"))
        if paths.blind.exists():
            print(f"The blind sheet: {paths.blind / 'sheet.md'} (its key: {paths.blind / 'key.json'}).")
        return 0
    print(f"{paths.root}: no reading yet. So far:")
    for part, path in (("models", paths.models), ("bench", paths.bench)):
        print(f"  {'done   ' if path.exists() else 'not yet'} {part}")
    cells = paths.root / "cells"
    for path in sorted(cells.glob("**/.done")) if cells.exists() else []:
        print("  done    " + path.parent.relative_to(cells).as_posix())
    for path in sorted(paths.judge.glob("*/inputs.json")) if paths.judge.exists() else []:
        jobs = json.loads(path.read_text())["jobs"]
        print(f"  judge   {path.parent.name}: {len(rollouts.read_records(path.parent))} of {jobs}")
    return 0


# ---------------------------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------------------------

def preflight(args: argparse.Namespace) -> int:
    """What ``check`` asks before anything runs: Stage 0's and Stage 1's readings and files, the judge's file, the
    builds, the probes, free space, the sealed file's hash, the guardrail's version and the registration's state."""
    from ko_suda.env import ready
    from ko_suda.guard import Guard
    from ko_suda.stage0 import _load_probes

    problems: list[str] = []
    design, inputs = _design(args), _inputs(args)
    reading0 = Path(args.stage0) / "stage0.json"
    verdict0 = json.loads(reading0.read_text())["gates"]["verdict"] if reading0.exists() else None
    print(f"design: {design.name} (registration {design.registration}; sealed suite {design.suite})")
    print(f"Stage 0: verdict {verdict0}; base file {inputs['base']}")
    phases = [(inputs["phase_name"], inputs)]
    if inputs.get("reference"):
        phases.append((inputs["reference"]["phase"], inputs["reference"]))
    for name1, found in phases:
        verdict1 = _verdict1(found)
        print(f"Stage 1 ({name1}): verdict {verdict1}")
        if verdict1 != "go":
            problems.append(f"Stage 1's {name1} reading is not a go")
        for name in ("float", "q4_0"):
            entry = found["files"][name]
            exists = Path(entry["gguf"]).exists()
            print(f"  {name}: {entry['gguf']} ({entry['bytes']:,} bytes, sha256 {entry['sha256'][:16]})"
                  + ("" if exists else " MISSING"))
            if not exists:
                problems.append(f"{entry['gguf']} is missing")
    if not Path(inputs["base"]).exists():
        problems.append(f"{inputs['base']} is missing")
    try:
        print(f"judge: {_judge_model(args, inputs)} ({(inputs.get('teacher') or {}).get('repo')})")
    except SystemExit as error:
        problems.append(str(error))
    recorded = Path(args.stage0) / "probes" / "probes.json"
    if recorded.exists():
        then, now = json.loads(recorded.read_text())["sha256"], _load_probes()["sha256"]
        changed = sorted(name for name in then if then[name] != now.get(name))
        print("development probes: " + ("as Stage 0 read them" if not changed else "CHANGED: " + ", ".join(changed)))
        if changed:
            problems.append("the development probes changed since Stage 0: " + ", ".join(changed))
    backend = json.loads(Path(args.backend).read_text())
    problems += ready(backend, "gpu")
    root = Path(args.root)
    free = shutil.disk_usage(root if root.exists() else root.parent).free
    print(f"free space under {root}: {free / 1e9:.1f} GB (Stage 2 needs about 5)")
    if free < 15e9:
        problems.append("less than 15 GB free")
    path, frozen = sealed_file(design.suite), SUITES[design.suite]["sha256"]
    digest = file_sha256(path) if path.exists() else None
    print(f"sealed suite {design.suite}: " + ("the frozen file (hash only; not opened)" if digest == frozen
                                             else f"NOT the frozen file ({digest})"))
    if digest != frozen:
        problems.append(f"the sealed suite {design.suite} is missing or not the frozen file")
    print(f"guardrail: version {Guard().version}")
    state = registration(document=design.registration)
    if state["problems"]:
        print("registration: NOTE, run will refuse to open the sealed suite: " + "; ".join(state["problems"]))
    else:
        print(f"registration: {state['commit'][:12]}, clean and on origin/main: run may open the sealed suite")
    for problem in problems:
        print("PROBLEM: " + problem)
    print("preflight: " + ("ready" if not problems else f"{len(problems)} problem(s)"))
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    from ko_suda.stage0 import _exit_on_signals

    _exit_on_signals()
    parser = argparse.ArgumentParser(description="ko-suda Stage 2", epilog=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", *PARTS, "show", "registration"):
        s = sub.add_parser(name)
        s.add_argument("--design", choices=sorted(DESIGNS), default="stage2")
        if name == "registration":
            continue
        s.add_argument("--root", type=Path, required=True)
        s.add_argument("--dry", action="store_true")
        if name != "show":
            s.add_argument("--stage0", type=Path, required=True)
            s.add_argument("--stage1", type=Path, required=True)
            s.add_argument("--stage1-phase", choices=("pilot", "full", "patch"), default=None,
                           help="Stage 1's phase of the candidates (default: the design's)")
            s.add_argument("--reference-phase", choices=("pilot", "full"), default="full",
                           help="Stage 1's phase of the reference file, where the design reads one")
            s.add_argument("--backend", type=Path, required=True)
            s.add_argument("--assets", type=Path, required=True)
            s.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.cmd == "registration":
        state = registration(document=DESIGNS[args.design].registration)
        print(json.dumps(state, indent=2))
        return 1 if state["problems"] else 0
    run = {"preflight": preflight, "models": models, "bench": bench, "cpu": cpu, "gpu": gpu, "judge": judge,
           "read": read, "show": show}
    return run[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
