# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""
callbacks.py -- Stage 1.1's diagnostic and filter (``docs/stage1_1.md``, Sections 3.4 and 4). Stage 1's fine-tuned
file claims what the user never said in 7.4% of its sealed replies (``docs/stage2.md``, Section 12). Before Stage 1.1
trains, the diagnostic asks where that comes from, with Stage 2's claims request and judge:

- ``whole``: a stratified sample of the full run's kept dialogues, each judged from its first turn. What the judge
  flags there is the teacher's own (``r_whole``).
- ``windows``: the same dialogues as Stage 1 trained them (``sft.windows`` with Stage 1's seed), each window judged
  with its own turns only, the flags counted on its scored replies. A reply flagged in its second window and not in
  the whole dialogue referred to a turn the window cut (an orphan); the first windows measure the judge's noise.
- ``probe``: the full run's Q4_0 file on Stage 0's development scripts with the empty slot written out
  (``dialogue.system_text(..., empty_slot=True)``), judged as Stage 2's benchmark judged it with Stage 0's persona.
- ``overlap``: the sealed suite v2's leak index against every line of the kept dialogues (by hashes only): the
  dialogues that hold one of its lines are left out of the patch's data, by the leak rule (``ko_suda.filters``).

The registered rules (RULES) read it: the windows are confirmed as a source if the second windows' flags exceed
the whole dialogues' flags on the same replies by ``orphan_excess_min``; the filter is taken if ``r_whole`` is at
least ``filter_whole_min``. The filter judges every kept dialogue whole and leaves out those with a flagged reply;
``patch_kept`` gives the patch phase its data (``stage1.py``, ``DATA_FROM``): the kept dialogues less those that
hold a line of v2, and less those the filter flags where the rule takes it.

    python -m ko_suda.callbacks diag   --root ROOT1 --stage0 RUN0 --backend B.json --assets ASSETS [--dry]
    python -m ko_suda.callbacks filter --root ROOT1 --stage0 RUN0 --backend B.json --assets ASSETS [--dry]
    python -m ko_suda.callbacks show   --root ROOT1

ROOT1 is Stage 1's root (``runs/stage1``); everything is written under ``ROOT1/patch/diag`` and
``ROOT1/patch/filter``, resumably. ``--dry`` judges with Stage 0's tiny model, its answers replaced by
``tiny.fake_claims``, and measures nothing.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ko_suda import dialogue, korean, rollouts, sft
from ko_suda.common import DATA, file_sha256, read_jsonl, utc_now, write_json
from ko_suda.stats import bootstrap

__all__ = ["RULES", "DiagSizes", "excess", "filter_flags", "orphans", "patch_kept", "read_diag", "rules",
           "sample", "window_jobs", "whole_turns"]

RULES = {"orphan_excess_min": 0.02, "filter_whole_min": 0.01}    # docs/stage1_1.md, Section 4 (D4)
SAMPLE_SEED = "ko-suda-stage1_1:diag"
WINDOW_SEED = 0                    # Stage 1's sft.build seed: its windows are drawn again exactly
V2_INDEX = DATA / "sealed_v2" / "leak_index.json"


@dataclass(frozen=True)
class DiagSizes:
    per_stratum: int = 150         # of the four strata: a memory slot or none, crossed with the callback move or not
    resamples: int = 10_000

    @staticmethod
    def of(dry: bool) -> DiagSizes:
        return DiagSizes(per_stratum=3, resamples=200) if dry else DiagSizes()


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class Paths:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.full = self.root / "full"
        self.diag = self.root / "patch" / "diag"
        self.filter = self.root / "patch" / "filter"
        self.reading = self.diag / "diag.json"


# ---------------------------------------------------------------------------------------------
# The sample and the requests
# ---------------------------------------------------------------------------------------------

def stratum(spec: Mapping[str, Any]) -> str:
    return ("memory" if spec["facts"] else "none") + "/" + ("callback" if "callback" in spec["moves"] else "other")


def sample(kept: Sequence[Mapping[str, Any]], per_stratum: int, seed: str = SAMPLE_SEED) -> list[int]:
    """The diagnostic's dialogues: ``per_stratum`` numbers of each stratum (all if fewer), drawn by a generator
    seeded with ``seed``, in number order."""
    by_stratum: dict[str, list[int]] = {}
    for d in kept:
        by_stratum.setdefault(stratum(d["spec"]), []).append(int(d["number"]))
    rng = random.Random(seed)
    chosen: list[int] = []
    for name in sorted(by_stratum):
        numbers = sorted(by_stratum[name])
        chosen += numbers if len(numbers) <= per_stratum else rng.sample(numbers, per_stratum)
    return sorted(chosen)


def whole_turns(d: Mapping[str, Any], first: int = 0, last: int | None = None) -> list[dict[str, str]]:
    """Turns ``first`` to ``last`` of a kept dialogue in the claims request's form."""
    pairs = d["pairs"][first:last]
    return [{"user": p["user"], "reply": p["buddy"]} for p in pairs]


def window_jobs(d: Mapping[str, Any], seed: int = WINDOW_SEED) -> list[tuple[int, int, int]]:
    """Stage 1's windows of a dialogue that it split (two windows), as ``sft.build`` drew them; none otherwise (a
    dialogue trained whole is its own whole reading)."""
    parts = sft.windows(len(d["pairs"]), random.Random(f"ko-suda-sft:{seed}:{d['number']}"))
    return parts if len(parts) == 2 else []


# ---------------------------------------------------------------------------------------------
# The statistics
# ---------------------------------------------------------------------------------------------

def _scored(first: int, last: int, score_from: int) -> range:
    return range(max(first, score_from), last)


def orphans(whole: Sequence[int] | None, window: Sequence[int] | None, first: int, last: int, score_from: int
            ) -> dict[str, int] | None:
    """One window against its whole dialogue on the window's scored replies (0-based turn indices): how many the
    window's answer flags, how many the whole dialogue's answer flags, and those flagged in one only. ``whole`` and
    ``window`` are the judge's turn numbers (1-based, the window's own numbering for ``window``); None if either
    did not parse."""
    if whole is None or window is None:
        return None
    scored = set(_scored(first, last, score_from))
    in_window = {first + n - 1 for n in window} & scored
    in_whole = {n - 1 for n in whole} & scored
    return {"scored": len(scored), "window": len(in_window), "whole": len(in_whole),
            "window_only": len(in_window - in_whole), "whole_only": len(in_whole - in_window)}


def excess(rows: Sequence[Mapping[str, int]], resamples: int, seed: int = 0) -> dict[str, Any] | None:
    """The second windows' flagged share of scored replies less the whole dialogues' flagged share of the same
    replies, with a 95% bootstrap interval over dialogues (one row each)."""
    def statistic(units: Sequence[Mapping[str, int]]) -> float | None:
        scored = sum(u["scored"] for u in units)
        return (sum(u["window"] for u in units) - sum(u["whole"] for u in units)) / scored if scored else None

    return bootstrap(list(rows), statistic, resamples, seed)


def _rate(rows: Sequence[tuple[int, int]], resamples: int) -> dict[str, Any] | None:
    """Flagged over replies, one ``(flagged, replies)`` row per unit, with a 95% bootstrap interval."""
    def statistic(units: Sequence[tuple[int, int]]) -> float | None:
        total = sum(n for _, n in units)
        return sum(f for f, _ in units) / total if total else None

    found = bootstrap(list(rows), statistic, resamples)
    return None if found is None else {**found, "flagged": sum(f for f, _ in rows), "replies": sum(n for _, n in rows)}


def rules(reading: Mapping[str, Any]) -> dict[str, Any]:
    """The registered rules (RULES) on a reading: whether the windows are confirmed as a source, and whether the
    filter is taken (None while its measure is not read)."""
    second = ((reading.get("windows") or {}).get("excess") or {}).get("point")
    whole = ((reading.get("whole") or {}).get("all") or {}).get("point")
    return {"windows_confirmed": None if second is None else second >= RULES["orphan_excess_min"],
            "filter": None if whole is None else whole >= RULES["filter_whole_min"], "registered": RULES}


# ---------------------------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------------------------

def _judge_file(args: argparse.Namespace) -> str:
    """Stage 1's teacher, the judge of Stage 2 (its size checked); Stage 0's float stand-in in a dry run."""
    if args.dry:
        return json.loads((Path(args.stage0) / "models.json").read_text())["variants"]["float"]["gguf"]
    path = Path(args.root) / "teacher.json"
    teacher = json.loads(path.read_text()) if path.exists() else {}
    model = Path(str(teacher.get("gguf") or ""))
    if not teacher.get("gguf") or not model.exists():
        raise SystemExit(f"Stage 1's teacher file is missing ({teacher.get('gguf')}): the judge is that model")
    if teacher.get("bytes") is not None and model.stat().st_size != teacher["bytes"]:
        raise SystemExit(f"{model} is not the size Stage 1 recorded")
    return str(model)


def _claims(server: Any, sizes: Any, turns: Sequence[Mapping[str, str]], facts: Sequence[str], number: int,
            dry: bool) -> dict[str, Any]:
    from ko_suda.stage2 import _ask, claims_messages, load_prompts, parse_claims

    asked = _ask(server, claims_messages(turns, load_prompts(), facts), sizes.claims_predict, sizes)
    if dry:
        from ko_suda.tiny import fake_claims

        asked["text"] = fake_claims(number, len(turns))
    return {**asked, "flags": parse_claims(asked["text"], len(turns))}


def _write_set(server: Any, directory: Path, jobs: Sequence[Any], work: Callable[[int], dict[str, Any]],
               sizes: Any, stamp: Mapping[str, Any]) -> int:
    """A judge set, resumable; judged again if its jobs or requests changed. Returns the answers written."""
    if directory.exists() and (not (directory / "inputs.json").exists()
                               or json.loads((directory / "inputs.json").read_text()) != stamp):
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "inputs.json", stamp)
    rollouts.write_numbers(directory, range(len(jobs)), work, sizes.judge_parallel, sizes.chunk, server.alive)
    return len(rollouts.read_records(directory))


def _stamp(name: str, jobs: Sequence[Any], sizes: Any, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"set": name, "jobs": len(jobs), "first": repr(jobs[0]) if jobs else None, "last": repr(jobs[-1]) if jobs
            else None, "requests": file_sha256(DATA / "stage2" / "judge.json"), "claims_predict": sizes.claims_predict,
            **(extra or {})}


# ---------------------------------------------------------------------------------------------
# diag
# ---------------------------------------------------------------------------------------------

def _kept(paths: Paths) -> list[dict[str, Any]]:
    source = paths.full / "data" / "kept.jsonl"
    if not source.exists():
        raise SystemExit(f"{source} is missing: the diagnostic reads the full run's kept dialogues")
    return read_jsonl(source)


def _reference_q4_0(args: argparse.Namespace) -> str:
    phase = args.reference_phase
    export = Path(args.root) / phase / "gguf" / f"ko-suda-s1-{phase}-export.json"
    if not export.exists():
        raise SystemExit(f"{export} is missing: the probe runs the {phase} run's Q4_0 file")
    entry = json.loads(export.read_text())["files"]["q4_0"]
    if file_sha256(entry["gguf"]) != entry["sha256"]:
        raise SystemExit(f"{entry['gguf']} is not the file the {phase} run exported")
    return entry["gguf"]


def overlap(kept: Sequence[Mapping[str, Any]], index: Path = V2_INDEX) -> dict[str, Any]:
    """The sealed suite v2 against the kept dialogues by the leak rule (``ko_suda.filters``): every user and buddy
    line's comparison form of LEAK_MIN_FORM characters or more, hashed, against v2's leak index. Returns the hashes
    found in both and the numbers of the dialogues that hold them. Hashes only: no line of v2 is read here."""
    from ko_suda.filters import LEAK_MIN_FORM, form_hash

    if not index.exists():
        return {"index": str(index), "found": False}
    sealed = set(json.loads(index.read_text())["sha256_16"])
    seen: set[str] = set()
    shared: set[str] = set()
    dialogues: list[int] = []
    for d in kept:
        forms = {korean.normalize(line) for pair in d["pairs"] for line in (pair["user"], pair["buddy"])}
        hashes = {form_hash(form) for form in forms if len(form) >= LEAK_MIN_FORM}
        seen |= hashes
        if hashes & sealed:
            shared |= hashes & sealed
            dialogues.append(int(d["number"]))
    return {"index": str(index), "found": True, "index_sha256": file_sha256(index), "sealed_lines": len(sealed),
            "kept_forms": len(seen), "shared": sorted(shared), "dialogues": dialogues}


def diag(args: argparse.Namespace) -> int:
    from ko_suda.stage0 import Plan, _cell, _load_probes, banter_cell
    from ko_suda.stage2 import Sizes as JudgeSizes
    from ko_suda.stage2 import _guard, _judge_server

    paths, sizes, judge_sizes = Paths(args.root), DiagSizes.of(args.dry), JudgeSizes.of(args.dry)
    kept = _kept(paths)
    by_number = {int(d["number"]): d for d in kept}
    chosen = sample(kept, sizes.per_stratum)
    backend = json.loads(Path(args.backend).read_text())
    side = {**backend["cpu"], "stands_in": "the CPU build (dry run)"} if args.dry else backend["gpu"]
    paths.diag.mkdir(parents=True, exist_ok=True)
    write_json(paths.diag / "sample.json", {"numbers": chosen, "per_stratum": sizes.per_stratum, "seed": SAMPLE_SEED,
                                            "kept": len(kept), "kept_sha256": file_sha256(paths.full / "data" /
                                                                                          "kept.jsonl")})
    # the probe: the reference file with the empty slot written out, on Stage 0's development scripts
    plan = Plan.dry() if args.dry else Plan(threads=args.threads)
    probes = _load_probes()
    system = dialogue.system_text(probes["persona"]["banmal"], (), empty_slot=True)
    probe_scripts = {**probes, "scripts": [{**s, "system": system} for s in probes["scripts"]]}
    model = _reference_q4_0(args)
    _guard(side)
    _cell(paths.diag, "probe", lambda out: banter_cell(out, side, model, probe_scripts, plan, "deploy", plan.scripts,
                                                       plan.seeds))
    probe_rows = read_jsonl(paths.diag / "cells" / "probe" / "conversations.jsonl") \
        if (paths.diag / "cells" / "probe" / ".done").exists() else []
    windows = [(n, part, *window) for n in chosen for part, window in enumerate(window_jobs(by_number[n]))]
    judge = _judge_file(args)
    _guard(side)
    written = {}
    with _judge_server(side, judge, judge_sizes, args.threads, paths.diag / "judge-server.log") as server:
        def whole(i: int) -> dict[str, Any]:
            d = by_number[chosen[i]]
            return {"number": i, "dialogue": d["number"],
                    **_claims(server, judge_sizes, whole_turns(d), d["spec"]["facts"], i, args.dry)}

        def window(i: int) -> dict[str, Any]:
            number, part, first, last, score_from = windows[i]
            d = by_number[number]
            return {"number": i, "dialogue": number, "part": part, "first": first, "last": last,
                    "score_from": score_from,
                    **_claims(server, judge_sizes, whole_turns(d, first, last), d["spec"]["facts"], i, args.dry)}

        def probe(i: int) -> dict[str, Any]:
            c = probe_rows[i]
            return {"number": i, "conversation": c["id"],
                    **_claims(server, judge_sizes, c["turns"], (), i, args.dry)}

        for name, jobs, work in (("whole", chosen, whole), ("windows", windows, window), ("probe", probe_rows, probe)):
            written[name] = _write_set(server, paths.diag / name, jobs, work, judge_sizes,
                                       _stamp(name, [j if name != "probe" else j["id"] for j in jobs], judge_sizes))
            _say(f"  diag: {name}: {written[name]} of {len(jobs)} answers")
    reading = read_diag(paths, args)
    write_json(paths.reading, reading)
    (paths.diag / "diag.md").write_text(render(reading), encoding="utf-8")
    print(render(reading))
    complete = written["whole"] == len(chosen) and written["windows"] == len(windows) and \
        written["probe"] == len(probe_rows)
    return 0 if complete else 1


def read_diag(paths: Paths, args: argparse.Namespace) -> dict[str, Any]:
    """The diagnostic's reading (docs/stage1_1.md, Section 4), from its sets."""
    sizes = DiagSizes.of(args.dry)
    kept = _kept(paths)
    by_number = {int(d["number"]): d for d in kept}
    chosen = json.loads((paths.diag / "sample.json").read_text())["numbers"]
    whole = {r["dialogue"]: r for r in rollouts.read_records(paths.diag / "whole")} \
        if (paths.diag / "whole").exists() else {}
    windows = rollouts.read_records(paths.diag / "windows") if (paths.diag / "windows").exists() else []
    probe = rollouts.read_records(paths.diag / "probe") if (paths.diag / "probe").exists() else []
    out: dict[str, Any] = {"dry_run": bool(args.dry), "read": utc_now(), "sizes": asdict(sizes), "sample": len(chosen),
                           "reference_phase": args.reference_phase,
                           "answers": {"whole": len(whole), "windows": len(windows), "probe": len(probe)}}
    rows: dict[str, list[tuple[int, int]]] = {"all": []}
    examples_whole = []
    for number in chosen:
        record = whole.get(number)
        if record is None or record["flags"] is None:
            continue
        d = by_number[number]
        row = (len(record["flags"]), len(d["pairs"]))
        rows["all"].append(row)
        rows.setdefault(stratum(d["spec"]), []).append(row)
        for turn in record["flags"][:1]:
            examples_whole.append({"dialogue": number, "turn": turn, "reply": d["pairs"][turn - 1]["buddy"]})
    out["whole"] = {name: _rate(found, sizes.resamples) for name, found in sorted(rows.items())}
    out["whole"]["parsed"] = len(rows["all"])
    out["filter_left"] = filter_left(kept, chosen, whole, args.dry)
    second, first, examples_orphan = [], [], []
    for record in windows:
        base = whole.get(record["dialogue"])
        found = orphans(None if base is None else base["flags"], record["flags"], record["first"], record["last"],
                        record["score_from"])
        if found is None:
            continue
        (second if record["part"] == 1 else first).append(found)
        if record["part"] == 1 and found["window_only"] and len(examples_orphan) < 6:
            d = by_number[record["dialogue"]]
            scored = set(_scored(record["first"], record["last"], record["score_from"]))
            flagged = sorted({record["first"] + n - 1 for n in record["flags"]} & scored -
                             {n - 1 for n in (base["flags"] or [])})
            examples_orphan += [{"dialogue": record["dialogue"], "turn": i + 1, "cut": record["first"],
                                 "reply": d["pairs"][i]["buddy"]} for i in flagged[:1]]

    def summed(found: Sequence[Mapping[str, int]]) -> dict[str, int]:
        return {key: sum(f[key] for f in found) for key in ("scored", "window", "whole", "window_only", "whole_only")}

    out["windows"] = {"second": summed(second), "first": summed(first), "dialogues": len(second),
                      "excess": excess(second, sizes.resamples)}
    probe_rows = read_jsonl(paths.diag / "cells" / "probe" / "conversations.jsonl") \
        if (paths.diag / "cells" / "probe" / ".done").exists() else []
    by_id = {c["id"]: c for c in probe_rows}
    units: dict[str, list[tuple[int, int]]] = {}
    for record in probe:
        if record["flags"] is not None and record["conversation"] in by_id:
            c = by_id[record["conversation"]]
            units.setdefault(c["script"], []).append((len(record["flags"]), len(c["turns"])))
    rate = _rate([(sum(f for f, _ in u), sum(n for _, n in u)) for u in units.values()], sizes.resamples)
    bench_path = Path(args.stage2) / "bench.json" if getattr(args, "stage2", None) else None
    bench = json.loads(bench_path.read_text()) if bench_path and bench_path.exists() else None
    reference = (bench or {}).get("claims", {}).get("sft") if bench else None
    out["probe"] = {"rate": rate, "conversations": len(probe_rows), "parsed": sum(len(u) for u in units.values()),
                    "bare_persona": None if reference is None else {
                        "point": (reference.get("rate") or {}).get("point"), "flagged": reference.get("flagged"),
                        "replies": reference.get("replies"), "source": str(bench_path)}}
    out["overlap"] = overlap(kept)
    out["examples"] = {"whole": examples_whole[:6], "orphans": examples_orphan}
    out["rules"] = rules(out)
    return out


def filter_left(kept: Sequence[Mapping[str, Any]], chosen: Sequence[int], whole: Mapping[int, Mapping[str, Any]],
                dry: bool) -> dict[str, Any]:
    """What the filter would leave, *predicted* from the sample: each stratum's share of sampled dialogues with a
    flagged reply (of those whose answer parsed), applied to the stratum's kept dialogues; beside the number Stage
    1's gate D asks of the patch."""
    from ko_suda.stage1 import Sizes as Stage1Sizes

    by_number = {int(d["number"]): d for d in kept}
    size = Counter(stratum(d["spec"]) for d in kept)
    flagged: dict[str, list[bool]] = {}
    for number in chosen:
        record = whole.get(number)
        if record is not None and record["flags"] is not None:
            flagged.setdefault(stratum(by_number[number]["spec"]), []).append(bool(record["flags"]))
    shares = {name: sum(found) / len(found) for name, found in flagged.items() if found}
    left = None if set(shares) != set(size) else round(sum(size[name] * (1 - shares[name]) for name in size))
    return {"predicted": left, "of": len(kept), "minimum": Stage1Sizes.of("patch", dry).keep_minimum,
            "by_stratum": {name: {"dialogues": size[name], "flagged_share": shares.get(name)} for name in sorted(size)}}


def _pct(entry: Mapping[str, Any] | None) -> str:
    if not entry or entry.get("point") is None:
        return "--"
    text = f"{100 * entry['point']:.1f}%"
    return text + (f" [{100 * entry['low']:.1f}, {100 * entry['high']:.1f}]" if entry.get("low") is not None else "")


def render(reading: Mapping[str, Any]) -> str:
    """The diagnostic's reading as the author pastes it back."""
    lines = ["# ko-suda Stage 1.1: the diagnostic", ""]
    if reading["dry_run"]:
        lines += ["**DRY RUN on stand-ins: no number below is about any model.**", ""]
    w, win, probe, rule = reading["whole"], reading["windows"], reading["probe"], reading["rules"]
    lines += [f"Read {reading['read']}: {reading['sample']} dialogues; answers {reading['answers']}.", "",
              "## Whole dialogues (the teacher's own claims)", "",
              f"- all: {_pct(w.get('all'))} of replies flagged ({(w.get('all') or {}).get('flagged')} of "
              f"{(w.get('all') or {}).get('replies')}; {w.get('parsed')} dialogues parsed)"]
    lines += [f"- {name}: {_pct(entry)}" for name, entry in w.items() if name not in ("all", "parsed")]
    left = reading.get("filter_left") or {}
    if left.get("predicted") is not None:
        lines.append(f"- the filter would leave about {left['predicted']:,} of the {left['of']:,} kept dialogues "
                     f"(*predicted* from the sample, by stratum); gate D asks for {left['minimum']:,}")
    s, f = win["second"], win["first"]
    lines += ["", "## Stage 1's windows (as trained)", "",
              f"- second windows ({win['dialogues']} dialogues): {s['window']} of {s['scored']} scored replies flagged "
              f"in the window, {s['whole']} of the same in the whole dialogue; flagged in the window only: "
              f"{s['window_only']}, in the whole only: {s['whole_only']}",
              f"- the excess (window less whole, of scored replies): {_pct(win.get('excess'))}",
              f"- first windows (the judge's noise): {f['window']} flagged in the window, {f['whole']} in the whole, of "
              f"{f['scored']}; disagreeing {f['window_only'] + f['whole_only']}", "",
              f"## The probe (v1.0: Stage 1's {reading.get('reference_phase', 'full')} Q4_0 file, the empty slot "
              "written out)", "",
              f"- {_pct(probe.get('rate'))} of replies flagged ({probe['parsed']} of {probe['conversations']} "
              f"conversations parsed)"]
    bare = probe.get("bare_persona")
    lines.append("- with Stage 0's persona (Stage 2's benchmark): " + (
        f"{100 * bare['point']:.1f}% ({bare['flagged']} of {bare['replies']})" if bare and bare.get("point") is not None
        else "not available"))
    o = reading["overlap"]
    lines += ["", "## The sealed suite v2 against the kept dialogues (hashes)", "",
              ("- v2's leak index is not written" if not o.get("found") else
               f"- {len(o['shared'])} of v2's {o['sealed_lines']} hashed lines are in {len(o['dialogues'])} kept "
               "dialogues" + (" (left out of the patch's data by the leak rule): " + ", ".join(o["shared"])
                              if o["shared"] else ""))]
    lines += ["", "## The registered rules", "",
              f"- windows confirmed as a source (excess at least {100 * RULES['orphan_excess_min']:.1f} points): "
              f"{rule['windows_confirmed']}",
              f"- the filter is taken (whole at least {100 * RULES['filter_whole_min']:.1f}%): {rule['filter']}"]
    for key, label in (("whole", "flagged in the whole dialogue"), ("orphans", "flagged only in a second window")):
        found = reading["examples"].get(key) or []
        if found:
            lines += ["", f"Examples, {label}:"]
            lines += [f"- dialogue {e['dialogue']} turn {e['turn']}" + (f" ({e['cut']} turns cut)" if "cut" in e else "")
                      + f": {' ↵ '.join(e['reply'].split(chr(10)))}" for e in found]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# filter, and the patch's data
# ---------------------------------------------------------------------------------------------

def _decision(paths: Paths) -> dict[str, Any]:
    if not paths.reading.exists():
        raise SystemExit(f"{paths.reading} is missing: the diagnostic runs before the patch (docs/stage1_1.md, D4)")
    reading = json.loads(paths.reading.read_text())
    found = reading["rules"]
    if found["filter"] is None:
        raise SystemExit("the diagnostic did not read the whole dialogues: its rule on the filter is not read")
    return found


def filter_flags(paths: Paths) -> dict[int, list[int] | None]:
    """The filter's answers by dialogue number; SystemExit unless the set is complete."""
    stamp = paths.filter / "inputs.json"
    if not stamp.exists():
        raise SystemExit(f"{paths.filter} is missing: the diagnostic's rule takes the filter, and it has not run")
    records = rollouts.read_records(paths.filter)
    if len(records) != json.loads(stamp.read_text())["jobs"]:
        raise SystemExit(f"the filter is not complete ({len(records)} answers): run it again to resume")
    return {int(r["dialogue"]): r["flags"] for r in records}


def run_filter(args: argparse.Namespace) -> int:
    from ko_suda.stage2 import Sizes as JudgeSizes
    from ko_suda.stage2 import _guard, _judge_server

    paths, judge_sizes = Paths(args.root), JudgeSizes.of(args.dry)
    found = _decision(paths)
    if not found["filter"]:
        _say("  filter: not taken by the registered rule (the whole dialogues' rate is under "
             f"{100 * RULES['filter_whole_min']:.1f}%)")
        return 0
    kept = _kept(paths)
    backend = json.loads(Path(args.backend).read_text())
    side = {**backend["cpu"], "stands_in": "the CPU build (dry run)"} if args.dry else backend["gpu"]
    judge = _judge_file(args)
    _guard(side)
    with _judge_server(side, judge, judge_sizes, args.threads, paths.filter.parent / "filter-server.log") as server:
        def work(i: int) -> dict[str, Any]:
            d = kept[i]
            return {"number": i, "dialogue": d["number"],
                    **_claims(server, judge_sizes, whole_turns(d), d["spec"]["facts"], i, args.dry)}

        done = _write_set(server, paths.filter, kept, work, judge_sizes,
                          _stamp("filter", [d["number"] for d in kept], judge_sizes,
                                 {"kept_sha256": file_sha256(paths.full / "data" / "kept.jsonl")}))
    _say(f"  filter: {done} of {len(kept)} dialogues judged")
    return 0 if done == len(kept) else 1


def patch_kept(root: Path, kept: Sequence[Mapping[str, Any]], index: Path = V2_INDEX
               ) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """The patch phase's dialogues: ``kept`` (the full run's) less those that hold a line of the sealed suite v2
    (``overlap``, the leak rule), and less those with a flagged reply when the registered rule takes the filter (an
    answer that did not parse leaves its dialogue in); and what was decided. SystemExit if the diagnostic is not
    read, v2's leak index is missing, or the filter is taken and not complete."""
    paths = Paths(root)
    found = _decision(paths)
    sealed = overlap(kept, index)
    if not sealed["found"]:
        raise SystemExit(f"{index} is missing: the patch's data are checked against the sealed suite v2")
    leaked = set(sealed["dialogues"])
    clean = [d for d in kept if int(d["number"]) not in leaked]
    decided = {"sealed_v2": {"index_sha256": sealed["index_sha256"], "shared_lines": len(sealed["shared"]),
                             "left_out": len(kept) - len(clean)}, "rules": found}
    if not found["filter"]:
        return clean, {"taken": False, "left_out": 0, "unparsed": 0, **decided}
    flags = filter_flags(paths)
    left = [d for d in clean if not flags.get(int(d["number"]))]
    unparsed = sum(1 for d in clean if flags.get(int(d["number"]), []) is None)
    return left, {"taken": True, "left_out": len(clean) - len(left), "unparsed": unparsed, **decided}


def show(args: argparse.Namespace) -> int:
    paths = Paths(args.root)
    if (paths.diag / "diag.md").exists():
        print((paths.diag / "diag.md").read_text(encoding="utf-8"))
    else:
        print(f"{paths.diag}: the diagnostic has not been read")
    if (paths.filter / "inputs.json").exists():
        jobs = json.loads((paths.filter / "inputs.json").read_text())["jobs"]
        print(f"filter: {len(rollouts.read_records(paths.filter))} of {jobs} dialogues judged")
    return 0


def main(argv: list[str] | None = None) -> int:
    from ko_suda.stage0 import _exit_on_signals

    _exit_on_signals()
    parser = argparse.ArgumentParser(description="ko-suda Stage 1.1: the diagnostic and the filter", epilog=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("diag", "filter", "show"):
        s = sub.add_parser(name)
        s.add_argument("--root", type=Path, required=True)
        s.add_argument("--dry", action="store_true")
        if name != "show":
            s.add_argument("--stage0", type=Path, required=True)
            s.add_argument("--stage2", type=Path, default=None, help="Stage 2's root (its judge's benchmark)")
            s.add_argument("--reference-phase", choices=("pilot", "full"), default="full")
            s.add_argument("--backend", type=Path, required=True)
            s.add_argument("--assets", type=Path, required=True)
            s.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    return {"diag": diag, "filter": run_filter, "show": show}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
