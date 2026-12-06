# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""
stage1.py -- ko-suda's Stage 1 (``docs/stage1.md``): synthetic banter from a local Gemma 4 teacher, filtered; a LoRA
fine-tune of Gemma 3 1B's QAT checkpoint on it; the Q4_0 file of the result; and Stage 0's banter measures on that
file against the file Stage 0 chose. A **pilot** is read by registered gates before the **full** run may start.

    python -m ko_suda.stage1 preflight --root ROOT --stage0 RUN0 --backend B.json --assets ASSETS
    python -m ko_suda.stage1 PART --root ROOT --phase pilot|full --stage0 RUN0 --backend B.json --assets ASSETS [--dry]
    python -m ko_suda.stage1 show --root ROOT --phase pilot|full

The parts, in order; each is skipped once done, and ``gen`` resumes from the chunks it has written:

- ``teacher``: the teacher's file (looked up on the Hub, its licence tag checked, downloaded at the pinned commit,
  hashed), then a short benchmark on the L4: the GPU memory with every slot loaded, the tokens per second of all
  slots together, and how many of BENCH dialogues parse, pass the filters and get the judge's marks.
  ``ROOT/teacher.json``.
- ``gen``: dialogues ``0, 1, 2, ...`` of the seed stream in batches (``rollouts``), each batch filtered and its
  survivors judged, until the phase's number of kept dialogues, the time budget or the cap on raw dialogues is
  reached. The raw answers are shared by the two phases under ``ROOT/rollouts``; the pilot's kept dialogues are
  the first of the full run's. ``ROOT/PHASE/data/kept.jsonl`` and ``selection.json``.
- ``build``: the training examples (``sft``), and the check that the engine renders and tokenises the same
  prompts. ``ROOT/PHASE/sft``.
- ``train``: the LoRA fine-tune (``train``). ``ROOT/PHASE/train``.
- ``export``: the merge and the GGUF files (``export``). ``ROOT/PHASE/merged``, ``ROOT/PHASE/gguf``.
- ``eval``: Stage 0's banter cells on Stage 0's ``qat-q4_0`` file (``base``) and on the new Q4_0 file (``sft``),
  under the deploy and the raw sampler, and ``llama-perplexity`` on the new float and Q4_0 files.
  ``ROOT/PHASE/cells``.
- ``read``: the gates and the tables. ``ROOT/PHASE/stage1.json`` and ``stage1.md``.

``--dry`` runs every part on Stage 0's stand-ins: the stand-in is served and asked as the teacher will be, and its
answers are replaced by ``tiny.fake_dialogue`` (it cannot write Korean), so the filters, the trainer, the export and
the cells run end to end. It measures nothing.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ko_suda import dialogue, filters, rollouts
from ko_suda.common import DATA, file_sha256, read_jsonl, utc_now, write_json, write_jsonl
from ko_suda.stats import bootstrap

__all__ = ["BASE_VARIANT", "GATES", "PARTS", "TEACHER_REPO", "Sizes", "gates", "read_stage1", "render"]

TEACHER_REPO = "google/gemma-4-26B-A4B-it-qat-q4_0-gguf"
TEACHER_LICENSE = "apache-2.0"
STUDENT_KEY = "qat_unquantized"       # Stage 0's key of google/gemma-3-1b-it-qat-q4_0-unquantized
BASE_VARIANT = "qat-q4_0"             # Stage 0's file that the fine-tuned file is compared with
SIZE_CAP = 900_000_000
VRAM_LIMIT_MIB = 22_000               # of the L4's 23,034: the teacher with every slot loaded
PARTS = ("teacher", "gen", "build", "train", "export", "eval", "read")
# The gates on the fine-tuned Q4_0 file under the deploy sampler (docs/stage1.md, Section 8).
GATES = {"drift_max": 0.005, "markdown_max": 0.002, "short_ok_min": 0.95, "polite_max": 0.005,
         "mean_chars": list(filters.MEAN_CHARS)}


@dataclass(frozen=True)
class Sizes:
    """The sizes of a phase. The defaults are the pilot's registered ones; ``full`` and ``dry`` change them."""

    keep_target: int = 6_000              # kept dialogues at which generation stops
    keep_minimum: int = 5_000             # gate D
    raw_cap: int = 30_000                 # raw dialogues at which generation stops
    gen_hours: float = 10.0               # of writing (dialogues and judgements), over every run of the part
    batch: int = 512                      # raw dialogues between two counts
    chunk: int = 128
    parallel: int = 16                    # the teacher's slots
    slot_context: int = 4_096
    n_predict: int = 1_536                # a dialogue of 12 turns at the longest replies is about 1,150 tokens
    judge_predict: int = 24
    bench: int = 32
    epochs: float = 3.0
    rank: int = 16
    alpha: float = 32.0
    lr: float = 2e-4
    batch_size: int = 16
    micro_tokens: int = 4_096             # padded tokens of a micro-batch (halved by the trainer if memory runs out)
    parity: int = 32                      # examples whose prompt the engine must tokenise identically
    heldout_per_mille: int = 30           # of the kept dialogues, held out of training for the loss curve
    resamples: int = 10_000

    @staticmethod
    def of(phase: str, dry: bool) -> Sizes:
        if dry:
            return Sizes(keep_target=24 if phase == "pilot" else 40, keep_minimum=12 if phase == "pilot" else 30,
                         raw_cap=96, gen_hours=1.0, batch=32, chunk=16, parallel=2, slot_context=8_192, n_predict=8,
                         judge_predict=4, bench=4, epochs=1.0, rank=4, alpha=8.0, batch_size=8, parity=4,
                         heldout_per_mille=250, resamples=200)
        if phase == "full":
            return Sizes(keep_target=24_000, keep_minimum=20_000, raw_cap=120_000, gen_hours=36.0)
        return Sizes()


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class Paths:
    def __init__(self, root: Path, phase: str) -> None:
        self.root, self.phase = Path(root), Path(root) / phase
        self.dialogues, self.judge = self.root / "rollouts" / "dialogues", self.root / "rollouts" / "judge"
        self.teacher = self.root / "teacher.json"


def _stage0(args: argparse.Namespace) -> dict[str, Any]:
    """Stage 0's files: its models.json, which must hold the QAT checkpoint and its Q4_0 file."""
    path = Path(args.stage0) / "models.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: Stage 1 starts from Stage 0's run (bash scripts/ncp/stage0.sh run)")
    info = json.loads(path.read_text())
    if STUDENT_KEY not in info.get("hf", {}) or BASE_VARIANT not in info.get("variants", {}):
        raise SystemExit(f"{path} has no {STUDENT_KEY} checkpoint or no {BASE_VARIANT} file: Stage 1's student")
    return info


def _backend(args: argparse.Namespace) -> dict[str, Any]:
    backend = json.loads(Path(args.backend).read_text())
    if args.dry:
        backend["gpu"] = {**backend["cpu"], "stands_in": "the CPU build in place of the GPU build (dry run)"}
    if not backend.get("gpu"):
        raise SystemExit(f"{args.backend} names no GPU build: the teacher and the cells need the L4")
    return backend


def _guard(side: Mapping[str, Any]) -> None:
    from ko_suda.stage0 import gpu_guard

    if side.get("gpu") and not side.get("stands_in"):
        gpu_guard()


def _server(side: Mapping[str, Any], model: str, sizes: Sizes, threads: int, log: Path) -> Any:
    from ko_suda.engine import Server, ServerConfig

    gpu = bool(side.get("gpu")) and not side.get("stands_in")
    return Server(ServerConfig(binary_dir=side["dir"], model=model, gpu=gpu, threads=None if gpu else threads,
                               context=sizes.slot_context * sizes.parallel, parallel=sizes.parallel,
                               env=tuple(sorted((side.get("env") or {}).items()))), log)


# ---------------------------------------------------------------------------------------------
# The teacher
# ---------------------------------------------------------------------------------------------

def _ask_dialogue(server: Any, spec: Mapping[str, Any], sizes: Sizes, dry: bool) -> dict[str, Any]:
    ids = server.chat_ids(dialogue.teacher_messages(spec), thinking=False)
    if len(ids) + sizes.n_predict > sizes.slot_context:
        raise RuntimeError(f"{spec['id']}: the request needs {len(ids)} + {sizes.n_predict} tokens, more than a "
                           f"slot's {sizes.slot_context}")
    stream = 1 if spec["stream"] == "train" else 2
    reply = server.complete(ids, sizes.n_predict, "raw", seed=1_000_003 * stream + int(spec["number"]))
    text, stop = reply["content"], reply["stop_type"]
    if dry:
        from ko_suda.tiny import fake_dialogue

        text, stop = fake_dialogue(dict(spec)), "eos"
    return {"number": spec["number"], "spec": dict(spec), "text": text, "stop_type": stop,
            "tokens": reply["predicted_n"], "prompt_tokens": len(ids), "predicted_ms": reply["predicted_ms"],
            "stand_in": bool(dry)}


def _ask_judge(server: Any, record: Mapping[str, Any], sizes: Sizes, dry: bool) -> dict[str, Any]:
    pairs = dialogue.parse_dialogue(record["text"])
    ids = server.chat_ids(dialogue.judge_messages(pairs, record["spec"]["register"]), thinking=False)
    reply = server.complete(ids, sizes.judge_predict, "greedy", seed=0)
    text = reply["content"]
    if dry:
        from ko_suda.tiny import fake_judgement

        text = fake_judgement(int(record["number"]))
    return {"number": record["number"], "text": text, "marks": dialogue.parse_judgement(text),
            "tokens": reply["predicted_n"], "prompt_tokens": len(ids)}


def _judgements(directory: Path) -> dict[int, dict[str, int] | None]:
    return {r["number"]: r["marks"] for r in rollouts.read_records(directory)} if directory.exists() else {}


def _teacher_file(args: argparse.Namespace, paths: Paths) -> dict[str, Any]:
    """The teacher's file: Stage 0's float stand-in in a dry run; otherwise looked up, checked, downloaded and
    hashed once (``ROOT/teacher.json`` remembers it)."""
    from ko_suda.hub import download, hub_info, verify
    from ko_suda.stage0 import _pick_gguf

    if args.dry:
        return {"repo": None, "stand_in": True, "gguf": _stage0(args)["variants"]["float"]["gguf"]}
    known = json.loads(paths.teacher.read_text()) if paths.teacher.exists() else {}
    if known.get("repo") == args.teacher and known.get("gguf") and Path(known["gguf"]).exists():
        return known
    hub = hub_info(args.teacher)
    if not hub["found"]:
        raise SystemExit(f"{args.teacher} was not found on the Hub ({'; '.join(hub['errors'])[:300]})")
    if str(hub.get("license")).lower() != TEACHER_LICENSE:
        raise SystemExit(f"{hub['repo']} carries the licence tag {hub.get('license')!r}, not {TEACHER_LICENSE}: "
                         "the data policy allows a local Apache-2.0 teacher only")
    name = _pick_gguf(hub["files"])
    if name is None:
        raise SystemExit(f"{hub['repo']} does not hold exactly one model file: {sorted(hub['files'])}")
    target = Path(args.assets) / "models" / hub["repo"].split("/")[-1]
    how = download(hub, target, [name, "README.md"])
    checked = verify(target, hub, [name, "README.md"])
    differs = [n for n, v in checked.items() if not v["same"]]
    if differs:
        raise SystemExit(f"{target}: {', '.join(differs)} differ from the Hub's hashes")
    card = target / "README.md"
    info = {"repo": hub["repo"], "commit": hub["sha"], "license": hub.get("license"), "gated": hub.get("gated"),
            "file": name, "gguf": str(target / name), "bytes": (target / name).stat().st_size,
            "sha256": checked.get(name, {}).get("sha256") or file_sha256(target / name), "how": how,
            "card_sha256": file_sha256(card) if card.exists() else None, "downloaded": utc_now()}
    _say(f"  teacher: {hub['repo']} at {hub['sha'][:12]}, {name}, {info['bytes'] / 1e9:.2f} GB, licence tag "
         f"{hub.get('license')}; {how}")
    return info


def _bench(args: argparse.Namespace, paths: Paths, sizes: Sizes, model: str, backend: Mapping[str, Any]
           ) -> dict[str, Any]:
    """The teacher's benchmark (module docstring): numbers of the "bench" stream, never training data."""
    from ko_suda.stage0 import gpu_memory

    side = backend["gpu"]
    _guard(side)
    out = paths.root / "bench"
    if out.exists():
        shutil.rmtree(out)
    ctx = filters.Context()
    specs = {n: dialogue.seed_spec(n, "bench") for n in range(sizes.bench)}
    with _server(side, model, sizes, args.threads, paths.root / "bench-server.log") as server:
        loaded = None if side.get("stands_in") else gpu_memory()
        started = time.monotonic()
        rollouts.write_numbers(out / "dialogues", specs, lambda n: _ask_dialogue(server, specs[n], sizes, args.dry),
                               sizes.parallel, sizes.chunk, server.alive)
        seconds = time.monotonic() - started
        raw = rollouts.read_records(out / "dialogues")
        first = filters.select(raw, {}, ctx)
        by_number = {r["number"]: r for r in raw}
        judge_started = time.monotonic()
        rollouts.write_numbers(out / "judge", first["pending"],
                               lambda n: _ask_judge(server, by_number[n], sizes, args.dry), sizes.parallel,
                               sizes.chunk, server.alive)
        judge_seconds = time.monotonic() - judge_started
        peak = None if side.get("stands_in") else gpu_memory()
    judged = _judgements(out / "judge")
    final = filters.select(raw, judged, ctx)
    tokens = sum(r["tokens"] for r in raw)
    parsed = sum(1 for r in raw if not any(x.startswith("format") or x == "runaway"
                                           for x in final["left_out"].get(r["number"], [])))
    passed, kept = len(first["pending"]), len(final["kept"])
    per_dialogue = (seconds + judge_seconds) / max(len(raw), 1)
    yield_share = kept / len(raw) if raw else 0.0
    return {
        "dialogues": len(raw), "asked": sizes.bench, "parallel": sizes.parallel, "seconds": seconds,
        "judge_seconds": judge_seconds, "generated_tokens": tokens, "tokens_per_second": tokens / max(seconds, 1e-9),
        "tokens_per_dialogue": tokens / max(len(raw), 1), "parsed": parsed, "passed_rules": passed,
        "judged_with_marks": sum(1 for marks in judged.values() if marks is not None), "kept": kept,
        "reasons": final["reasons"], "vram_loaded_mib": loaded[0] if loaded else None,
        "vram_after_mib": peak[0] if peak else None, "vram_limit_mib": VRAM_LIMIT_MIB,
        "seconds_per_raw_dialogue": per_dialogue, "kept_share": yield_share,
        "predicted_hours_to_target": (sizes.keep_target / yield_share * per_dialogue / 3600.0) if yield_share else None,
        "samples": [r["text"][:900] for r in raw[:2]], "stand_in": bool(args.dry), "measured": utc_now(),
    }


def teacher(args: argparse.Namespace) -> int:
    paths, sizes = Paths(args.root, args.phase), Sizes.of(args.phase, args.dry)
    paths.root.mkdir(parents=True, exist_ok=True)
    backend = _backend(args)
    info = _teacher_file(args, paths)
    known = json.loads(paths.teacher.read_text()) if paths.teacher.exists() else {}
    if known.get("gguf") == info["gguf"] and known.get("bench") and not args.bench:
        info["bench"] = known["bench"]
        _say("  teacher: benchmark done (ROOT/teacher.json)")
    else:
        info["bench"] = _bench(args, paths, sizes, info["gguf"], backend)
    write_json(paths.teacher, info)
    bench = info["bench"]
    problems = []
    if bench["vram_loaded_mib"] is not None and bench["vram_loaded_mib"] > VRAM_LIMIT_MIB:
        problems.append(f"the teacher holds {bench['vram_loaded_mib']} MiB with {bench['parallel']} slots, over "
                        f"{VRAM_LIMIT_MIB}: fewer slots (PARALLEL), or the registered fallback")
    if bench["parsed"] == 0:
        problems.append("no answer of the benchmark is a dialogue in the asked form (the samples in teacher.json)")
    print(f"teacher benchmark ({'stand-in, measures nothing' if bench['stand_in'] else 'measured'}): "
          f"{bench['dialogues']} dialogues in {bench['seconds']:.0f} s on {bench['parallel']} slots, "
          f"{bench['tokens_per_second']:.0f} generated tokens/s, {bench['tokens_per_dialogue']:.0f} tokens per "
          f"dialogue; GPU memory {bench['vram_loaded_mib']} MiB loaded, {bench['vram_after_mib']} MiB after")
    print(f"  in the asked form: {bench['parsed']} of {bench['dialogues']}; passing the rules: "
          f"{bench['passed_rules']}; with the judge's marks: {bench['judged_with_marks']}; kept: {bench['kept']}; "
          f"left out by: {bench['reasons']}")
    if bench["predicted_hours_to_target"] is not None:
        print(f"  predicted from these {bench['dialogues']} dialogues (a small sample): about "
              f"{bench['predicted_hours_to_target']:.1f} h of generation for {sizes.keep_target} kept dialogues")
    for sample in bench["samples"][:1]:
        print("  first answer:\n    " + sample.replace("\n", "\n    "))
    for problem in problems:
        print("PROBLEM: " + problem)
    return 1 if problems else 0


# ---------------------------------------------------------------------------------------------
# gen: the dialogues
# ---------------------------------------------------------------------------------------------

def _describe(kept: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What the kept dialogues are: turns, registers, the memory slot, lengths, the commonest openers."""
    from ko_suda import korean

    replies = [pair["buddy"] for d in kept for pair in d["pairs"]]
    users = [pair["user"] for d in kept for pair in d["pairs"]]
    openers = Counter(korean.normalize(r)[:filters.OPENER] for r in replies)

    def chars(texts: Sequence[str]) -> float | None:
        return sum(sum(1 for ch in t if not ch.isspace()) for t in texts) / len(texts) if texts else None

    return {"dialogues": len(kept), "buddy_turns": len(replies),
            "turns": dict(sorted(Counter(len(d["pairs"]) for d in kept).items())),
            "registers": dict(Counter(d["spec"]["register"] for d in kept)),
            "groups": dict(sorted(Counter(d["spec"]["group"] for d in kept).items())),
            "with_memory": sum(1 for d in kept if d["spec"]["facts"]),
            "mean_buddy_chars": chars(replies), "mean_user_chars": chars(users),
            "top_openers": [[key, count] for key, count in openers.most_common(8)]}


def gen(args: argparse.Namespace) -> int:
    paths, sizes = Paths(args.root, args.phase), Sizes.of(args.phase, args.dry)
    done = paths.phase / "data" / "selection.json"
    if done.exists() and json.loads(done.read_text()).get("complete"):
        _say(f"  gen: done ({done})")
        return 0
    backend = _backend(args)
    model = _teacher_file(args, paths)["gguf"]
    ctx = filters.Context()
    cache: dict[int, Any] = {}
    side = backend["gpu"]
    _guard(side)
    stopped = "the number of kept dialogues"
    with _server(side, model, sizes, args.threads, paths.root / "teacher-server.log") as server:
        while True:
            raw = rollouts.read_records(paths.dialogues) if paths.dialogues.exists() else []
            chosen = filters.select(raw, _judgements(paths.judge), ctx, cache)
            if chosen["pending"]:
                by_number = {r["number"]: r for r in raw}
                rollouts.write_numbers(paths.judge, chosen["pending"],
                                       lambda n, rows=by_number: _ask_judge(server, rows[n], sizes, args.dry),
                                       sizes.parallel, sizes.chunk, server.alive)
                continue
            spent = sum(rollouts.spent_seconds(d) for d in (paths.dialogues, paths.judge) if d.exists())
            _say(f"  gen: {len(raw)} raw, {len(chosen['kept'])} kept of {sizes.keep_target}, "
                 f"{spent / 3600:.2f} h of {sizes.gen_hours} written")
            if len(chosen["kept"]) >= sizes.keep_target:
                break
            if spent >= sizes.gen_hours * 3600.0:
                stopped = "the time budget"
                break
            first = max((r["number"] for r in raw), default=-1) + 1
            if first >= sizes.raw_cap:
                stopped = "the cap on raw dialogues"
                break
            numbers = range(first, min(first + sizes.batch, sizes.raw_cap))
            counts = rollouts.write_numbers(
                paths.dialogues, numbers, lambda n: _ask_dialogue(server, dialogue.seed_spec(n), sizes, args.dry),
                sizes.parallel, sizes.chunk, server.alive)
            if counts["finished"] == 0:
                raise SystemExit(f"none of the {counts['asked']} requests of the last batch finished: "
                                 f"{paths.dialogues / 'failed.jsonl'} and {paths.root / 'teacher-server.log'}")
    kept = chosen["kept"][:sizes.keep_target]
    write_jsonl(paths.phase / "data" / "kept.jsonl", kept)
    write_json(done, {"complete": True, "stopped_by": stopped, "raw": len(raw), "kept_all": len(chosen["kept"]),
                      "kept": len(kept), "reasons": chosen["reasons"], "hours": spent / 3600.0,
                      "generated_tokens": sum(int(r.get("tokens") or 0) for r in raw),
                      "last_number": max((r["number"] for r in raw), default=None),
                      "stand_in": bool(args.dry), "sizes": asdict(sizes), "kept_is": _describe(kept),
                      "seed_bank_sha256": file_sha256(DATA / "stage1" / "seed_bank.json"), "written": utc_now()})
    _say(f"  gen: {len(kept)} dialogues kept of {len(raw)} raw (stopped by {stopped})")
    return 0


# ---------------------------------------------------------------------------------------------
# build, train, export
# ---------------------------------------------------------------------------------------------

def build(args: argparse.Namespace) -> int:
    from ko_suda import sft
    from ko_suda.engine import Server, ServerConfig
    from ko_suda.prompting import chat_messages

    paths, sizes = Paths(args.root, args.phase), Sizes.of(args.phase, args.dry)
    out = paths.phase / "sft"
    if (out / "sft.json").exists() and "engine_parity" in json.loads((out / "sft.json").read_text()):
        _say(f"  build: done ({out / 'sft.json'})")
        return 0
    info0, backend = _stage0(args), _backend(args)
    kept = read_jsonl(paths.phase / "data" / "kept.jsonl")
    persona = json.loads((DATA / "probes" / "persona.json").read_text(encoding="utf-8"))
    tokenizer = Path(info0["hf"][STUDENT_KEY]) / "tokenizer.model"
    info = sft.build(kept, tokenizer, persona, out, heldout_per_mille=sizes.heldout_per_mille)
    pieces = sft.Pieces(tokenizer)
    by_number = {d["number"]: d for d in kept}
    cpu = backend["cpu"]
    config = ServerConfig(binary_dir=cpu["dir"], model=info0["variants"][BASE_VARIANT]["gguf"], threads=args.threads,
                          context=2_048, env=tuple(sorted((cpu.get("env") or {}).items())))
    identical, first_difference = 0, None
    examples = read_jsonl(out / "train.jsonl")[:sizes.parity]
    with Server(config, out / "parity-server.log") as server:
        for row in examples:
            source = by_number[row["number"]]
            pairs = source["pairs"]
            system = dialogue.system_text(persona[row["register"]], source["spec"]["facts"])
            turns = [(p["user"], p["buddy"]) for p in pairs[row["first"]:row["last"] - 1]]
            turns.append((pairs[row["last"] - 1]["user"], None))
            engine = server.chat_ids(chat_messages(system, turns))
            mine = sft.prompt_ids(pairs, system, pieces, row["first"], row["last"])
            if engine == mine:
                identical += 1
            elif first_difference is None:
                at = next((i for i, (a, b) in enumerate(zip(engine, mine, strict=False)) if a != b),
                          min(len(engine), len(mine)))
                first_difference = {"number": row["number"], "at": at, "engine": engine[at:at + 8],
                                    "builder": mine[at:at + 8], "lengths": [len(engine), len(mine)]}
    info["engine_parity"] = {"examples": len(examples), "identical": identical, "first_difference": first_difference}
    write_json(out / "sft.json", info)
    _say(f"  build: {info['train']['examples']} training examples ({info['train']['scored_tokens']} scored tokens), "
         f"{info['heldout']['examples']} held out; the engine's prompt is the builder's in {identical} of "
         f"{len(examples)}")
    if identical != len(examples):
        raise SystemExit(f"the engine tokenises a prompt differently from the builder ({first_difference}): the "
                         "examples would train a prompt the app never writes")
    return 0


def train(args: argparse.Namespace) -> int:
    from ko_suda.train import train_adapter

    paths, sizes = Paths(args.root, args.phase), Sizes.of(args.phase, args.dry)
    out = paths.phase / "train"
    if (out / "training.json").exists():
        _say(f"  train: done ({out / 'training.json'})")
        return 0
    base = Path(_stage0(args)["hf"][STUDENT_KEY])
    if not args.dry:
        _guard({"gpu": True})
    info = train_adapter(base, paths.phase / "sft", out, sizes.epochs, device="cpu" if args.dry else "cuda",
                         dtype="float32" if args.dry else "bfloat16", rank=sizes.rank, alpha=sizes.alpha,
                         lr=sizes.lr, batch=sizes.batch_size, micro_tokens=sizes.micro_tokens,
                         log_every=2 if args.dry else 10)
    _say(f"  train: {info['step']} steps in {info['minutes']:.1f} min; held-out NLL {info['heldout_nll_first']} "
         f"-> {info['heldout_nll_last']}")
    return 0


def export(args: argparse.Namespace) -> int:
    import torch

    from ko_suda.export import merge_checkpoint, to_gguf

    paths = Paths(args.root, args.phase)
    out = paths.phase / "gguf"
    name = f"ko-suda-s1-{args.phase}"
    if (out / f"{name}-export.json").exists():
        _say(f"  export: done ({out / f'{name}-export.json'})")
        return 0
    base = Path(_stage0(args)["hf"][STUDENT_KEY])
    adapter = torch.load(paths.phase / "train" / "adapter.pt", map_location="cpu", weights_only=False)
    merged = merge_checkpoint(base, adapter, paths.phase / "merged")
    info = to_gguf(paths.phase / "merged", _backend(args), out, name, threads=args.threads)
    q4 = info["files"]["q4_0"]
    _say(f"  export: {merged['merged']} matrices merged (largest relative change {merged['relative_change_max']:.4f}); "
         f"{Path(q4['gguf']).name}: {q4['bytes']:,} bytes; Q4_0 blocks equal to Q4_0 of the merged checkpoint: "
         f"{info['blocks']['equal_share']}")
    return 0


# ---------------------------------------------------------------------------------------------
# eval and read
# ---------------------------------------------------------------------------------------------

def evaluate(args: argparse.Namespace) -> int:
    from ko_suda.stage0 import Plan, _cell, _corpus, _load_probes, banter_cell, ppl_cell

    paths = Paths(args.root, args.phase)
    info0, backend = _stage0(args), _backend(args)
    plan = Plan.dry() if args.dry else Plan(threads=args.threads)
    probes = _load_probes()
    exported = json.loads((paths.phase / "gguf" / f"ko-suda-s1-{args.phase}-export.json").read_text())["files"]
    files = {"base": info0["variants"][BASE_VARIANT]["gguf"], "sft": exported["q4_0"]["gguf"]}
    side, cpu = backend["gpu"], backend["cpu"]
    write_json(paths.phase / "eval.json", {"plan": asdict(plan), "files": files, "probes": probes["sha256"],
                                           "side": {k: side.get(k) for k in ("dir", "version", "stands_in")}})
    ok = True
    for name, model in files.items():
        for sampler, scripts, seeds in (("deploy", plan.scripts, plan.seeds), ("raw", plan.raw_scripts,
                                                                             plan.raw_seeds)):
            _guard(side)
            ok &= _cell(paths.phase, f"banter/{name}/{sampler}",
                        lambda out, model=model, sampler=sampler, scripts=scripts, seeds=seeds: banter_cell(
                            out, side, model, probes, plan, sampler, scripts, seeds))
    corpus = paths.phase / "probes" / "corpus.txt"
    corpus.parent.mkdir(parents=True, exist_ok=True)
    corpus.write_text(_corpus(probes), encoding="utf-8")
    ok &= _cell(paths.phase, "ppl/sft-float", lambda out: ppl_cell(out, cpu, exported["float"]["gguf"], None,
                                                                   corpus, plan))
    logits = paths.phase / "cells" / "ppl" / "sft-float" / "base.logits"
    if logits.exists() or not (paths.phase / "cells" / "ppl" / "sft-q4_0" / ".done").exists():
        ok &= _cell(paths.phase, "ppl/sft-q4_0", lambda out: ppl_cell(out, cpu, exported["q4_0"]["gguf"], logits,
                                                                      corpus, plan))
    if (paths.phase / "cells" / "ppl" / "sft-q4_0" / ".done").exists():
        logits.unlink(missing_ok=True)
    return 0 if ok else 1


def _cell_json(phase: Path, name: str) -> dict[str, Any] | None:
    path = phase / "cells" / name / "cell.json"
    return json.loads(path.read_text()) if (path.parent / ".done").exists() and path.exists() else None


def _paired(base: Sequence[Mapping[str, Any]], tuned: Sequence[Mapping[str, Any]], resamples: int
            ) -> dict[str, Any]:
    """Differences (fine-tuned minus base) over the conversations both cells hold (the same script and seed), with
    a bootstrap over scripts: the share collapsed by the last turn, the drift rate, the mean reply length."""
    from ko_suda.chat_metrics import conversation_metrics

    left = {c["id"]: c for c in base}
    units: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for conversation in tuned:
        if conversation["id"] in left:
            units.setdefault(conversation["script"], []).append(
                (conversation_metrics(left[conversation["id"]]["turns"]), conversation_metrics(conversation["turns"])))
    groups = list(units.values())

    def collapsed(us: Sequence[Sequence[tuple[dict[str, Any], dict[str, Any]]]], side: int) -> float:
        pairs = [pair for u in us for pair in u]
        return sum(1 for pair in pairs if pair[side]["collapse_turn"] is not None) / max(len(pairs), 1)

    def rate(us: Sequence[Sequence[tuple[dict[str, Any], dict[str, Any]]]], side: int, key: str) -> float:
        rows = [row for u in us for pair in u for row in pair[side]["turns"]]
        return sum(float(row[key]) for row in rows) / max(len(rows), 1)

    return {"conversations": sum(len(u) for u in groups), "scripts": len(groups),
            "collapsed": bootstrap(groups, lambda us: collapsed(us, 1) - collapsed(us, 0), resamples),
            "drift": bootstrap(groups, lambda us: rate(us, 1, "drift") - rate(us, 0, "drift"), resamples),
            "mean_chars": bootstrap(groups, lambda us: rate(us, 1, "chars") - rate(us, 0, "chars"), resamples)}


def _point(entry: Mapping[str, Any] | None) -> float | None:
    return None if entry is None else entry["point"]


def gates(result: Mapping[str, Any]) -> dict[str, Any]:
    """The registered gates (docs/stage1.md, Section 8) on a reading: each True, False or None (not read), and the
    verdict: "go" if all hold, "stop" if one fails, "not read" otherwise."""
    data, sft_info, exported = result.get("data") or {}, result.get("sft") or {}, result.get("export") or {}
    tuned = (result.get("banter") or {}).get("sft", {}).get("deploy")
    base = (result.get("banter") or {}).get("base", {}).get("deploy")
    sizes = result["sizes"]
    out: dict[str, Any] = {}
    out["D"] = None if "kept" not in data else data["kept"] >= sizes["keep_minimum"]
    parity = sft_info.get("engine_parity")
    blocks = exported.get("blocks", {}).get("equal_share")
    size = exported.get("files", {}).get("q4_0", {}).get("bytes")
    out["E"] = None if parity is None or blocks is None or size is None else bool(
        parity["identical"] == parity["examples"] and blocks == 1.0 and size <= SIZE_CAP)
    if tuned is None or base is None:
        out.update({key: None for key in ("G1", "G2", "G3", "G4", "G5", "G6")})
    else:
        rates = tuned["rates"]
        chars = _point(tuned["mean_chars"])
        out["G1"] = _point(rates["drift"]) < GATES["drift_max"]
        out["G2"] = _point(rates["markdown"]) <= GATES["markdown_max"]
        out["G3"] = _point(rates["short_ok"]) > GATES["short_ok_min"]
        out["G4"] = _point(tuned["collapsed_by_end"]) < _point(base["collapsed_by_end"])
        out["G5"] = chars is not None and GATES["mean_chars"][0] <= chars <= GATES["mean_chars"][1]
        polite = _point(tuned["polite"])
        out["G6"] = polite is not None and polite <= GATES["polite_max"]
    values = list(out.values())
    out["verdict"] = "stop" if any(v is False for v in values) else "go" if all(v is True for v in values) \
        else "not read"
    return out


def read_stage1(root: Path, phase: str, dry: bool) -> dict[str, Any]:
    """Everything the phase reads (docs/stage1.md, Section 9), from the parts and cells that are done."""
    from ko_suda.chat_metrics import summarize

    paths, sizes = Paths(root, phase), Sizes.of(phase, dry)

    def load(path: Path) -> dict[str, Any] | None:
        return json.loads(path.read_text()) if path.exists() else None

    out: dict[str, Any] = {"phase": phase, "dry_run": dry, "read": utc_now(), "sizes": asdict(sizes),
                           "gates_registered": GATES, "teacher": load(paths.teacher),
                           "data": load(paths.phase / "data" / "selection.json"),
                           "sft": load(paths.phase / "sft" / "sft.json"),
                           "training": load(paths.phase / "train" / "training.json"),
                           "export": load(paths.phase / "gguf" / f"ko-suda-s1-{phase}-export.json"),
                           "eval": load(paths.phase / "eval.json"), "banter": {}, "ppl": {}, "cells": {}}
    if out["export"]:
        out["merge"] = {k: v for k, v in (load(paths.phase / "merged" / "merge.json") or {}).items() if k != "tensors"}
    conversations: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for name in ("base", "sft"):
        for sampler in ("deploy", "raw"):
            cell = f"banter/{name}/{sampler}"
            done = _cell_json(paths.phase, cell)
            failed = (paths.phase / "cells" / cell / "failed.json").exists()
            out["cells"][cell] = "done" if done else "failed" if failed else "missing"
            if done:
                rows = read_jsonl(paths.phase / "cells" / cell / "conversations.jsonl")
                conversations.setdefault(name, {})[sampler] = rows
                out["banter"].setdefault(name, {})[sampler] = {**summarize(rows, sizes.resamples),
                                                               "settings_match": done.get("settings_match")}
    out["paired"] = {sampler: _paired(conversations["base"][sampler], conversations["sft"][sampler], sizes.resamples)
                     for sampler in ("deploy", "raw")
                     if sampler in conversations.get("base", {}) and sampler in conversations.get("sft", {})}
    for name in ("sft-float", "sft-q4_0"):
        done = _cell_json(paths.phase, f"ppl/{name}")
        out["cells"][f"ppl/{name}"] = "done" if done else "missing"
        if done:
            out["ppl"][name] = {k: done.get(k) for k in ("ppl", "kld", "kld_unc", "same_top", "attempts")}
    tuned = conversations.get("sft", {}).get("deploy", [])
    out["samples"] = [{"id": c["id"], "turns": [{"user": t["user"], "reply": t["reply"]} for t in c["turns"]]}
                      for c in tuned[:2]]
    out["gates"] = gates(out)
    return out


def _pct(entry: Mapping[str, Any] | None, digits: int = 1) -> str:
    if entry is None or entry.get("point") is None:
        return "--"
    if entry.get("low") is None:
        return f"{100 * entry['point']:.{digits}f}%"
    return f"{100 * entry['point']:.{digits}f}% [{100 * entry['low']:.{digits}f}, {100 * entry['high']:.{digits}f}]"


def _num(entry: Mapping[str, Any] | None, digits: int = 1) -> str:
    if entry is None or entry.get("point") is None:
        return "--"
    if entry.get("low") is None:
        return f"{entry['point']:.{digits}f}"
    return f"{entry['point']:.{digits}f} [{entry['low']:.{digits}f}, {entry['high']:.{digits}f}]"


def _mark(value: Any) -> str:
    return "pass" if value is True else "FAIL" if value is False else "not read"


def render(result: Mapping[str, Any]) -> str:
    """The phase's reading as Markdown: what the author pastes back."""
    g, sizes = result["gates"], result["sizes"]
    lines = [f"# ko-suda Stage 1 ({result['phase']}): data, fine-tune and banter gates", ""]
    if result["dry_run"]:
        lines += ["**DRY RUN on stand-ins and composed text: no number below is about any model.**", ""]
    lines += [f"Read {result['read']}. **Verdict: {g['verdict']}.**", "",
              "| Gate | Rule | Result |", "|---|---|---|",
              f"| D | at least {sizes['keep_minimum']:,} kept dialogues | {_mark(g['D'])} |",
              f"| E | the engine's prompts are the builder's; Q4_0 blocks exact; file at most {SIZE_CAP:,} bytes | "
              f"{_mark(g['E'])} |",
              f"| G1 | language drift under {100 * GATES['drift_max']:.1f}% | {_mark(g['G1'])} |",
              f"| G2 | markdown in at most {100 * GATES['markdown_max']:.1f}% of replies | {_mark(g['G2'])} |",
              f"| G3 | 1 to 3 sentences, at most 120 characters, ended by itself: over "
              f"{100 * GATES['short_ok_min']:.0f}% | {_mark(g['G3'])} |",
              f"| G4 | fewer conversations collapsed by the last turn than the base | {_mark(g['G4'])} |",
              f"| G5 | mean reply length {GATES['mean_chars'][0]:.0f} to {GATES['mean_chars'][1]:.0f} characters | "
              f"{_mark(g['G5'])} |",
              f"| G6 | polite replies in banmal at most {100 * GATES['polite_max']:.1f}% | {_mark(g['G6'])} |", ""]
    teacher_info = result.get("teacher") or {}
    bench = teacher_info.get("bench") or {}
    if teacher_info:
        lines += ["## 1. Teacher", "",
                  f"{teacher_info.get('repo') or 'a stand-in'}"
                  + (f" at {teacher_info['commit'][:12]}, {teacher_info['file']}, {teacher_info['bytes']:,} bytes, "
                     f"sha256 {teacher_info['sha256'][:16]}, licence tag {teacher_info['license']}"
                     if teacher_info.get("commit") else "") + ".", ""]
        if bench:
            lines += [f"Benchmark: {bench['dialogues']} dialogues on {bench['parallel']} slots, "
                      f"{bench['tokens_per_second']:.0f} generated tokens/s, GPU memory "
                      f"{bench['vram_loaded_mib']} MiB loaded; in the asked form {bench['parsed']}, kept "
                      f"{bench['kept']}.", ""]
    data = result.get("data")
    if data:
        what = data["kept_is"]
        lines += ["## 2. Data", "",
                  f"{data['raw']:,} raw dialogues, {data['kept_all']:,} kept by the filters, the first "
                  f"{data['kept']:,} used ({100 * data['kept_all'] / max(data['raw'], 1):.1f}% kept); "
                  f"{data['generated_tokens']:,} generated tokens in {data['hours']:.2f} h of writing; stopped by "
                  f"{data['stopped_by']}.", "",
                  f"Kept: {what['buddy_turns']:,} replies, mean {what['mean_buddy_chars']:.1f} characters (users' "
                  f"turns {what['mean_user_chars']:.1f}); registers {what['registers']}; {what['with_memory']:,} "
                  f"with a memory slot; turns per dialogue {what['turns']}.", "",
                  "| Left out by | Dialogues |", "|---|---|",
                  *[f"| `{reason}` | {count:,} |" for reason, count in data["reasons"].items()], "",
                  "Commonest 4-character openers: " + ", ".join(f"{key} ({count})" for key, count in
                                                                what["top_openers"]) + ".", ""]
    sft_info, training, exported = result.get("sft"), result.get("training"), result.get("export")
    if sft_info:
        parity = sft_info.get("engine_parity") or {}
        lines += ["## 3. Fine-tune and export", "",
                  f"Examples: {sft_info['train']['examples']:,} for training ({sft_info['train']['scored_tokens']:,} "
                  f"scored tokens of {sft_info['train']['tokens']:,}), {sft_info['heldout']['examples']:,} held out; "
                  f"{sft_info['too_long']} left out as too long. Engine parity: {parity.get('identical')} of "
                  f"{parity.get('examples')} prompts identical.", ""]
    if training:
        config = training["config"]
        before, after = training["heldout_nll_first"], training["heldout_nll_last"]
        curve = "no dialogue was held out" if before is None else f"{before:.3f} before, {after:.3f} after"
        lines += [f"LoRA rank {config['rank']}, alpha {config['alpha']:.0f} on {training['adapted']} matrices "
                  f"({training['trained_parameters'] / 1e6:.2f}M parameters); {training['step']:,} steps of "
                  f"{config['batch']} ({training['epochs']} epochs) in {training['minutes']:.1f} min; held-out NLL "
                  f"per scored token: {curve}.", ""]
    if exported:
        q4, merge = exported["files"]["q4_0"], result.get("merge") or {}
        lines += [f"File: `{Path(q4['gguf']).name}`, {q4['bytes']:,} bytes, sha256 {q4['sha256'][:16]}; tensor "
                  f"types {q4['types']}; Q4_0 blocks equal to Q4_0 of the merged checkpoint: "
                  f"{exported['blocks']['equal_share']}; largest relative change of a merged matrix "
                  f"{merge.get('relative_change_max', float('nan')):.4f}.", ""]
    if result["ppl"]:
        q4 = result["ppl"].get("sft-q4_0") or {}
        flt = result["ppl"].get("sft-float") or {}
        lines += [f"Quantisation of the fine-tuned model on the probe corpus (llama-perplexity): perplexity "
                  f"{flt.get('ppl')} float, {q4.get('ppl')} Q4_0; KL divergence {q4.get('kld')}; same top token "
                  f"{q4.get('same_top')}.", ""]
    if result["banter"]:
        plan = (result.get("eval") or {}).get("plan", {})
        lines += ["## 4. Banter: Stage 0's measures", "",
                  f"`base` is Stage 0's `{BASE_VARIANT}` file, `sft` the fine-tuned Q4_0 file; {plan.get('scripts')} "
                  f"scripts x {plan.get('turns')} turns x {plan.get('seeds')} seeds under `deploy`, "
                  f"{plan.get('raw_scripts')} x {plan.get('raw_seeds')} under `raw`. Intervals: bootstrap over "
                  f"scripts, 95%.", ""]
        rows = (("language drift", "rate", "drift"), ("markdown", "rate", "markdown"),
                ("1 to 3 sentences, short, ended", "rate", "short_ok"), ("did not end by itself", "rate", "runaway"),
                ("near duplicate", "rate", "near_dup"), ("same opener", "rate", "same_opener"),
                ("echo", "rate", "echo"), ("disclaimer", "rate", "disclaimer"), ("helpdesk", "rate", "helpdesk"),
                ("polite replies", "top", "polite"), ("collapsed by turn 6", "top", "collapsed_by_6"),
                ("collapsed by the last turn", "top", "collapsed_by_end"),
                ("mean characters", "num", "mean_chars"), ("mean sentences", "num", "mean_sentences"))
        for sampler in ("deploy", "raw"):
            cells = {name: result["banter"].get(name, {}).get(sampler) for name in ("base", "sft")}
            if not any(cells.values()):
                continue
            lines += [f"### {sampler}", "", "| Measure | base | sft |", "|---|---|---|"]
            for label, kind, key in rows:
                shown = []
                for name in ("base", "sft"):
                    cell = cells[name]
                    entry = None if cell is None else cell["rates"].get(key) if kind == "rate" else cell.get(key)
                    shown.append(_num(entry) if kind == "num" else _pct(entry))
                lines.append(f"| {label} | {shown[0]} | {shown[1]} |")
            paired = result["paired"].get(sampler)
            if paired:
                lines += ["", f"Paired differences, sft minus base, over {paired['conversations']} conversations: "
                          f"collapsed by the last turn {_pct(paired['collapsed'])}; drift {_pct(paired['drift'])}; "
                          f"mean characters {_num(paired['mean_chars'])}."]
            lines.append("")
    if result.get("samples"):
        lines += ["## 5. The fine-tuned file's first conversations (deploy)", ""]
        for sample in result["samples"]:
            lines += [f"`{sample['id']}`", ""]
            lines += [f"- {turn['user']} / {turn['reply']}" for turn in sample["turns"]]
            lines.append("")
    undone = [name for name, state in result["cells"].items() if state != "done"]
    if undone:
        lines += ["Cells not done: " + ", ".join(undone) + ".", ""]
    return "\n".join(lines)


def read(args: argparse.Namespace) -> int:
    paths = Paths(args.root, args.phase)
    result = read_stage1(paths.root, args.phase, args.dry)
    write_json(paths.phase / "stage1.json", result)
    (paths.phase / "stage1.md").write_text(render(result), encoding="utf-8")
    _say(f"  read: verdict {result['gates']['verdict']} ({paths.phase / 'stage1.md'})")
    return 0


def show(args: argparse.Namespace) -> int:
    paths = Paths(args.root, args.phase)
    if (paths.phase / "stage1.md").exists():
        print((paths.phase / "stage1.md").read_text(encoding="utf-8"))
        return 0
    print(f"{paths.phase}: no reading yet. Parts so far:")
    marks = {"teacher": paths.teacher, "gen": paths.phase / "data" / "selection.json",
             "build": paths.phase / "sft" / "sft.json", "train": paths.phase / "train" / "training.json",
             "export": paths.phase / "gguf" / f"ko-suda-s1-{args.phase}-export.json"}
    for part, path in marks.items():
        print(f"  {'done   ' if path.exists() else 'not yet'} {part}")
    if paths.dialogues.exists():
        print(f"  {len(rollouts.done_numbers(paths.dialogues))} raw dialogues written")
    for path in sorted((paths.phase / "cells").glob("**/cell.json")) if (paths.phase / "cells").exists() else []:
        print("  done    " + path.parent.relative_to(paths.phase / "cells").as_posix())
    return 0


# ---------------------------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------------------------

def preflight(args: argparse.Namespace) -> int:
    """What ``check`` asks before anything is loaded: Stage 0's reading and files, the builds, torch on the GPU,
    the teacher's repository and licence tag, the frozen probes, free space."""
    from ko_suda.env import ready
    from ko_suda.hub import hub_info
    from ko_suda.stage0 import _load_probes, _pick_gguf

    problems: list[str] = []
    info0 = _stage0(args)
    reading_path = Path(args.stage0) / "stage0.json"
    reading = json.loads(reading_path.read_text()) if reading_path.exists() else None
    if reading is None:
        problems.append(f"{reading_path} is missing: Stage 0 has not been read")
    else:
        verdict, passing = reading["gates"]["verdict"], reading["gates"].get("passing", [])
        print(f"Stage 0: verdict {verdict}; passing S and M: {', '.join(passing)}")
        if verdict != "go" or BASE_VARIANT not in passing:
            problems.append(f"Stage 0's verdict is not a go with {BASE_VARIANT} passing")
        tok = reading.get("tok") or {}
        template, pieces = tok.get("template_parity") or {}, tok.get("sentencepiece_parity") or {}
        print(f"  template parity {template.get('identical')} of {template.get('of')}; SentencePiece parity "
              f"{pieces.get('identical')} of {pieces.get('lines')}")
        if template.get("identical") != template.get("of") or pieces.get("identical") != pieces.get("lines"):
            problems.append("Stage 0 found the engine's template or tokens different from the reference: the "
                            "training examples are built from that reference")
    recorded = Path(args.stage0) / "probes" / "probes.json"
    if recorded.exists():
        then, now = json.loads(recorded.read_text())["sha256"], _load_probes()["sha256"]
        changed = sorted(name for name in then if then[name] != now.get(name))
        print("development probes: " + ("as Stage 0 read them" if not changed else "CHANGED: " + ", ".join(changed)))
        if changed:
            problems.append("the development probes changed since Stage 0: " + ", ".join(changed))
    student = Path(info0["hf"][STUDENT_KEY])
    for name in ("tokenizer.model", "config.json"):
        if not (student / name).exists():
            problems.append(f"{student / name} is missing")
    print(f"student: {student} ({info0['repos'].get(STUDENT_KEY, {}).get('repo')} at "
          f"{str(info0['repos'].get(STUDENT_KEY, {}).get('sha'))[:12]}); base file "
          f"{info0['variants'][BASE_VARIANT]['gguf']}")
    backend = json.loads(Path(args.backend).read_text())
    problems += ready(backend, "gpu")
    try:
        import torch

        cuda = torch.cuda.is_available()
        print(f"torch {torch.__version__}: " + (torch.cuda.get_device_name(0) if cuda else "NO GPU"))
        if not cuda:
            problems.append("torch does not see the GPU: the fine-tune needs it")
    except ImportError:
        problems.append("torch is not installed")
    hub = hub_info(args.teacher)
    if not hub["found"]:
        problems.append(f"{args.teacher} was not found on the Hub ({'; '.join(hub['errors'])[:200]})")
    else:
        name = _pick_gguf(hub["files"])
        size = int(hub["files"][name]["size"] or 0) if name else 0
        print(f"teacher: {hub['repo']} at {hub['sha'][:12]}, licence tag {hub.get('license')}, gated "
              f"{hub.get('gated')}, file {name} ({size / 1e9:.2f} GB)")
        if str(hub.get("license")).lower() != TEACHER_LICENSE:
            problems.append(f"the teacher's licence tag is {hub.get('license')!r}, not {TEACHER_LICENSE}")
        if name is None:
            problems.append(f"{hub['repo']} does not hold exactly one model file")
    assets = Path(args.assets)
    free = shutil.disk_usage(assets if assets.exists() else assets.parent).free
    print(f"free space under {assets}: {free / 1e9:.1f} GB (Stage 1 needs about 30)")
    if free < 40e9:
        problems.append("less than 40 GB free")
    sealed = DATA / "sealed" / "leak_index.json"
    print("sealed suite: " + (f"its index holds {len(json.loads(sealed.read_text())['sha256_16'])} hashed lines"
                              if sealed.exists() else "NOT WRITTEN YET"))
    if not sealed.exists():
        problems.append("the sealed suite is not written: it must exist before any pilot reading is seen")
    for problem in problems:
        print("PROBLEM: " + problem)
    print("preflight: " + ("ready" if not problems else f"{len(problems)} problem(s)"))
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    from ko_suda.stage0 import _exit_on_signals

    _exit_on_signals()
    parser = argparse.ArgumentParser(description="ko-suda Stage 1", epilog=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", *PARTS, "show"):
        s = sub.add_parser(name)
        s.add_argument("--root", type=Path, required=True)
        s.add_argument("--phase", choices=("pilot", "full"), default="pilot")
        s.add_argument("--dry", action="store_true")
        if name != "show":
            s.add_argument("--stage0", type=Path, required=True)
            s.add_argument("--backend", type=Path, required=True)
            s.add_argument("--assets", type=Path, required=True)
            s.add_argument("--threads", type=int, default=4)
            s.add_argument("--teacher", default=TEACHER_REPO)
        if name == "teacher":
            s.add_argument("--bench", action="store_true", help="run the benchmark again")
    args = parser.parse_args(argv)
    run = {"preflight": preflight, "teacher": teacher, "gen": gen, "build": build, "train": train, "export": export,
           "eval": evaluate, "read": read, "show": show}
    return run[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
