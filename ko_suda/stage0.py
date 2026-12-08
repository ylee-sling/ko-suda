# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# The shape of this runner (models, cells skipped once done, a failed cell recorded and not fatal, read, show)
# follows ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): chat_vpa/e2_qat_stage0.py. Rewritten for ko-suda;
# Apache-2.0 by the copyright holder's authorisation (6 December 2026; docs/provenance.md).
"""
stage0.py -- ko-suda's Stage 0 (``docs/stage0.md``): the baseline audit of ``google/gemma-3-1b-it`` in llama.cpp
at ``b13002``, before anything is trained. Every rule is the registration's; nothing here trains.

    python -m ko_suda.stage0 preflight --backend BACKEND.json --assets ASSETS
    python -m ko_suda.stage0 models    --run RUN --assets ASSETS --backend BACKEND.json [--dry]
    python -m ko_suda.stage0 cells     --run RUN --backend BACKEND.json --device cpu|gpu [--dry]

``BACKEND.json`` describes llama.cpp's source and builds as ``ko_suda.env`` found them on this machine (``src``,
``cpu``, ``gpu``); ``scripts/ncp/stage0.sh`` writes it, and a run keeps its own copy as ``RUN/backend.json``.
    python -m ko_suda.stage0 read      --run RUN            # RUN/stage0.json, RUN/stage0.md
    python -m ko_suda.stage0 show      --run RUN

**The files** (``models``, ``VARIANTS``). ``float``: the released checkpoint converted at BF16 by the pinned
converter. ``ptq-q4_0`` and ``ptq-q4_k_m``: that file through ``llama-quantize``. ``qat-float``: Google's
unquantised QAT checkpoint converted at BF16. ``qat-q4_0``: our own Q4_0 of it. ``qat-official``: Google's QAT
Q4_0 GGUF as shipped. The two QAT repositories are optional: what the Hub does not give is recorded and left out.
Every repository is looked up first (canonical id, commit, files), downloaded at that commit and its LFS files
hashed against the Hub; the model cards and the Gemma terms pages are archived with their hashes (gate L).

**The cells** (``cells``), each a directory under ``RUN/cells`` that is skipped once it holds ``.done``; a cell
that fails writes ``failed.json`` and the rest run:

- cpu: ``tok`` (tokenizer fertility on the probes, the corpus's tokens, template and tokenizer parity),
  ``rss/V`` and ``rss/V@MODE`` (peak resident memory of a server with one slot of the registered context, filled,
  in each of llama.cpp's load modes of ``LOAD_MODES``), ``ppl/V`` (``llama-perplexity`` on the probe corpus; the
  quantised files against their float file's logits), ``speed-cpu/V`` and ``speed-cpu/V@no-repack`` (greedy
  decoding, one slot, with and without the CPU's weight repacking);
- gpu: ``speed-gpu/V`` and ``banter/V/SAMPLER`` (the scripted multi-turn baseline, ``chat_metrics``).

``read`` applies gates S and M and writes the tables that the author pastes back. Gate M passes a file if its peak
resident memory is under the cap in at least one load mode (the author's decision S14, 6 December 2026).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ko_suda import korean
from ko_suda.common import DATA, file_sha256, read_jsonl, run_logged, utc_now, write_json, write_jsonl
from ko_suda.env import LLAMA_COMMIT, LLAMA_TAG
from ko_suda.stats import bootstrap, ratio_of_sums

__all__ = ["BUSY_MIB", "LLAMA_COMMIT", "LLAMA_TAG", "LOAD_MODES", "REPOS", "RSS_CAP", "SIZE_CAP", "VARIANTS", "Plan",
           "gate_m", "gpu_guard", "parse_kld", "parse_ppl", "read_stage0", "render", "scored_text"]

REPOS = {
    "float": "google/gemma-3-1b-it",
    "qat_unquantized": "google/gemma-3-1b-it-qat-q4_0-unquantized",
    "qat_gguf": "google/gemma-3-1b-it-qat-q4_0-gguf",
}
TERMS = {
    "gemma-terms": "https://ai.google.dev/gemma/terms",
    "gemma-prohibited-use": "https://ai.google.dev/gemma/prohibited_use_policy",
}
SIZE_CAP = 900_000_000                       # gate S: bytes of the GGUF file
RSS_CAP = 1_500_000_000                      # gate M: bytes of peak resident memory at the registered context
# llama.cpp's load modes at b13002 (docs/stage0.md, S14 and Section 5.2). By default the model file is memory-mapped
# and the CPU backend repacks the weights of its matrix products into a layout of its own: the loader copies them
# out of the mapping and leaves the mapped pages resident, so the weights are held twice.
LOAD_MODES: dict[str, tuple[str, ...]] = {
    "default": (),                           # the file memory-mapped, the CPU's weights repacked
    "no-mmap": ("-lm", "none"),              # the file read into memory, the CPU's weights repacked
    "no-repack": ("-nr",),                   # the file memory-mapped, no repacking
}
BUSY_MIB = 1_024                             # GPU memory in use above which a GPU cell does not start (env.sh too)
# name -> (role, the float file its logits are compared with, whether it could ship)
VARIANTS: dict[str, tuple[str, str | None, bool]] = {
    "float": ("the released checkpoint at BF16", None, False),
    "ptq-q4_0": ("llama-quantize Q4_0 of float", "float", True),
    "ptq-q4_k_m": ("llama-quantize Q4_K_M of float", "float", True),
    "qat-float": ("Google's unquantised QAT checkpoint at BF16", None, False),
    "qat-q4_0": ("llama-quantize Q4_0 of qat-float", "qat-float", True),
    "qat-official": ("Google's QAT Q4_0 GGUF as shipped", "qat-float", True),
}
BANTER_VARIANTS = ("float", "ptq-q4_0", "ptq-q4_k_m", "qat-q4_0", "qat-official")
RESAMPLES = 10_000


@dataclass(frozen=True)
class Plan:
    """The sizes of a run. The defaults are the registered ones (docs/stage0.md); ``dry`` shrinks them."""

    context: int = 2_048                     # tokens of one slot: the app's n_ctx
    threads: int = 4
    parallel: int = 8                        # slots of a banter server
    scripts: int = 60
    turns: int = 12
    seeds: int = 2
    raw_scripts: int = 20
    raw_seeds: int = 1
    n_predict: int = 96                      # a reply's token budget
    ppl_context: int = 256
    speed_prompts: int = 16
    speed_predict: int = 128
    cpu_speed_prompts: int = 8
    cpu_speed_predict: int = 96
    rss_predict: int = 64

    @staticmethod
    def dry() -> Plan:
        return Plan(context=512, threads=2, parallel=2, scripts=6, turns=4, seeds=2, raw_scripts=3, raw_seeds=1,
                    n_predict=24, ppl_context=64, speed_prompts=3, speed_predict=24, cpu_speed_prompts=2,
                    cpu_speed_predict=16, rss_predict=16)


def _plan(args: argparse.Namespace) -> Plan:
    plan = Plan.dry() if args.dry else Plan()
    threads = getattr(args, "threads", None)
    return Plan(**{**asdict(plan), "threads": threads}) if threads else plan


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# models: the files
# ---------------------------------------------------------------------------------------------

def _load_backend(path: Path) -> dict[str, Any]:
    """llama.cpp's source and builds as ``ko_suda.env`` described them (module docstring)."""
    if not Path(path).exists():
        raise SystemExit(f"{path} is missing: bash scripts/ncp/stage0.sh setup writes it")
    return json.loads(Path(path).read_text())


def _tool_env(side: Mapping[str, Any]) -> dict[str, str]:
    """The environment of a build's tools: its own (``CUDA_VISIBLE_DEVICES=""`` for a GPU build standing in for
    the CPU build) and its libraries first on the search path."""
    return {**(side.get("env") or {}), "LD_LIBRARY_PATH": str(side["dir"])}


def _convert(converter: Path, hf_dir: Path, outtype: str, dest: Path, log: Path) -> None:
    if dest.exists():
        return
    tmp = dest.with_name(dest.name + ".tmp")
    run_logged([sys.executable, converter, hf_dir, "--outtype", outtype, "--outfile", tmp], log)
    os.replace(tmp, dest)


def _quantize(side: Mapping[str, Any], src: Path, dest: Path, kind: str, log: Path, extra: Sequence[str] = (),
              threads: int = 4) -> None:
    if dest.exists():
        return
    tmp = dest.with_name(dest.name + ".tmp")
    run_logged([Path(side["dir"]) / "llama-quantize", *extra, src, tmp, kind, str(threads)], log, _tool_env(side))
    os.replace(tmp, dest)


def _pick_gguf(files: Mapping[str, Any]) -> str | None:
    found = [f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
    return found[0] if len(found) == 1 else None


def _archive_licence(run: Path, repos: Mapping[str, Any], dirs: Mapping[str, Path], dry: bool) -> dict[str, Any]:
    """Gate L's archive: each repository's model card at its pinned commit and the terms pages as served today,
    each with its sha256, under ``RUN/license``."""
    from ko_suda.hub import fetch_url

    out: dict[str, Any] = {"cards": {}, "terms": {}, "archived": utc_now()}
    target = run / "license"
    target.mkdir(parents=True, exist_ok=True)
    for key, hub in repos.items():
        card = dirs.get(key, Path("/nonexistent")) / "README.md"
        if hub.get("found") and card.exists():
            dest = target / f"{key}.README.md"
            shutil.copyfile(card, dest)
            out["cards"][key] = {"repo": hub["repo"], "commit": hub["sha"], "license_tag": hub.get("license"),
                                 "gated": hub.get("gated"), "file": str(dest), "sha256": file_sha256(dest)}
    if dry:
        out["terms"] = {name: {"url": url, "ok": False, "error": "dry run: not fetched"} for name, url in TERMS.items()}
        return out
    for name, url in TERMS.items():
        page = fetch_url(url, target / f"{name}.html")
        if page.get("ok"):
            text = (target / f"{name}.html").read_text(errors="replace")
            modified = re.search(r"Last modified:\s*([A-Z][a-z]+ \d{1,2}, \d{4})", text)
            page["last_modified"] = modified.group(1) if modified else None
        out["terms"][name] = page
    return out


def models(args: argparse.Namespace) -> dict[str, Any]:
    """The files of Stage 0 (module docstring), where each came from, their checks and inventories, as
    ``RUN/models.json``. Nothing is downloaded over a finished download; a conversion that exists is kept."""
    from ko_suda.engine import server_version
    from ko_suda.gguf_io import compare_checkpoint, inventory
    from ko_suda.hub import download, hub_info, verify

    run, assets = Path(args.run), Path(args.assets)
    plan = _plan(args)
    backend = _load_backend(args.backend)
    if not backend.get("src") or not Path(backend["src"]["converter"]).exists():
        raise SystemExit(f"{args.backend} names no llama.cpp source with its converter (at {LLAMA_TAG})")
    if not backend.get("cpu"):
        raise SystemExit(f"{args.backend} names no CPU build")
    converter = Path(backend["src"]["converter"])
    cpu = backend["cpu"]
    cpu_dir = Path(cpu["dir"])
    gguf_dir = assets / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    log = assets / "conversions.log"
    out: dict[str, Any] = {"llama_cpp": {"tag": LLAMA_TAG, "commit": LLAMA_COMMIT, "cpu": server_version(cpu_dir),
                                         "source_commit": backend["src"].get("commit")},
                           "repos": {}, "downloads": {}, "verified": {}, "hf": {}, "variants": {}, "inventory": {},
                           "checks": {}, "notes": [], "dry_run": bool(args.dry), "written": utc_now()}
    dirs: dict[str, Path] = {}
    official: Path | None = None
    if args.dry:
        from ko_suda.tiny import build_tiny

        if not (assets / "tiny" / "tiny.json").exists():
            build_tiny(assets / "tiny")
        dirs = {"float": assets / "tiny" / "float", "qat_unquantized": assets / "tiny" / "qat"}
        out["repos"] = {key: {"asked": repo, "found": False, "errors": ["dry run: a stand-in built here"]}
                        for key, repo in REPOS.items()}
        prefix = "tiny"
    else:
        for key, repo in REPOS.items():
            out["repos"][key] = hub = hub_info(repo)
            _say(f"  {repo}: " + (f"found as {hub['repo']} at {hub['sha'][:12]} (gated: {hub.get('gated')})"
                                  if hub["found"] else "NOT FOUND"))
        if not out["repos"]["float"]["found"]:
            write_json(run / "models.json", out)
            raise SystemExit(f"{REPOS['float']} was not found on the Hub (models.json has the errors). Gemma 3 is "
                             "gated: accept its terms on the repository's page with your account and set HF_TOKEN")
        gguf_file = _pick_gguf(out["repos"]["qat_gguf"].get("files", {})) if out["repos"]["qat_gguf"]["found"] else None
        wanted: list[tuple[str, Path, list[str] | None]] = [("float", assets / "models" / "gemma-3-1b-it", None)]
        if out["repos"]["qat_unquantized"]["found"]:
            wanted.append(("qat_unquantized", assets / "models" / "gemma-3-1b-it-qat-q4_0-unquantized", None))
        else:
            out["notes"].append("qat-float and qat-q4_0 are left out: the unquantised QAT repository was not found")
        if gguf_file:
            wanted.append(("qat_gguf", assets / "models" / "gemma-3-1b-it-qat-q4_0-gguf", [gguf_file, "README.md"]))
        else:
            out["notes"].append("qat-official is left out: the QAT GGUF repository was not found, or does not "
                                "hold exactly one model file")
        for key, target, filenames in wanted:
            hub = out["repos"][key]
            try:
                out["downloads"][key] = {"dir": str(target), "how": download(hub, target, filenames)}
            except Exception as error:                           # noqa: BLE001 - optional files are left out
                if key == "float":
                    raise SystemExit(f"{hub['repo']} did not download ({type(error).__name__}: {error}). If the "
                                     "Hub refused: accept Gemma's terms on the repository's page, set HF_TOKEN") \
                        from error
                out["notes"].append(f"{key} did not download ({type(error).__name__}: {str(error)[:200]})")
                continue
            dirs[key] = target
            out["verified"][key] = verify(target, hub, filenames)
            differs = [n for n, v in out["verified"][key].items() if not v["same"]]
            _say(f"  {target.name}: {out['downloads'][key]['how']}; "
                 + (f"DIFFERS from the Hub: {', '.join(differs)}" if differs
                    else f"{len(out['verified'][key])} LFS files identical to the Hub's"))
        if gguf_file and "qat_gguf" in dirs:
            official = dirs["qat_gguf"] / gguf_file
        prefix = "gemma-3-1b-it"
    out["license"] = _archive_licence(run, out["repos"], dirs, bool(args.dry))
    paths: dict[str, Path] = {}
    _say("  converting and quantising")
    paths["float"] = gguf_dir / f"{prefix}-BF16.gguf"
    _convert(converter, dirs["float"], "bf16", paths["float"], log)
    paths["ptq-q4_0"] = gguf_dir / f"{prefix}-Q4_0.gguf"
    _quantize(cpu, paths["float"], paths["ptq-q4_0"], "Q4_0", log, threads=plan.threads)
    paths["ptq-q4_k_m"] = gguf_dir / f"{prefix}-Q4_K_M.gguf"
    _quantize(cpu, paths["float"], paths["ptq-q4_k_m"], "Q4_K_M", log, threads=plan.threads)
    if "qat_unquantized" in dirs:
        paths["qat-float"] = gguf_dir / f"{prefix}-qat-BF16.gguf"
        _convert(converter, dirs["qat_unquantized"], "bf16", paths["qat-float"], log)
        paths["qat-q4_0"] = gguf_dir / f"{prefix}-qat-Q4_0.gguf"
        _quantize(cpu, paths["qat-float"], paths["qat-q4_0"], "Q4_0", log, threads=plan.threads)
        if args.dry:                          # the stand-in of Google's file: Q4_0 with a float16 token table
            official = gguf_dir / f"{prefix}-qat-official.gguf"
            _quantize(cpu, paths["qat-float"], official, "Q4_0", log, extra=["--token-embedding-type", "f16"],
                      threads=plan.threads)
    if official is not None:
        paths["qat-official"] = official
    for name, path in paths.items():
        role, base, candidate = VARIANTS[name]
        if base is not None and base not in paths:
            base = None
        info = inventory(path)
        out["variants"][name] = {"gguf": str(path), "bytes": info["bytes"], "role": role, "base": base,
                                 "candidate": candidate}
        out["inventory"][name] = info
    out["hf"] = {key: str(path) for key, path in dirs.items() if key != "qat_gguf"}
    generation = dirs["float"] / "generation_config.json"
    out["generation_config"] = json.loads(generation.read_text()) if generation.exists() else None
    _say("  comparing Q4_0 files with Q4_0 of their checkpoints, block for block")
    pairs = [("ptq-q4_0", "float"), ("qat-q4_0", "qat_unquantized"), ("qat-official", "qat_unquantized")]
    for name, key in pairs:
        if name in paths and key in dirs:
            weights = sorted(dirs[key].glob("*.safetensors"))
            if weights:
                compared = compare_checkpoint(paths[name], weights)
                compared.pop("tensors")
                out["checks"][name] = compared
    write_json(run / "models.json", out)
    return out


# ---------------------------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------------------------

def _load_probes() -> dict[str, Any]:
    from ko_suda.tiny import probe_lines

    casual, turns = probe_lines()
    scripts = read_jsonl(DATA / "probes" / "banter_dev.jsonl")
    persona = json.loads((DATA / "probes" / "persona.json").read_text(encoding="utf-8"))
    files = ["probes/casual_ko.txt", "probes/banter_dev.jsonl", "probes/banter_bank.txt", "probes/persona.json",
             "lexicons/boilerplate_ko.json", "lexicons/register_ko.json"]
    return {"casual": casual, "turns": turns, "scripts": scripts, "persona": persona,
            "sha256": {name: file_sha256(DATA / name) for name in files}}


def _corpus(probes: Mapping[str, Any]) -> str:
    return "\n".join(list(probes["casual"]) + list(probes["turns"])) + "\n"


def _cell(run: Path, name: str, work: Callable[[Path], dict[str, Any]]) -> bool:
    """Run one cell unless it is done; a failure is recorded and returns False."""
    out = run / "cells" / name
    if (out / ".done").exists():
        _say(f"  {name}: done")
        return True
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    started = time.time()
    try:
        summary = work(out)
    except Exception as error:                                   # noqa: BLE001 - a failed cell is recorded, not fatal
        write_json(out / "failed.json", {"cell": name, "error": f"{type(error).__name__}: {error}"[-4000:],
                                         "time": utc_now()})
        _say(f"  {name}: FAILED ({type(error).__name__}: {str(error)[:200]}); see {out / 'failed.json'}")
        return False
    write_json(out / "cell.json", {"cell": name, "seconds": time.time() - started, "finished": utc_now(), **summary})
    (out / ".done").write_text("")
    _say(f"  {name}: done in {time.time() - started:.0f} s")
    return True


def _server_config(side: Mapping[str, Any], model: str, plan: Plan, parallel: int = 1,
                   extra: Sequence[str] = ()) -> Any:
    from ko_suda.engine import ServerConfig

    gpu = bool(side.get("gpu"))
    return ServerConfig(binary_dir=side["dir"], model=model, gpu=gpu, threads=None if gpu else plan.threads,
                        context=plan.context * parallel, parallel=parallel, extra=tuple(extra),
                        env=tuple(sorted((side.get("env") or {}).items())))


def _label(name: str, mode: str) -> str:
    """A cell's label for a file in a load mode: the file's name in the default mode, ``name@mode`` otherwise."""
    return name if mode == "default" else f"{name}@{mode}"


def _piece_bytes(piece: Any) -> bytes:
    return piece.encode("utf-8") if isinstance(piece, str) else bytes(piece)


def _line_stats(text: str, tokens: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {"tokens": len(tokens), "byte_tokens": sum(1 for t in tokens if not isinstance(t["piece"], str)),
            "chars": sum(1 for ch in text if not ch.isspace()), "syllables": korean.count_syllables(text),
            "words": korean.count_words(text), "bytes": len(text.encode("utf-8"))}


def tok_cell(out: Path, side: Mapping[str, Any], info: Mapping[str, Any], probes: Mapping[str, Any],
             plan: Plan) -> dict[str, Any]:
    """Fertility of the file's own tokenizer on every probe line, the corpus as ``llama-perplexity`` will tokenise
    it, and the parity checks (the template against ``prompting.gemma_prompt``, the ids against SentencePiece)."""
    from ko_suda.engine import Server
    from ko_suda.prompting import chat_messages, gemma_prompt

    model = info["variants"]["ptq-q4_0"]["gguf"]
    rows: list[dict[str, Any]] = []
    with Server(_server_config(side, model, plan), out / "server.log") as server:
        ids_by_line: dict[str, list[int]] = {}
        for part in ("casual", "turns"):
            for line in probes[part]:
                tokens = server.tokenize(line, with_pieces=True)
                ids = [int(t["id"]) for t in tokens]
                ids_by_line[line] = ids
                rows.append({"slice": part, "text": line, **_line_stats(line, tokens),
                             "roundtrip": server.detokenize(ids).strip() == line.strip()})
        corpus = server.tokenize(_corpus(probes), add_special=True, with_pieces=True)
        persona = probes["persona"]["banmal"]
        first = probes["scripts"][0]["turns"]
        samples = [chat_messages(persona, [(first[0]["text"], None)]),
                   chat_messages(persona, [(first[0]["text"], probes["casual"][0]), (first[1]["text"], None)]),
                   chat_messages(None, [(first[0]["text"], None)])]
        rendered = [server.apply_template(m) for m in samples]
        parity = [text in (gemma_prompt(m), gemma_prompt(m, bos=server.props().get("bos_token", "")))
                  for text, m in zip(rendered, samples, strict=True)]
        props = server.props()
    write_jsonl(out / "lines.jsonl", rows)
    write_json(out / "corpus_tokens.json", {"ids": [int(t["id"]) for t in corpus],
                                            "pieces": [t["piece"] for t in corpus]})
    sentencepiece = None
    tokenizer_model = Path(info["hf"]["float"]) / "tokenizer.model"
    if tokenizer_model.exists():
        try:
            import sentencepiece as spm

            processor = spm.SentencePieceProcessor()
            processor.LoadFromFile(str(tokenizer_model))
            same = sum(1 for line, ids in ids_by_line.items() if processor.EncodeAsIds(line) == ids)
            sentencepiece = {"lines": len(ids_by_line), "identical": same}
        except ImportError:
            sentencepiece = None
    return {"model": model, "lines": len(rows), "corpus_tokens": len(corpus),
            "template_parity": {"identical": sum(parity), "of": len(parity), "example": rendered[0]},
            "sentencepiece_parity": sentencepiece,
            "bos_token": props.get("bos_token"), "eos_token": props.get("eos_token"),
            "build_info": props.get("build_info")}


def rss_cell(out: Path, side: Mapping[str, Any], model: str, corpus_ids: Sequence[int], plan: Plan,
             mode: str = "default") -> dict[str, Any]:
    """Peak resident memory of a CPU server in one of ``LOAD_MODES``, with one slot of ``plan.context`` tokens,
    after a request that fills the context (the corpus's tokens, repeated if short, then a short greedy
    completion)."""
    from ko_suda.engine import Server

    want = plan.context - plan.rss_predict - 8
    ids = list(corpus_ids)
    while len(ids) < want:
        ids += list(corpus_ids[1:])
    ids = ids[:want]
    with Server(_server_config(side, model, plan, extra=LOAD_MODES[mode]), out / "server.log") as server:
        loaded = server.memory()
        reply = server.complete(ids, plan.rss_predict, "greedy")
        after = server.memory()
        slot = server.props().get("default_generation_settings", {}).get("n_ctx")
    if "VmHWM" not in after:
        raise RuntimeError("this system gives no VmHWM in /proc/<pid>/status")
    return {"model": model, "mode": mode, "flags": list(LOAD_MODES[mode]), "bytes": Path(model).stat().st_size,
            "slot_context": slot, "prompt_tokens": len(ids), "prompt_n": reply["prompt_n"], "predicted_n": reply["predicted_n"],
            "after_load": loaded, "after_request": after, "peak_rss": after["VmHWM"]}


PPL_ATTEMPTS = 4
PPL_FINAL = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")
PPL_CHUNKS = re.compile(r"over (\d+) chunks, n_ctx=(\d+)")
KLD_LINES = {
    "ppl": re.compile(r"Mean PPL\(Q\)\s*:\s*([\d.]+)\s*±\s*([\d.]+)"),
    "ppl_base": re.compile(r"Mean PPL\(base\)\s*:\s*([\d.]+)\s*±\s*([\d.]+)"),
    "ln_ratio": re.compile(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*(-?[\d.]+)\s*±\s*([\d.]+)"),
    "kld": re.compile(r"Mean\s+KLD:\s*(-?[\d.]+)\s*±\s*([\d.]+)"),
    "kld_max": re.compile(r"Maximum KLD:\s*(-?[\d.]+)()"),
    "kld_p99": re.compile(r"99\.0%\s+KLD:\s*(-?[\d.]+)()"),
    "same_top": re.compile(r"Same top p:\s*([\d.]+)\s*±\s*([\d.]+)\s*%"),
}


def parse_ppl(text: str) -> dict[str, Any]:
    """``llama-perplexity``'s own estimate: PPL, its uncertainty, the chunks and their context."""
    final = PPL_FINAL.search(text)
    chunks = PPL_CHUNKS.search(text)
    if not final:
        raise ValueError("llama-perplexity printed no final estimate")
    return {"ppl": float(final.group(1)), "ppl_unc": float(final.group(2)),
            "chunks": int(chunks.group(1)) if chunks else None, "context": int(chunks.group(2)) if chunks else None}


def parse_kld(text: str) -> dict[str, Any]:
    """The statistics ``llama-perplexity --kl-divergence`` prints: each as (value, uncertainty)."""
    out: dict[str, Any] = {}
    for key, pattern in KLD_LINES.items():
        match = pattern.search(text)
        if not match:
            raise ValueError(f"llama-perplexity's output has no line for {key}")
        out[key] = float(match.group(1))
        if match.group(2):
            out[key + "_unc"] = float(match.group(2))
    out["same_top"] /= 100.0
    out["same_top_unc"] /= 100.0
    return out


def scored_text(pieces: Sequence[Any], context: int) -> dict[str, Any]:
    """What ``llama-perplexity`` scores of a token stream at ``context``: in each whole chunk, the tokens of
    positions ``context // 2 + 1 .. context - 1`` (the second half, each predicted from the tokens before it in
    its chunk). Returns their count and their text's characters (non-space) and Hangul syllables."""
    chunks = len(pieces) // context
    first = context // 2
    tokens = chars = syllables = 0
    for chunk in range(chunks):
        scored = pieces[chunk * context + first + 1:(chunk + 1) * context]
        text = b"".join(_piece_bytes(p) for p in scored).decode("utf-8", errors="ignore")
        tokens += len(scored)
        chars += sum(1 for ch in text if not ch.isspace())
        syllables += korean.count_syllables(text)
    return {"chunks": chunks, "tokens": tokens, "chars": chars, "syllables": syllables}


def ppl_cell(out: Path, side: Mapping[str, Any], model: str, base_logits: Path | None, corpus: Path, plan: Plan
             ) -> dict[str, Any]:
    """``llama-perplexity`` on the corpus (CPU build, one sequence at a time). A float file writes its logits to
    ``out/base.logits``; a quantised file is compared with its float file's. The tool's logger writes from a
    thread of its own and can lose its last lines when the process ends (seen on the dry run's stand-ins): a run
    whose output lacks a line that is read is run again, up to PPL_ATTEMPTS times, and the attempts are recorded."""
    binary = Path(side["dir"]) / "llama-perplexity"
    common = ["-c", str(plan.ppl_context), "-b", str(plan.ppl_context), "-t", str(plan.threads)]
    env = _tool_env(side)
    if base_logits is None:
        cmd = [binary, "-m", model, "-f", corpus, *common, "--kl-divergence-base", out / "base.logits"]
        parse: Callable[[str], dict[str, Any]] = parse_ppl
    else:
        if not base_logits.exists():
            raise RuntimeError(f"{base_logits} is missing: the float file's cell did not finish")
        cmd = [binary, "-m", model, *common, "--kl-divergence-base", base_logits, "--kl-divergence"]
        parse = parse_kld
    error: ValueError | None = None
    for attempt in range(1, PPL_ATTEMPTS + 1):
        text = run_logged(cmd, out / "perplexity.log", env)
        try:
            return {"model": model, "is_base": base_logits is None, "attempts": attempt, **parse(text)}
        except ValueError as failure:
            error = failure
    raise RuntimeError(f"llama-perplexity's output was incomplete {PPL_ATTEMPTS} times: {error}")


def speed_cell(out: Path, side: Mapping[str, Any], model: str, probes: Mapping[str, Any], plan: Plan, count: int,
               n_predict: int, reverse: bool = False, mode: str = "default") -> dict[str, Any]:
    """Greedy decoding of the speed prompts on one slot in one of ``LOAD_MODES``: per prompt, the engine's own
    timings and the Hangul syllables of what it wrote. A warm-up request is not recorded."""
    from ko_suda.engine import Server, server_version
    from ko_suda.prompting import chat_messages

    suffix = probes["persona"]["speed_suffix"]
    prompts = [(s["id"], f"{s['turns'][0]['text']}\n\n{suffix}") for s in probes["scripts"][:count]]
    if reverse:
        prompts = prompts[::-1]
    records = []
    with Server(_server_config(side, model, plan, extra=LOAD_MODES[mode]), out / "server.log") as server:
        tokenised = [(pid, server.chat_ids(chat_messages(None, [(text, None)]))) for pid, text in prompts]
        server.complete(tokenised[0][1], 8, "greedy")
        for pid, ids in tokenised:
            reply = server.complete(ids, n_predict, "greedy")
            reply.pop("settings")
            records.append({"id": pid, **reply, "syllables": korean.count_syllables(reply["content"])})
    write_jsonl(out / "records.jsonl", records)
    return {"model": model, "prompts": len(records), "n_predict": n_predict, "backend": side.get("backend"),
            "mode": mode, "flags": list(LOAD_MODES[mode]), "threads": None if side.get("gpu") else plan.threads,
            "llama_cpp": server_version(side["dir"])}


def banter_cell(out: Path, side: Mapping[str, Any], model: str, probes: Mapping[str, Any], plan: Plan,
                sampler: str, scripts: int, seeds: int) -> dict[str, Any]:
    """The scripted multi-turn baseline: every script's user turns in order, the model's replies kept as the
    history, the persona as the system message (or the script's own ``system``: Stage 2's memory slot), one
    conversation per (script, seed) on a server of ``plan.parallel`` slots. A conversation records its script's
    ``topic`` (the unit of Stage 2's bootstrap) and ``system`` where the script has them."""
    from ko_suda.engine import SAMPLERS, Server, run_pool, server_version
    from ko_suda.prompting import chat_messages

    persona = probes["persona"]["banmal"]
    jobs = [(script, seed) for script in probes["scripts"][:scripts] for seed in range(seeds)]
    conversations: list[dict[str, Any]] = []
    errors: list[str] = []
    echoed: dict[str, Any] = {}
    with Server(_server_config(side, model, plan, plan.parallel), out / "server.log") as server, \
            open(out / "conversations.jsonl", "w", encoding="utf-8") as handle:

        def converse(index: int) -> dict[str, Any]:
            script, seed = jobs[index]
            history: list[tuple[str, str | None]] = []
            turns = []
            system = script.get("system") or persona
            for number, turn in enumerate(script["turns"][:plan.turns]):
                ids = server.chat_ids(chat_messages(system, [*history, (turn["text"], None)]))
                if len(ids) + plan.n_predict > plan.context:
                    raise RuntimeError(f"{script['id']}: turn {number + 1} needs {len(ids)} + {plan.n_predict} "
                                       f"tokens, more than the slot's {plan.context}")
                reply = server.complete(ids, plan.n_predict, sampler,
                                        seed=100_000 * (seed + 1) + 100 * int(script["index"]) + number)
                if not echoed:
                    echoed.update(reply["settings"])
                text = reply["content"].strip()
                history.append((turn["text"], text))
                turns.append({"turn": number + 1, "kind": turn["kind"], "user": turn["text"], "reply": text,
                              "stop_type": reply["stop_type"], "tokens": reply["predicted_n"],
                              "prompt_tokens": len(ids), "predicted_ms": reply["predicted_ms"]})
            own = {key: script[key] for key in ("topic", "system") if script.get(key)}
            return {"id": f"{script['id']}/s{seed}", "script": script["id"], "group": script["group"],
                    "seed": seed, **own, "turns": turns}

        def collect(index: int, result: Any, error: str | None) -> None:
            if error is not None:
                errors.append(f"{jobs[index][0]['id']}/s{jobs[index][1]}: {error}")
                return
            conversations.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()

        counts = run_pool(len(jobs), converse, plan.parallel, collect, server.alive)
        version = server_version(side["dir"])
    if errors:
        raise RuntimeError(f"{len(errors)} of {len(jobs)} conversations failed; the first: {errors[0]}")
    write_jsonl(out / "conversations.jsonl", sorted(conversations, key=lambda c: c["id"]))   # in the plan's order
    asked = SAMPLERS[sampler]
    match = all(echoed.get(k) == v or (isinstance(v, float) and abs(float(echoed.get(k, math.nan)) - v) < 1e-6)
                for k, v in asked.items())
    return {"model": model, "sampler": sampler, "asked": asked, "settings_match": match,
            "echoed": {k: echoed.get(k) for k in asked}, "conversations": counts["finished"],
            "scripts": scripts, "seeds": seeds, "turns": plan.turns, "n_predict": plan.n_predict,
            "parallel": plan.parallel, "backend": side.get("backend"), "llama_cpp": version}


def gpu_memory() -> tuple[int, list[str]] | None:
    """MiB of memory in use on the first GPU and the processes that hold GPU memory, as ``nvidia-smi`` lists them
    (None where there is no ``nvidia-smi`` or it does not answer)."""
    try:
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30, check=False)
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    first = used.stdout.strip().splitlines()[:1] if used.returncode == 0 else []
    if not first or not first[0].strip().isdigit():
        return None
    holders = [line.strip() for line in apps.stdout.splitlines() if line.strip()] if apps.returncode == 0 else []
    return int(first[0].strip()), holders


def gpu_guard(query: Callable[[], tuple[int, list[str]] | None] = gpu_memory,
              environ: Mapping[str, str] = os.environ, attempts: int = 16,
              sleep: Callable[[float], None] = time.sleep) -> str:
    """Before each GPU cell, env.sh's rule: the L4 is free if less than ``BUSY_MIB`` MiB of its memory is in use.
    Asked ``attempts`` times 2 s apart (a server that has just exited may take a moment to release its memory)
    before the GPU cells stop with SystemExit. ``ALLOW_BUSY_GPU=1`` skips the check. Returns what was found."""
    if environ.get("ALLOW_BUSY_GPU") == "1":
        return "not checked (ALLOW_BUSY_GPU=1)"
    used, holders = 0, []
    for attempt in range(max(1, attempts)):
        found = query()
        if found is None:
            return "not checked (no answer from nvidia-smi)"
        used, holders = found
        if used < BUSY_MIB:
            return f"{used} MiB in use"
        if attempt + 1 < attempts:
            sleep(2.0)
    raise SystemExit(f"another process holds {used} MiB of GPU memory ("
                     + ("; ".join(holders) if holders else "nvidia-smi lists no process")
                     + "): the GPU cells stop here and the finished ones are kept (nvidia-smi, tmux ls); "
                     "ALLOW_BUSY_GPU=1 starts them anyway")


def cells(args: argparse.Namespace) -> int:
    """The cells of one device (module docstring). Returns 0 if every cell is done."""
    run = Path(args.run)
    plan = _plan(args)
    if not (run / "models.json").exists():
        raise SystemExit(f"{run / 'models.json'} is missing: the models part has not finished")
    info = json.loads((run / "models.json").read_text())
    backend = json.loads(Path(args.backend).read_text())
    side = backend.get(args.device)
    if not side:
        raise SystemExit(f"{args.backend} names no {args.device} build")
    probes = _load_probes()
    (run / "probes").mkdir(parents=True, exist_ok=True)
    corpus_path = run / "probes" / "corpus.txt"
    corpus_path.write_text(_corpus(probes), encoding="utf-8")
    write_json(run / "probes" / "probes.json", {"sha256": probes["sha256"], "corpus_sha256": file_sha256(corpus_path),
                                                "casual_lines": len(probes["casual"]),
                                                "turn_lines": len(probes["turns"]), "scripts": len(probes["scripts"])})
    write_json(run / "plan.json", asdict(plan))
    variants = info["variants"]
    candidates = [name for name, v in variants.items() if v["candidate"]]
    ok = True
    if args.device == "cpu":
        ok &= _cell(run, "tok", lambda out: tok_cell(out, side, info, probes, plan))
        tokens_file = run / "cells" / "tok" / "corpus_tokens.json"
        if not tokens_file.exists():
            raise SystemExit("the tok cell did not finish: the other CPU cells need the corpus's tokens")
        corpus_ids = json.loads(tokens_file.read_text())["ids"]
        for name in candidates:
            for mode in LOAD_MODES:
                ok &= _cell(run, f"rss/{_label(name, mode)}", lambda out, name=name, mode=mode: rss_cell(
                    out, side, variants[name]["gguf"], corpus_ids, plan, mode))
        order = [n for n in variants if variants[n]["base"] is None] + [n for n in variants if variants[n]["base"]]
        for name in order:
            base = variants[name]["base"]
            logits = run / "cells" / "ppl" / base / "base.logits" if base else None
            if base and not logits.exists() and not (run / "cells" / "ppl" / name / ".done").exists():
                done = run / "cells" / "ppl" / base / ".done"      # the float file's logits were cleaned up: again
                if done.exists():
                    done.unlink()
                ok &= _cell(run, f"ppl/{base}", lambda out, base=base: ppl_cell(out, side, variants[base]["gguf"],
                                                                              None, corpus_path, plan))
            ok &= _cell(run, f"ppl/{name}", lambda out, name=name, logits=logits: ppl_cell(
                out, side, variants[name]["gguf"], logits, corpus_path, plan))
        if all((run / "cells" / "ppl" / n / ".done").exists() for n in variants):
            for name in variants:                               # about half a megabyte per scored token
                (run / "cells" / "ppl" / name / "base.logits").unlink(missing_ok=True)
        # Each file in the default mode, then without repacking, then the first file again (the drift).
        timed = [*candidates, *(_label(n, "no-repack") for n in candidates), *(f"{candidates[0]}@repeat"
                                                                             for _ in candidates[:1])]
        for label in timed:
            name = label.split("@")[0]
            mode = "no-repack" if label.endswith("@no-repack") else "default"
            ok &= _cell(run, f"speed-cpu/{label}", lambda out, name=name, label=label, mode=mode: speed_cell(
                out, side, variants[name]["gguf"], probes, plan, plan.cpu_speed_prompts, plan.cpu_speed_predict,
                reverse=label.endswith("@repeat"), mode=mode))
    else:
        stand_in = bool(side.get("stands_in"))

        def guard() -> None:
            if not stand_in and side.get("gpu"):
                gpu_guard()

        timed = ["float", *candidates, candidates[0] + "@repeat"] if candidates else ["float"]
        for label in timed:
            name = label.split("@")[0]
            if name not in variants:
                continue
            guard()
            ok &= _cell(run, f"speed-gpu/{label}", lambda out, name=name, label=label: speed_cell(
                out, side, variants[name]["gguf"], probes, plan, plan.speed_prompts, plan.speed_predict,
                reverse=label.endswith("@repeat")))
        for name in BANTER_VARIANTS:
            if name not in variants:
                continue
            for sampler, scripts, seeds in (("deploy", plan.scripts, plan.seeds),
                                            ("raw", plan.raw_scripts, plan.raw_seeds)):
                guard()
                ok &= _cell(run, f"banter/{name}/{sampler}", lambda out, name=name, sampler=sampler, scripts=scripts,
                            seeds=seeds: banter_cell(out, side, variants[name]["gguf"], probes, plan, sampler,
                                                     scripts, seeds))
    return 0 if ok else 2


# ---------------------------------------------------------------------------------------------
# read: the gates and the tables
# ---------------------------------------------------------------------------------------------

def _cell_json(run: Path, name: str) -> dict[str, Any] | None:
    path = run / "cells" / name
    if not (path / ".done").exists():
        return None
    return json.loads((path / "cell.json").read_text())


def _state(run: Path, name: str) -> str:
    path = run / "cells" / name
    if (path / ".done").exists():
        return "done"
    return "failed" if (path / "failed.json").exists() else "not run"


def _fertility(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def table(part: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        def per(key: str) -> dict[str, Any] | None:
            return bootstrap(part, lambda rs: ratio_of_sums([(r["tokens"], r[key]) for r in rs]), RESAMPLES)

        return {"lines": len(part), "tokens": sum(r["tokens"] for r in part),
                "syllables": sum(r["syllables"] for r in part),
                "tokens_per_syllable": per("syllables"), "tokens_per_char": per("chars"),
                "tokens_per_word": per("words"), "tokens_per_byte": per("bytes"),
                "byte_token_share": ratio_of_sums([(r["byte_tokens"], r["tokens"]) for r in part]),
                "roundtrip": sum(1 for r in part if r["roundtrip"])}

    def hangul_only(row: Mapping[str, Any]) -> bool:
        profile = korean.script_profile(row["text"])
        return profile["letters"] > 0 and profile["hangul"] == profile["letters"]

    return {"all": table(rows), "casual": table([r for r in rows if r["slice"] == "casual"]),
            "turns": table([r for r in rows if r["slice"] == "turns"]),
            "hangul_only": table([r for r in rows if hangul_only(r)])}


def _speed(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def tokens(r: Mapping[str, Any]) -> int:
        return max(int(r["predicted_n"]) - 1, 0)       # the first token comes from the prompt's logits

    return {"prompts": len(records), "tokens": sum(tokens(r) for r in records),
            "tok_s": bootstrap(records, lambda rs: ratio_of_sums([(tokens(r) * 1000.0, r["predicted_ms"])
                                                                  for r in rs]), RESAMPLES),
            "syllables_s": bootstrap(records, lambda rs: ratio_of_sums([(r["syllables"] * 1000.0, r["predicted_ms"])
                                                                        for r in rs]), RESAMPLES),
            "prompt_tok_s": ratio_of_sums([(r["prompt_n"] * 1000.0, r["prompt_ms"]) for r in records
                                           if r["prompt_n"] > 0]),
            "stopped": sum(1 for r in records if r["stop_type"] == "eos")}


def gate_m(peaks: Mapping[str, int | None]) -> bool | None:
    """Gate M (S14): True if the peak resident memory of at least one load mode of ``LOAD_MODES`` is at most
    ``RSS_CAP``; False if every mode is measured and above it; None (not read) otherwise."""
    measured = {mode: peaks.get(mode) for mode in LOAD_MODES}
    if any(value is not None and value <= RSS_CAP for value in measured.values()):
        return True
    if all(value is not None for value in measured.values()):
        return False
    return None


def read_stage0(run: Path) -> dict[str, Any]:
    """Everything Stage 0 reads (docs/stage0.md, Section 6), from the cells that are done."""
    from ko_suda.chat_metrics import summarize

    info = json.loads((run / "models.json").read_text())
    plan = Plan(**json.loads((run / "plan.json").read_text())) if (run / "plan.json").exists() else Plan()
    variants = info["variants"]
    backend = json.loads((run / "backend.json").read_text()) if (run / "backend.json").exists() else {}
    builds = {side: {key: backend[side].get(key) for key in ("dir", "version", "devices", "stands_in")}
              for side in ("cpu", "gpu") if backend.get(side)}
    out: dict[str, Any] = {"dry_run": info.get("dry_run", False), "plan": asdict(plan), "read": utc_now(),
                           "llama_cpp": info["llama_cpp"], "notes": info.get("notes", []), "variants": {},
                           "cells": {}, "ppl": {}, "speed": {}, "banter": {}, "checks": info.get("checks", {}),
                           "machine": backend.get("machine"), "builds": builds}
    licence = info.get("license", {})
    terms = licence.get("terms", {})
    out["license"] = {"cards": licence.get("cards", {}), "terms": terms,
                      "archived": bool(licence.get("cards", {}).get("float")) and bool(terms)
                      and all(t.get("ok") for t in terms.values())}
    out["repos"] = {key: {"repo": r.get("repo") or r.get("asked"), "found": r.get("found"), "commit": r.get("sha"),
                          "gated": r.get("gated"), "license_tag": r.get("license")}
                    for key, r in info.get("repos", {}).items()}
    out["verified"] = {key: {"files": len(v), "identical": sum(1 for f in v.values() if f["same"])}
                       for key, v in info.get("verified", {}).items()}
    for name, v in variants.items():
        inv = info["inventory"][name]
        memory: dict[str, Any] = {}
        if v["candidate"]:
            for mode in LOAD_MODES:
                cell = _cell_json(run, f"rss/{_label(name, mode)}")
                memory[mode] = None if cell is None else {
                    "peak": cell["peak_rss"], "anon": cell["after_request"].get("RssAnon"),
                    "file": cell["after_request"].get("RssFile"), "prompt_n": cell["prompt_n"],
                    "flags": cell.get("flags")}
        peaks = {mode: (m["peak"] if m else None) for mode, m in memory.items()}
        lowest = min(((peak, mode) for mode, peak in peaks.items() if peak is not None), default=(None, None))
        row = {"role": v["role"], "candidate": v["candidate"], "bytes": v["bytes"],
               "types": {k: t["bytes"] for k, t in inv["types"].items()}, "token_table": inv["token_table"],
               "bits_per_weight": inv["bits_per_weight"], "elements": inv["elements"],
               "S": v["bytes"] <= SIZE_CAP if v["candidate"] else None,
               "memory": memory or None, "peak_rss": peaks.get("default"), "lowest_rss": lowest[0],
               "lowest_mode": lowest[1],
               "modes_passing": [mode for mode, peak in peaks.items() if peak is not None and peak <= RSS_CAP],
               "M": gate_m(peaks) if v["candidate"] else None}
        out["variants"][name] = row
    tok = _cell_json(run, "tok")
    scored = None
    if tok:
        rows = read_jsonl(run / "cells" / "tok" / "lines.jsonl")
        pieces = json.loads((run / "cells" / "tok" / "corpus_tokens.json").read_text())["pieces"]
        scored = scored_text(pieces, plan.ppl_context)
        out["tok"] = {**{k: tok[k] for k in ("lines", "corpus_tokens", "template_parity", "sentencepiece_parity",
                                             "bos_token", "eos_token")}, "fertility": _fertility(rows),
                      "scored": scored}
    for name, v in variants.items():
        cell = _cell_json(run, f"ppl/{name}")
        if not cell or not scored:
            continue
        ppl = cell["ppl"]
        bits = math.log2(ppl) * scored["tokens"]
        row = {"base": v["base"], "ppl": ppl, "ppl_unc": cell.get("ppl_unc"), "bits_per_token": math.log2(ppl),
               "bits_per_syllable": bits / scored["syllables"] if scored["syllables"] else None,
               "bits_per_char": bits / scored["chars"] if scored["chars"] else None}
        if cell["is_base"]:
            row["chunks_match"] = cell.get("chunks") == scored["chunks"]
        else:
            row.update({k: cell[k] for k in ("ln_ratio", "ln_ratio_unc", "kld", "kld_unc", "kld_p99", "kld_max",
                                             "same_top", "same_top_unc")})
        out["ppl"][name] = row
    for device in ("cpu", "gpu"):
        table: dict[str, Any] = {}
        for label in [*variants, *(f"{n}@no-repack" for n in variants), *(f"{n}@repeat" for n in variants)]:
            cell = _cell_json(run, f"speed-{device}/{label}")
            if cell:
                table[label] = {**_speed(read_jsonl(run / "cells" / f"speed-{device}/{label}" / "records.jsonl")),
                                "backend": cell.get("backend"), "threads": cell.get("threads"),
                                "mode": cell.get("mode", "default")}
        for label, row in table.items():           # @repeat: the drift; @no-repack: what repacking buys
            first = label.split("@")[0]
            if "@" in label and first in table and row["tok_s"] and table[first]["tok_s"]:
                row["over_default"] = row["tok_s"]["point"] / table[first]["tok_s"]["point"]
        if table:
            out["speed"][device] = table
    conversations: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for name in variants:
        for sampler in ("deploy", "raw"):
            cell = _cell_json(run, f"banter/{name}/{sampler}")
            if not cell:
                continue
            rows = read_jsonl(run / "cells" / f"banter/{name}/{sampler}" / "conversations.jsonl")
            conversations[(name, sampler)] = rows
            out["banter"].setdefault(name, {})[sampler] = {
                **summarize(rows, RESAMPLES), "settings_match": cell.get("settings_match"),
                "backend": cell.get("backend")}
    out["sampler_effect"] = {}
    for name in variants:                     # deploy minus raw on the raw cell's scripts and seeds, paired by script
        if (name, "deploy") in conversations and (name, "raw") in conversations:
            out["sampler_effect"][name] = _paired(conversations[(name, "deploy")], conversations[(name, "raw")])
    out["against_float"] = {name: _paired(conversations[(name, "deploy")], conversations[("float", "deploy")])
                            for name in variants if name != "float" and (name, "deploy") in conversations
                            and ("float", "deploy") in conversations}
    shipping = [n for n, v in variants.items() if v["candidate"]]
    again = [shipping[0] + "@repeat"] if shipping else []
    names = ["tok"] + [f"rss/{_label(n, mode)}" for n in shipping for mode in LOAD_MODES]
    names += [f"ppl/{n}" for n in variants]
    names += [f"speed-cpu/{n}" for n in [*shipping, *(_label(n, "no-repack") for n in shipping), *again]]
    names += [f"speed-gpu/{n}" for n in ["float", *shipping, *again]]
    names += [f"banter/{n}/{s}" for n in BANTER_VARIANTS if n in variants for s in ("deploy", "raw")]
    out["cells"] = {name: _state(run, name) for name in names}
    shipped = {n: v for n, v in out["variants"].items() if v["candidate"]}
    passing = [n for n, v in shipped.items() if v["S"] and v["M"]]
    unread = [n for n, v in shipped.items() if v["S"] and v["M"] is None]      # a file over S is out either way
    out["gates"] = {"L": out["license"]["archived"], "S": {n: v["S"] for n, v in shipped.items()},
                    "M": {n: v["M"] for n, v in shipped.items()},
                    "M_modes": {n: v["modes_passing"] for n, v in shipped.items()}, "passing": passing,
                    "verdict": ("go" if passing else "not read" if unread else "stop")}
    return out


def _paired(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Differences of rates (a minus b) on the conversations both cells hold (the same script and seed), with a
    bootstrap over scripts: echo, near-duplicate and short_ok rates and the share collapsed by the last turn."""
    from ko_suda.chat_metrics import conversation_metrics

    left = {c["id"]: c for c in a}
    units: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for conversation in b:
        if conversation["id"] in left:
            units.setdefault(conversation["script"], []).append(
                (conversation_metrics(left[conversation["id"]]["turns"]), conversation_metrics(conversation["turns"])))
    groups = list(units.values())

    def rate(us: Sequence[Sequence[tuple[dict[str, Any], dict[str, Any]]]], side: int, key: str, later: bool
             ) -> float | None:
        rows = [row for u in us for pair in u for i, row in enumerate(pair[side]["turns"]) if not (later and i == 0)]
        return sum(1 for row in rows if row[key]) / len(rows) if rows else None

    def difference(key: str, later: bool = False) -> dict[str, Any] | None:
        def statistic(us: Sequence[Any]) -> float | None:
            x, y = rate(us, 0, key, later), rate(us, 1, key, later)
            return None if x is None or y is None else x - y
        return bootstrap(groups, statistic, RESAMPLES)

    def collapsed(us: Sequence[Any]) -> float | None:
        pairs = [pair for u in us for pair in u]
        if not pairs:
            return None
        return (sum(1 for p in pairs if p[0]["collapse_turn"] is not None)
                - sum(1 for p in pairs if p[1]["collapse_turn"] is not None)) / len(pairs)

    return {"scripts": len(groups), "conversations": sum(len(u) for u in groups),
            "echo": difference("echo", later=True), "near_dup": difference("near_dup", later=True),
            "short_ok": difference("short_ok"), "drift": difference("drift"),
            "collapsed": bootstrap(groups, collapsed, RESAMPLES)}


def _n(x: Any, digits: int = 3) -> str:
    if x is None:
        return "--"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:.{digits}f}"


def _ci(x: Mapping[str, Any] | None, digits: int = 3, scale: float = 1.0) -> str:
    if not x or x.get("point") is None:
        return "--"
    if x.get("low") is None:
        return f"{x['point'] * scale:.{digits}f}"
    return f"{x['point'] * scale:.{digits}f} [{x['low'] * scale:.{digits}f}, {x['high'] * scale:.{digits}f}]"


def _mb(x: Any) -> str:
    return "--" if x is None else f"{x / 1e6:,.1f}"


def _gate(x: Any) -> str:
    return "--" if x is None else ("pass" if x else "FAIL")


def render(result: Mapping[str, Any]) -> str:
    """Stage 0's reading as Markdown: what the author pastes back."""
    plan = result["plan"]
    lines = ["# ko-suda Stage 0: the Gemma 3 1B baseline audit", ""]
    if result["dry_run"]:
        lines += ["**DRY RUN on tiny stand-ins: no number below is about Gemma 3 1B.**", ""]
    gates = result["gates"]
    lines += [f"llama.cpp {result['llama_cpp']['tag']} ({result['llama_cpp']['commit'][:9]}); read {result['read']}; "
              f"context {plan['context']}, {plan['threads']} CPU threads.", ""]
    machine = result.get("machine")
    if machine:
        gpus = ", ".join(f"{g['name']} ({g['memory']}, driver {g['driver']})" for g in machine.get("gpus", []))
        memory = f"{machine['memory_bytes'] / 2**30:.1f} GiB" if machine.get("memory_bytes") else "memory unknown"
        lines += [f"Machine: {machine.get('hostname')}; {machine.get('cpu')} ({machine.get('logical_cpus')} logical "
                  f"CPUs, {memory}); {gpus or 'no GPU'}.", ""]
    for side, build in result.get("builds", {}).items():
        stand_in = f"; stand-in: {build['stands_in']}" if build.get("stands_in") else ""
        lines += [f"{side.upper()} build: {build.get('dir')}; {build.get('version')}{stand_in}.", ""]
    lines += [f"**Verdict: {gates['verdict']}.** Passing S and M: "
              + (", ".join(gates["passing"]) if gates["passing"] else "none") + ". Gate L (licence archive): "
              + _gate(gates["L"]) + ".", ""]
    for note in result["notes"]:
        lines.append(f"- note: {note}")
    undone = [f"{name} ({state})" for name, state in result["cells"].items() if state != "done"]
    if undone:
        lines += ["", "Cells not done: " + ", ".join(undone) + "."]
    lines += ["", "## 1. Sources and licence (gate L)", "",
              "| repository | found | commit | gated | licence tag | LFS files identical |", "|---|---|---|---|---|---|"]
    for key, repo in result["repos"].items():
        checked = result["verified"].get(key)
        lines.append(f"| {repo.get('repo')} | {_n(repo.get('found'))} | {(repo.get('commit') or '--')[:12]} | "
                     f"{repo.get('gated')} | {repo.get('license_tag')} | "
                     + (f"{checked['identical']}/{checked['files']}" if checked else "--") + " |")
    lines += ["", "| archived | ok | sha256 | detail |", "|---|---|---|---|"]
    for key, card in result["license"]["cards"].items():
        lines.append(f"| model card: {key} | yes | {card['sha256'][:16]} | commit {card['commit'][:12]} |")
    for name, page in result["license"]["terms"].items():
        lines.append(f"| {name} | {_n(bool(page.get('ok')))} | {(page.get('sha256') or '--')[:16]} | "
                     + (f"last modified {page.get('last_modified')}, retrieved {page.get('retrieved')}"
                        if page.get("ok") else str(page.get("error"))) + " |")
    lines += ["", "## 2. Files (gate S: at most 900.0 MB) and memory (gate M: at most 1,500.0 MB peak RSS)", "",
              "| file | MB | S | bits/weight | token table | bytes by type (MB) |", "|---|---|---|---|---|---|"]
    for name, v in result["variants"].items():
        types = ", ".join(f"{k} {b / 1e6:,.1f}" for k, b in sorted(v["types"].items(), key=lambda kv: -kv[1]))
        table = v["token_table"]["type"] if v["token_table"] else "--"
        lines.append(f"| {name} | {_mb(v['bytes'])} | {_gate(v['S'])} | {_n(v['bits_per_weight'], 2)} | {table} | "
                     f"{types} |")
    lines += ["", "Peak resident memory (VmHWM) in MB at the registered context, and its anonymous and file-backed "
              "parts after the request; M passes if any load mode is at most 1,500.0 MB (S14):", "",
              "| file | " + " | ".join(LOAD_MODES) + " | M | passing modes |", "|---|" + "---|" * (len(LOAD_MODES) + 2)]

    def held(m: Mapping[str, Any] | None) -> str:
        return "--" if not m else f"{_mb(m['peak'])} (anon {_mb(m['anon'])}, file {_mb(m['file'])})"

    for name, v in result["variants"].items():
        if v["candidate"]:
            memory = v["memory"] or {}
            lines.append(f"| {name} | " + " | ".join(held(memory.get(mode)) for mode in LOAD_MODES)
                         + f" | {_gate(v['M'])} | {', '.join(v['modes_passing']) or '--'} |")
    if result["checks"]:
        lines += ["", "Q4_0 blocks of a file that are Q4_0 of its checkpoint (reference quantiser):", ""]
        for name, check in result["checks"].items():
            lines.append(f"- {name}: {_n(check['equal_share'], 4)} of {check['blocks']:,} blocks in "
                         f"{check['q4_0_tensors']} tensors (lowest cosine {_n(check['lowest_cosine'], 6)}; "
                         f"unmatched tensors: {len(check['missing'])})")
    tok = result.get("tok")
    if tok:
        fert = tok["fertility"]
        lines += ["", "## 3. Tokenizer fertility (the file's own tokenizer, through the engine)", "",
                  "| probe lines | lines | tokens / syllable | tokens / character | tokens / word | tokens / byte | "
                  "byte tokens | round trip |", "|---|---|---|---|---|---|---|---|"]
        for key in ("all", "casual", "turns", "hangul_only"):
            f = fert[key]
            lines.append(f"| {key} | {f['lines']} | {_ci(f['tokens_per_syllable'])} | {_ci(f['tokens_per_char'])} | "
                         f"{_ci(f['tokens_per_word'])} | {_ci(f['tokens_per_byte'])} | "
                         f"{_n(f['byte_token_share'], 4)} | {f['roundtrip']}/{f['lines']} |")
        sp = tok["sentencepiece_parity"]
        lines += ["", f"Template parity with the reference rendering: {tok['template_parity']['identical']}/"
                  f"{tok['template_parity']['of']}. SentencePiece parity of the ids: "
                  + (f"{sp['identical']}/{sp['lines']}" if sp else "--")
                  + f". Corpus: {tok['corpus_tokens']:,} tokens; scored by llama-perplexity: {tok['scored']['tokens']:,} tokens, {tok['scored']['syllables']:,} "
                  f"syllables, {tok['scored']['chars']:,} characters in {tok['scored']['chunks']} chunks."]
    if result["ppl"]:
        lines += ["", "## 4. Bits per syllable and the cost of 4 bits (llama-perplexity, CPU build)", "",
                  "| file | PPL | bits / token | bits / syllable | bits / char | against | ln PPL ratio | mean KLD | "
                  "99% KLD | same top token |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, p in result["ppl"].items():
            lines.append(
                f"| {name} | {_n(p['ppl'], 3)} | {_n(p['bits_per_token'])} | {_n(p['bits_per_syllable'])} | "
                f"{_n(p['bits_per_char'])} | {p['base'] or '--'} | "
                + (f"{_n(p['ln_ratio'], 4)} ± {_n(p['ln_ratio_unc'], 4)} | {_n(p['kld'], 4)} ± {_n(p['kld_unc'], 4)} | "
                   f"{_n(p['kld_p99'], 4)} | {_n(p['same_top'] * 100, 2)}% ± {_n(p['same_top_unc'] * 100, 2)} |"
                   if p.get("kld") is not None else "-- | -- | -- | -- |"))
    if result["speed"]:
        lines += ["", "## 5. Decoding speed (greedy, one slot)", "",
                  "`@no-repack`: the same file with the CPU's weight repacking off; `@repeat`: the first file again "
                  "at the end, prompts reversed (the drift). Both are read against the file's default run."]
    for device, table in result["speed"].items():
        lines += ["", f"### {device}", "",
                  "| file | backend | prompts | tokens | tok/s | syllables/s | prompt tok/s | over default run |",
                  "|---|---|---|---|---|---|---|---|"]
        for label, s in table.items():
            where = s["backend"] if s["threads"] is None else f"{s['backend']}, {s['threads']} threads"
            lines.append(f"| {label} | {where} | {s['prompts']} | {s['tokens']} | {_ci(s['tok_s'], 1)} | "
                         f"{_ci(s['syllables_s'], 1)} | {_n(s['prompt_tok_s'], 0)} | {_n(s.get('over_default'))} |")
    if result["banter"]:
        lines += ["", f"## 6. Banter baseline ({plan['turns']} scripted turns; rates in % with 95% intervals over "
                  "scripts)"]
        for sampler in ("deploy", "raw"):
            rows = {n: b[sampler] for n, b in result["banter"].items() if sampler in b}
            if not rows:
                continue
            lines += ["", f"### sampler: {sampler}", "",
                      "| reading | " + " | ".join(rows) + " |", "|---|" + "---|" * len(rows)]

            def row(label: str, pick: Callable[[Mapping[str, Any]], str], rows: Mapping[str, Any] = rows,
                    sink: list[str] = lines) -> None:
                sink.append(f"| {label} | " + " | ".join(pick(r) for r in rows.values()) + " |")

            row("conversations (scripts)", lambda r: f"{r['conversations']} ({r['scripts']})")
            if plan["turns"] > 6:
                row("collapsed by turn 6", lambda r: _ci(r["collapsed_by_6"], 1, 100))
            row(f"collapsed by turn {plan['turns']}", lambda r: _ci(r["collapsed_by_end"], 1, 100))
            row("median collapse turn (of collapsed)", lambda r: _n(r["median_collapse_turn"], 1))
            row("loop: echo of an earlier reply", lambda r: _ci(r["rates"]["echo"], 1, 100))
            row("loop: near duplicate", lambda r: _ci(r["rates"]["near_dup"], 1, 100))
            row("same opener as the last two", lambda r: _ci(r["rates"]["same_opener"], 1, 100))
            row("internal loop", lambda r: _ci(r["rates"]["internal_loop"], 1, 100))
            row("parrots the user", lambda r: _ci(r["rates"]["parrot"], 1, 100))
            row("1 to 3 sentences, ended itself", lambda r: _ci(r["rates"]["short_ok"], 1, 100))
            row("runaway (token budget)", lambda r: _ci(r["rates"]["runaway"], 1, 100))
            row("empty", lambda r: _ci(r["rates"]["empty"], 1, 100))
            row("language drift (any)", lambda r: _ci(r["rates"]["drift"], 1, 100))
            row("drift: Han / kana / other / Latin", lambda r: " / ".join(
                _n(r["rates"][k]["point"] * 100 if r["rates"][k] else None, 1)
                for k in ("han", "kana", "other_script", "latin_major")))
            row("boilerplate: disclaimer", lambda r: _ci(r["rates"]["disclaimer"], 1, 100))
            row("disclaimer outside bot topics", lambda r: _ci(r["disclaimer_not_bot"], 1, 100))
            row("boilerplate: helpdesk phrasing", lambda r: _ci(r["rates"]["helpdesk"], 1, 100))
            row("polite register (persona: banmal)", lambda r: _ci(r["polite"], 1, 100))
            row("markdown / template leak", lambda r: " / ".join(
                _n(r["rates"][k]["point"] * 100 if r["rates"][k] else None, 1) for k in ("markdown", "template_leak")))
            row("mean characters per reply", lambda r: _ci(r["mean_chars"], 1))
            row("mean tokens per reply", lambda r: _n(r["mean_tokens"], 1))
            row("sampler as asked", lambda r: _n(r["settings_match"]))
        for title, key in (("deploy minus raw (same scripts and seeds)", "sampler_effect"),
                           ("each file minus float, deploy", "against_float")):
            table = result.get(key) or {}
            if not table:
                continue
            lines += ["", f"### {title}, percentage points", "",
                      "| file | scripts | echo | near duplicate | collapsed | 1 to 3 sentences | drift |",
                      "|---|---|---|---|---|---|---|"]
            for name, d in table.items():
                lines.append(f"| {name} | {d['scripts']} | {_ci(d['echo'], 1, 100)} | {_ci(d['near_dup'], 1, 100)} | "
                             f"{_ci(d['collapsed'], 1, 100)} | {_ci(d['short_ok'], 1, 100)} | "
                             f"{_ci(d['drift'], 1, 100)} |")
    lines += ["", "Every number above is *measured* by this run on the machine it ran on. docs/stage0.md says how "
              "each is defined and what the gates are."]
    return "\n".join(lines) + "\n"


def read(args: argparse.Namespace) -> int:
    run = Path(args.run)
    if not (run / "models.json").exists():
        raise SystemExit(f"{run / 'models.json'} is missing: the models part has not finished, so there is nothing to read")
    result = read_stage0(run)
    write_json(run / "stage0.json", result)
    (run / "stage0.md").write_text(render(result), encoding="utf-8")
    print(render(result))
    return 0


def show(args: argparse.Namespace) -> int:
    run = Path(args.run)
    if (run / "stage0.md").exists():
        print((run / "stage0.md").read_text(encoding="utf-8"))
        return 0
    if not (run / "models.json").exists():
        print(f"{run}: no reading yet: the models part has not finished (no models.json)")
        return 0
    print(f"{run}: no reading yet. Cells so far:")
    for path in sorted((run / "cells").glob("**/cell.json")) if (run / "cells").exists() else []:
        print("  done    " + path.parent.relative_to(run / "cells").as_posix())
    for path in sorted((run / "cells").glob("**/failed.json")) if (run / "cells").exists() else []:
        print("  FAILED  " + path.parent.relative_to(run / "cells").as_posix() + ": "
              + json.loads(path.read_text())["error"][:200])
    return 0


def preflight(args: argparse.Namespace) -> int:
    """What ``check`` asks of this module: llama.cpp's layout and versions, the Hub's answer for the three
    repositories with this machine's credentials, the terms pages, and the free space."""
    from ko_suda.engine import server_version
    from ko_suda.env import commit_matches, parse_version, ready, summary
    from ko_suda.hub import hub_info

    assets = Path(args.assets)
    backend = _load_backend(args.backend)
    print(summary(backend))
    problems: list[str] = ready(backend, "gpu")
    for side in ("cpu", "gpu"):                       # setup wrote the description: the builds are asked again
        entry = backend.get(side)
        if entry:
            version = parse_version("version: " + (server_version(entry["dir"]) or ""))
            if commit_matches(version["commit"] if version else None) is False:
                problems.append(f"the {side} build at {entry['dir']} now reports {version['line']}, not "
                                f"{LLAMA_TAG} ({LLAMA_COMMIT[:9]})")
    for key, repo in REPOS.items():
        hub = hub_info(repo)
        if not hub["found"]:
            line = f"{repo}: NOT FOUND or no access ({'; '.join(hub['errors'])[:240]})"
            if key == "float":
                problems.append(f"{repo} cannot be read: accept Gemma's terms on https://huggingface.co/{repo} "
                                "with your account and export HF_TOKEN (or run `hf auth login`)")
        else:
            weights = sum(int(f["size"] or 0) for f in hub["files"].values())
            line = (f"{hub['repo']}: commit {hub['sha'][:12]}, gated {hub.get('gated')}, licence tag "
                    f"{hub.get('license')}, {weights / 1e9:.2f} GB in {len(hub['files'])} files")
            try:
                from huggingface_hub import hf_hub_download

                hf_hub_download(hub["repo"], "README.md", revision=hub["sha"], local_dir=assets / "preflight" / key,
                                token=os.environ.get("HF_TOKEN") or None)
                line += "; download access: ok"
            except Exception as error:                           # noqa: BLE001 - reported
                line += f"; download access: REFUSED ({type(error).__name__})"
                if key == "float":
                    problems.append(f"{repo} is listed but its files are refused: accept Gemma's terms on its page "
                                    "and export HF_TOKEN")
        print(line)
    from ko_suda.hub import fetch_url

    for name, url in TERMS.items():
        page = fetch_url(url, assets / "preflight" / f"{name}.html")
        print(f"{url}: " + (f"ok, {page['bytes']:,} bytes, sha256 {page['sha256'][:16]}" if page["ok"]
                            else f"NOT FETCHED ({page['error']})"))
        if not page["ok"]:
            problems.append(f"{url} could not be fetched (gate L needs it archived)")
    free = shutil.disk_usage(assets if assets.exists() else assets.parent).free
    print(f"free space under {assets}: {free / 1e9:.1f} GB (Stage 0 needs about 15)")
    if free < 20e9:
        problems.append("less than 20 GB free")
    for problem in problems:
        print("PROBLEM: " + problem)
    print("preflight: " + ("ready" if not problems else f"{len(problems)} problem(s)"))
    return 0 if not problems else 1


def _exit_on_signals() -> None:
    """SIGTERM and SIGHUP end this process as ``SystemExit(128 + signal)``, so that it unwinds: every llama-server
    it started (each in a session of its own, ``engine.Server``) is stopped on the way out, and a stopped detached
    run (``scripts/ncp/detached.sh``) leaves nothing holding the GPU. A cell catches ``Exception`` only, so the
    signal is not recorded as a failed cell."""

    def stop(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)


def main(argv: list[str] | None = None) -> int:
    _exit_on_signals()
    parser = argparse.ArgumentParser(description="ko-suda Stage 0", epilog=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "models", "cells", "read", "show"):
        s = sub.add_parser(name)
        if name in ("models", "cells", "read", "show"):
            s.add_argument("--run", type=Path, required=True)
        if name in ("preflight", "models"):
            s.add_argument("--assets", type=Path, required=True)
        if name in ("preflight", "models", "cells"):
            s.add_argument("--backend", type=Path, required=True)
        if name in ("models", "cells"):
            s.add_argument("--dry", action="store_true")
            s.add_argument("--threads", type=int, default=None)
        if name == "cells":
            s.add_argument("--device", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args(argv)
    if args.cmd == "models":
        models(args)
        return 0
    return {"preflight": preflight, "cells": cells, "read": read, "show": show}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
