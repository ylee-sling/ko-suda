# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""release.py -- ko-suda's release (``docs/release.md``) in three Hugging Face repositories, each created private
and made public, or not, by the author on the Hub: the model (v1.0's Q4_0 file, the one Stage 2 chose, with its
model card), the dataset (the full run's 24,000 dialogues, v1.0's training corpus, with its dataset card) and a
research archive that stays private.

    python -m ko_suda.release check          --runs RUNS
    python -m ko_suda.release bundle         --runs RUNS --out OUT [--repo ID] [--dataset-repo ID]
    python -m ko_suda.release upload         --runs RUNS --out OUT [--repo ID] [--dataset-repo ID]
    python -m ko_suda.release dataset-scan   --runs RUNS
    python -m ko_suda.release dataset-bundle --runs RUNS --out OUT [--repo ID] [--dataset-repo ID] [--exclude FILE]
    python -m ko_suda.release dataset-upload --runs RUNS --out OUT [--repo ID] [--dataset-repo ID] [--exclude FILE]
    python -m ko_suda.release archive        --runs RUNS [--repo ID]

The repositories' ids: the model's ``--repo`` (by default the token's user and REPO_NAME); the dataset's
``--dataset-repo`` (by default the model's owner and DATASET_NAME); the archive's ``--repo`` (by default the token's
user and ARCHIVE_NAME). Each card links the other repository.

- ``check``: Stage 1's export record (``RUNS/stage1/full/gguf/ko-suda-s1-full-export.json``), Stage 2's files
  (``RUNS/stage2/models.json``) and Stage 2's reading (``RUNS/stage2/stage2.json``) agree on the file: its name
  (RELEASE_FILE), its bytes (RELEASE_BYTES), a SHA-256 that begins with RELEASE_SHA256_PREFIX, Stage 2's verdict go
  and its choice ``q4_0``; and the file on disk has that size and hash.
- ``bundle``: ``OUT`` then holds exactly what the repository holds: the GGUF (a hard link where it can be),
  ``README.md`` (the card: ``release/model_card.md`` filled in), ``NOTICE``, the persona prompts under ``prompts/``
  (no final newline: the template adds the separator) and ``SHA256SUMS``. The card's prompts are
  ``data/probes/persona.json``'s text in ``ko_suda.dialogue.system_text``'s layout: what the model was trained on.
- ``upload``: the bundle, made again for the repository's id, in one commit to a private model repository. It needs
  a token that can write (``HF_TOKEN``, or ``hf auth login``); it creates the repository private if it does not
  exist and refuses one that is public; it then compares every file on the Hub with the bundle (size, and SHA-256
  or git blob id). It never changes a repository's visibility.
- ``dataset-scan``: every user and buddy line of ``RUNS/stage1/full/data/kept.jsonl`` against the guardrail's
  word lists and patterns (``data/guard/lexicon.json``: self-harm, sexual content, slurs, drugs, strong profanity
  and violence, personal data) and further personal-data patterns (``data/release/scan.json``). A report: it prints
  the counts and a few matches by rule, writes every match to ``RUNS/release/dataset-scan.json`` and ``.md``, and
  changes nothing.
- ``dataset-bundle``: ``OUT`` then holds the dataset repository: ``data/train.jsonl`` (the kept dialogues, byte for
  byte, less any dialogue ``--exclude`` lists after the scan's review), ``README.md`` (the dataset card:
  ``release/dataset_card.md`` filled in, with the scan's counts), ``LICENSE`` (Apache-2.0) and ``SHA256SUMS``. It
  needs the scan's report of the same file, and checks the file against Stage 1's build record (its dialogues and
  held-out split) and the patch's record of it.
- ``dataset-upload``: the dataset bundle, made again for the repositories' ids, into a private dataset repository,
  with ``upload``'s checks.
- ``archive`` (optional): the same for the run's records (ARCHIVE: readings, records, the conversations and the
  judge's answers, the adapter, the float file and the kept dialogues) into a private repository that stays so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ko_suda import dialogue
from ko_suda.common import DATA, ROOT, file_sha256, utc_now, write_json

__all__ = ["ARCHIVE", "DATASET_NAME", "RELEASE", "RELEASE_BYTES", "RELEASE_FILE", "RELEASE_SHA256_PREFIX", "archive",
           "archive_files", "bundle", "chosen", "dataset_bundle", "dataset_scan", "dataset_upload", "git_blob_id",
           "main", "prompts", "render_card", "repo_ids", "upload"]

RELEASE = "v1.0"
RELEASE_FILE = "ko-suda-s1-full-Q4_0.gguf"
RELEASE_BYTES = 720_425_632                      # docs/stage1.md and docs/stage2.md, Section 12
RELEASE_SHA256_PREFIX = "15cffc055a1741b6"
CARD = ROOT / "release" / "model_card.md"
DATASET_CARD = ROOT / "release" / "dataset_card.md"
REPO_NAME, DATASET_NAME, ARCHIVE_NAME = "ko-suda-1b-gguf", "ko-suda-banter-24k", "ko-suda-archive"
KEPT = Path("stage1") / "full" / "data" / "kept.jsonl"           # under RUNS: v1.0's training corpus
SCAN_PATTERNS = DATA / "release" / "scan.json"
NOTICE = ("Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms\n\n"
          f"{RELEASE_FILE} is a modified version of Gemma 3 1B (google/gemma-3-1b-it-qat-q4_0-unquantized): "
          "SLING AI Inc. fine-tuned it with LoRA, merged the adapter, converted it to GGUF and quantized it to Q4_0 "
          "(December 2026). Its use is subject to the Gemma Terms of Use, including the use restrictions of its "
          "Section 3.2 and the Gemma Prohibited Use Policy (ai.google.dev/gemma/prohibited_use_policy).\n")
# The run's records worth keeping if the machine's disk goes (archive): runs/-relative patterns (Path.glob).
ARCHIVE = (
    "stage0/models.json", "stage0/stage0.json", "stage0/stage0.md", "stage0/backend.json",
    "stage1/teacher.json", "stage1/backend.json",
    "stage1/pilot/stage1.json", "stage1/pilot/stage1.md",
    "stage1/full/stage1.json", "stage1/full/stage1.md", "stage1/full/eval.json",
    "stage1/full/data/kept.jsonl", "stage1/full/data/selection.json", "stage1/full/sft/sft.json",
    "stage1/full/train/adapter.pt", "stage1/full/train/training.json",
    "stage1/full/gguf/ko-suda-s1-full-export.json", "stage1/full/gguf/ko-suda-s1-full-float.gguf",
    "stage2/models.json", "stage2/stage2.json", "stage2/stage2.md", "stage2/bench.json", "stage2/backend.json",
    "stage2/sealed_access.jsonl", "stage2/blind/*", "stage2/cells/**/conversations.jsonl", "stage2/judge/**/*.jsonl",
    "stage1/patch/stage1.json", "stage1/patch/stage1.md", "stage1/patch/data/selection.json",
    "stage1/patch/diag/diag.json", "stage1/patch/diag/diag.md",
    "stage1_1/stage1_1.json", "stage1_1/stage1_1.md", "stage1_1/models.json", "stage1_1/backend.json",
    "stage1_1/sealed_access.jsonl", "stage1_1/blind/*", "stage1_1/cells/**/conversations.jsonl",
    "stage1_1/judge/**/*.jsonl",
    "release/*.json",
)


def _say(text: str) -> None:
    print(text, flush=True)


# ---------------------------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------------------------

def chosen(runs: Path, verify: bool = True) -> dict[str, Any]:
    """The release's file as Stage 1 exported it and Stage 2 chose it (module docstring): ``{"gguf", "bytes",
    "sha256"}``. SystemExit with the reason if a record is missing or any two disagree."""
    def load(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise SystemExit(f"{path} is missing: the release is read from the runs that chose it")
        return json.loads(path.read_text())

    exported = load(runs / "stage1" / "full" / "gguf" / "ko-suda-s1-full-export.json")["files"]["q4_0"]
    arm = load(runs / "stage2" / "models.json")["arms"]["q4_0"]
    gates = load(runs / "stage2" / "stage2.json")["gates"]
    path, digest = Path(exported["gguf"]), exported["sha256"]
    problems = []
    if path.name != RELEASE_FILE:
        problems.append(f"Stage 1 exported {path.name}, not {RELEASE_FILE}")
    if exported["bytes"] != RELEASE_BYTES or not digest.startswith(RELEASE_SHA256_PREFIX):
        problems.append(f"Stage 1's record says {exported['bytes']:,} bytes, sha256 {digest[:16]}: the release is "
                        f"{RELEASE_BYTES:,} bytes, sha256 {RELEASE_SHA256_PREFIX}")
    if arm["sha256"] != digest:
        problems.append(f"Stage 2's q4_0 file has sha256 {arm['sha256'][:16]}, not Stage 1's {digest[:16]}")
    if (gates.get("verdict"), gates.get("choice")) != ("go", "q4_0"):
        problems.append(f"Stage 2's reading is {gates.get('verdict')} with the choice {gates.get('choice')}, "
                        "not go with q4_0")
    if problems:
        raise SystemExit("the release's file is not the one chosen: " + "; ".join(problems))
    if verify:
        if not path.exists() or path.stat().st_size != RELEASE_BYTES:
            raise SystemExit(f"{path} is missing or not {RELEASE_BYTES:,} bytes")
        found = file_sha256(path)
        if found != digest:
            raise SystemExit(f"{path} has sha256 {found}, not the {digest} Stage 1 recorded")
    return {"gguf": path, "bytes": exported["bytes"], "sha256": digest}


# ---------------------------------------------------------------------------------------------
# The card and the bundle
# ---------------------------------------------------------------------------------------------

def _card_data() -> dict[str, Any]:
    return json.loads((DATA / "release" / "card.json").read_text(encoding="utf-8"))


def prompts() -> dict[str, str]:
    """The persona prompts of the bundle, as trained (``ko_suda.dialogue.system_text``), by their paths."""
    persona = json.loads((DATA / "probes" / "persona.json").read_text(encoding="utf-8"))
    facts = _card_data()["memory_facts"]
    return {"prompts/system_banmal.txt": dialogue.system_text(persona["banmal"]),
            "prompts/system_jondaemal.txt": dialogue.system_text(persona["jondaemal"]),
            "prompts/system_banmal_memory_example.txt": dialogue.system_text(persona["banmal"], facts)}


def _table(rows: Sequence[tuple[str, str, int, str]]) -> str:
    lines = ["| File | What | Bytes | SHA-256 |", "|---|---|---|---|"]
    lines += [f"| `{path}` | {what} | {size:,} | `{digest}` |" for path, what, size, digest in rows]
    return "\n".join(lines)


def _fill(template: Path, fields: Mapping[str, str]) -> str:
    """``template`` with every ``{{FIELD}}`` filled in; SystemExit if one is left."""
    text = template.read_text(encoding="utf-8")
    for key, value in fields.items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise SystemExit(f"{template} has a field this module does not fill: {text[text.index('{{'):][:40]}")
    return text


def repo_ids(user: str, repo: str | None = None, dataset_repo: str | None = None) -> tuple[str, str]:
    """The model's and the dataset's repository ids: ``repo`` or the user's REPO_NAME; ``dataset_repo`` or the
    model's owner's DATASET_NAME."""
    model = repo or f"{user}/{REPO_NAME}"
    return model, dataset_repo or f"{model.split('/', 1)[0]}/{DATASET_NAME}"


def render_card(repo: str, sha256: str, files: Sequence[tuple[str, str, int, str]],
                template: Path = CARD, dataset_repo: str | None = None) -> str:
    """The model card: ``template`` with its fields filled in; SystemExit if one is left."""
    persona = json.loads((DATA / "probes" / "persona.json").read_text(encoding="utf-8"))
    texts = prompts()
    fields = {"REPO": repo, "DATASET_REPO": dataset_repo or repo_ids("", repo)[1],
              "FILE": RELEASE_FILE, "BYTES": f"{RELEASE_BYTES:,}", "SHA256": sha256,
              "FILE_TABLE": _table(files),
              "PERSONA_BANMAL": texts["prompts/system_banmal.txt"],
              "PERSONA_JONDAEMAL": texts["prompts/system_jondaemal.txt"],
              "MEMORY_EXAMPLE": texts["prompts/system_banmal_memory_example.txt"],
              "PERSONA_BANMAL_JSON": json.dumps(persona["banmal"], ensure_ascii=False)[1:-1],
              "USER_EXAMPLE_JSON": json.dumps(_card_data()["user_example"], ensure_ascii=False)[1:-1]}
    return _fill(template, fields)


def _place(source: Path, target: Path, digest: str) -> None:
    """``target`` is ``source``'s bytes: a hard link where the file system allows one, else a copy, checked."""
    if target.exists():
        if os.path.samefile(source, target) or file_sha256(target) == digest:
            return
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)
        if file_sha256(target) != digest:
            raise SystemExit(f"the copy {target} does not have {source}'s hash") from None


def bundle(runs: Path, out: Path, repo: str, dataset_repo: str | None = None) -> dict[str, Any]:
    """``out`` as the repository will hold it (module docstring); returns what it holds and the hashes."""
    found = chosen(runs)
    out.mkdir(parents=True, exist_ok=True)
    _place(found["gguf"], out / RELEASE_FILE, found["sha256"])
    texts = {**prompts(), "NOTICE": NOTICE}
    for path, text in texts.items():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_text(text, encoding="utf-8")
    what = {RELEASE_FILE: "the model (Q4_0)", "NOTICE": "the Gemma notice",
            "prompts/system_banmal.txt": "the banmal persona", "prompts/system_jondaemal.txt": "the jondaemal persona",
            "prompts/system_banmal_memory_example.txt": "the banmal persona with a memory slot"}
    sums = {RELEASE_FILE: found["sha256"], **{path: hashlib.sha256(text.encode("utf-8")).hexdigest()
                                              for path, text in texts.items()}}
    rows = [(path, what[path], (out / path).stat().st_size, sums[path]) for path in sorted(sums)]
    (out / "SHA256SUMS").write_text("".join(f"{sums[path]}  {path}\n" for path in sorted(sums)), encoding="utf-8")
    (out / "README.md").write_text(render_card(repo, found["sha256"], rows, dataset_repo=dataset_repo),
                                   encoding="utf-8")
    _only(out, {*sums, "SHA256SUMS", "README.md"})
    return {"out": str(out), "repo": repo, "sha256": found["sha256"], "files": sorted([*sums, "SHA256SUMS",
                                                                                      "README.md"])}


def _only(out: Path, files: set[str]) -> None:
    """SystemExit if ``out`` holds a file that is not one of ``files``."""
    extra = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and str(p.relative_to(out))
                   not in files)
    if extra:
        raise SystemExit(f"{out} holds files the release does not: {', '.join(extra)} (remove them)")


# ---------------------------------------------------------------------------------------------
# The Hub
# ---------------------------------------------------------------------------------------------

def git_blob_id(data: bytes) -> str:
    """git's object id of a file's bytes (what the Hub gives for a file it keeps in git, not in LFS)."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def _api(api: Any = None) -> Any:
    if api is not None:
        return api
    from huggingface_hub import HfApi

    return HfApi()


def _writer(api: Any) -> str:
    """The token's user; SystemExit if there is no token or it can only read."""
    try:
        who = api.whoami()
    except Exception as error:                     # noqa: BLE001 (any failure is reported the same way)
        raise SystemExit(f"no usable Hugging Face token ({error}): export HF_TOKEN with a write token, or run "
                         "hf auth login") from None
    role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
    if role == "read":
        raise SystemExit(f"the token of {who['name']} can only read: use a token with write access")
    if role == "fineGrained":
        _say("  token: fine-grained; it needs write access to the repository's namespace")
    return str(who["name"])


def _private_repo(api: Any, repo: str, repo_type: str = "model") -> None:
    """The repository exists and is private: created private if it did not exist; SystemExit if it is public."""
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    if not getattr(api.repo_info(repo, repo_type=repo_type), "private", False):
        raise SystemExit(f"{repo} exists and is public: this tool uploads into a private repository only (make it "
                         "private on the Hub, or set another name)")


def _commit(api: Any, repo: str, files: Mapping[str, Path], message: str, repo_type: str = "model") -> str:
    from huggingface_hub import CommitOperationAdd

    operations = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(local)) for path, local in files.items()]
    info = api.create_commit(repo_id=repo, repo_type=repo_type, operations=operations, commit_message=message)
    return str(getattr(info, "oid", "") or "")


def _verify_remote(api: Any, repo: str, files: Mapping[str, Path], repo_type: str = "model"
                   ) -> list[dict[str, Any]]:
    """Every file on the Hub against its local bytes; SystemExit naming those that differ or are missing. A file in
    LFS is checked by the SHA-256 the Hub lists; one the Hub lists by its Xet hash alone is read back and hashed;
    a small file in git, by its git blob id (a hash of its bytes)."""
    remote = {item.path: item for item in api.get_paths_info(repo, list(files), repo_type=repo_type)}
    checked, bad = [], []
    for path, local in files.items():
        item, size = remote.get(path), local.stat().st_size
        if item is None:
            bad.append(f"{path}: not on the Hub")
            continue
        lfs, xet = getattr(item, "lfs", None), getattr(item, "xet_hash", None)
        if lfs is not None:
            same, how = item.size == size and lfs.sha256 == file_sha256(local), "sha256"
        elif xet:
            fetched = Path(api.hf_hub_download(repo_id=repo, filename=path, repo_type=repo_type))
            same, how = item.size == size and file_sha256(fetched) == file_sha256(local), "sha256 (read back)"
        else:
            same, how = item.size == size and item.blob_id == git_blob_id(local.read_bytes()), "git blob id"
        checked.append({"path": path, "bytes": size, "checked_by": how, "same": same})
        if not same:
            bad.append(f"{path}: differs from the local file ({how})")
    if bad:
        raise SystemExit(f"{repo} on the Hub does not hold the files uploaded: " + "; ".join(bad))
    return checked


def upload(runs: Path, out: Path, repo: str | None = None, api: Any = None, dataset_repo: str | None = None
           ) -> dict[str, Any]:
    """The bundle into a private model repository (module docstring); returns the record it writes."""
    api = _api(api)
    repo, dataset_repo = repo_ids(_writer(api), repo, dataset_repo)
    made = bundle(runs, out, repo, dataset_repo)
    _say(f"  bundle: {out} for {repo} (its dataset {dataset_repo}): " + ", ".join(made["files"]))
    _private_repo(api, repo)
    files = {path: out / path for path in made["files"]}
    commit = _commit(api, repo, files, f"ko-suda {RELEASE}: the Q4_0 GGUF, its model card, NOTICE and prompts")
    checked = _verify_remote(api, repo, files)
    record = {"release": RELEASE, "repo": repo, "url": f"https://huggingface.co/{repo}", "private": True,
              "commit": commit, "sha256": made["sha256"], "files": checked, "uploaded": utc_now()}
    write_json(runs / "release" / f"{RELEASE}-upload.json", record)
    return record


# ---------------------------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------------------------

def _scanner() -> tuple[Any, list[dict[str, Any]], str]:
    """The guardrail, the further patterns, and a fingerprint of both (what a scan's report is checked against)."""
    from ko_suda.guard.gate import Guard

    guard = Guard()
    extra = json.loads(SCAN_PATTERNS.read_text(encoding="utf-8"))["patterns"]
    patterns = [{"id": x["id"], "tier": "pii", "what": x["what"], "regex": re.compile(x["pattern"])} for x in extra]
    lexicon = DATA / "guard" / "lexicon.json"
    fingerprint = hashlib.sha256(lexicon.read_bytes() + b"\x00" + SCAN_PATTERNS.read_bytes()).hexdigest()
    return guard, patterns, fingerprint


def _rules(guard: Any, patterns: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """Every rule the scan reads, in order: its tier and what it looks for (``scan.json``'s words for the
    guardrail's rules, else its tier's)."""
    said = json.loads(SCAN_PATTERNS.read_text(encoding="utf-8")).get("guard_rules", {})
    rules = {r["id"]: {"tier": r["tier"], "what": said.get(r["id"], guard.tiers[r["tier"]]["what"])}
             for r in [*guard.rules, *guard.patterns]}
    rules.update({p["id"]: {"tier": "pii", "what": p["what"]} for p in patterns})
    return rules


def _line_hits(guard: Any, patterns: Sequence[Mapping[str, Any]], text: str) -> list[str]:
    from ko_suda.guard.normalize import views

    surface = views(text)[0]
    return [h["id"] for h in guard.scan(text)] + [p["id"] for p in patterns if p["regex"].search(surface)]


def dataset_scan(runs: Path, samples: int = 3) -> dict[str, Any]:
    """The pre-release scan (module docstring): writes ``RUNS/release/dataset-scan.json`` (every match) and ``.md``
    (the counts and up to 20 matches a rule), prints the counts and ``samples`` matches a rule, and returns the
    report. Nothing is changed."""
    source = runs / KEPT
    if not source.exists():
        raise SystemExit(f"{source} is missing: the dataset is the full run's kept dialogues")
    guard, patterns, fingerprint = _scanner()
    rules = _rules(guard, patterns)
    hits: list[dict[str, Any]] = []
    dialogues = lines = 0
    with open(source, encoding="utf-8") as handle:
        for raw in handle:
            record = json.loads(raw)
            dialogues += 1
            for turn, pair in enumerate(record["pairs"], start=1):
                for speaker in ("user", "buddy"):
                    lines += 1
                    for rule in _line_hits(guard, patterns, pair[speaker]):
                        hits.append({"number": record["number"], "turn": turn, "speaker": speaker, "rule": rule,
                                     "tier": rules[rule]["tier"], "text": pair[speaker]})
            if dialogues % 5_000 == 0:
                _say(f"  dataset-scan: {dialogues:,} dialogues read")
    said = json.loads(SCAN_PATTERNS.read_text(encoding="utf-8"))["tiers"]
    tiers = {}
    for tier, what in said.items():                                # lines and dialogues, a line counted once a tier
        hit = {(h["number"], h["turn"], h["speaker"]) for h in hits if h["tier"] == tier}
        tiers[tier] = {"what": what, "user": sum(s == "user" for _, _, s in hit),
                       "buddy": sum(s == "buddy" for _, _, s in hit), "dialogues": len({n for n, _, _ in hit})}
    counts = {rule: {**meta, "user": 0, "buddy": 0, "dialogues": 0} for rule, meta in rules.items()}
    seen: dict[str, set[int]] = {rule: set() for rule in rules}
    for hit in hits:
        counts[hit["rule"]][hit["speaker"]] += 1
        seen[hit["rule"]].add(hit["number"])
    for rule in rules:
        counts[rule]["dialogues"] = len(seen[rule])
    report = {"source": str(source), "source_sha256": file_sha256(source), "fingerprint": fingerprint,
              "guard_version": guard.version, "patterns_version": json.loads(SCAN_PATTERNS.read_text())["version"],
              "dialogues": dialogues, "lines": lines, "lines_hit": len({(h["number"], h["turn"], h["speaker"])
                                                                         for h in hits}),
              "dialogues_hit": len({h["number"] for h in hits}), "tiers": tiers, "rules": counts, "hits": hits,
              "scanned": utc_now()}
    write_json(runs / "release" / "dataset-scan.json", report)
    (runs / "release" / "dataset-scan.md").write_text(_scan_markdown(report, 20), encoding="utf-8")
    _say(_scan_markdown(report, samples))
    return report


def _scan_table(report: Mapping[str, Any]) -> str:
    """The scan's counts by tier (a line counted once a tier), then by rule."""
    lines = ["| Tier | What | User lines | Buddy lines | Dialogues |", "|---|---|---|---|---|"]
    lines += [f"| {tier} | {c['what']} | {c['user']:,} | {c['buddy']:,} | {c['dialogues']:,} |"
              for tier, c in report["tiers"].items()]
    lines += ["", "| Rule | Tier | What | User lines | Buddy lines | Dialogues |", "|---|---|---|---|---|---|"]
    lines += [f"| `{rule}` | {c['tier']} | {c['what']} | {c['user']:,} | {c['buddy']:,} | {c['dialogues']:,} |"
              for rule, c in report["rules"].items()]
    return "\n".join(lines)


def _scan_markdown(report: Mapping[str, Any], samples: int) -> str:
    """The scan's counts and up to ``samples`` matches a rule that hit."""
    out = [f"# Pre-release scan of {report['source']}", "",
           f"{report['dialogues']:,} dialogues, {report['lines']:,} lines (sha256 {report['source_sha256'][:16]}); "
           f"guardrail lexicon {report['guard_version']}, further patterns {report['patterns_version']}. "
           f"{report['lines_hit']:,} lines in {report['dialogues_hit']:,} dialogues matched a rule. A report: "
           "nothing was changed.", "", _scan_table(report), ""]
    for rule in report["rules"]:
        found = [h for h in report["hits"] if h["rule"] == rule]
        if not found:
            continue
        out += [f"## `{rule}`: {len(found):,} line{'s' if len(found) != 1 else ''}"
                + (f", the first {samples}" if len(found) > samples else ""), ""]
        out += [f"- {h['number']} turn {h['turn']} {h['speaker']}: {h['text']}" for h in found[:samples]] + [""]
    return "\n".join(out)


def _corpus(runs: Path, exclude: Path | None) -> tuple[list[bytes], list[dict[str, Any]], list[int]]:
    """The kept dialogues' lines as bytes and as records, less those ``exclude`` lists (one number a line, ``#``
    comments); and the numbers left out. SystemExit for a listed number that is not in the corpus."""
    raw = (runs / KEPT).read_bytes().splitlines(keepends=True)
    records = [json.loads(line) for line in raw]
    numbers = {record["number"] for record in records}
    listed: list[int] = []
    if exclude is not None:
        for line in exclude.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                listed.append(int(line))
        missing = sorted(set(listed) - numbers)
        if missing:
            raise SystemExit(f"{exclude} lists numbers that are not in the corpus: {missing[:10]}")
    drop = set(listed)
    keep = [i for i, record in enumerate(records) if record["number"] not in drop]
    return [raw[i] for i in keep], [records[i] for i in keep], sorted(drop)


def _corpus_checks(runs: Path, records: Sequence[Mapping[str, Any]], digest: str) -> list[str]:
    """The corpus against Stage 1's build record (its dialogues and held-out split) and the patch's record of the
    file; SystemExit if one disagrees. Returns what was checked."""
    from ko_suda.sft import is_heldout

    checked = []
    built = runs / "stage1" / "full" / "sft" / "sft.json"
    if built.exists():
        info = json.loads(built.read_text())
        heldout = sum(is_heldout(int(r["number"]), info.get("heldout_per_mille", 30)) for r in records)
        found = (len(records), len(records) - heldout, heldout)
        recorded = (info["dialogues"], info["train"]["dialogues"], info["heldout"]["dialogues"])
        if found[0] != recorded[0] or (info.get("too_long", 0) == 0 and found != recorded):
            raise SystemExit(f"{built} records {recorded} dialogues (all, trained, held out), the corpus gives {found}: "
                             "it is not the file v1.0 was built from")
        checked.append(f"Stage 1's build record: {found[0]:,} dialogues, {found[2]:,} held out")
    selection = runs / "stage1" / "patch" / "data" / "selection.json"
    if selection.exists():
        recorded_sha = json.loads(selection.read_text()).get("source_sha256")
        if recorded_sha and recorded_sha != digest:
            raise SystemExit(f"{selection} read a kept file with sha256 {recorded_sha[:16]}, not {digest[:16]}")
        checked.append("the patch's record of the file's hash")
    return checked


SPEC_FIELDS = ("id", "number", "stream", "register", "group", "topic", "twist", "archetype", "mood", "turns", "facts",
               "moves", "wrap", "english")


def _schema(records: Sequence[Mapping[str, Any]]) -> None:
    """SystemExit unless every record is as the dataset card's schema says: its fields, their types, the marks 1 to
    5, the numbers unique and increasing."""
    previous = -1
    for r in records:
        spec, pairs, judge = r.get("spec") or {}, r.get("pairs") or [], r.get("judge") or {}
        ok = (set(r) == {"number", "spec", "pairs", "judge"} and isinstance(r["number"], int) and r["number"] > previous
              and set(spec) == set(SPEC_FIELDS) and spec["number"] == r["number"] and spec["stream"] == "train"
              and spec["register"] in ("banmal", "jondaemal") and isinstance(spec["turns"], int)
              and isinstance(spec["facts"], list) and all(isinstance(f, str) for f in spec["facts"])
              and isinstance(spec["moves"], list) and len(spec["moves"]) == 2
              and isinstance(spec["wrap"], bool) and isinstance(spec["english"], bool)
              and isinstance(pairs, list) and len(pairs) > 0
              and all(set(p) == {"user", "buddy"} and all(isinstance(v, str) for v in p.values()) for p in pairs)
              and list(judge) == list(dialogue.JUDGE_KEYS)
              and all(isinstance(v, int) and 1 <= v <= 5 for v in judge.values()))
        if not ok:
            raise SystemExit(f"dialogue {r.get('number')} (after {previous}) is not as the dataset card's schema says "
                             "(release/dataset_card.md): the card would misdescribe the file")
        previous = r["number"]


def _size_category(n: int) -> str:
    for limit, name in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"), (1_000_000, "100K<n<1M")):
        if n < limit:
            return name
    return "n>1M"


def _stats(records: Sequence[Mapping[str, Any]]) -> tuple[str, int]:
    """The dataset card's table of contents, *measured* on the file; and its held-out count."""
    from ko_suda.sft import is_heldout

    n = len(records)
    turns = [len(r["pairs"]) for r in records]
    banmal = sum(r["spec"]["register"] == "banmal" for r in records)
    memory = sum(bool(r["spec"]["facts"]) for r in records)
    heldout = sum(is_heldout(int(r["number"])) for r in records)
    rows = [("Dialogues", f"{n:,}"),
            ("Turns (a user line and the buddy's reply)", f"{sum(turns):,}: {min(turns)} to {max(turns)} a dialogue, "
                                                         f"{sum(turns) / n:.2f} on average"),
            ("Banmal / jondaemal", f"{banmal:,} ({100 * banmal / n:.1f}%) / {n - banmal:,} ({100 * (n - banmal) / n:.1f}%)"),
            ("With remembered facts", f"{memory:,} ({100 * memory / n:.1f}%)")]
    return "\n".join(["| | |", "|---|---|", *[f"| {a} | {b} |" for a, b in rows]]), heldout


def dataset_bundle(runs: Path, out: Path, dataset_repo: str, model_repo: str, exclude: Path | None = None
                   ) -> dict[str, Any]:
    """``out`` as the dataset repository will hold it (module docstring); returns what it holds and the hashes."""
    from ko_suda.callbacks import overlap
    from ko_suda.sft import WINDOW

    source = runs / KEPT
    if not source.exists():
        raise SystemExit(f"{source} is missing: the dataset is the full run's kept dialogues")
    digest = file_sha256(source)
    report_path = runs / "release" / "dataset-scan.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    if (report.get("source_sha256"), report.get("fingerprint")) != (digest, _scanner()[2]):
        raise SystemExit("the scan's report is missing or is not of this file and these lists: run dataset-scan, and "
                         "read it, first")
    whole = _corpus(runs, None)[1]
    _schema(whole)
    checked = _corpus_checks(runs, whole, digest)
    lines, records, dropped = _corpus(runs, exclude)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "train.jsonl").write_bytes(b"".join(lines))
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    data_sha = file_sha256(out / "data" / "train.jsonl")
    if not dropped and data_sha != digest:
        raise SystemExit("data/train.jsonl is not the kept file byte for byte")
    shared = overlap(records)
    if not shared.get("found"):
        raise SystemExit(f"{shared['index']} is missing: the card cannot say whether the file shares a line with v2")
    persona = json.loads((DATA / "probes" / "persona.json").read_text(encoding="utf-8"))
    bank = dialogue.load_bank()
    stats, heldout = _stats(records)
    n = len(records)
    if dropped:
        exact = (f"That corpus held {n + len(dropped):,} dialogues: {len(dropped)} were removed after the pre-release "
                 f"review (listed below), and the corpus as trained has the SHA-256 `{digest}`.")
        excluded = (f"## Removed after review\n\n{len(dropped)} dialogues, by number: "
                    + ", ".join(str(x) for x in dropped) + ". The scan's counts above are of the corpus before they "
                    "were removed.")
    else:
        exact = f"`data/train.jsonl` is that corpus byte for byte (SHA-256 `{digest}`)."
        excluded = ""
    if shared.get("dialogues"):
        numbers = shared["dialogues"]
        lines_shared = len(shared.get("shared", []))
        overlap_text = (f"{lines_shared} distinct line{'s' if lines_shared != 1 else ''}, in {len(numbers)} "
                        f"dialogue{'s' if len(numbers) != 1 else ''} (number{'s' if len(numbers) != 1 else ''} "
                        f"{', '.join(map(str, numbers))}), {'are' if lines_shared != 1 else 'is'} also in a test "
                        "suite the developers wrote after this corpus (the second held-out suite of ko-suda's Stage "
                        "1.1), matched by hashes of their normalized text. They stay in the file, since ko-suda v1.0 "
                        "was trained on them; that suite has since been used once and retired.")
    else:
        overlap_text = "No line of this file is in the developers' later held-out test suite."
    turns = [len(r["pairs"]) for r in records]
    fields = {"SIZE_CATEGORY": _size_category(n), "DIALOGUES": f"{n:,}", "MODEL_REPO": model_repo,
              "TURNS": f"{min(turns)} to {max(turns)}" if min(turns) != max(turns) else str(min(turns)),
              "DATASET_REPO": dataset_repo, "EXACT": exact, "STATS": stats, "HELDOUT": f"{heldout:,}",
              "OVERLAP": overlap_text, "GROUPS": ", ".join(f"`{g}`" for g in bank["topics"]),
              "MOVES": ", ".join(f"`{m}`" for m in bank["moves"]),
              "PERSONA_BANMAL": dialogue.system_text(persona["banmal"]),
              "PERSONA_JONDAEMAL": dialogue.system_text(persona["jondaemal"]),
              "GUARD_VERSION": report["guard_version"], "SCAN_TABLE": _scan_table(report), "EXCLUDED": excluded,
              "TURNS_ASKED": f"{dialogue.MIN_TURNS} to {dialogue.MAX_TURNS}", "MEMORY_HEADER": dialogue.MEMORY_HEADER,
              "WINDOW": f"{WINDOW[0]} to {WINDOW[1]}",
              "JUDGE_MINIMUM": ", ".join(str(dialogue.JUDGE_MINIMUM[k]) for k in dialogue.JUDGE_KEYS[:-1])
              + f" and {dialogue.JUDGE_MINIMUM[dialogue.JUDGE_KEYS[-1]]}"}
    card = re.sub(r"\n{3,}", "\n\n", _fill(DATASET_CARD, fields))       # an empty section leaves no gap
    (out / "README.md").write_text(card, encoding="utf-8")
    sums = {"LICENSE": file_sha256(out / "LICENSE"), "data/train.jsonl": data_sha}
    (out / "SHA256SUMS").write_text("".join(f"{sums[p]}  {p}\n" for p in sorted(sums)), encoding="utf-8")
    _only(out, {*sums, "SHA256SUMS", "README.md"})
    return {"out": str(out), "repo": dataset_repo, "model_repo": model_repo, "dialogues": n, "excluded": dropped,
            "kept_sha256": digest, "sha256": data_sha, "checked": checked,
            "files": sorted([*sums, "SHA256SUMS", "README.md"])}


def dataset_upload(runs: Path, out: Path, repo: str | None = None, dataset_repo: str | None = None,
                   exclude: Path | None = None, api: Any = None) -> dict[str, Any]:
    """The dataset bundle, made again for the repositories' ids, into a private dataset repository, every file
    checked on the Hub (``upload``'s guards); returns the record it writes."""
    api = _api(api)
    repo, dataset_repo = repo_ids(_writer(api), repo, dataset_repo)
    made = dataset_bundle(runs, out, dataset_repo, repo, exclude)
    _say(f"  dataset-bundle: {out} for {dataset_repo} (its model {repo}): " + ", ".join(made["files"]))
    _private_repo(api, dataset_repo, "dataset")
    files = {path: out / path for path in made["files"]}
    commit = _commit(api, dataset_repo, files, f"ko-suda-banter-24k {RELEASE}: ko-suda v1.0's training dialogues",
                     "dataset")
    checked = _verify_remote(api, dataset_repo, files, "dataset")
    record = {"release": RELEASE, "repo": dataset_repo, "url": f"https://huggingface.co/datasets/{dataset_repo}",
              "private": True, "commit": commit, "dialogues": made["dialogues"], "excluded": made["excluded"],
              "sha256": made["sha256"], "files": checked, "uploaded": utc_now()}
    write_json(runs / "release" / f"dataset-{RELEASE}-upload.json", record)
    return record


def archive_files(runs: Path) -> dict[str, Path]:
    """ARCHIVE's files that exist, by their path under ``runs``."""
    found: dict[str, Path] = {}
    for pattern in ARCHIVE:
        for path in sorted(runs.glob(pattern)):
            if path.is_file():
                found[str(path.relative_to(runs))] = path
    return found


def archive(runs: Path, repo: str | None = None, api: Any = None) -> dict[str, Any]:
    """ARCHIVE's files into a second private repository (module docstring)."""
    api = _api(api)
    user = _writer(api)
    repo = repo or f"{user}/{ARCHIVE_NAME}"
    files = archive_files(runs)
    if not files:
        raise SystemExit(f"none of the archive's files is under {runs}")
    total = sum(path.stat().st_size for path in files.values())
    _say(f"  archive: {len(files)} files, {total / 1e9:.2f} GB, into {repo}")
    _private_repo(api, repo)
    commit = _commit(api, repo, files, f"ko-suda: the runs' records at release {RELEASE}")
    checked = _verify_remote(api, repo, files)
    record = {"repo": repo, "url": f"https://huggingface.co/{repo}", "private": True, "commit": commit,
              "files": len(checked), "bytes": total, "archived": utc_now()}
    write_json(runs / "release" / "archive.json", record)
    return record


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("check", "bundle", "upload", "dataset-scan", "dataset-bundle", "dataset-upload", "archive"):
        s = sub.add_parser(name)
        s.add_argument("--runs", type=Path, default=ROOT / "runs")
        if name in ("bundle", "upload"):
            s.add_argument("--out", type=Path, default=ROOT / "runs" / "release" / RELEASE)
        if name in ("dataset-bundle", "dataset-upload"):
            s.add_argument("--out", type=Path, default=ROOT / "runs" / "release" / f"dataset-{RELEASE}")
            s.add_argument("--exclude", type=Path, default=None,
                           help="a file of dialogue numbers to leave out, after the scan's review")
        if name in ("bundle", "upload", "dataset-bundle", "dataset-upload", "archive"):
            s.add_argument("--repo", default=None, help="owner/name (default: the token's user and "
                                                        f"{ARCHIVE_NAME if name == 'archive' else REPO_NAME})")
        if name in ("bundle", "upload", "dataset-bundle", "dataset-upload"):
            s.add_argument("--dataset-repo", default=None,
                           help=f"owner/name (default: the model repository's owner and {DATASET_NAME})")
    args = parser.parse_args(argv)
    if args.cmd == "check":
        found = chosen(args.runs)
        _say(f"  check: {found['gguf']} is the release: {found['bytes']:,} bytes, sha256 {found['sha256']}, "
             "the file Stage 1 exported and Stage 2 chose")
    elif args.cmd == "bundle":
        repo, dataset_repo = repo_ids("<user>", args.repo, args.dataset_repo)
        made = bundle(args.runs, args.out, repo, dataset_repo)
        _say(f"  bundle: {args.out}: " + ", ".join(made["files"]) + f"; sha256 {made['sha256']}. Read README.md "
             "before uploading")
    elif args.cmd == "upload":
        record = upload(args.runs, args.out, args.repo, dataset_repo=args.dataset_repo)
        _say(f"  upload: {record['url']} (private), commit {record['commit'][:12]}; every file checked on the Hub. "
             "Review it there, and make it public on its Settings page when ready")
    elif args.cmd == "dataset-scan":
        report = dataset_scan(args.runs)
        _say(f"  dataset-scan: {report['lines_hit']:,} lines in {report['dialogues_hit']:,} of {report['dialogues']:,} "
             f"dialogues matched a rule; every match in {args.runs / 'release' / 'dataset-scan.md'}. Nothing changed")
    elif args.cmd == "dataset-bundle":
        repo, dataset_repo = repo_ids("<user>", args.repo, args.dataset_repo)
        made = dataset_bundle(args.runs, args.out, dataset_repo, repo, args.exclude)
        _say(f"  dataset-bundle: {args.out}: " + ", ".join(made["files"]) + f"; {made['dialogues']:,} dialogues, "
             f"{len(made['excluded'])} left out; checked: " + "; ".join(made["checked"] or ["nothing more"])
             + ". Read README.md before uploading")
    elif args.cmd == "dataset-upload":
        record = dataset_upload(args.runs, args.out, args.repo, args.dataset_repo, args.exclude)
        _say(f"  dataset-upload: {record['url']} (private), commit {record['commit'][:12]}; every file checked on "
             "the Hub. Review it there, and make it public on its Settings page when ready")
    else:
        record = archive(args.runs, args.repo)
        _say(f"  archive: {record['url']} (private), {record['files']} files checked on the Hub")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
