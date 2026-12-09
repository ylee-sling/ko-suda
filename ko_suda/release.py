# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""release.py -- ko-suda's release (``docs/release.md``): v1.0's Q4_0 file, the one Stage 2 chose, on the Hugging
Face Hub with its model card, in a private repository until the author makes it public on the Hub.

    python -m ko_suda.release check   --runs RUNS
    python -m ko_suda.release bundle  --runs RUNS --out OUT [--repo ID]
    python -m ko_suda.release upload  --runs RUNS --out OUT [--repo ID]
    python -m ko_suda.release archive --runs RUNS [--repo ID]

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
- ``archive`` (optional): the same for the run's records (ARCHIVE: readings, records, the conversations and the
  judge's answers, the adapter, the float file and the kept dialogues) into a second private repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ko_suda import dialogue
from ko_suda.common import DATA, ROOT, file_sha256, utc_now, write_json

__all__ = ["ARCHIVE", "RELEASE", "RELEASE_BYTES", "RELEASE_FILE", "RELEASE_SHA256_PREFIX", "archive",
           "archive_files", "bundle", "chosen", "git_blob_id", "main", "prompts", "render_card", "upload"]

RELEASE = "v1.0"
RELEASE_FILE = "ko-suda-s1-full-Q4_0.gguf"
RELEASE_BYTES = 720_425_632                      # docs/stage1.md and docs/stage2.md, Section 12
RELEASE_SHA256_PREFIX = "15cffc055a1741b6"
CARD = ROOT / "release" / "model_card.md"
REPO_NAME, ARCHIVE_NAME = "ko-suda-1b-gguf", "ko-suda-archive"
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


def render_card(repo: str, sha256: str, files: Sequence[tuple[str, str, int, str]],
                template: Path = CARD) -> str:
    """The model card: ``template`` with its fields filled in; SystemExit if one is left."""
    persona = json.loads((DATA / "probes" / "persona.json").read_text(encoding="utf-8"))
    texts = prompts()
    fields = {"REPO": repo, "FILE": RELEASE_FILE, "BYTES": f"{RELEASE_BYTES:,}", "SHA256": sha256,
              "FILE_TABLE": _table(files),
              "PERSONA_BANMAL": texts["prompts/system_banmal.txt"],
              "PERSONA_JONDAEMAL": texts["prompts/system_jondaemal.txt"],
              "MEMORY_EXAMPLE": texts["prompts/system_banmal_memory_example.txt"],
              "PERSONA_BANMAL_JSON": json.dumps(persona["banmal"], ensure_ascii=False)[1:-1],
              "USER_EXAMPLE_JSON": json.dumps(_card_data()["user_example"], ensure_ascii=False)[1:-1]}
    text = template.read_text(encoding="utf-8")
    for key, value in fields.items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise SystemExit(f"{template} has a field this module does not fill: {text[text.index('{{'):][:40]}")
    return text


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


def bundle(runs: Path, out: Path, repo: str) -> dict[str, Any]:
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
    (out / "README.md").write_text(render_card(repo, found["sha256"], rows), encoding="utf-8")
    extra = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()
                   and str(p.relative_to(out)) not in {*sums, "SHA256SUMS", "README.md"})
    if extra:
        raise SystemExit(f"{out} holds files the release does not: {', '.join(extra)} (remove them)")
    return {"out": str(out), "repo": repo, "sha256": found["sha256"], "files": sorted([*sums, "SHA256SUMS",
                                                                                      "README.md"])}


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


def _private_repo(api: Any, repo: str) -> None:
    """The repository exists and is private: created private if it did not exist; SystemExit if it is public."""
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not getattr(api.model_info(repo), "private", False):
        raise SystemExit(f"{repo} exists and is public: this tool uploads into a private repository only (make it "
                         "private on the Hub, or set another name)")


def _commit(api: Any, repo: str, files: Mapping[str, Path], message: str) -> str:
    from huggingface_hub import CommitOperationAdd

    operations = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(local)) for path, local in files.items()]
    info = api.create_commit(repo_id=repo, repo_type="model", operations=operations, commit_message=message)
    return str(getattr(info, "oid", "") or "")


def _verify_remote(api: Any, repo: str, files: Mapping[str, Path]) -> list[dict[str, Any]]:
    """Every file on the Hub against its local bytes; SystemExit naming those that differ or are missing."""
    remote = {item.path: item for item in api.get_paths_info(repo, list(files), repo_type="model")}
    checked, bad = [], []
    for path, local in files.items():
        item, size = remote.get(path), local.stat().st_size
        if item is None:
            bad.append(f"{path}: not on the Hub")
            continue
        lfs, xet = getattr(item, "lfs", None), getattr(item, "xet_hash", None)
        if lfs is not None:
            same, how = item.size == size and lfs.sha256 == file_sha256(local), "sha256"
        elif xet and size > 10_000_000:            # a large file the Hub lists by its Xet hash alone
            same, how = item.size == size, "size (Xet)"
        else:
            same, how = item.size == size and item.blob_id == git_blob_id(local.read_bytes()), "git blob id"
        checked.append({"path": path, "bytes": size, "checked_by": how, "same": same})
        if not same:
            bad.append(f"{path}: differs from the local file ({how})")
    if bad:
        raise SystemExit(f"{repo} on the Hub does not hold the files uploaded: " + "; ".join(bad))
    return checked


def upload(runs: Path, out: Path, repo: str | None = None, api: Any = None) -> dict[str, Any]:
    """The bundle into a private model repository (module docstring); returns the record it writes."""
    api = _api(api)
    user = _writer(api)
    repo = repo or f"{user}/{REPO_NAME}"
    made = bundle(runs, out, repo)
    _say(f"  bundle: {out} for {repo}: " + ", ".join(made["files"]))
    _private_repo(api, repo)
    files = {path: out / path for path in made["files"]}
    commit = _commit(api, repo, files, f"ko-suda {RELEASE}: the Q4_0 GGUF, its model card, NOTICE and prompts")
    checked = _verify_remote(api, repo, files)
    record = {"release": RELEASE, "repo": repo, "url": f"https://huggingface.co/{repo}", "private": True,
              "commit": commit, "sha256": made["sha256"], "files": checked, "uploaded": utc_now()}
    write_json(runs / "release" / f"{RELEASE}-upload.json", record)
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
    for name in ("check", "bundle", "upload", "archive"):
        s = sub.add_parser(name)
        s.add_argument("--runs", type=Path, default=ROOT / "runs")
        if name in ("bundle", "upload"):
            s.add_argument("--out", type=Path, default=ROOT / "runs" / "release" / RELEASE)
        if name != "check":
            s.add_argument("--repo", default=None, help="owner/name (default: the token's user and "
                                                        f"{REPO_NAME if name != 'archive' else ARCHIVE_NAME})")
    args = parser.parse_args(argv)
    if args.cmd == "check":
        found = chosen(args.runs)
        _say(f"  check: {found['gguf']} is the release: {found['bytes']:,} bytes, sha256 {found['sha256']}, "
             "the file Stage 1 exported and Stage 2 chose")
    elif args.cmd == "bundle":
        made = bundle(args.runs, args.out, args.repo or f"<user>/{REPO_NAME}")
        _say(f"  bundle: {args.out}: " + ", ".join(made["files"]) + f"; sha256 {made['sha256']}. Read README.md "
             "before uploading")
    elif args.cmd == "upload":
        record = upload(args.runs, args.out, args.repo)
        _say(f"  upload: {record['url']} (private), commit {record['commit'][:12]}; every file checked on the Hub. "
             "Review it there, and make it public on its Settings page when ready")
    else:
        record = archive(args.runs, args.repo)
        _say(f"  archive: {record['url']} (private), {record['files']} files checked on the Hub")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
