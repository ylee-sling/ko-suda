# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The release (ko_suda/release.py, docs/release.md): the file is the one Stage 1 exported and Stage 2 chose, the
card says what the model was trained on and what the terms ask, the bundle is what the repository holds, and the
upload and the archive go only to private repositories and check every file on the Hub. The Hub is a stand-in
(FakeHub); the shell wrapper is run offline on a stand-in runs/ tree."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from ko_suda import dialogue, release, stage0, stage1
from ko_suda.common import DATA, ROOT, write_json

PERSONA = json.loads((DATA / "probes" / "persona.json").read_text(encoding="utf-8"))


def fake_runs(runs: Path, content: bytes, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A runs/ tree whose release file holds ``content``, recorded as Stage 1 and Stage 2 record it; the expected
    size and hash prefix are made the stand-in's."""
    digest = hashlib.sha256(content).hexdigest()
    gguf = runs / "stage1" / "full" / "gguf" / release.RELEASE_FILE
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(content)
    entry = {"gguf": str(gguf), "bytes": len(content), "sha256": digest}
    write_json(gguf.parent / "ko-suda-s1-full-export.json", {"files": {"q4_0": entry}})
    write_json(runs / "stage2" / "models.json", {"arms": {"q4_0": dict(entry)}})
    write_json(runs / "stage2" / "stage2.json", {"gates": {"verdict": "go", "choice": "q4_0"}})
    monkeypatch.setattr(release, "RELEASE_BYTES", len(content))
    monkeypatch.setattr(release, "RELEASE_SHA256_PREFIX", digest[:16])
    return gguf


def test_the_release_is_stage_2s_choice() -> None:
    """The constants are the figures the records report (docs/stage1.md and docs/stage2.md, Section 12)."""
    assert (release.RELEASE, release.RELEASE_FILE) == ("v1.0", "ko-suda-s1-full-Q4_0.gguf")
    for document in ("stage1.md", "stage2.md"):
        text = (ROOT / "docs" / document).read_text(encoding="utf-8")
        assert f"{release.RELEASE_BYTES:,}" in text and release.RELEASE_SHA256_PREFIX in text, document
    assert "15cffc055a1741b6" in (ROOT / "docs" / "stage1_1.md").read_text(encoding="utf-8")


def test_the_file_is_the_one_chosen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    content = b"GGUF" + bytes(range(256)) * 4
    gguf = fake_runs(tmp_path, content, monkeypatch)
    found = release.chosen(tmp_path)
    assert found == {"gguf": gguf, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    reading = tmp_path / "stage2" / "stage2.json"
    write_json(reading, {"gates": {"verdict": "go", "choice": "q4_k_m"}})
    with pytest.raises(SystemExit, match="not go with q4_0"):
        release.chosen(tmp_path)
    write_json(reading, {"gates": {"verdict": "go", "choice": "q4_0"}})
    models = tmp_path / "stage2" / "models.json"
    write_json(models, {"arms": {"q4_0": {"sha256": "0" * 64}}})
    with pytest.raises(SystemExit, match="Stage 2's q4_0 file has sha256 0000000000000000"):
        release.chosen(tmp_path)
    write_json(models, {"arms": {"q4_0": {"sha256": found["sha256"]}}})
    gguf.write_bytes(content[:-1] + b"x")                      # the same size, another hash
    with pytest.raises(SystemExit, match="not the .* Stage 1 recorded"):
        release.chosen(tmp_path)
    assert release.chosen(tmp_path, verify=False)["sha256"] == found["sha256"]
    gguf.write_bytes(content[:-1])
    with pytest.raises(SystemExit, match="missing or not"):
        release.chosen(tmp_path)
    monkeypatch.setattr(release, "RELEASE_SHA256_PREFIX", "f" * 16)
    with pytest.raises(SystemExit, match="the release is"):
        release.chosen(tmp_path)


def test_the_card_says_what_the_model_was_trained_on() -> None:
    digest = "ab" * 32
    card = release.render_card("tester/ko-suda-1b-gguf", digest, [(release.RELEASE_FILE, "the model", 9, digest)])
    assert "{{" not in card and "}}" not in card
    front = yaml.safe_load(card.split("---\n")[1])
    assert front["license"] == "gemma" and front["language"] == ["ko"]
    assert front["base_model"] == stage0.REPOS["qat_unquantized"] and front["base_model_relation"] == "finetune"
    assert {"gguf", "llama.cpp", "korean", "companion", "q4_0"} <= set(front["tags"])
    # the prompts are the trained ones, each alone in a code block
    blocks = re.findall(r"```text\n(.*?)\n```", card, flags=re.S)
    facts = json.loads((DATA / "release" / "card.json").read_text(encoding="utf-8"))["memory_facts"]
    assert PERSONA["banmal"] in blocks and PERSONA["jondaemal"] in blocks
    assert dialogue.system_text(PERSONA["banmal"], facts) in blocks
    assert dialogue.system_text(PERSONA["banmal"], facts) == (PERSONA["banmal"] + "\n\n사용자에 대해 기억하고 있는 것:\n"
                                                             + "\n".join(f"- {fact}" for fact in facts))
    bank = json.loads((DATA / "stage1" / "seed_bank.json").read_text(encoding="utf-8"))["facts"]
    assert all(any(fact in kind for kind in bank.values()) for fact in facts)
    # the request is valid JSON whose system message is the persona
    body = json.loads(re.search(r"<<'EOF'\n(.*?)\nEOF", card, flags=re.S).group(1))
    assert body["messages"][0] == {"role": "system", "content": PERSONA["banmal"]} and body["max_tokens"] == 96
    # what the terms ask, the teacher and the hash
    assert "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms" in card
    assert all(url in card for url in stage0.TERMS.values()) and stage1.TEACHER_REPO in card
    assert f"`{digest}`" in card and "hf download tester/ko-suda-1b-gguf" in card
    # the evaluation's settings: the deploy sampler and the measured context
    from ko_suda.engine import SAMPLERS

    deploy = SAMPLERS["deploy"]
    flags = (f"--temp {deploy['temperature']} --top-k {deploy['top_k']} --top-p {deploy['top_p']} "
             f"--min-p {deploy['min_p']} --repeat-penalty {deploy['repeat_penalty']}")
    assert card.count(flags) == 2 and card.count('--samplers "' + ";".join(deploy["samplers"]) + '"') == 2
    assert card.count(f"--dry-multiplier {deploy['dry_multiplier']} --dry-base {deploy['dry_base']} "
                      f"--dry-allowed-length {deploy['dry_allowed_length']} "
                      f"--dry-penalty-last-n {deploy['dry_penalty_last_n']}") == 2
    assert card.count(f"-c {stage0.Plan().context} -t {stage0.Plan().threads} -lm none") == 2
    assert stage0.LOAD_MODES["no-mmap"] == ("-lm", "none")


def test_the_bundle_is_what_the_repository_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    content = b"GGUF" + os.urandom(4096)
    gguf = fake_runs(tmp_path / "runs", content, monkeypatch)
    out = tmp_path / "out"
    made = release.bundle(tmp_path / "runs", out, "tester/ko-suda-1b-gguf")
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert files == made["files"] == sorted([release.RELEASE_FILE, "README.md", "NOTICE", "SHA256SUMS",
                                             "prompts/system_banmal.txt", "prompts/system_jondaemal.txt",
                                             "prompts/system_banmal_memory_example.txt"])
    assert os.path.samefile(out / release.RELEASE_FILE, gguf)        # a hard link, not a copy
    if shutil.which("sha256sum"):                                     # coreutils checks the sums
        done = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=out, capture_output=True, text=True,
                              check=False)
        assert done.returncode == 0, done.stdout + done.stderr
        assert done.stdout.count(": OK") == 5
    for path, text in release.prompts().items():
        assert (out / path).read_text(encoding="utf-8") == text and not text.endswith("\n")
    assert (out / "prompts/system_banmal.txt").read_text(encoding="utf-8") == PERSONA["banmal"]
    assert (out / "NOTICE").read_text(encoding="utf-8").startswith(
        "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms\n")
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert hashlib.sha256(content).hexdigest() in readme and f"| {len(content):,} |" in readme
    assert release.bundle(tmp_path / "runs", out, "tester/ko-suda-1b-gguf") == made   # again: the same
    (out / "stray.txt").write_text("x")
    with pytest.raises(SystemExit, match="stray.txt"):
        release.bundle(tmp_path / "runs", out, "tester/ko-suda-1b-gguf")


def test_git_blob_id_is_gits(tmp_path: Path) -> None:
    if not shutil.which("git"):
        pytest.skip("git is not on this machine")
    for data in (b"", b"hello\n", "사용자에 대해 기억하고 있는 것:".encode(), os.urandom(3000)):
        path = tmp_path / "blob"
        path.write_bytes(data)
        expected = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True,
                                  check=True).stdout.strip()
        assert release.git_blob_id(data) == expected


class FakeHub:
    """The Hub as the release uses it: a token's user, repositories with a visibility, one commit of whole files,
    and each file's size with its SHA-256 (over 1,000 bytes, as LFS) or its git blob id. ``spoil`` names a file
    whose stored bytes are changed."""

    def __init__(self, role: str = "write", public: tuple[str, ...] = (), spoil: str | None = None) -> None:
        self.role, self.spoil = role, spoil
        self.repos: dict[str, dict[str, Any]] = {name: {"private": False, "files": {}} for name in public}
        self.commits: list[str] = []

    def whoami(self) -> dict[str, Any]:
        return {"name": "tester", "auth": {"accessToken": {"role": self.role}}}

    def create_repo(self, repo_id: str, repo_type: str, private: bool, exist_ok: bool) -> str:
        assert repo_type == "model" and private is True and exist_ok is True
        self.repos.setdefault(repo_id, {"private": private, "files": {}})
        return f"https://huggingface.co/{repo_id}"

    def model_info(self, repo_id: str) -> SimpleNamespace:
        return SimpleNamespace(private=self.repos[repo_id]["private"])

    def create_commit(self, repo_id: str, repo_type: str, operations: list[Any], commit_message: str) -> Any:
        files = self.repos[repo_id]["files"]
        for op in operations:
            data = Path(op.path_or_fileobj).read_bytes()
            files[op.path_in_repo] = data + b"!" if op.path_in_repo == self.spoil else data
        self.commits.append(commit_message)
        return SimpleNamespace(oid="c" * 40)

    def get_paths_info(self, repo_id: str, paths: list[str], repo_type: str) -> list[SimpleNamespace]:
        found = []
        for path in paths:
            data = self.repos[repo_id]["files"].get(path)
            if data is None:
                continue
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if len(data) > 1000 else None
            blob = hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()
            found.append(SimpleNamespace(path=path, size=len(data), lfs=lfs, blob_id=blob))
        return found


def test_upload_goes_to_a_private_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("huggingface_hub")                 # its commit operations read the files
    content = b"GGUF" + os.urandom(5000)
    runs = tmp_path / "runs"
    fake_runs(runs, content, monkeypatch)
    hub = FakeHub()
    record = release.upload(runs, tmp_path / "out", api=hub)
    assert record["repo"] == "tester/ko-suda-1b-gguf" and record["private"] is True
    stored = hub.repos["tester/ko-suda-1b-gguf"]
    assert stored["private"] is True and stored["files"][release.RELEASE_FILE] == content
    assert sorted(stored["files"]) == sorted(f["path"] for f in record["files"]) and len(hub.commits) == 1
    assert {f["checked_by"] for f in record["files"]} == {"sha256", "git blob id"}
    assert "hf download tester/ko-suda-1b-gguf" in stored["files"]["README.md"].decode("utf-8")
    assert json.loads((runs / "release" / "v1.0-upload.json").read_text())["commit"] == "c" * 40
    # a read token, a public repository, and a file that differs on the Hub are refused
    with pytest.raises(SystemExit, match="can only read"):
        release.upload(runs, tmp_path / "out", api=FakeHub(role="read"))
    public = FakeHub(public=("tester/ko-suda-1b-gguf",))
    with pytest.raises(SystemExit, match="is public"):
        release.upload(runs, tmp_path / "out", api=public)
    assert public.repos["tester/ko-suda-1b-gguf"]["files"] == {} and public.commits == []
    assert len((tmp_path / "out" / "NOTICE").read_bytes()) < 1000            # kept in git by the stand-in
    with pytest.raises(SystemExit, match=r"NOTICE: differs .*git blob id"):
        release.upload(runs, tmp_path / "out", api=FakeHub(spoil="NOTICE"))
    with pytest.raises(SystemExit, match=rf"{release.RELEASE_FILE}: differs .*sha256"):
        release.upload(runs, tmp_path / "out", "someone/else", api=FakeHub(spoil=release.RELEASE_FILE))


def test_the_archive_keeps_the_runs_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("huggingface_hub")                 # its commit operations read the files
    runs = tmp_path / "runs"
    fake_runs(runs, b"GGUF" + os.urandom(2000), monkeypatch)
    for path in ("stage1/full/train/adapter.pt", "stage1/full/data/kept.jsonl", "stage2/stage2.md",
                 "stage2/cells/sealed/q4_0/conversations.jsonl", "stage2/cells/dev/q4_0/deploy/conversations.jsonl",
                 "stage2/judge/claims-sealed-q4_0/chunk-00000.jsonl", "stage2/cells/sealed/q4_0/.done",
                 "stage1/rollouts/dialogues/chunk-00000.jsonl", "stage1_1/blind/sheet.md"):
        (runs / path).parent.mkdir(parents=True, exist_ok=True)
        (runs / path).write_text(path)
    files = release.archive_files(runs)
    assert sorted(files) == ["stage1/full/data/kept.jsonl", "stage1/full/gguf/ko-suda-s1-full-export.json",
                             "stage1/full/train/adapter.pt", "stage1_1/blind/sheet.md",
                             "stage2/cells/dev/q4_0/deploy/conversations.jsonl",
                             "stage2/cells/sealed/q4_0/conversations.jsonl",
                             "stage2/judge/claims-sealed-q4_0/chunk-00000.jsonl", "stage2/models.json",
                             "stage2/stage2.json", "stage2/stage2.md"]
    hub = FakeHub()
    record = release.archive(runs, api=hub)
    stored = hub.repos["tester/ko-suda-archive"]
    assert stored["private"] is True and sorted(stored["files"]) == sorted(files) and record["files"] == len(files)
    with pytest.raises(SystemExit, match="is public"):
        release.archive(runs, api=FakeHub(public=("tester/ko-suda-archive",)))


def test_the_wrapper_runs_offline() -> None:
    """``release.sh check`` reaches the check on a stand-in runs/ tree (which is not the release) and says why it
    refuses; an unknown action is refused."""
    runs = ROOT / "runs" / f"test-release-{os.getpid()}"
    try:
        gguf = runs / "stage1" / "full" / "gguf" / release.RELEASE_FILE
        gguf.parent.mkdir(parents=True)
        gguf.write_bytes(b"GGUF")
        entry = {"gguf": str(gguf), "bytes": 4, "sha256": hashlib.sha256(b"GGUF").hexdigest()}
        write_json(gguf.parent / "ko-suda-s1-full-export.json", {"files": {"q4_0": entry}})
        write_json(runs / "stage2" / "models.json", {"arms": {"q4_0": entry}})
        write_json(runs / "stage2" / "stage2.json", {"gates": {"verdict": "go", "choice": "q4_0"}})
        env = {**os.environ, "PY": sys.executable, "RUNS": str(runs)}
        done = subprocess.run(["bash", "scripts/ncp/release.sh", "check"], cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=120, check=False)
        assert done.returncode != 0 and "the release is 720,425,632 bytes" in done.stderr + done.stdout
        done = subprocess.run(["bash", "scripts/ncp/release.sh", "publish"], cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=120, check=False)
        assert done.returncode != 0 and "usage: release.sh" in done.stderr + done.stdout
    finally:
        shutil.rmtree(runs, ignore_errors=True)
