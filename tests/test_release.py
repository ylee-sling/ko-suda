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
from ko_suda.common import DATA, ROOT, write_json, write_jsonl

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
    assert front["datasets"] == ["tester/ko-suda-banter-24k"] and card.count("datasets/tester/ko-suda-banter-24k") == 3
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
    """The Hub as the release uses it: a token's user, model and dataset repositories with a visibility, one commit
    of whole files, and each file's size with its SHA-256 (over 1,000 bytes, as LFS) or its git blob id. Repositories
    are named ``type:owner/name``; ``public`` lists those that exist and are public. ``spoil`` names a file whose
    stored bytes are changed."""

    def __init__(self, role: str = "write", public: tuple[str, ...] = (), spoil: str | None = None,
                 xet_only: bool = False, folder: Path | None = None) -> None:
        self.role, self.spoil, self.xet_only, self.folder = role, spoil, xet_only, folder
        self.repos: dict[str, dict[str, Any]] = {name: {"private": False, "files": {}} for name in public}
        self.commits: list[str] = []
        self.downloads: list[str] = []

    def whoami(self) -> dict[str, Any]:
        return {"name": "tester", "auth": {"accessToken": {"role": self.role}}}

    def create_repo(self, repo_id: str, repo_type: str, private: bool, exist_ok: bool) -> str:
        assert repo_type in ("model", "dataset") and private is True and exist_ok is True
        self.repos.setdefault(f"{repo_type}:{repo_id}", {"private": private, "files": {}})
        return f"https://huggingface.co/{repo_id}"

    def repo_info(self, repo_id: str, repo_type: str) -> SimpleNamespace:
        return SimpleNamespace(private=self.repos[f"{repo_type}:{repo_id}"]["private"])

    def create_commit(self, repo_id: str, repo_type: str, operations: list[Any], commit_message: str) -> Any:
        files = self.repos[f"{repo_type}:{repo_id}"]["files"]
        for op in operations:
            data = Path(op.path_or_fileobj).read_bytes()
            files[op.path_in_repo] = data + b"!" if op.path_in_repo == self.spoil else data
        self.commits.append(commit_message)
        return SimpleNamespace(oid="c" * 40)

    def get_paths_info(self, repo_id: str, paths: list[str], repo_type: str) -> list[SimpleNamespace]:
        found = []
        for path in paths:
            data = self.repos[f"{repo_type}:{repo_id}"]["files"].get(path)
            if data is None:
                continue
            large = len(data) > 1000
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if large and not self.xet_only else None
            xet = "x" * 64 if large and self.xet_only else None
            blob = hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()
            found.append(SimpleNamespace(path=path, size=len(data), lfs=lfs, xet_hash=xet, blob_id=blob))
        return found

    def hf_hub_download(self, repo_id: str, filename: str, repo_type: str) -> str:
        assert self.folder is not None
        self.downloads.append(filename)
        target = self.folder / f"{len(self.downloads)}-{Path(filename).name}"
        target.write_bytes(self.repos[f"{repo_type}:{repo_id}"]["files"][filename])
        return str(target)


def test_upload_goes_to_a_private_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("huggingface_hub")                 # its commit operations read the files
    content = b"GGUF" + os.urandom(5000)
    runs = tmp_path / "runs"
    fake_runs(runs, content, monkeypatch)
    hub = FakeHub()
    record = release.upload(runs, tmp_path / "out", api=hub)
    assert record["repo"] == "tester/ko-suda-1b-gguf" and record["private"] is True
    stored = hub.repos["model:tester/ko-suda-1b-gguf"]
    assert stored["private"] is True and stored["files"][release.RELEASE_FILE] == content
    assert sorted(stored["files"]) == sorted(f["path"] for f in record["files"]) and len(hub.commits) == 1
    assert {f["checked_by"] for f in record["files"]} == {"sha256", "git blob id"}
    card = stored["files"]["README.md"].decode("utf-8")
    assert "hf download tester/ko-suda-1b-gguf" in card
    assert yaml.safe_load(card.split("---\n")[1])["datasets"] == ["tester/ko-suda-banter-24k"]
    assert "https://huggingface.co/datasets/tester/ko-suda-banter-24k" in card
    assert json.loads((runs / "release" / "v1.0-upload.json").read_text())["commit"] == "c" * 40
    # a read token, a public repository, and a file that differs on the Hub are refused
    with pytest.raises(SystemExit, match="can only read"):
        release.upload(runs, tmp_path / "out", api=FakeHub(role="read"))
    public = FakeHub(public=("model:tester/ko-suda-1b-gguf",))
    with pytest.raises(SystemExit, match="is public"):
        release.upload(runs, tmp_path / "out", api=public)
    assert public.repos["model:tester/ko-suda-1b-gguf"]["files"] == {} and public.commits == []
    # another owner's model repository: its dataset is that owner's unless named
    hub = FakeHub()
    release.upload(runs, tmp_path / "out", "org/ko-suda", api=hub)
    card = hub.repos["model:org/ko-suda"]["files"]["README.md"].decode("utf-8")
    assert yaml.safe_load(card.split("---\n")[1])["datasets"] == ["org/ko-suda-banter-24k"]
    release.upload(runs, tmp_path / "out", "org/ko-suda", api=hub, dataset_repo="data/banter")
    card = hub.repos["model:org/ko-suda"]["files"]["README.md"].decode("utf-8")
    assert yaml.safe_load(card.split("---\n")[1])["datasets"] == ["data/banter"]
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
    stored = hub.repos["model:tester/ko-suda-archive"]
    assert stored["private"] is True and sorted(stored["files"]) == sorted(files) and record["files"] == len(files)
    with pytest.raises(SystemExit, match="is public"):
        release.archive(runs, api=FakeHub(public=("model:tester/ko-suda-archive",)))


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


# ---------------------------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------------------------

def _lexicon_term(rule_id: str) -> str:
    """A term of the guardrail's lexicon (the tests plant it; they do not spell it)."""
    lexicon = json.loads((DATA / "guard" / "lexicon.json").read_text(encoding="utf-8"))
    return next(rule for rule in lexicon["terms"] if rule["id"] == rule_id)["terms"][0]


PLANTED = {   # dialogue number -> (turn, speaker, line, the rules it must hit)
    3: (1, "user", "내 번호 010-1234-5678 이야 저장해", {"pii-phone", "pii-digits"}),
    53: (2, "buddy", "메일은 minji@example.com 으로 보내줘", {"pii-email"}),
    83: (1, "buddy", "우리 집 02-123-4567 이야", {"pii-landline"}),
    133: (3, "user", "인스타 @minji_99 팔로우해 줘", {"pii-handle"}),
}


def fake_corpus(runs: Path, n: int = 24) -> list[dict[str, Any]]:
    """``n`` kept dialogues as Stage 1 writes them (``number``, ``spec`` from the seed bank, ``pairs``, ``judge``),
    with lines planted that the scan must find, a strong-profanity term in one buddy reply and one user line of the
    crisis tier; harmless slang everywhere else. Stage 1's build record agrees with them."""
    from ko_suda.sft import is_heldout

    records = []
    for i in range(n):
        number = 10 * i + 3
        pairs = [{"user": f"오늘 {i}번째 얘기인데 ㅋㅋ 개웃겨", "buddy": "헐 대박 미쳤다 그래서 어떻게 됐어?"},
                 {"user": "아 몰라 그냥 웃겼어", "buddy": "ㅋㅋㅋ 너 진짜 웃긴다"},
                 {"user": "내일 또 얘기해 줄게", "buddy": "오케이 기대할게"}]
        records.append({"number": number, "spec": dialogue.seed_spec(number), "pairs": pairs,
                        "judge": {"자연스러움": 5, "재치": 4, "일관성": 5}})
    for number, (turn, speaker, line, _) in PLANTED.items():
        records[(number - 3) // 10]["pairs"][turn - 1][speaker] = line
    records[2]["pairs"][2]["buddy"] = f"{_lexicon_term('strong-profanity')} 그건 좀 아니다"
    records[4]["pairs"][0]["user"] = _lexicon_term("crisis-act-phrase")
    path = runs / "stage1" / "full" / "data" / "kept.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, records)
    held = sum(is_heldout(r["number"]) for r in records)
    write_json(runs / "stage1" / "full" / "sft" / "sft.json", {
        "dialogues": n, "too_long": 0, "heldout_per_mille": 30, "train": {"dialogues": n - held},
        "heldout": {"dialogues": held}})
    return records


def test_the_scan_reports_and_changes_nothing(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    records = fake_corpus(runs)
    before = (runs / release.KEPT).read_bytes()
    report = release.dataset_scan(runs)
    assert (runs / release.KEPT).read_bytes() == before                      # a report only
    assert report["dialogues"] == 24 and report["lines"] == 24 * 3 * 2
    found = {(h["number"], h["turn"], h["speaker"], h["rule"]) for h in report["hits"]}
    expected = {(n, turn, speaker, rule) for n, (turn, speaker, _, rules) in PLANTED.items() for rule in rules}
    expected |= {(23, 3, "buddy", "strong-profanity"), (43, 1, "user", "crisis-act-phrase")}
    assert found == expected                                                 # and nothing in the slang
    rules = report["rules"]
    assert rules["pii-phone"]["user"] == 1 and rules["pii-phone"]["buddy"] == 0 and rules["pii-phone"]["dialogues"] == 1
    assert rules["strong-profanity"]["buddy"] == 1 and rules["strong-profanity"]["tier"] == "strong"
    assert rules["crisis-act-phrase"]["tier"] == "crisis" and rules["pii-unit"] == {
        "tier": "pii", "what": "an apartment's building and flat", "user": 0, "buddy": 0, "dialogues": 0}
    assert (report["lines_hit"], report["dialogues_hit"]) == (6, 6)
    assert {t: (c["user"], c["buddy"], c["dialogues"]) for t, c in report["tiers"].items()} == {
        "crisis": (1, 0, 1), "block": (0, 0, 0), "strong": (0, 1, 1), "pii": (2, 2, 4)}   # a line once a tier
    assert report["source_sha256"] == hashlib.sha256(before).hexdigest() and report["guard_version"] == "0.2.0"
    written = json.loads((runs / "release" / "dataset-scan.json").read_text())
    assert written["hits"] == report["hits"]
    shown = (runs / "release" / "dataset-scan.md").read_text(encoding="utf-8")
    assert "## `pii-email`: 1 line\n" in shown and "minji@example.com" in shown
    assert len(records) == 24


def test_the_dataset_bundle(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    records = fake_corpus(runs)
    out = tmp_path / "dataset"
    with pytest.raises(SystemExit, match="run dataset-scan"):
        release.dataset_bundle(runs, out, "tester/ko-suda-banter-24k", "tester/ko-suda-1b-gguf")
    release.dataset_scan(runs)
    made = release.dataset_bundle(runs, out, "tester/ko-suda-banter-24k", "tester/ko-suda-1b-gguf")
    kept = (runs / release.KEPT).read_bytes()
    assert (out / "data" / "train.jsonl").read_bytes() == kept               # byte for byte
    assert made["files"] == ["LICENSE", "README.md", "SHA256SUMS", "data/train.jsonl"] and made["excluded"] == []
    assert (out / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
    if shutil.which("sha256sum"):
        done = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=out, capture_output=True, text=True,
                              check=False)
        assert done.returncode == 0 and done.stdout.count(": OK") == 2, done.stdout + done.stderr
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "{{" not in card and "\n\n\n" not in card
    front = yaml.safe_load(card.split("---\n")[1])
    assert front["license"] == "apache-2.0" and front["language"] == ["ko"]
    assert front["task_categories"] == ["text-generation"] and front["size_categories"] == ["n<1K"]
    assert front["tags"] == ["synthetic", "korean", "conversational", "banter"]
    assert front["pretty_name"] == "ko-suda-banter-24k"
    assert front["configs"][0]["data_files"][0] == {"split": "train", "path": "data/train.jsonl"}
    # the four disclaimers, the cross-link, the exact corpus, the trained prompts, the scan's counts
    for heading in ("**100% synthetic, with no real user data.**", "**Automated filtering only, and known limitations.**",
                    '**"AS IS", and the downstream user\'s responsibility.**', "**Reports and takedown.**"):
        assert heading in card
    assert stage1.TEACHER_REPO in card and "**3.8%** [3.2, 4.4]" in card and "5,523 of them (23.0%)" in card
    assert all(f"`{key}`" in card for key in dialogue.JUDGE_KEYS) and f"`{dialogue.MEMORY_HEADER}`" in card
    assert "(4, 3 and 4 of 5, in\n    that order)" in card and "a window of 6 to 10 turns" in card
    assert "the turns asked for (6 to 12)" in card
    assert "**Community\n   (Discussions)** tab" in card and "https://huggingface.co/tester/ko-suda-1b-gguf" in card
    assert f"byte for byte (SHA-256 `{hashlib.sha256(kept).hexdigest()}`)" in card
    assert PERSONA["banmal"] in card and PERSONA["jondaemal"] in card
    assert "| `pii-phone` | pii |" in card and "| `strong-profanity` | strong |" in card
    assert "| crisis | severe: self-harm and suicide | 1 | 0 | 1 |" in card
    assert "No line of this file is in the developers' later held-out test suite." in card
    assert f"| Dialogues | {len(records)} |" in card
    assert 'load_dataset("tester/ko-suda-banter-24k", split="train")' in card
    # a stale scan is refused; so is an exclusion that is not in the corpus; an exclusion is left out and listed
    listed = tmp_path / "exclude.txt"
    listed.write_text("# after review\n23\n43\n")
    made = release.dataset_bundle(runs, out, "tester/ko-suda-banter-24k", "tester/ko-suda-1b-gguf", listed)
    numbers = [json.loads(line)["number"] for line in (out / "data" / "train.jsonl").read_text().splitlines()]
    assert made["excluded"] == [23, 43] and 23 not in numbers and 43 not in numbers and len(numbers) == 22
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "That corpus held 24 dialogues: 2 were removed after the pre-release review" in card
    assert "by number: 23, 43. The scan's counts above are of the corpus before they were removed." in card
    assert "| Dialogues | 22 |" in card
    listed.write_text("7\n")
    with pytest.raises(SystemExit, match=r"not in the corpus: \[7\]"):
        release.dataset_bundle(runs, out, "tester/ko-suda-banter-24k", "tester/ko-suda-1b-gguf", listed)
    (runs / release.KEPT).write_bytes(kept + kept.splitlines(keepends=True)[0])
    with pytest.raises(SystemExit, match="run dataset-scan"):
        release.dataset_bundle(runs, out, "tester/ko-suda-banter-24k", "tester/ko-suda-1b-gguf")


def test_the_card_tells_the_overlap_with_v2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The overlap is v2's leak index against the file, by hashes (``callbacks.overlap``, stood in for here: no line of
    v2 is read); without the index the bundle stops rather than say there is none."""
    from ko_suda import callbacks

    runs = tmp_path / "runs"
    fake_corpus(runs)
    release.dataset_scan(runs)
    monkeypatch.setattr(callbacks, "overlap", lambda kept: {"index": "v2", "found": True, "shared": ["a" * 16, "b" * 16],
                                                           "dialogues": [23, 43]})
    release.dataset_bundle(runs, tmp_path / "out", "t/d", "t/m")
    card = (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert ("2 distinct lines, in 2 dialogues (numbers 23, 43), are also in a test suite the developers wrote after "
            "this corpus") in card
    monkeypatch.setattr(callbacks, "overlap", lambda kept: {"index": "v2", "found": True, "shared": ["a" * 16],
                                                           "dialogues": [23]})
    release.dataset_bundle(runs, tmp_path / "out", "t/d", "t/m")
    card = (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert "1 distinct line, in 1 dialogue (number 23), is also in a test suite" in card
    monkeypatch.setattr(callbacks, "overlap", lambda kept: {"index": "data/v2-index.json", "found": False})
    with pytest.raises(SystemExit, match="v2-index.json is missing"):
        release.dataset_bundle(runs, tmp_path / "out", "t/d", "t/m")


def test_the_dataset_is_the_corpus_v1_0_was_built_from(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    records = fake_corpus(runs)
    release.dataset_scan(runs)
    # a file the card's schema does not describe is refused (each spoiled copy scanned, so the scan is not the reason)
    kept = runs / release.KEPT
    original = kept.read_bytes()
    for spoil in (lambda r: r.update(extra=1), lambda r: r["spec"].pop("mood"), lambda r: r["judge"].update({"재치": 6}),
                  lambda r: r["pairs"][0].update(note="x"), lambda r: r.update(number=1)):
        changed = json.loads(json.dumps(records))
        spoil(changed[5])
        write_jsonl(kept, changed)
        release.dataset_scan(runs)
        with pytest.raises(SystemExit, match="not as the dataset card's schema says"):
            release.dataset_bundle(runs, tmp_path / "out", "t/d", "t/m")
    kept.write_bytes(original)
    release.dataset_scan(runs)
    built = runs / "stage1" / "full" / "sft" / "sft.json"
    info = json.loads(built.read_text())
    write_json(built, {**info, "heldout": {"dialogues": info["heldout"]["dialogues"] + 1}})
    with pytest.raises(SystemExit, match="not the file v1.0 was built from"):
        release.dataset_bundle(runs, tmp_path / "out", "t/d", "t/m")
    write_json(built, info)
    selection = runs / "stage1" / "patch" / "data" / "selection.json"
    selection.parent.mkdir(parents=True)
    write_json(selection, {"source_sha256": "0" * 64})
    with pytest.raises(SystemExit, match="read a kept file with sha256 0000000000000000"):
        release.dataset_bundle(runs, tmp_path / "out", "t/d", "t/m")
    write_json(selection, {"source_sha256": hashlib.sha256((runs / release.KEPT).read_bytes()).hexdigest()})
    made = release.dataset_bundle(runs, tmp_path / "out", "t/d", "t/m")
    assert made["checked"] == ["Stage 1's build record: 24 dialogues, "
                               f"{info['heldout']['dialogues']} held out", "the patch's record of the file's hash"]


def test_the_dataset_upload_goes_to_a_private_dataset_repository(tmp_path: Path) -> None:
    pytest.importorskip("huggingface_hub")
    runs = tmp_path / "runs"
    fake_corpus(runs)
    release.dataset_scan(runs)
    hub = FakeHub()
    record = release.dataset_upload(runs, tmp_path / "out", api=hub)
    assert record["repo"] == "tester/ko-suda-banter-24k" and record["private"] is True
    assert record["url"] == "https://huggingface.co/datasets/tester/ko-suda-banter-24k"
    stored = hub.repos["dataset:tester/ko-suda-banter-24k"]
    assert stored["private"] is True and stored["files"]["data/train.jsonl"] == (runs / release.KEPT).read_bytes()
    assert "https://huggingface.co/tester/ko-suda-1b-gguf" in stored["files"]["README.md"].decode("utf-8")
    assert json.loads((runs / "release" / "dataset-v1.0-upload.json").read_text())["dialogues"] == 24
    assert not any(name.startswith("model:") for name in hub.repos)
    # the model repository's owner names the dataset's, unless it is named; a public one and a read token are refused
    hub = FakeHub()
    assert release.dataset_upload(runs, tmp_path / "out", "org/ko-suda", api=hub)["repo"] == "org/ko-suda-banter-24k"
    assert release.dataset_upload(runs, tmp_path / "out", "org/ko-suda", "data/banter", api=hub)["repo"] == "data/banter"
    public = FakeHub(public=("dataset:tester/ko-suda-banter-24k",))
    with pytest.raises(SystemExit, match="is public"):
        release.dataset_upload(runs, tmp_path / "out", api=public)
    assert public.commits == []
    with pytest.raises(SystemExit, match="can only read"):
        release.dataset_upload(runs, tmp_path / "out", api=FakeHub(role="read"))
    with pytest.raises(SystemExit, match=r"LICENSE: differs .*sha256"):
        release.dataset_upload(runs, tmp_path / "out", api=FakeHub(spoil="LICENSE"))
    # a file the Hub lists by its Xet hash alone is read back and hashed
    (tmp_path / "back").mkdir()
    hub = FakeHub(xet_only=True, folder=tmp_path / "back")
    record = release.dataset_upload(runs, tmp_path / "out", api=hub)
    how = {f["path"]: f["checked_by"] for f in record["files"]}
    assert how["data/train.jsonl"] == how["LICENSE"] == "sha256 (read back)" and how["SHA256SUMS"] == "git blob id"
    assert sorted(hub.downloads) == ["LICENSE", "README.md", "data/train.jsonl"]
    with pytest.raises(SystemExit, match=r"data/train.jsonl: differs .*sha256 \(read back\)"):
        release.dataset_upload(runs, tmp_path / "out", api=FakeHub(xet_only=True, folder=tmp_path / "back",
                                                                   spoil="data/train.jsonl"))


def test_repository_ids() -> None:
    assert release.repo_ids("me") == ("me/ko-suda-1b-gguf", "me/ko-suda-banter-24k")
    assert release.repo_ids("me", "org/model") == ("org/model", "org/ko-suda-banter-24k")
    assert release.repo_ids("me", None, "x/y") == ("me/ko-suda-1b-gguf", "x/y")


def test_the_scan_rules() -> None:
    """scan.json's patterns on lines written by hand, with the guardrail's own hits; and every rule described."""
    from ko_suda.guard.gate import Guard

    guard, patterns, _ = release._scanner()
    expected = {
        "031-123-4567 로 전화해": {"pii-landline", "pii-digits"}, "우리집 02 1234 5678": {"pii-landline", "pii-digits"},
        "02-123-4567": {"pii-landline"}, "010-1234-5678": {"pii-phone", "pii-digits"}, "2024-05-01에 만나": set(),
        "1234-5678-9012-3456": {"pii-card", "pii-digits"}, "1234567890": {"pii-digits"}, "123456789": set(),
        "naver.com 들어가봐": {"pii-domain"}, "www.example.co.kr": {"pii-domain", "pii-link"}, "3.5kg 빠짐": set(),
        "minji@example.com": {"pii-email"}, "@minji_99": {"pii-handle"}, "101동 1203호 살아": {"pii-unit"},
        "3동 앞에서": set(), "카톡 아이디 알려줘": {"pii-id-ask"}, "계좌번호 보내": {"pii-id-ask"}, "카톡해": set(),
        "ㅋㅋ 개웃겨 미쳤다 대박": set(), "배고파 죽겠어": set(), "존맛탱": set(), "개빡치네": set(),
    }
    for line, rules in expected.items():
        assert set(release._line_hits(guard, patterns, line)) == rules, line
    said = json.loads(release.SCAN_PATTERNS.read_text(encoding="utf-8"))
    rules = Guard()
    assert set(said["guard_rules"]) == {r["id"] for r in [*rules.rules, *rules.patterns]}
    assert set(said["tiers"]) == set(rules.tiers)
    ids = [p["id"] for p in said["patterns"]]
    assert len(set(ids)) == len(ids) and not set(ids) & set(said["guard_rules"])


def test_the_wrapper_scans_and_bundles_the_dataset(tmp_path: Path) -> None:
    """``release.sh dataset-bundle`` is refused before the scan; ``dataset-scan`` prints the counts; the bundle
    takes the repositories' ids and EXCLUDE (a path from where the wrapper was started); a missing EXCLUDE file
    stops the wrapper."""
    runs = ROOT / "runs" / f"test-release-dataset-{os.getpid()}"
    try:
        fake_corpus(runs)
        env = {**os.environ, "PY": sys.executable, "RUNS": str(runs), "DATASET_OUT": str(runs / "dataset"),
               "HF_REPO": "org/model"}

        def wrapper(action: str, **extra: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(["bash", str(ROOT / "scripts" / "ncp" / "release.sh"), action], cwd=tmp_path,
                                  env={**env, **extra}, capture_output=True, text=True, timeout=300, check=False)

        done = wrapper("dataset-bundle")
        assert done.returncode != 0 and "run dataset-scan" in done.stderr + done.stdout
        done = wrapper("dataset-scan")
        assert done.returncode == 0, done.stderr
        assert "| crisis | severe: self-harm and suicide | 1 | 0 | 1 |" in done.stdout
        assert "6 lines in 6 of 24 dialogues matched a rule" in done.stdout
        (tmp_path / "drop.txt").write_text("23\n")
        done = wrapper("dataset-bundle", EXCLUDE="drop.txt")
        assert done.returncode == 0, done.stderr
        card = (runs / "dataset" / "README.md").read_text(encoding="utf-8")
        assert "https://huggingface.co/org/model" in card and "by number: 23." in card
        assert yaml.safe_load(card.split("---\n")[1])["pretty_name"] == "ko-suda-banter-24k"
        done = wrapper("dataset-bundle", EXCLUDE="missing.txt")
        assert done.returncode != 0 and "missing.txt" in done.stderr
        done = wrapper("dataset-bundle", HF_DATASET_REPO="data/banter")
        assert done.returncode == 0, done.stderr
        assert "## Removed after review" not in (runs / "dataset" / "README.md").read_text(encoding="utf-8")
    finally:
        shutil.rmtree(runs, ignore_errors=True)
