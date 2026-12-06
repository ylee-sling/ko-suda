# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 0's ``models`` part as the server runs it (not the dry branch), with the Hub and the web replaced by
local fakes that serve the dry run's stand-ins: the lookups, the pinned downloads, the licence archive, the
conversions, and what happens when Google's QAT repositories are refused. Needs llama.cpp b13002."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("sentencepiece")

from ko_suda import hub, stage0  # noqa: E402
from ko_suda.tiny import build_tiny  # noqa: E402

COMMIT = "0123456789abcdef0123456789abcdef01234567"
OFFICIAL = "gemma-3-1b-it-q4_0.gguf"
TERMS_PAGE = b"<html><body><h1>Gemma Terms of Use</h1><p>Last modified: April 1, 2026</p></body></html>"


@pytest.fixture(scope="module")
def stand_ins(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    return build_tiny(tmp_path_factory.mktemp("tiny"))


def fake_hub(monkeypatch: pytest.MonkeyPatch, stand_ins: dict[str, str], llama_backend: Path,
             refuse: tuple[str, ...] = ()) -> list[str]:
    """Replace the Hub and the web: every repository is listed, the ones in ``refuse`` cannot be downloaded."""
    backend = json.loads(llama_backend.read_text())
    cpu = Path(backend["cpu"]["dir"])
    tool_env = {**(backend["cpu"].get("env") or {}), "LD_LIBRARY_PATH": str(cpu)}
    sources = {stage0.REPOS["float"]: stand_ins["float"], stage0.REPOS["qat_unquantized"]: stand_ins["qat"]}
    calls: list[str] = []

    def hub_info(repo_id: str, repo_type: str = "model") -> dict[str, Any]:
        files = {"README.md": {"size": 10, "sha256": None}}
        if repo_id == stage0.REPOS["qat_gguf"]:
            files[OFFICIAL] = {"size": 1, "sha256": None}
        else:
            files["model.safetensors"] = {"size": 1, "sha256": None}
        return {"asked": repo_id, "repo": repo_id, "found": True, "sha": COMMIT, "gated": "manual",
                "private": False, "license": "gemma", "files": files}

    def download(info: dict[str, Any], target: Path, filenames: Any = None, allow_patterns: Any = None,
                 repo_type: str = "model") -> str:
        calls.append(info["repo"])
        key = next(k for k, v in stage0.REPOS.items() if v == info["repo"])
        if key in refuse:
            raise PermissionError("403: access to this gated repository is refused")
        target.mkdir(parents=True, exist_ok=True)
        (target / "README.md").write_text(f"---\nlicense: gemma\n---\n# {info['repo']}\n")
        if key == "qat_gguf":                  # Google's file: Q4_0 with a float16 token table
            assert filenames == [OFFICIAL, "README.md"]
            bf16 = target / "bf16.gguf"
            subprocess.run([sys.executable, backend["src"]["converter"], stand_ins["qat"],
                            "--outtype", "bf16", "--outfile", str(bf16)], check=True, capture_output=True)
            subprocess.run([str(cpu / "llama-quantize"), "--token-embedding-type", "f16", str(bf16),
                            str(target / OFFICIAL), "Q4_0", "2"], check=True, capture_output=True,
                           env=tool_env)
            bf16.unlink()
        else:
            shutil.copytree(sources[info["repo"]], target, dirs_exist_ok=True)
        return f"downloaded {info['repo']} at {info['sha']}"

    def fetch_url(url: str, dest: Path, timeout: float = 60.0) -> dict[str, Any]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(TERMS_PAGE)
        return {"url": url, "final_url": url, "ok": True, "file": str(dest), "bytes": len(TERMS_PAGE),
                "sha256": hashlib.sha256(TERMS_PAGE).hexdigest(), "retrieved": "2026-12-06T00:00:00Z"}

    monkeypatch.setattr(hub, "hub_info", hub_info)
    monkeypatch.setattr(hub, "download", download)
    monkeypatch.setattr(hub, "verify", lambda target, info, names=None: {})
    monkeypatch.setattr(hub, "fetch_url", fetch_url)
    return calls


def run_models(tmp_path: Path, llama_backend: Path) -> dict[str, Any]:
    args = argparse.Namespace(run=tmp_path / "run", assets=tmp_path / "assets", backend=llama_backend, dry=False,
                              threads=2)
    (tmp_path / "run").mkdir()
    return stage0.models(args)


def test_models_with_all_three_repositories(tmp_path: Path, llama_backend: Path, stand_ins: dict[str, str],
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_hub(monkeypatch, stand_ins, llama_backend)
    out = run_models(tmp_path, llama_backend)
    assert calls == list(stage0.REPOS.values()) and out["dry_run"] is False and out["notes"] == []
    assert list(out["variants"]) == list(stage0.VARIANTS)
    assert out["variants"]["qat-official"]["gguf"].endswith(OFFICIAL)
    assert {n: v["base"] for n, v in out["variants"].items()} == {
        "float": None, "ptq-q4_0": "float", "ptq-q4_k_m": "float", "qat-float": None, "qat-q4_0": "qat-float",
        "qat-official": "qat-float"}
    assert {n: c["equal_share"] for n, c in out["checks"].items()} == {
        "ptq-q4_0": 1.0, "qat-q4_0": 1.0, "qat-official": 1.0}
    licence = out["license"]
    assert set(licence["cards"]) == set(stage0.REPOS)
    assert all(card["commit"] == COMMIT and card["license_tag"] == "gemma" for card in licence["cards"].values())
    assert all(page["ok"] and page["last_modified"] == "April 1, 2026" for page in licence["terms"].values())
    archived = tmp_path / "run" / "license"
    assert (archived / "gemma-terms.html").read_bytes() == TERMS_PAGE
    assert (archived / "float.README.md").exists() and (archived / "qat_gguf.README.md").exists()
    assert out["generation_config"]["top_k"] == 64
    assert json.loads((tmp_path / "run" / "models.json").read_text())["variants"].keys() == out["variants"].keys()


def test_the_audit_runs_without_the_qat_repositories(tmp_path: Path, llama_backend: Path, stand_ins: dict[str, str],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """Google's two QAT repositories listed but refused (their gates are their own): the float checkpoint and its
    two PTQ files are audited, every cell runs, and the reading says what was left out."""
    fake_hub(monkeypatch, stand_ins, llama_backend, refuse=("qat_unquantized", "qat_gguf"))
    out = run_models(tmp_path, llama_backend)
    assert list(out["variants"]) == ["float", "ptq-q4_0", "ptq-q4_k_m"]
    assert len(out["notes"]) == 2 and all("did not download" in note for note in out["notes"])
    run = tmp_path / "run"
    resolved = json.loads(llama_backend.read_text())
    backend = run / "backend.json"
    backend.write_text(json.dumps({**resolved, "gpu": {**resolved["cpu"], "stands_in": "the CPU build (test)"}}))
    for device in ("cpu", "gpu"):
        args = argparse.Namespace(run=run, backend=backend, device=device, dry=True, threads=None)
        assert stage0.cells(args) == 0
    result = stage0.read_stage0(run)
    # 1 tok + 2 files x 3 load modes + 3 ppl + 5 CPU speed + 4 GPU speed + 6 banter cells
    assert set(result["cells"].values()) == {"done"} and len(result["cells"]) == 25
    every = ["default", "no-mmap", "no-repack"]
    assert result["gates"] == {"L": True, "S": {"ptq-q4_0": True, "ptq-q4_k_m": True},
                               "M": {"ptq-q4_0": True, "ptq-q4_k_m": True},
                               "M_modes": {"ptq-q4_0": every, "ptq-q4_k_m": every},
                               "passing": ["ptq-q4_0", "ptq-q4_k_m"], "verdict": "go"}
    assert list(result["banter"]) == ["float", "ptq-q4_0", "ptq-q4_k_m"]
    assert set(result["against_float"]) == {"ptq-q4_0", "ptq-q4_k_m"}
    report = stage0.render(result)
    assert "did not download" in report and "DRY RUN" not in report and "Gate L (licence archive): pass" in report
    assert not list((run / "cells" / "ppl").glob("*/base.logits"))          # the saved logits are cleaned up


def test_a_refused_float_repository_stops_with_instructions(tmp_path: Path, llama_backend: Path, stand_ins: dict[str, str],
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    fake_hub(monkeypatch, stand_ins, llama_backend, refuse=("float",))
    with pytest.raises(SystemExit, match="accept Gemma's terms"):
        run_models(tmp_path, llama_backend)
