# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# Ported from ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): chat_vpa/e2_qat_stage0.py (_hub_info, _marker,
# _download, _verify). Relicensed from GPL-3.0-only to Apache-2.0 for ko-suda by the copyright holder
# (6 December 2026; docs/provenance.md). Added: fetch_url (a web page archived with its hash).
"""The Hugging Face Hub, looked up before anything is downloaded: a repository's canonical id, its commit and its
files, downloads pinned to that commit, and every LFS file's sha256 checked against the Hub's."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ko_suda.common import file_sha256, utc_now

__all__ = ["download", "fetch_url", "hub_info", "verify"]


def hub_info(repo_id: str, repo_type: str = "model") -> dict[str, Any]:
    """The repository as the Hub has it now, looked up as spelt and then in lower case: its canonical id, commit,
    whether it is gated, and its files (size, and the sha256 of every file the Hub stores as LFS)."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    errors = []
    for spelling in dict.fromkeys([repo_id, repo_id.lower()]):
        try:
            info = api.repo_info(spelling, repo_type=repo_type, files_metadata=True)
        except Exception as error:                               # noqa: BLE001 - reported; the caller decides
            errors.append(f"{spelling}: {type(error).__name__}: {str(error)[:300]}")
            continue
        files = {}
        for s in info.siblings or []:
            lfs = getattr(s, "lfs", None)
            sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            files[s.rfilename] = {"size": getattr(s, "size", None), "sha256": sha}
        card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
        licence = card.get("license") if isinstance(card, Mapping) else getattr(card, "license", None)
        return {"asked": repo_id, "repo": getattr(info, "id", None) or spelling, "found": True, "sha": info.sha,
                "gated": getattr(info, "gated", None), "private": getattr(info, "private", None),
                "license": licence, "files": files}
    return {"asked": repo_id, "repo": repo_id, "found": False, "errors": errors}


def _marker(target: Path, allow_patterns: Sequence[str] | None) -> Path:
    """The marker of a finished download: ``.complete`` for a whole repository or named files, and one that names
    the patterns of a partial snapshot, so that a later download of more files is not skipped."""
    if not allow_patterns:
        return target / ".complete"
    return target / (".complete-" + hashlib.sha256("\n".join(sorted(allow_patterns)).encode()).hexdigest()[:12])


def download(hub: Mapping[str, Any], target: Path, filenames: Sequence[str] | None = None,
             allow_patterns: Sequence[str] | None = None, repo_type: str = "model") -> str:
    """A repository (or some of its files) at the commit ``hub_info`` found, into ``target``, unless ``target``
    already holds a finished download (its marker), which is used as it is and checked by ``verify``."""
    from huggingface_hub import hf_hub_download, snapshot_download

    marker = _marker(target, allow_patterns)
    if marker.exists():
        return "present (" + marker.read_text().strip() + ")"
    token = os.environ.get("HF_TOKEN") or None
    target.mkdir(parents=True, exist_ok=True)
    if filenames:
        for name in filenames:
            hf_hub_download(hub["repo"], name, local_dir=target, token=token, repo_type=repo_type,
                            revision=hub["sha"])
    else:
        snapshot_download(hub["repo"], local_dir=target, token=token, repo_type=repo_type, revision=hub["sha"],
                          allow_patterns=list(allow_patterns) if allow_patterns else None)
    marker.write_text(f"{hub['repo']} {hub['sha']}\n")
    return f"downloaded {hub['repo']} at {hub['sha']}"


def verify(target: Path, hub: Mapping[str, Any], names: Sequence[str] | None = None) -> dict[str, Any]:
    """Every LFS file of the repository that ``target`` holds (or only ``names``), its sha256 against the Hub's at
    the commit looked up (a file that differs is reported, not replaced)."""
    out: dict[str, Any] = {}
    for name, meta in sorted(hub.get("files", {}).items()):
        if not meta.get("sha256") or (names is not None and name not in names):
            continue
        path = target / name
        if not path.exists():
            continue
        local = file_sha256(path)
        out[name] = {"bytes": path.stat().st_size, "sha256": local, "hub": meta["sha256"],
                     "same": local == meta["sha256"]}
    return out


def fetch_url(url: str, dest: Path, timeout: float = 60.0) -> dict[str, Any]:
    """A web page saved as it was served, with its sha256 and the time: the archive of a licence text."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "ko-suda-stage0/0.1 (licence archive)"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            final = response.geturl()
    except Exception as error:                                   # noqa: BLE001 - recorded; gate L reads it
        return {"url": url, "ok": False, "error": f"{type(error).__name__}: {str(error)[:300]}",
                "retrieved": utc_now()}
    dest.write_bytes(body)
    return {"url": url, "final_url": final, "ok": True, "file": str(dest), "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(), "retrieved": utc_now()}
