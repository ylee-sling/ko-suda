# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Small shared helpers: JSON files written atomically, hashes, logged subprocesses, the repository's paths."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = ["DATA", "ROOT", "file_sha256", "read_jsonl", "run_logged", "utc_now", "write_json", "write_jsonl"]

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def write_json(path: str | Path, value: Any) -> None:
    """``value`` as indented UTF-8 JSON, written to a temporary file and moved into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run_logged(cmd: Sequence[Any], log: str | Path, env: Mapping[str, str] | None = None) -> str:
    """Run ``cmd`` with its output appended to ``log``; a non-zero exit raises with the log's last lines.
    Returns what this command wrote (stdout and stderr together)."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(str(c) for c in cmd)}\n")
        handle.flush()
        start = handle.tell()
        result = subprocess.run([str(c) for c in cmd], stdout=handle, stderr=subprocess.STDOUT, check=False,
                                env={**os.environ, **(env or {})})
    with open(log, encoding="utf-8", errors="replace") as handle:
        handle.seek(start)
        text = handle.read()
    if result.returncode != 0:
        tail = "\n".join(text.splitlines()[-30:])
        raise RuntimeError(f"{cmd[0]} exited with {result.returncode}:\n{tail}")
    return text
