# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# Ported from ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): chat_vpa/e2_qat_rollouts.py (chunk_paths,
# done_numbers, spent_seconds, ChunkWriter). Relicensed from GPL-3.0-only to Apache-2.0 for ko-suda by the copyright
# holder (6 December 2026; docs/provenance.md). The records are ko-suda's own (whole dialogues and judgements, not
# token rollouts), the pool is ko_suda.engine.run_pool, and the time budget is the caller's.
"""Resumable writing of the teacher's answers (docs/stage1.md, Section 4): records written in chunks as they
finish, each chunk whole with a metadata file written last (``chunk-NNNNN.jsonl`` and ``.json``), so that a stopped
writer resumes with the numbers no finished chunk holds. A request that fails twice is recorded in
``failed.jsonl`` and its number is not tried again by that run.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from ko_suda.common import write_json
from ko_suda.engine import run_pool

__all__ = ["ChunkWriter", "chunk_paths", "done_numbers", "read_records", "spent_seconds", "write_numbers"]


def chunk_paths(out: Path, index: int) -> tuple[Path, Path]:
    """The records and the metadata of chunk ``index``; the metadata is written last."""
    return out / f"chunk-{index:05d}.jsonl", out / f"chunk-{index:05d}.json"


def _chunks(out: Path) -> list[Path]:
    return sorted(p for p in Path(out).glob("chunk-*.json") if p.with_suffix(".jsonl").exists())


def read_records(out: Path) -> list[dict[str, Any]]:
    """Every record of the finished chunks under ``out``, in the order of their numbers."""
    records: list[dict[str, Any]] = []
    for meta in _chunks(out):
        with open(meta.with_suffix(".jsonl"), encoding="utf-8") as handle:
            records.extend(json.loads(line) for line in handle if line.strip())
    return sorted(records, key=lambda r: r["number"])


def done_numbers(out: Path) -> set[int]:
    return {record["number"] for record in read_records(out)}


def spent_seconds(out: Path) -> float:
    """The writing time of every finished chunk under ``out`` (what a time budget counts)."""
    return sum(json.loads(p.read_text())["seconds"] for p in _chunks(out))


class ChunkWriter:
    """Records written in chunks of ``size`` as they finish (module docstring)."""

    def __init__(self, out: Path, size: int) -> None:
        self.out, self.size = Path(out), size
        self.out.mkdir(parents=True, exist_ok=True)
        self.index = len(_chunks(self.out))
        self.pending: list[dict[str, Any]] = []
        self.since = time.monotonic()
        self.written = 0

    def add(self, record: dict[str, Any]) -> None:
        self.pending.append(record)
        if len(self.pending) >= self.size:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        records = sorted(self.pending, key=lambda r: r["number"])
        self.pending = []
        data, info = chunk_paths(self.out, self.index)
        tmp = data.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        tmp.replace(data)
        now = time.monotonic()
        seconds, self.since = now - self.since, now
        tokens = sum(int(r.get("tokens") or 0) for r in records)
        write_json(info, {"chunk": self.index, "records": len(records), "seconds": seconds,
                          "generated_tokens": tokens, "prompt_tokens": sum(int(r.get("prompt_tokens") or 0)
                                                                           for r in records),
                          "first_number": records[0]["number"], "last_number": records[-1]["number"],
                          "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
        self.index += 1
        self.written += len(records)
        print(f"  {self.out.name} chunk {self.index - 1}: {len(records)} records in {seconds:.0f} s "
              f"({tokens / max(seconds, 1e-9):.0f} generated tokens/s)", flush=True)


def write_numbers(out: Path, numbers: Iterable[int], work: Callable[[int], dict[str, Any]], workers: int,
                  chunk: int, alive: Callable[[], bool] = lambda: True) -> dict[str, int]:
    """``work(number)`` (a record with that ``number``) for every number that no finished chunk under ``out``
    holds, by ``workers`` threads; the records written in chunks of ``chunk``. Returns what finished and failed."""
    out = Path(out)
    todo: Sequence[int] = sorted(set(numbers) - done_numbers(out)) if out.exists() else sorted(set(numbers))
    writer = ChunkWriter(out, chunk)
    failed: list[dict[str, Any]] = []

    def collect(index: int, record: Any, error: str | None) -> None:
        if error is not None:
            failed.append({"number": todo[index], "error": error})
        else:
            writer.add(record)

    counts = run_pool(len(todo), lambda index: work(todo[index]), workers, collect, alive) if todo else \
        {"finished": 0, "failed": 0}
    writer.flush()
    if failed:
        with open(out / "failed.jsonl", "a", encoding="utf-8") as handle:
            for row in failed:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"asked": len(todo), "finished": int(counts["finished"]), "failed": len(failed)}
