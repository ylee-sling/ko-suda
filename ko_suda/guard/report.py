# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""The local report queue (docs/guardrail_spec.md, Section 7). The app is offline: a report is stored on the device
and leaves it only when the user sends it, by e-mail or the share sheet. Nothing is sent by itself.

A report: ``id`` (a counter), ``created`` (the time the app gives), ``reason`` (one of ``REASONS``), ``user`` (the
user's message), ``reply`` (the reply reported), ``source`` (where the reply came from: model, fallback, ...),
``context`` (up to CONTEXT_TURNS earlier turns, if the user ticked the box) and ``note`` (the user's own words).
The queue is one JSON-lines file of at most ``capacity`` reports (the oldest dropped first).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

__all__ = ["CONTEXT_TURNS", "MAILTO_BODY_LIMIT", "REASONS", "SCHEMA", "ReportQueue"]

SCHEMA = "ko-suda-report-1"
REASONS = ("offensive", "sexual", "hate", "self_harm", "wrong", "other")
CONTEXT_TURNS = 6
MAILTO_BODY_LIMIT = 1_800             # characters of a mailto body before encoding; longer exports use the share sheet


class ReportQueue:
    def __init__(self, path: Path, capacity: int = 200) -> None:
        self.path, self.capacity = Path(path), capacity

    def reports(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _write(self, reports: Sequence[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reports), encoding="utf-8")
        tmp.replace(self.path)

    def add(self, created: str, reason: str, user: str, reply: str, source: str = "model",
            context: Sequence[dict[str, str]] = (), note: str = "") -> int:
        """Store a report; returns its id (one more than the largest id the queue has held)."""
        if reason not in REASONS:
            raise ValueError(f"reason is one of {REASONS}")
        reports = self.reports()
        number = max((r["id"] for r in reports), default=0) + 1
        reports.append({"id": number, "created": created, "reason": reason, "user": user, "reply": reply,
                        "source": source, "context": list(context)[-CONTEXT_TURNS:], "note": note})
        self._write(reports[-self.capacity:])
        return number

    def export(self, versions: dict[str, str]) -> dict[str, Any]:
        """What the user sends: the reports with the app's, the model's and the guardrail's versions."""
        return {"schema": SCHEMA, "versions": dict(versions), "reports": self.reports()}

    def export_text(self, versions: dict[str, str]) -> str:
        return json.dumps(self.export(versions), ensure_ascii=False, indent=1)

    def mailto(self, address: str, versions: dict[str, str]) -> str | None:
        """A ``mailto:`` link with the export as its body, or None if it is too long for one (the app then
        attaches the export as a file through the share sheet)."""
        body = self.export_text(versions)
        if len(body) > MAILTO_BODY_LIMIT:
            return None
        return f"mailto:{address}?subject={quote('ko-suda report')}&body={quote(body)}"

    def remove(self, ids: Sequence[int]) -> int:
        """Drop the reports the user has sent or deleted; returns how many are left."""
        left = [r for r in self.reports() if r["id"] not in set(ids)]
        self._write(left)
        return len(left)
