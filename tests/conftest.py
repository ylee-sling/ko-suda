# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Shared test configuration.

Rules (CLAUDE.md): a reference is computed independently of the function under test (by hand, by an explicit
loop, or by another library); seeds are fixed; values are compared, not only shapes; everything runs on the CPU.
Korean text in the tests is test data and is written as it is.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def llama_dir() -> Path | None:
    """llama.cpp b13002 as chat-VPA's setup lays it out (src/, cpu/, backend.json), where this machine has it."""
    for candidate in (os.environ.get("KO_SUDA_LLAMA"), Path.home() / "chat-VPA" / "runs" / "assets" / "llama.cpp"):
        if candidate and (Path(candidate) / "backend.json").exists():
            return Path(candidate)
    return None


@pytest.fixture
def llama() -> Path:
    found = llama_dir()
    if found is None:
        pytest.skip("llama.cpp b13002 is not on this machine (KO_SUDA_LLAMA)")
    return found
