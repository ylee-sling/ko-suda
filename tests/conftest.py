# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Shared test configuration.

Rules (CLAUDE.md): a reference is computed independently of the function under test (by hand, by an explicit
loop, or by another library); seeds are fixed; values are compared, not only shapes; everything runs on the CPU.
Korean text in the tests is test data and is written as it is.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def llama_backend(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """llama.cpp b13002 where ko_suda.env finds it on this machine (KO_SUDA_LLAMA_CPP, the repository's
    runs/assets/llama.cpp, ...), described in a JSON file as setup writes it. Skips unless it is ready for the dry
    run (a source with its converter and a build that runs on the CPU)."""
    from ko_suda.env import llama_dir, ready, resolve

    directory, _ = llama_dir()
    resolved = resolve(directory)
    problems = ready(resolved, "dry")
    if problems:
        pytest.skip(f"llama.cpp b13002 is not ready on this machine (KO_SUDA_LLAMA_CPP): {'; '.join(problems)[:300]}")
    path = tmp_path_factory.mktemp("llama") / "backend.json"
    path.write_text(json.dumps(resolved))
    return path


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Stage 0's stand-ins (``ko_suda.tiny.build_tiny``): two tiny Gemma 3 checkpoints with their SentencePiece
    tokenizer. Skips without torch or sentencepiece."""
    pytest.importorskip("torch")
    pytest.importorskip("sentencepiece")
    from ko_suda.tiny import build_tiny

    return build_tiny(tmp_path_factory.mktemp("tiny-models"))
