# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 1.1 end to end (docs/stage1_1.md): where llama.cpp and torch are on the machine, the dry run through the
machine's own script: Stage 1's dry run as the inputs, the diagnostic, the filter, the patch phase and the reading on
the sealed suite v2's stand-ins."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ko_suda import dialogue
from ko_suda.common import read_jsonl
from ko_suda.stage2 import facts_of

ROOT = Path(__file__).resolve().parent.parent


def test_dry_run_end_to_end(llama_backend: Path) -> None:
    """Every part on stand-ins through the machine's script: the diagnostic read and its rules applied, the patch
    built from the full run's data as whole dialogues with Stage 0's persona, every cell and judge set of
    the reading on v2 done, every gate of v11 read, each file with its own prompt, v2 never opened, the blind sheet
    blind, and everything shown."""
    pytest.importorskip("torch")
    pytest.importorskip("sentencepiece")
    dry = ROOT / "runs" / f"dry-s11-test-{os.getpid()}"
    resolved = json.loads(llama_backend.read_text())
    env = {**os.environ, "PY": sys.executable, "KO_SUDA_LLAMA_CPP": resolved["root"], "DRY": str(dry)}
    try:
        done = subprocess.run(["bash", "scripts/ncp/stage1_1.sh", "dry"], cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=3_000, check=False)
        assert done.returncode == 0, (done.stdout + done.stderr)[-4_000:]
        root1, root11 = dry / "stage1", dry / "stage1_1"
        diag = json.loads((root1 / "patch" / "diag" / "diag.json").read_text())
        assert diag["dry_run"] is True and diag["sample"] == 12 and diag["rules"]["filter"] in (True, False)
        assert diag["overlap"]["found"] is True and diag["reference_phase"] == "pilot"
        chosen = json.loads((root1 / "patch" / "data" / "selection.json").read_text())
        source = read_jsonl(root1 / "full" / "data" / "kept.jsonl")
        assert chosen["source"] == str(root1 / "full" / "data" / "kept.jsonl") and chosen["source_kept"] == len(source)
        assert chosen["filter"]["taken"] is diag["rules"]["filter"]
        assert chosen["kept"] == len(source) - chosen["filter"]["left_out"] - chosen["filter"]["sealed_v2"]["left_out"]
        built = json.loads((root1 / "patch" / "sft" / "sft.json").read_text())
        assert (built["policy"], built["empty_slot"]) == ("whole", False)        # D1 withdrawn (Section 2a)
        assert built["engine_parity"]["identical"] == built["engine_parity"]["examples"] > 0
        assert built["train"]["examples"] == built["train"]["dialogues"]          # one example per dialogue
        evaluated = json.loads((root1 / "patch" / "eval.json").read_text())
        persona = json.loads((ROOT / "data" / "probes" / "persona.json").read_text(encoding="utf-8"))["banmal"]
        assert dialogue.system_text(persona, ()) == persona
        assert evaluated["systems"] == {"base": persona, "sft": persona}
        patch = json.loads((root1 / "patch" / "stage1.json").read_text())
        assert set(patch["cells"].values()) == {"done"} and patch["gates"]["verdict"] in ("go", "stop")

        result = json.loads((root11 / "stage1_1.json").read_text())
        assert (result["design"], result["suite"], result["dry_run"]) == ("stage1_1", "v2", True)
        assert set(result["cells"].values()) == {"done"}
        # rss 3, speed 3 + 1, ppl 2, dev 3 x 2, sealed 4, memory 2, judge 3 pairs + 4 sealed + 2 memory + 2 dev
        assert len(result["cells"]) == 3 + 4 + 2 + 6 + 4 + 2 + 11
        assert result["access"] == [] and not (root11 / "sealed_access.jsonl").exists()
        pilot = json.loads((root1 / "pilot" / "gguf" / "ko-suda-s1-pilot-export.json").read_text())["files"]
        patched = json.loads((root1 / "patch" / "gguf" / "ko-suda-s1-patch-export.json").read_text())["files"]
        assert result["arms"]["v10"]["sha256"] == pilot["q4_0"]["sha256"]
        assert result["arms"]["v11"]["sha256"] == patched["q4_0"]["sha256"]
        assert result["arms"]["float"]["sha256"] == patched["float"]["sha256"]
        for name, system in (("base", None), ("v10", None), ("float", None), ("v11", None)):
            rows = read_jsonl(root11 / "cells" / "sealed" / name / "conversations.jsonl")
            assert len(rows) == 16 and all(c["id"].startswith("stand-in-dev-") for c in rows)
            assert all(c.get("system") == system for c in rows), name
        for name in ("v10", "v11"):
            rows = read_jsonl(root11 / "cells" / "memory" / name / "conversations.jsonl")
            assert len(rows) == 8 and all(len(facts_of(c["system"])) == 2 for c in rows)
        gates = result["gates"]["v11"]
        assert set(gates) - {"status"} == {"S", "M", "P", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "X1", "X2", "X3", "X4",
                                           "B", "F", "R"}
        assert all(read in (True, False) for key, read in gates.items() if key != "status")
        assert result["gates"]["verdict"] in ("go", "stop")
        for pair in result["pairs"].values():
            assert pair["read"] is True
        sheet = (root11 / "blind" / "sheet.md").read_text(encoding="utf-8")
        key = json.loads((root11 / "blind" / "key.json").read_text())
        assert sheet.startswith("# ko-suda Stage 1.1: blind sheet") and len(key["items"]) == 4
        assert "v10" not in sheet and "v11" not in sheet
        report = (root11 / "stage1_1.md").read_text(encoding="utf-8")
        assert "DRY RUN" in report and "| R |" in report and "never made: at most 1.0% of replies" in report
        shown = subprocess.run(["bash", "scripts/ncp/stage1_1.sh", "show"], cwd=ROOT, capture_output=True, text=True,
                               env={**env, "ROOT1": str(root1), "ROOT11": str(root11)}, timeout=120, check=False)
        assert shown.returncode == 0, shown.stderr[-2_000:]
        for heading in ("# ko-suda Stage 1.1: the diagnostic", "# ko-suda Stage 1 (patch)",
                        "# ko-suda Stage 1.1: the patched file, read on the sealed suite v2"):
            assert heading in shown.stdout
    finally:
        shutil.rmtree(dry, ignore_errors=True)
