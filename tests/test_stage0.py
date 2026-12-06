# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Stage 0 (ko_suda/stage0.py): its parsers on llama-perplexity's own output (build 13002), the scored span worked
out by hand, the plan, and, where llama.cpp is on the machine, the dry run end to end."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from ko_suda.stage0 import (
    BUSY_MIB,
    LOAD_MODES,
    RSS_CAP,
    SIZE_CAP,
    VARIANTS,
    Plan,
    gate_m,
    gpu_guard,
    parse_kld,
    parse_ppl,
    scored_text,
)

ROOT = Path(__file__).resolve().parent.parent

# As printed by llama-perplexity b13002 on the dry run's stand-ins (timestamps as the logger writes them).
BASE_OUTPUT = """\
0.00.025.199 I perplexity: saving all logits to base.logits
0.00.026.000 I perplexity: calculating perplexity over 38 chunks, n_ctx=64, batch_size=64, n_seq=1
0.00.028.213 I perplexity: 0.00 seconds per pass - ETA 0.00 minutes
[1]151.2345,[2]149.0001,
0.00.129.241 I Final estimate: PPL = 145.6473 +/- 14.34638
"""
KLD_OUTPUT = """\
  38     160.5334 ±   15.6481       0.09893 ±    0.01238       0.05612 ±    0.00235     3.879 ±  0.234 %    85.484 ±  1.027 %

====== Perplexity statistics ======
Mean PPL(Q)                   : 160.533377 ±  15.648136
Mean PPL(base)                : 145.412305 ±  14.299366
Cor(ln(PPL(Q)), ln(PPL(base))):  99.20%
Mean ln(PPL(Q)/PPL(base))     :   0.098929 ±   0.012378
Mean PPL(Q)/PPL(base)         :   1.103988 ±   0.013665
Mean PPL(Q)-PPL(base)         :  15.121072 ±   2.319173

====== KL divergence statistics ======
Mean    KLD:   0.056116 ±   0.002350
Maximum KLD:   0.961761
99.9%   KLD:   0.718033
99.0%   KLD:   0.351931
95.0%   KLD:   0.214158
Median  KLD:   0.031483

====== Token probability statistics ======
Mean    Δp: -0.806 ± 0.111 %
RMS Δp    :  3.879 ± 0.234 %
Same top p: 85.484 ± 1.027 %
"""


def test_perplexity_output_is_parsed() -> None:
    assert parse_ppl(BASE_OUTPUT) == {"ppl": 145.6473, "ppl_unc": 14.34638, "chunks": 38, "context": 64}
    kld = parse_kld(KLD_OUTPUT)
    assert kld["ppl"] == 160.533377 and kld["ppl_unc"] == 15.648136 and kld["ppl_base"] == 145.412305
    assert kld["ln_ratio"] == 0.098929 and kld["ln_ratio_unc"] == 0.012378
    assert kld["kld"] == 0.056116 and kld["kld_unc"] == 0.00235 and kld["kld_max"] == 0.961761
    assert kld["kld_p99"] == 0.351931
    assert kld["same_top"] == pytest.approx(0.85484) and kld["same_top_unc"] == pytest.approx(0.01027)


def test_output_that_lost_its_last_lines_is_refused() -> None:
    with pytest.raises(ValueError):
        parse_kld(KLD_OUTPUT[:KLD_OUTPUT.index("====== Token probability")])
    with pytest.raises(ValueError):
        parse_ppl(BASE_OUTPUT.splitlines()[0])
    negative = parse_kld(KLD_OUTPUT.replace("0.098929", "-0.004823"))
    assert negative["ln_ratio"] == -0.004823


def test_scored_span_by_hand() -> None:
    # 19 tokens at a context of 8: two whole chunks. In each, positions 5, 6 and 7 are scored (context // 2 + 1 on).
    pieces = ["<bos>", "안", "녕", " ", "ㅋ", "하", "세", "요", "!", "a", "b", "c", "d", "가", " ", [237, 149, 156],
              "x", "y", "z"]
    scored = scored_text(pieces, 8)
    # chunk 0: "하세요" (3 characters, 3 syllables); chunk 1: "가", " ", the bytes of U+D55C (one syllable).
    assert scored == {"chunks": 2, "tokens": 6, "chars": 5, "syllables": 5}
    assert scored_text(pieces[:7], 8) == {"chunks": 0, "tokens": 0, "chars": 0, "syllables": 0}


def test_the_registered_plan_and_gates() -> None:
    plan = Plan()
    assert (plan.context, plan.threads, plan.scripts, plan.turns, plan.seeds) == (2048, 4, 60, 12, 2)
    assert (plan.raw_scripts, plan.raw_seeds, plan.n_predict, plan.ppl_context) == (20, 1, 96, 256)
    assert SIZE_CAP == 900 * 10**6 and RSS_CAP == 1500 * 10**6
    assert list(VARIANTS) == ["float", "ptq-q4_0", "ptq-q4_k_m", "qat-float", "qat-q4_0", "qat-official"]
    assert [name for name, (_, _, ships) in VARIANTS.items() if ships] == ["ptq-q4_0", "ptq-q4_k_m", "qat-q4_0",
                                                                           "qat-official"]
    assert {name: base for name, (_, base, _) in VARIANTS.items() if base} == {
        "ptq-q4_0": "float", "ptq-q4_k_m": "float", "qat-q4_0": "qat-float", "qat-official": "qat-float"}
    dry = Plan.dry()
    assert dry.scripts < plan.scripts and dry.context < plan.context and dry.context % dry.parallel == 0


def test_load_modes_are_llama_cpp_flags() -> None:
    assert LOAD_MODES == {"default": (), "no-mmap": ("-lm", "none"), "no-repack": ("-nr",)}


def test_gate_m_passes_on_any_mode_and_fails_only_when_every_mode_is_read() -> None:
    over, under = RSS_CAP + 1, RSS_CAP
    assert gate_m({"default": over, "no-mmap": over, "no-repack": under}) is True     # one mode is enough
    assert gate_m({"default": under, "no-mmap": None, "no-repack": None}) is True     # even before the others
    assert gate_m({"default": over, "no-mmap": over, "no-repack": over}) is False
    assert gate_m({"default": over, "no-mmap": None, "no-repack": over}) is None      # one mode not read
    assert gate_m({}) is None


class FakeSmi:
    """nvidia-smi's answers in turn: (MiB in use, holders) or None."""

    def __init__(self, *answers: tuple[int, list[str]] | None) -> None:
        self.answers, self.calls = list(answers), 0

    def __call__(self) -> tuple[int, list[str]] | None:
        self.calls += 1
        return self.answers[min(self.calls, len(self.answers)) - 1]


def test_gpu_guard_follows_env_sh() -> None:
    naps: list[float] = []
    quiet = FakeSmi((BUSY_MIB - 1, ["123, python, 600 MiB"]))     # under the threshold: env.sh's check passes too
    assert gpu_guard(quiet, environ={}, sleep=naps.append) == f"{BUSY_MIB - 1} MiB in use" and quiet.calls == 1
    releasing = FakeSmi((4_000, ["77, llama-server, 4000 MiB"]), (3, []))   # a server that has just exited
    assert gpu_guard(releasing, environ={}, sleep=naps.append) == "3 MiB in use" and naps == [2.0]
    busy = FakeSmi((9_000, ["42, python, 9000 MiB"]))
    with pytest.raises(SystemExit, match="9000 MiB.*42, python"):
        gpu_guard(busy, environ={}, attempts=3, sleep=naps.append)
    assert busy.calls == 3
    allowed = FakeSmi((9_000, []))
    assert gpu_guard(allowed, environ={"ALLOW_BUSY_GPU": "1"}).startswith("not checked") and allowed.calls == 0
    assert gpu_guard(FakeSmi(None), environ={}).startswith("not checked")


def test_dry_run_end_to_end(llama_backend: Path) -> None:
    """The whole pipeline on the stand-ins through the machine's script: every cell done, the gates read, the
    builds and the machine recorded."""
    pytest.importorskip("torch")
    pytest.importorskip("sentencepiece")
    dry = ROOT / "runs" / f"dry-test-{os.getpid()}"
    resolved = json.loads(llama_backend.read_text())
    env = {**os.environ, "PY": sys.executable, "KO_SUDA_LLAMA_CPP": resolved["root"], "DRY": str(dry)}
    try:
        done = subprocess.run(["bash", "scripts/ncp/stage0.sh", "dry"], cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=1_800, check=False)
        assert done.returncode == 0, (done.stdout + done.stderr)[-4_000:]
        result = json.loads((dry / "stage0" / "stage0.json").read_text())
        # 1 tok + 4 files x 3 load modes + 6 ppl + 9 CPU speed + 6 GPU speed + 10 banter cells
        assert result["dry_run"] is True and len(result["cells"]) == 44
        assert set(result["cells"].values()) == {"done"}
        assert list(result["variants"]) == list(VARIANTS)
        assert result["gates"]["verdict"] == "go" and result["gates"]["L"] is False       # terms are not fetched dry
        assert set(result["gates"]["passing"]) == {"ptq-q4_0", "ptq-q4_k_m", "qat-q4_0", "qat-official"}
        assert all(modes == list(LOAD_MODES) for modes in result["gates"]["M_modes"].values())
        # Each Q4_0 file is Q4_0 of the checkpoint it was made from, block for block.
        assert {name: check["equal_share"] for name, check in result["checks"].items()} == {
            "ptq-q4_0": 1.0, "qat-q4_0": 1.0, "qat-official": 1.0}
        assert result["variants"]["qat-official"]["token_table"]["type"] == "F16"
        assert result["variants"]["ptq-q4_0"]["token_table"]["type"] == "Q8_0"
        tok = result["tok"]
        assert tok["lines"] == 565 and tok["template_parity"] == {**tok["template_parity"], "identical": 3, "of": 3}
        assert tok["sentencepiece_parity"] == {"lines": 565, "identical": 565}
        assert tok["fertility"]["all"]["roundtrip"] == 565
        assert result["ppl"]["float"]["chunks_match"] is True
        for name in ("ptq-q4_0", "ptq-q4_k_m", "qat-q4_0", "qat-official"):
            row = result["ppl"][name]
            assert row["kld"] > 0 and 0 < row["same_top"] <= 1 and row["bits_per_syllable"] > 0
            memory = result["variants"][name]["memory"]
            assert list(memory) == list(LOAD_MODES) and all(m["peak"] > 0 for m in memory.values())
            assert memory["no-mmap"]["flags"] == ["-lm", "none"] and memory["no-repack"]["flags"] == ["-nr"]
            assert memory["default"]["peak"] == result["variants"][name]["peak_rss"]
            assert result["speed"]["cpu"][f"{name}@no-repack"]["mode"] == "no-repack"
            assert result["banter"][name]["deploy"]["settings_match"] is True
            assert result["banter"][name]["raw"]["settings_match"] is True
            assert result["banter"][name]["deploy"]["conversations"] == 12
        report = (dry / "stage0" / "stage0.md").read_text(encoding="utf-8")
        assert "DRY RUN" in report and "## 6. Banter baseline" in report and "passing modes" in report
        # The run's record: the builds it used, the CPU build standing in for the GPU's, and this machine.
        record = json.loads((dry / "stage0" / "backend.json").read_text())
        assert record["cpu"]["dir"] == resolved["cpu"]["dir"] and record["gpu"]["dir"] == resolved["cpu"]["dir"]
        assert record["gpu"]["stands_in"] and record["src"]["dir"] == resolved["src"]["dir"]
        assert record["machine"]["hostname"] == socket.gethostname()
        assert f"Machine: {socket.gethostname()};" in report and f"CPU build: {resolved['cpu']['dir']};" in report
    finally:
        shutil.rmtree(dry, ignore_errors=True)


def test_run_reports_a_job_that_fails_and_keeps_show_out_of_its_log(llama_backend: Path) -> None:
    """``stage0.sh run`` on a private tmux server, its job made to fail at once (the read part without the models
    part): run shows the job's own output and stops with its exit code and the log's path instead of saying it
    started; the log holds the job's output and nothing of show; show reports the failure and leaves the log as it
    was."""
    pytest.importorskip("torch")
    if shutil.which("tmux") is None:
        pytest.skip("tmux is not installed")
    resolved = json.loads(llama_backend.read_text())
    run = ROOT / "runs" / f"run-test-{os.getpid()}"
    session = f"ko-suda-test-{os.getpid()}"
    tmux_dir = tempfile.mkdtemp(prefix="kt", dir="/tmp")
    env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE", "KO_SUDA_SESSION")}
    env.update({"PY": sys.executable, "KO_SUDA_LLAMA_CPP": resolved["root"], "RUN": str(run), "PARTS": "read",
                "SESSION": session, "REQUIRE_GPU": "0", "TMUX_TMPDIR": tmux_dir, "START_WAIT": "120"})

    def stage0(action: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["bash", "scripts/ncp/stage0.sh", action], cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=600, check=False)

    try:
        done = stage0("run")
        log = run / "stage0.log"
        assert done.returncode == 1, done.stdout + done.stderr
        assert "started in tmux session" not in done.stdout
        assert "== read" in done.stdout and "the read part needs the files of the models part" in done.stdout
        assert "exited with 1 after about" in done.stderr and str(log) in done.stderr
        text = log.read_text()
        first = rf"\[[-0-9: ]+\] job started on \S+ in tmux session '{session}': \S*bash {ROOT}/scripts/ncp/stage0.sh fg"
        assert re.fullmatch(first, text.splitlines()[0]), text.splitlines()[0]
        assert "llama.cpp: ready for the CPU cells" in text and "the read part needs the files" in text
        assert text.splitlines()[-1].endswith("job exited with 1")
        assert "no reading yet" not in text and "nothing has run yet" not in text
        assert (run / "stage0.exit").read_text().strip() == "1"
        listed = subprocess.run(["tmux", "has-session", "-t", f"={session}"], env=env, capture_output=True, check=False)
        assert listed.returncode != 0
        shown = stage0("show")
        assert shown.returncode == 0, shown.stderr
        assert "no reading yet" in shown.stdout and "the last detached run FAILED (exit 1)" in shown.stdout
        assert log.read_text() == text
    finally:
        subprocess.run(["tmux", "kill-server"], env=env, capture_output=True, check=False)
        shutil.rmtree(tmux_dir, ignore_errors=True)
        shutil.rmtree(run, ignore_errors=True)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_a_stop_signal_unwinds_so_that_servers_are_stopped(tmp_path: Path, sig: signal.Signals) -> None:
    """What a stopped detached run sends ko_suda.stage0 (SIGTERM; SIGHUP from a closed terminal) ends it as an
    exception: a ``with`` block's exit runs, as engine.Server's does to stop its llama-server."""
    marker = tmp_path / "stopped"
    code = f"""
import contextlib, time
from ko_suda.stage0 import _exit_on_signals

_exit_on_signals()

@contextlib.contextmanager
def server():
    try:
        yield
    finally:
        open({str(marker)!r}, "w").write("stopped")

with server():
    print("ready", flush=True)
    time.sleep(30)
"""
    child = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    assert child.stdout is not None and child.stdout.readline().strip() == "ready"
    child.send_signal(sig)
    assert child.wait(timeout=10) == 128 + sig and marker.read_text() == "stopped"
    child.stdout.close()
