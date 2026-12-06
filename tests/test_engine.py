# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# The command-line and request tests follow ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4):
# tests/test_e2_qat_engine.py. Apache-2.0 by the copyright holder's authorisation (6 December 2026).
"""llama.cpp's server as the engine (ko_suda/engine.py): its command lines, its requests, the memory lines it
reads, and the worker pool."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from ko_suda.engine import SAMPLERS, ServerConfig, command, parse_status, request_body, run_pool

# The memory lines of /proc/<pid>/status as Linux prints them (kB), among lines that are not read.
STATUS = """\
Name:\tllama-server
VmPeak:\t 2300000 kB
VmSize:\t 2200000 kB
VmHWM:\t  812345 kB
VmRSS:\t  800000 kB
RssAnon:\t   90000 kB
RssFile:\t  710000 kB
RssShmem:\t       0 kB
Threads:\t9
"""


def test_command_lines() -> None:
    cpu = ServerConfig(binary_dir="/b", model="/m.gguf", threads=4, context=2048)
    args = command(cpu, 8080, Path("/log"))
    assert args[0] == "/b/llama-server"
    for flag, value in (("-m", "/m.gguf"), ("-c", "2048"), ("-np", "1"), ("-cram", "0"), ("-ctxcp", "0"),
                        ("-fit", "off"), ("-fa", "off"), ("--port", "8080"), ("--log-file", "/log"), ("-t", "4"),
                        ("-tb", "4")):
        assert args[args.index(flag) + 1] == value
    assert "--metrics" in args and "-ngl" not in args and "-md" not in args
    gpu = ServerConfig(binary_dir="/b", model="/m.gguf", gpu=True, context=16_384, parallel=8, extra=("--x",))
    args = command(gpu, 1, Path("/log"))
    assert args[args.index("-ngl") + 1] == "999" and args[args.index("-np") + 1] == "8"
    assert args[args.index("-c") + 1] == "16384" and "-t" not in args and args[-1] == "--x"


def test_server_config_refuses_inconsistent_slots() -> None:
    with pytest.raises(ValueError):
        ServerConfig(binary_dir="/b", model="/m", parallel=0)
    with pytest.raises(ValueError):
        ServerConfig(binary_dir="/b", model="/m", context=2048, parallel=3)


def test_requests_carry_the_sampler_and_no_prompt_cache() -> None:
    greedy = request_body([2, 105, 7], 64)
    assert greedy["prompt"] == [2, 105, 7] and greedy["n_predict"] == 64 and greedy["seed"] == 0
    assert greedy["samplers"] == ["top_k"] and greedy["top_k"] == 1 and greedy["temperature"] == 0.0
    assert greedy["cache_prompt"] is False and greedy["return_tokens"] is True and greedy["stream"] is False
    raw, deploy = request_body([2], 8, "raw", seed=7), request_body([2], 8, "deploy", seed=7)
    assert raw["seed"] == 7 and raw["temperature"] == 1.0 and raw["top_k"] == 64 and raw["top_p"] == 0.95
    assert raw["dry_multiplier"] == 0.0 and "dry" not in raw["samplers"]
    assert deploy["dry_multiplier"] == 0.8 and deploy["samplers"][0] == "dry"
    # The one difference between the two is the DRY sampler.
    differing = {k for k in set(raw) | set(deploy) if raw.get(k) != deploy.get(k)}
    assert differing == {"dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "samplers"}
    assert [s for s in deploy["samplers"] if s != "dry"] == raw["samplers"]
    assert request_body([2], 8, {"temperature": 0.5})["temperature"] == 0.5
    assert set(SAMPLERS) == {"greedy", "raw", "deploy"}


def test_memory_lines_are_read_in_bytes() -> None:
    memory = parse_status(STATUS)
    assert memory == {"VmPeak": 2_300_000 * 1024, "VmSize": 2_200_000 * 1024, "VmHWM": 812_345 * 1024,
                      "VmRSS": 800_000 * 1024, "RssAnon": 90_000 * 1024, "RssFile": 710_000 * 1024, "RssShmem": 0}
    assert parse_status("VmHWM:\tunknown\nName:\tx\n") == {}


def test_pool_runs_every_job_once_and_retries_a_failure() -> None:
    lock = threading.Lock()
    calls: dict[int, int] = {}

    def work(index: int) -> int:
        with lock:
            calls[index] = calls.get(index, 0) + 1
            attempt = calls[index]
        if index == 3 and attempt == 1:
            raise RuntimeError("once")
        if index == 5:
            raise ValueError("always")
        return index * index

    seen: dict[int, tuple[object, str | None]] = {}
    counts = run_pool(8, work, workers=3, on_result=lambda i, result, error: seen.__setitem__(i, (result, error)))
    assert counts == {"finished": 7, "failed": 1, "started": 8} or counts == {"finished": 7, "failed": 1}
    assert sorted(seen) == list(range(8))
    assert all(seen[i] == (i * i, None) for i in range(8) if i != 5)
    assert seen[5][0] is None and seen[5][1].startswith("ValueError: always")
    assert calls[3] == 2 and calls[5] == 2 and all(calls[i] == 1 for i in (0, 1, 2, 4, 6, 7))


def test_pool_stops_when_the_server_is_gone() -> None:
    def work(index: int) -> int:
        raise ConnectionError("refused")

    with pytest.raises(RuntimeError, match="server stopped"):
        run_pool(4, work, workers=2, on_result=lambda *_: None, alive=lambda: False)
