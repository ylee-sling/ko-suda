# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# Ported from ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): chat_vpa/e2_qat_engine.py (the server, its
# command line and requests) and chat_vpa/e2_qat_rollouts.py (run_requests). Relicensed from GPL-3.0-only to
# Apache-2.0 for ko-suda by the copyright holder (6 December 2026; docs/provenance.md). Dropped: the drafter and
# its counters (ko-suda has no speculative decoding). Added: sampler presets, chat templates and tokenisation
# through the server, the process's peak resident memory.
"""llama.cpp's server as ko-suda's engine: one server per cell, requests on token ids, and what the engine itself
reports.

**A server** runs one GGUF file with ``parallel`` slots of ``context / parallel`` tokens each, no prompt cache
(``-cram 0``), no context checkpoints (``-ctxcp 0``), no automatic fitting (``-fit off``) and flash attention off
(``-fa off``: chat-VPA measured that with it on, the CPU build's greedy output of a prompt depends on the requests
served before it). On the GPU every layer is offloaded.

**A request** is ``POST /completion`` on token ids with ``cache_prompt`` false, a seed and one of ``SAMPLERS``:

- ``greedy``: the top token (timing cells).
- ``raw``: the sampling Google's model card ships for Gemma 3 (temperature 1.0, top-k 64, top-p 0.95), nothing
  else in the chain.
- ``deploy``: ``raw`` with llama.cpp's DRY sampler in front (multiplier 0.8, base 1.75, allowed length 2, over
  the last 2,048 tokens, a slot's whole context): the one difference, so that the two read how much looping a
  sampler removes.

Parallel slots share batches, so a sampled run is not bit-reproducible: the seed fixes the sampler's generator,
not the last bits of the logits. Timing cells use one slot.

**Memory** is the server process's own account in ``/proc/<pid>/status``: ``VmHWM`` (the peak resident set, which
includes the pages of the memory-mapped model file that were read) and the resident set's parts at that moment.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["SAMPLERS", "Server", "ServerConfig", "command", "parse_status", "request_body", "run_pool",
           "server_version"]

HEALTH_TIMEOUT = 600.0               # seconds for a server to load its model
REQUEST_TIMEOUT = 1_800.0            # seconds for one request
_RAW = {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "min_p": 0.0, "repeat_penalty": 1.0, "dry_multiplier": 0.0}
SAMPLERS: dict[str, dict[str, Any]] = {
    "greedy": {"temperature": 0.0, "top_k": 1, "samplers": ["top_k"]},
    "raw": {**_RAW, "samplers": ["top_k", "top_p", "min_p", "temperature"]},
    "deploy": {**_RAW, "dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_penalty_last_n": 2_048,
               "samplers": ["dry", "top_k", "top_p", "min_p", "temperature"]},
}
STATUS_KEYS = ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem", "VmPeak", "VmSize")


@dataclass(frozen=True)
class ServerConfig:
    """One server: the binary's directory, the file, and how it runs."""

    binary_dir: str
    model: str
    gpu: bool = False
    threads: int | None = None
    context: int = 2_048                     # the whole context; each of ``parallel`` slots gets context / parallel
    parallel: int = 1
    extra: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    log_level: int = 3

    def __post_init__(self) -> None:
        if self.parallel < 1:
            raise ValueError("parallel must be at least 1")
        if self.context % self.parallel:
            raise ValueError("the context must be a multiple of the number of slots")


def command(config: ServerConfig, port: int, log: Path, host: str = "127.0.0.1") -> list[str]:
    """The server's command line for ``config`` (module docstring)."""
    args = [str(Path(config.binary_dir) / "llama-server"), "-m", config.model, "-c", str(config.context),
            "-np", str(config.parallel), "-cram", "0", "-ctxcp", "0", "-fit", "off", "-fa", "off", "--metrics",
            "-lv", str(config.log_level), "--host", host, "--port", str(port), "--log-file", str(log)]
    if config.gpu:
        args += ["-ngl", "999"]
    if config.threads:
        args += ["-t", str(config.threads), "-tb", str(config.threads)]
    return args + list(config.extra)


def request_body(ids: Sequence[int], n_predict: int, sampler: str | Mapping[str, Any] = "greedy",
                 seed: int = 0) -> dict[str, Any]:
    """One completion of a tokenised prompt under a sampler (a name of ``SAMPLERS`` or its fields)."""
    fields = SAMPLERS[sampler] if isinstance(sampler, str) else dict(sampler)
    return {"prompt": [int(t) for t in ids], "n_predict": int(n_predict), "cache_prompt": False,
            "return_tokens": True, "stream": False, "n_probs": 0, "seed": int(seed), **fields}


def parse_status(text: str) -> dict[str, int]:
    """The memory lines of ``/proc/<pid>/status`` in bytes (the file gives kB)."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name in STATUS_KEYS:
            parts = rest.split()
            if len(parts) == 2 and parts[1] == "kB" and parts[0].isdigit():
                out[name] = int(parts[0]) * 1024
    return out


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def server_version(binary_dir: str | Path) -> str | None:
    """What ``llama-server --version`` reports ("1.1.1-dev (build 13002, commit e339c7d31)")."""
    env = {**os.environ, "LD_LIBRARY_PATH": str(Path(binary_dir))}
    try:
        done = subprocess.run([str(Path(binary_dir) / "llama-server"), "--version"], capture_output=True, text=True,
                              timeout=60, env=env, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in (done.stdout + done.stderr).splitlines():
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip()
    return None


class Server:
    """A running ``llama-server`` (a context manager): started with ``config``, its log at ``log``."""

    def __init__(self, config: ServerConfig, log: Path) -> None:
        self.config = config
        self.log = Path(log)
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.process: subprocess.Popen[bytes] | None = None
        self.console = self.log.with_suffix(".console")

    def __enter__(self) -> Server:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        for path in (self.log, self.console):
            if path.exists():
                path.unlink()
        env = {**os.environ, **dict(self.config.env)}
        binary_dir = str(Path(self.config.binary_dir))
        env["LD_LIBRARY_PATH"] = binary_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        with open(self.console, "wb") as console:
            self.process = subprocess.Popen(command(self.config, self.port, self.log), stdout=console,
                                            stderr=subprocess.STDOUT, env=env, start_new_session=True)
        deadline = time.monotonic() + HEALTH_TIMEOUT
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.process.returncode} while loading:\n"
                                   + self.tail())
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as response:
                    if response.status == 200:
                        return self
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            time.sleep(0.25)
        self.__exit__(None, None, None)
        raise TimeoutError(f"llama-server did not become healthy in {HEALTH_TIMEOUT:.0f} s:\n" + self.tail())

    def __exit__(self, *_: Any) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGTERM)
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=30)

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def tail(self, lines: int = 40) -> str:
        texts = []
        for path in (self.console, self.log):
            if path.exists():
                texts.append("\n".join(path.read_text(errors="replace").splitlines()[-lines:]))
        return "\n".join(texts)

    def _get(self, path: str) -> Any:
        with urllib.request.urlopen(self.url + path, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    def _post(self, path: str, body: Mapping[str, Any], timeout: float = REQUEST_TIMEOUT) -> Any:
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"{path} answered {error.code}: {detail}") from error

    def props(self) -> dict[str, Any]:
        return self._get("/props")

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False,
                 with_pieces: bool = False) -> list[Any]:
        """Token ids of ``text`` (or ``{"id", "piece"}`` objects): special tokens are parsed and ``<bos>`` is
        added only if asked."""
        reply = self._post("/tokenize", {"content": text, "add_special": add_special, "parse_special": parse_special,
                                         "with_pieces": with_pieces})
        return list(reply["tokens"])

    def detokenize(self, ids: Sequence[int]) -> str:
        return str(self._post("/detokenize", {"tokens": [int(t) for t in ids]})["content"])

    def apply_template(self, messages: Sequence[Mapping[str, str]], thinking: bool | None = None) -> str:
        """The file's own chat template applied to ``messages``, the model's turn opened. ``thinking`` (for a
        template that has the switch, Gemma 4's): False renders the prompt with thinking off; None says nothing."""
        body: dict[str, Any] = {"messages": list(messages)}
        if thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        return str(self._post("/apply-template", body)["prompt"])

    def chat_ids(self, messages: Sequence[Mapping[str, str]], thinking: bool | None = None) -> list[int]:
        """The prompt of a conversation as token ids: the file's template, its special tokens parsed, exactly
        one ``<bos>`` at the start."""
        prompt = self.apply_template(messages, thinking)
        ids = [int(t) for t in self.tokenize(prompt, add_special=False, parse_special=True)]
        bos = [int(t) for t in self.tokenize("", add_special=True)]
        if bos and ids[:len(bos)] != bos:
            ids = bos + ids
        return ids

    def complete(self, ids: Sequence[int], n_predict: int, sampler: str | Mapping[str, Any] = "greedy",
                 seed: int = 0) -> dict[str, Any]:
        """One request (module docstring): the text, its tokens (the stop token included when one ended the
        response), the stop type ("eos", "limit" or "word") and the engine's own timings."""
        start = time.perf_counter()
        reply = self._post("/completion", request_body(ids, n_predict, sampler, seed))
        wall = (time.perf_counter() - start) * 1000.0
        timings = reply.get("timings", {})
        return {"content": reply.get("content", ""), "tokens": [int(t) for t in reply.get("tokens", [])],
                "stop_type": reply.get("stop_type"), "truncated": bool(reply.get("truncated", False)),
                "prompt_tokens": len(ids), "prompt_n": int(timings.get("prompt_n", -1)),
                "prompt_ms": float(timings.get("prompt_ms", 0.0)),
                "predicted_n": int(timings.get("predicted_n", 0)),
                "predicted_ms": float(timings.get("predicted_ms", 0.0)), "wall_ms": wall,
                "settings": reply.get("generation_settings", {})}

    def memory(self) -> dict[str, int]:
        """The server process's memory lines (module docstring); empty where ``/proc`` has none."""
        if self.process is None:
            return {}
        try:
            return parse_status(Path(f"/proc/{self.process.pid}/status").read_text())
        except OSError:
            return {}


def run_pool(count: int, work: Callable[[int], Any], workers: int,
             on_result: Callable[[int, Any, str | None], None], alive: Callable[[], bool] = lambda: True
             ) -> dict[str, int]:
    """Jobs 0 .. ``count`` - 1 (``work(index)``) by ``workers`` threads, taken in order. ``on_result(index,
    result, error)`` is called in this thread as each finishes; a job that raises is tried once more, then
    reported with its error. Raises if ``alive()`` turns false (the server died)."""
    lock = threading.Lock()
    taken = iter(range(count))
    results: queue.Queue[tuple[int, Any, str | None]] = queue.Queue()
    halted = threading.Event()

    def loop() -> None:
        while not halted.is_set():
            with lock:
                index = next(taken, None)
            if index is None:
                return
            result, error = None, None
            for _ in range(2):
                try:
                    result = work(index)
                    error = None
                    break
                except Exception as failure:                         # noqa: BLE001 - recorded, retried once
                    error = f"{type(failure).__name__}: {failure}"[:500]
                    if not alive():
                        halted.set()
                        break
            results.put((index, result, error))

    threads = [threading.Thread(target=loop, daemon=True) for _ in range(max(1, workers))]
    for thread in threads:
        thread.start()
    counts = {"finished": 0, "failed": 0}
    while any(t.is_alive() for t in threads) or not results.empty():
        try:
            index, result, error = results.get(timeout=0.2)
        except queue.Empty:
            continue
        counts["failed" if error is not None else "finished"] += 1
        on_result(index, result, error)
    for thread in threads:
        thread.join()
    if halted.is_set():
        raise RuntimeError("the server stopped while requests were running (its log says why)")
    return counts
