# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""
env.py -- where ko-suda's tools are on the machine it runs on. Standard library only, so that it runs before any
package is installed.

ko-suda runs on its own GCP VM, ``ylee@suda-l4`` (g2-standard-8: 8 vCPUs, one NVIDIA L4 with 24 GB, 200 GB disk),
with its own Python environment (``<repository>/.venv``, managed with uv) and its own llama.cpp ``b13002`` under
``<repository>/runs/assets/llama.cpp`` (``KO_SUDA_LLAMA_CPP``). It reads and writes nothing of another project.

**The llama.cpp directory** (``llama_dir``) is the first of:

1. ``KO_SUDA_LLAMA_CPP``; ``KO_SUDA_LLAMA``, its former name, is still read;
2. ``<repository>/runs/assets/llama.cpp`` if it exists;
3. ``~/chat-VPA/runs/assets/llama.cpp`` if it exists: where an older checkout on the NCP server found it, kept only
   as a fallback and never written;
4. ``<repository>/runs/assets/llama.cpp``.

**What is in it** (``resolve``) is found, not assumed, because a build made on the machine and the layout that
chat-VPA's setup left differ:

- the source, which holds the converter and gguf-py: ``KO_SUDA_LLAMA_SRC``, else the first of ``src/``, the
  directory itself and ko-suda's own clone (``runs/assets/llama-b13002-src``) that holds ``convert_hf_to_gguf.py``;
  its commit from git;
- the CPU build, which the CPU cells and the conversions use (``llama-server``, ``llama-quantize``,
  ``llama-perplexity``): ``KO_SUDA_LLAMA_CPU_BIN``, else ``cpu/``, else ko-suda's copy of the release's CPU build
  (``runs/assets/llama-b13002-cpu``, which ``setup`` downloads when there is no CPU-only build), else any build
  whose server lists no GPU device; failing all of these, the GPU build with the GPU hidden
  (``CUDA_VISIBLE_DEVICES=""``), recorded as a stand-in, since its CUDA libraries would weigh on gate M;
- the GPU build, which the L4's cells use: ``KO_SUDA_LLAMA_GPU_BIN``, else the first of ``build/bin``,
  ``build-cuda/bin``, ``gpu/``, ``bin/``, ``src/build/bin``, ``src/build-cuda/bin``, ``build/bin/Release``, the
  directory itself, any other ``*/bin`` or ``*/*/bin`` below it (a build directory of another name), and the
  directories a ``backend.json`` left by chat-VPA's setup names, whose server lists a GPU device.

Each build's server is asked for its version and its devices. A build or a source that reports another commit
than ``b13002``'s is a problem; one that reports none is a note.

What a part needs of it (``ready``): the dry run a source and a build that runs on the CPU (the stand-in will
do); the CPU cells a CPU-only build at ``b13002`` (docs/stage0.md, S2); the GPU cells a GPU build at ``b13002`` too.

A run keeps its own copy of the description (``pin``), with this machine's description beside it: written by its
first part, and compared by every later one, which stops if the source or a build has changed.

    python -m ko_suda.env llama [--dir DIR] [--write FILE] [--need dry|cpu|gpu] [--wants]
    python -m ko_suda.env pin --resolved FILE --run RUN/backend.json [--dry]
    python -m ko_suda.env packages [--tests]    # the requirements missing from this Python, one per line
    python -m ko_suda.env machine [--write FILE]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ko_suda.common import ROOT, utc_now, write_json

__all__ = ["LLAMA_COMMIT", "LLAMA_TAG", "NEEDS", "OWN_CPU", "OWN_SRC", "RELEASE_CPU_ASSET", "REQUIREMENTS",
           "TEST_REQUIREMENTS", "TOOLS", "commit_matches", "llama_dir", "machine", "missing_packages", "parse_devices",
           "parse_version", "pin", "probe", "ready", "resolve", "summary", "wants"]

LLAMA_TAG = "b13002"
LLAMA_COMMIT = "e339c7d31d5c8eeba9d874277289071a4600c6f3"
RELEASE_CPU_ASSET = f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
OWN_CPU = f"runs/assets/llama-{LLAMA_TAG}-cpu"       # ko-suda's copy of the release's CPU build
OWN_SRC = f"runs/assets/llama-{LLAMA_TAG}-src"       # ko-suda's clone of the source, if no source is found
LEGACY_LLAMA = Path("chat-VPA") / "runs" / "assets" / "llama.cpp"
TOOLS = ("llama-server", "llama-quantize", "llama-perplexity")
GPU_CANDIDATES = ("build/bin", "build-cuda/bin", "gpu", "bin", "src/build/bin", "src/build-cuda/bin",
                  "build/bin/Release", ".")
# import name -> requirement (requirements.txt says the same). What ko-suda's code needs to run, and what its tests
# need besides; gguf-py is not here: it comes from the pinned llama.cpp source. The lower bounds are the versions
# the code was tested with.
REQUIREMENTS: dict[str, str] = {
    "torch": "torch>=2.15", "transformers": "transformers>=5.26", "tokenizers": "tokenizers",
    "safetensors": "safetensors", "huggingface_hub": "huggingface_hub", "numpy": "numpy",
    "sentencepiece": "sentencepiece", "jinja2": "jinja2", "yaml": "pyyaml", "tqdm": "tqdm", "requests": "requests",
}
TEST_REQUIREMENTS: dict[str, str] = {"pytest": "pytest>=9"}
NEEDS = {"dry": "the dry run", "cpu": "the CPU cells", "gpu": "the GPU cells"}
_VERSION = re.compile(r"^version:\s*(?P<version>.*?)\s*\(build\s*(?P<build>\d+),\s*commit\s*(?P<commit>[^)\s]+)\)",
                      re.MULTILINE)
_DEVICE = re.compile(r"^\s+(?P<name>[A-Za-z]+\d*):\s*(?P<description>.+)$")
# llama-server --list-devices lists every device that is not the CPU, accelerators too (BLAS, for one): a GPU is
# a device of one of these backends.
_GPU_DEVICE = re.compile(r"^(CUDA|ROCm|HIP|Vulkan|SYCL|OpenCL|MTL|Metal|MUSA|CANN|WebGPU)\d*$", re.IGNORECASE)


def _expand(value: str) -> Path:
    return Path(value).expanduser()


def llama_dir(environ: Mapping[str, str] | None = None, root: Path = ROOT, home: Path | None = None
              ) -> tuple[Path, str]:
    """The llama.cpp directory and which rule chose it (module docstring)."""
    environ = os.environ if environ is None else environ
    home = Path.home() if home is None else home
    for name in ("KO_SUDA_LLAMA_CPP", "KO_SUDA_LLAMA"):
        if environ.get(name):
            return _expand(environ[name]), name
    own = root / "runs" / "assets" / "llama.cpp"
    if own.is_dir():
        return own, "the repository's runs/assets/llama.cpp"
    legacy = home / LEGACY_LLAMA
    if legacy.is_dir():
        return legacy, "the NCP server's former location (read only)"
    return own, "the repository's runs/assets/llama.cpp (not there yet)"


def parse_version(text: str) -> dict[str, Any] | None:
    """``llama-server --version``'s line: ``version: 1.1.1-dev (build 13002, commit e339c7d31)``."""
    match = _VERSION.search(text)
    if not match:
        return None
    return {"version": match.group("version"), "build": int(match.group("build")), "commit": match.group("commit"),
            "line": match.group(0).strip()}


def parse_devices(text: str) -> list[dict[str, str]]:
    """``llama-server --list-devices``: the devices under "Available devices:" (``(none)`` for a CPU build)."""
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "Available devices:")
    except StopIteration:
        return []
    out = []
    for line in lines[start + 1:]:
        match = _DEVICE.match(line)
        if match:
            out.append({"name": match.group("name"), "description": match.group("description").strip()})
        elif line.strip() and not line.startswith(" "):
            break
    return out


def commit_matches(reported: str | None) -> bool | None:
    """Whether a reported commit is ``b13002``'s: True or False for a hash of at least 7 hex digits, None for
    anything else (``unknown``, nothing)."""
    if not reported or not re.fullmatch(r"[0-9a-f]{7,40}", reported):
        return None
    return LLAMA_COMMIT.startswith(reported)


def _run(cmd: Sequence[str], env: Mapping[str, str], timeout: float = 60.0) -> tuple[str, str]:
    """A command's stdout and stderr (an error that stops it is put in stderr)."""
    try:
        done = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout, env=dict(env), check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return "", f"{type(error).__name__}: {error}"
    return done.stdout, done.stderr


def probe(bin_dir: Path, extra_env: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """A build directory as its server describes it: version, commit, devices, which of ``TOOLS`` it has. None if
    it has no ``llama-server``."""
    server = bin_dir / "llama-server"
    if not (server.is_file() and os.access(server, os.X_OK)):
        return None
    env = {**os.environ, **(extra_env or {})}
    env["LD_LIBRARY_PATH"] = str(bin_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    version = parse_version("\n".join(_run([str(server), "--version"], env)))
    listed, logged = _run([str(server), "--list-devices"], env)
    # The list is printed on stdout; the backends' own logs (CUDA's initialisation) go to stderr.
    devices = parse_devices(listed if "Available devices:" in listed else listed + "\n" + logged)
    return {"dir": str(bin_dir), "env": dict(extra_env or {}), "version": version["line"] if version else None,
            "commit": version["commit"] if version else None, "devices": devices,
            "gpu_devices": [d["name"] for d in devices if _GPU_DEVICE.match(d["name"])],
            "tools": {tool: (bin_dir / tool).is_file() for tool in TOOLS}}


def _git_head(directory: Path) -> str | None:
    if not (directory / ".git").exists():
        return None
    out = _run(["git", "-C", str(directory), "rev-parse", "HEAD"], os.environ)[0].strip()
    return out if re.fullmatch(r"[0-9a-f]{40}", out) else None


def _backend_kind(devices: Sequence[str]) -> str:
    names = " ".join(devices).upper()
    return "cuda" if "CUDA" in names else "vulkan" if "VULKAN" in names else "gpu"


def resolve(llama: Path, environ: Mapping[str, str] | None = None, root: Path = ROOT) -> dict[str, Any]:
    """What the llama.cpp directory holds (module docstring), as the description the Stage scripts read:
    ``src``, ``cpu`` and ``gpu`` (each None if not found), with ``problems`` and ``notes``."""
    environ = os.environ if environ is None else environ
    llama = Path(llama)
    out: dict[str, Any] = {"tag": LLAMA_TAG, "commit": LLAMA_COMMIT, "root": str(llama), "src": None, "cpu": None,
                           "gpu": None, "problems": [], "gpu_problems": [], "notes": [], "written": utc_now()}

    # The source.
    sources = [_expand(environ["KO_SUDA_LLAMA_SRC"])] if environ.get("KO_SUDA_LLAMA_SRC") else []
    sources += [llama / "src", llama, root / OWN_SRC]
    for directory in sources:
        if (directory / "convert_hf_to_gguf.py").is_file():
            head = _git_head(directory)
            gguf_py = directory / "gguf-py"
            out["src"] = {"dir": str(directory), "converter": str(directory / "convert_hf_to_gguf.py"),
                          "gguf_py": str(gguf_py) if (gguf_py / "pyproject.toml").is_file() else None,
                          "commit": head}
            if head is None:
                out["notes"].append(f"the source at {directory} is not a git checkout: its commit is not known")
            elif head != LLAMA_COMMIT:
                out["problems"].append(f"the source at {directory} is at {head[:9]}, not {LLAMA_TAG} "
                                       f"({LLAMA_COMMIT[:9]})")
            if out["src"]["gguf_py"] is None:
                out["problems"].append(f"the source at {directory} has no gguf-py")
            break
    else:
        out["problems"].append(f"no llama.cpp source with convert_hf_to_gguf.py (looked in "
                               f"{', '.join(str(d) for d in dict.fromkeys(sources))})")

    # Every build directory there is, probed once.
    legacy: list[Path] = []
    legacy_file = llama / "backend.json"
    if legacy_file.is_file():
        try:
            described = json.loads(legacy_file.read_text())
            legacy = [Path(described[side]["dir"]) for side in ("cpu", "gpu") if described.get(side, {}).get("dir")]
        except (OSError, ValueError, KeyError, TypeError):
            out["notes"].append(f"{legacy_file} could not be read")
    explicit_cpu = [_expand(environ["KO_SUDA_LLAMA_CPU_BIN"])] if environ.get("KO_SUDA_LLAMA_CPU_BIN") else []
    explicit_gpu = [_expand(environ["KO_SUDA_LLAMA_GPU_BIN"])] if environ.get("KO_SUDA_LLAMA_GPU_BIN") else []
    cpu_first = [*explicit_cpu, llama / "cpu", root / OWN_CPU]
    found_below = sorted({server.parent for pattern in ("*/bin/llama-server", "*/*/bin/llama-server")
                          for server in llama.glob(pattern)}) if llama.is_dir() else []
    others = [*explicit_gpu, *(llama / c for c in GPU_CANDIDATES), *found_below, *legacy]
    probed: dict[str, dict[str, Any]] = {}
    for directory in dict.fromkeys(p.resolve() if p.exists() else p for p in [*cpu_first, *others]):
        found = probe(directory)
        if found is not None:
            probed[str(directory)] = found

    def pick(candidates: Sequence[Path], gpu: bool) -> dict[str, Any] | None:
        for directory in dict.fromkeys(candidates):
            key = str(directory.resolve() if directory.exists() else directory)
            found = probed.get(key)
            if found is None or bool(found["gpu_devices"]) != gpu:
                continue
            if not gpu and not all(found["tools"].values()):
                missing = [t for t, there in found["tools"].items() if not there]
                out["notes"].append(f"{directory} is a CPU build without {', '.join(missing)}: not used")
                continue
            return found
        return None

    gpu = pick(others, gpu=True)
    if gpu is not None:
        out["gpu"] = {**gpu, "gpu": True, "backend": _backend_kind(gpu["gpu_devices"])}
    cpu = pick([*cpu_first, *others], gpu=False)
    if cpu is not None:
        out["cpu"] = {**cpu, "gpu": False, "backend": "cpu"}
    elif gpu is not None and all(gpu["tools"].values()):
        hidden = probe(Path(gpu["dir"]), {"CUDA_VISIBLE_DEVICES": ""})
        if hidden is not None and not hidden["gpu_devices"]:
            out["cpu"] = {**hidden, "gpu": False, "backend": "cpu",
                          "stands_in": "the GPU build with the GPU hidden: its CUDA libraries are loaded, so its "
                                       "memory readings are not a CPU build's"}
            out["notes"].append("no CPU-only build: the CPU cells run on the GPU build with the GPU hidden "
                                "(setup downloads the release's CPU build to avoid this)")
    if out["cpu"] is None:
        out["problems"].append("no CPU build with " + ", ".join(TOOLS) + f" under {llama} or {root / OWN_CPU}")
    if out["gpu"] is None:
        out["notes"].append(f"no GPU build: no llama-server under {llama} lists a GPU device (looked in "
                            f"{', '.join(GPU_CANDIDATES)}, */bin and */*/bin; KO_SUDA_LLAMA_GPU_BIN names another "
                            "directory)")
    for side in ("cpu", "gpu"):
        entry = out[side]
        if entry is None:
            continue
        verdict = commit_matches(entry["commit"])
        if verdict is False:                  # a wrong GPU build stops only what uses it: the dry run does not
            out["problems" if side == "cpu" else "gpu_problems"].append(
                f"the {side} build at {entry['dir']} reports commit {entry['commit']}, not {LLAMA_TAG} "
                f"({LLAMA_COMMIT[:9]})")
        elif verdict is None:
            out["notes"].append(f"the {side} build at {entry['dir']} reports no commit ({entry['version']})")
    return out


def wants(resolved: Mapping[str, Any]) -> list[str]:
    """What ``setup`` can still fetch: ``src`` (no source) and ``cpu`` (no CPU-only build)."""
    out = []
    if resolved["src"] is None:
        out.append("src")
    if resolved["cpu"] is None or resolved["cpu"].get("stands_in"):
        out.append("cpu")
    return out


def ready(resolved: Mapping[str, Any], need: str) -> list[str]:
    """The problems that stop what needs ``need`` (``NEEDS``: dry, cpu, gpu; module docstring)."""
    if need not in NEEDS:
        raise ValueError(f"need is one of {', '.join(NEEDS)}, not {need!r}")
    problems = list(resolved["problems"])
    cpu = resolved.get("cpu")
    if need in ("cpu", "gpu") and cpu is not None and cpu.get("stands_in"):
        problems.append("the CPU cells need a CPU-only build (docs/stage0.md, S2), not the GPU build with the GPU "
                        f"hidden: setup fetches the release's ({RELEASE_CPU_ASSET}), or KO_SUDA_LLAMA_CPU_BIN names one")
    if need == "gpu":
        problems += resolved.get("gpu_problems", [])
        if resolved.get("gpu") is None:
            problems.append("no GPU build (a llama-server that lists the L4): the GPU cells cannot run")
    return problems


def summary(resolved: Mapping[str, Any]) -> str:
    lines = [f"llama.cpp {resolved['tag']} under {resolved['root']}"]
    src = resolved["src"]
    lines.append("  source:    " + (f"{src['dir']} (commit {(src['commit'] or 'unknown')[:9]})" if src else "none"))
    for side in ("cpu", "gpu"):
        entry = resolved[side]
        if entry is None:
            lines.append(f"  {side} build: none")
            continue
        devices = ", ".join(f"{d['name']} {d['description']}" for d in entry["devices"]) or "no GPU device"
        note = " (stand-in: the GPU hidden)" if entry.get("stands_in") else ""
        lines.append(f"  {side} build: {entry['dir']}{note}; {entry['version']}; {devices}")
    lines += [f"  note: {n}" for n in resolved["notes"]]
    lines += [f"  PROBLEM: {p}" for p in [*resolved["problems"], *resolved.get("gpu_problems", [])]]
    fit = [label for need, label in NEEDS.items() if not ready(resolved, need)]
    lines.append("  ready for: " + (", ".join(fit) if fit else "nothing"))
    return "\n".join(lines)


def missing_packages(requirements: Mapping[str, str] = REQUIREMENTS) -> list[str]:
    """The requirements whose module this Python cannot import (found by ``importlib.util.find_spec``)."""
    return [spec for module, spec in requirements.items() if importlib.util.find_spec(module) is None]


def _read(path: str) -> str:
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def machine() -> dict[str, Any]:
    """This machine: host, CPU, memory, GPU and driver, kernel, Python (a run records it beside its numbers)."""
    cpu = re.search(r"^model name\s*:\s*(.+)$", _read("/proc/cpuinfo"), re.MULTILINE)
    memory = re.search(r"^MemTotal:\s*(\d+)\s*kB", _read("/proc/meminfo"), re.MULTILINE)
    gpus = []
    text, _ = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                   os.environ)
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[2].endswith("MiB"):
            gpus.append({"name": parts[0], "driver": parts[1], "memory": parts[2]})
    return {"hostname": socket.gethostname(), "cpu": cpu.group(1).strip() if cpu else None,
            "logical_cpus": os.cpu_count(), "memory_bytes": int(memory.group(1)) * 1024 if memory else None,
            "gpus": gpus, "kernel": platform.release(), "python": sys.version.split()[0]}


def pin(resolved: Mapping[str, Any], run_file: Path, dry: bool = False,
        here: Mapping[str, Any] | None = None) -> list[str]:
    """A run's record of llama.cpp (module docstring): written if it is not there yet, with this machine beside it
    (``here``, by default ``machine()``); otherwise what differs from it, as sentences (nothing if it is the same).
    A build the record lacks (the GPU build of a run whose first part was on the CPU) is added to it. The dry run
    puts its CPU build in place of the GPU build, marked as a stand-in."""
    record = {**resolved, "machine": dict(here if here is not None else machine())}
    if dry:
        if resolved.get("cpu") is None:
            return ["no build runs on the CPU: the dry run cannot run"]
        record["gpu"] = {**resolved["cpu"], "stands_in": "the CPU build in place of the GPU build (dry run)"}
    run_file = Path(run_file)
    if not run_file.exists():
        write_json(run_file, record)
        return []
    before = json.loads(run_file.read_text())
    differences = []
    if before.get("machine", {}).get("hostname") != record["machine"].get("hostname"):
        differences.append(f"the machine: {before.get('machine', {}).get('hostname')} then, "
                           f"{record['machine'].get('hostname')} now")
    added = False
    for side in ("src", "cpu", "gpu"):
        then, now = before.get(side), record.get(side)
        if then is None and now is not None:
            before[side] = now
            added = True
            continue
        if then is None or now is None:
            continue
        for key in ("dir", "commit", "env", "stands_in"):
            if then.get(key) != now.get(key):
                differences.append(f"{side} {key}: {then.get(key)!r} then, {now.get(key)!r} now")
    if added and not differences:
        write_json(run_file, before)
    return differences


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ko-suda's machine", epilog=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("llama", help="find llama.cpp's source and builds; write their description")
    s.add_argument("--dir", type=Path, default=None, help="the llama.cpp directory (default: llama_dir())")
    s.add_argument("--write", type=Path, default=None, help="where to write the description (JSON)")
    s.add_argument("--need", choices=tuple(NEEDS), default=None, help="exit 1 unless ready for this")
    s.add_argument("--wants", action="store_true", help="print only what setup could fetch: src, cpu")
    s = sub.add_parser("pin", help="a run's record of llama.cpp: write it, or compare with it")
    s.add_argument("--resolved", type=Path, required=True)
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--dry", action="store_true")
    s = sub.add_parser("packages", help="the requirements missing from this Python, one per line")
    s.add_argument("--tests", action="store_true", help="the tests' requirements too")
    s = sub.add_parser("machine", help="this machine, as JSON")
    s.add_argument("--write", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.cmd == "packages":
        wanted = {**REQUIREMENTS, **(TEST_REQUIREMENTS if args.tests else {})}
        print("\n".join(missing_packages(wanted)))
        return 0
    if args.cmd == "machine":
        here = machine()
        if args.write:
            write_json(args.write, here)
        print(json.dumps(here, indent=2))
        return 0
    if args.cmd == "pin":
        differences = pin(json.loads(args.resolved.read_text()), args.run, dry=args.dry)
        for line in differences:
            print("changed: " + line)
        return 1 if differences else 0
    directory, how = (args.dir, "--dir") if args.dir else llama_dir()
    resolved = resolve(directory)
    resolved["chosen_by"] = how
    if args.write:
        write_json(args.write, resolved)
    if args.wants:
        print(" ".join(wants(resolved)))
        return 0
    print(summary(resolved))
    if args.need:
        problems = ready(resolved, args.need)
        print(f"llama.cpp: {'ready' if not problems else 'NOT ready'} for {NEEDS[args.need]}")
        return 0 if not problems else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
