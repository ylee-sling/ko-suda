# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
"""Where ko-suda's tools are (ko_suda/env.py, scripts/ncp/env.sh): llama.cpp's output parsed as build 13002 prints it,
the three layouts the resolver must read (the dedicated VM's own checkout with a CUDA build, chat-VPA's old layout,
explicit directories) built from fake executables, the order in which the directory, the interpreter and the
environment are chosen, a run's record, and the shell rules (which tmux sessions block, the GPU's memory, what may
be installed where), run in bash on copies of env.sh."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from ko_suda.env import (
    LLAMA_COMMIT,
    OWN_CPU,
    commit_matches,
    llama_dir,
    missing_packages,
    parse_devices,
    parse_version,
    pin,
    probe,
    ready,
    resolve,
    summary,
    wants,
)

ROOT = Path(__file__).resolve().parent.parent
ENV_SH = ROOT / "scripts" / "ncp" / "env.sh"
SHORT = LLAMA_COMMIT[:9]
L4 = "  CUDA0: NVIDIA L4 (22478 MiB, 22179 MiB free)"


def executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def fake_build(directory: Path, cuda: bool, commit: str = SHORT, tools: tuple[str, ...] = (
        "llama-server", "llama-quantize", "llama-perplexity")) -> Path:
    """A build directory whose llama-server answers --version and --list-devices as b13002's does: the list on
    stdout, the CUDA backend's own log on stderr; CUDA_VISIBLE_DEVICES="" hides the GPU, as it does for CUDA."""
    listing = (f'if [ "${{CUDA_VISIBLE_DEVICES-unset}}" != "" ]; then echo "{L4}"; else echo "  (none)"; fi'
               if cuda else 'echo "  (none)"')
    log = 'echo "ggml_cuda_init: found 1 CUDA devices:" >&2; echo "  Device 0: NVIDIA L4, compute capability 8.9" >&2'
    server = f"""#!/bin/sh
case "$1" in
  --version) echo "version: 1.1.1-dev (build 13002, commit {commit})" >&2
             echo "built with GNU 11.4.0 for Linux x86_64" >&2 ;;
  --list-devices) {log if cuda else ":"}
             echo "Available devices:"
             {listing} ;;
esac
"""
    for tool in tools:
        executable(directory / tool, server if tool == "llama-server" else "#!/bin/sh\nexit 0\n")
    return directory


def fake_source(directory: Path) -> Path:
    (directory / "gguf-py").mkdir(parents=True, exist_ok=True)
    (directory / "gguf-py" / "pyproject.toml").write_text('[project]\nname = "gguf"\nversion = "0.19.0"\n')
    (directory / "convert_hf_to_gguf.py").write_text("# converter\n")
    return directory


# --- llama.cpp's output -------------------------------------------------------------------------------------------

def test_parse_version_reads_the_line_b13002_prints() -> None:
    # As the release's CPU build of b13002 prints it (llama-server --version, run in the sandbox on 6 Dec 2026).
    text = "version: 1.1.1-dev (build 13002, commit e339c7d31)\nbuilt with GNU 11.4.0 for Linux x86_64\n"
    assert parse_version(text) == {"version": "1.1.1-dev", "build": 13002, "commit": "e339c7d31",
                                   "line": "version: 1.1.1-dev (build 13002, commit e339c7d31)"}
    assert parse_version("load_backend: loaded CPU backend\nversion: 1 (build 1, commit 0abc123)")["build"] == 1
    assert parse_version("llama-server: error while loading shared libraries") is None


def test_parse_devices_reads_the_list_and_ignores_the_logs() -> None:
    assert parse_devices("Available devices:\n  (none)\n") == []
    listed = f"Available devices:\n{L4}\n  Vulkan0: NVIDIA L4 (22528 MiB, 22000 MiB free)\n"
    assert parse_devices(listed) == [{"name": "CUDA0", "description": "NVIDIA L4 (22478 MiB, 22179 MiB free)"},
                                     {"name": "Vulkan0", "description": "NVIDIA L4 (22528 MiB, 22000 MiB free)"}]
    # stderr after stdout: the CUDA backend's "Device 0: ..." is not a device of the list.
    noisy = "Available devices:\n  (none)\nggml_cuda_init: found 1 CUDA devices:\n  Device 0: NVIDIA L4\n"
    assert parse_devices(noisy) == []


def test_an_accelerator_is_not_a_gpu(tmp_path: Path) -> None:
    """--list-devices lists accelerators too (a BLAS build): such a build is still a CPU build."""
    tmp_path = tmp_path.resolve()
    build = fake_build(tmp_path / "blas", cuda=False)
    text = (build / "llama-server").read_text().replace('echo "  (none)"', 'echo "  BLAS: OpenBLAS (0 MiB, 0 MiB free)"')
    executable(build / "llama-server", text)
    found = probe(build)
    assert [d["name"] for d in found["devices"]] == ["BLAS"] and found["gpu_devices"] == []
    assert probe(fake_build(tmp_path / "cuda", cuda=True))["gpu_devices"] == ["CUDA0"]
    assert probe(tmp_path / "empty") is None
    assert parse_devices("ggml_cuda_init: failed to initialize CUDA\n") == []


def test_commit_matches_needs_a_hash() -> None:
    assert commit_matches("e339c7d31") is True and commit_matches(LLAMA_COMMIT) is True
    assert commit_matches("e339c7d") is True and commit_matches("0123abc") is False
    assert commit_matches("unknown") is None and commit_matches(None) is None and commit_matches("e339") is None


# --- the layouts --------------------------------------------------------------------------------------------------

def test_the_dedicated_vm_layout_a_checkout_with_a_cuda_build(tmp_path: Path) -> None:
    """ylee@suda-l4: the source checked out at the top (src/ is the library's C++), CUDA in build/bin. The CPU cells
    then run on the GPU build with the GPU hidden only as a dry-run stand-in, until the CPU-only build is beside it."""
    tmp_path = tmp_path.resolve()
    repo, llama = tmp_path / "repo", tmp_path / "repo" / "runs" / "assets" / "llama.cpp"
    fake_source(llama)
    (llama / "src").mkdir()
    (llama / "src" / "llama.cpp").write_text("// the library, not the converter\n")
    fake_build(llama / "build" / "bin", cuda=True)
    found = resolve(llama, environ={}, root=repo)
    assert found["src"]["dir"] == str(llama) and found["src"]["gguf_py"] == str(llama / "gguf-py")
    assert found["gpu"]["dir"] == str(llama / "build" / "bin") and found["gpu"]["backend"] == "cuda"
    assert found["gpu"]["devices"] == [{"name": "CUDA0", "description": "NVIDIA L4 (22478 MiB, 22179 MiB free)"}]
    assert found["cpu"]["dir"] == str(llama / "build" / "bin") and found["cpu"]["env"] == {"CUDA_VISIBLE_DEVICES": ""}
    assert found["cpu"]["stands_in"] and found["cpu"]["devices"] == [] and found["problems"] == []
    assert wants(found) == ["cpu"]
    assert ready(found, "dry") == []
    assert any("CPU-only build" in p for p in ready(found, "cpu")) and ready(found, "gpu") == ready(found, "cpu")
    assert "ready for: the dry run" in summary(found)

    fake_build(repo / OWN_CPU, cuda=False)                     # what setup fetches: the release's CPU build
    found = resolve(llama, environ={}, root=repo)
    assert found["cpu"]["dir"] == str(repo / OWN_CPU) and found["cpu"]["env"] == {} and "stands_in" not in found["cpu"]
    assert found["gpu"]["dir"] == str(llama / "build" / "bin")
    assert wants(found) == [] and all(ready(found, need) == [] for need in ("dry", "cpu", "gpu"))
    assert "ready for: the dry run, the CPU cells, the GPU cells" in summary(found)


def test_chat_vpa_layout_is_still_read(tmp_path: Path) -> None:
    """The NCP server's older layout: src/, cpu/, a GPU build named in backend.json."""
    tmp_path = tmp_path.resolve()
    llama = tmp_path / "llama.cpp"
    fake_source(llama / "src")
    fake_build(llama / "cpu", cuda=False)
    fake_build(llama / "cuda-build", cuda=True, tools=("llama-server",))
    (llama / "backend.json").write_text(json.dumps({"cpu": {"dir": str(llama / "cpu")},
                                                    "gpu": {"dir": str(llama / "cuda-build")}}))
    found = resolve(llama, environ={}, root=tmp_path / "repo")
    assert found["src"]["dir"] == str(llama / "src") and found["src"]["commit"] is None
    assert found["cpu"]["dir"] == str(llama / "cpu") and found["gpu"]["dir"] == str(llama / "cuda-build")
    assert any("not a git checkout" in n for n in found["notes"]) and wants(found) == []
    assert ready(found, "gpu") == []


def test_explicit_directories_win(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    llama = tmp_path / "llama.cpp"
    fake_source(llama)
    fake_build(llama / "cpu", cuda=False)
    fake_build(llama / "build" / "bin", cuda=True)
    environ = {"KO_SUDA_LLAMA_SRC": str(fake_source(tmp_path / "other-src")),
               "KO_SUDA_LLAMA_CPU_BIN": str(fake_build(tmp_path / "other-cpu", cuda=False)),
               "KO_SUDA_LLAMA_GPU_BIN": str(fake_build(tmp_path / "other-gpu", cuda=True))}
    found = resolve(llama, environ=environ, root=tmp_path / "repo")
    assert found["src"]["dir"] == environ["KO_SUDA_LLAMA_SRC"]
    assert found["cpu"]["dir"] == environ["KO_SUDA_LLAMA_CPU_BIN"]
    assert found["gpu"]["dir"] == environ["KO_SUDA_LLAMA_GPU_BIN"]


def test_a_build_directory_of_another_name_is_found(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    llama = fake_source(tmp_path / "llama.cpp")
    fake_build(llama / "cpu", cuda=False)
    fake_build(llama / "build-l4" / "bin", cuda=True, tools=("llama-server",))
    assert resolve(llama, environ={}, root=tmp_path / "repo")["gpu"]["dir"] == str(llama / "build-l4" / "bin")


def test_a_build_without_a_tool_is_passed_over(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    llama = tmp_path / "llama.cpp"
    fake_source(llama)
    fake_build(llama / "cpu", cuda=False, tools=("llama-server", "llama-quantize"))
    fake_build(llama / "bin", cuda=False)
    found = resolve(llama, environ={}, root=tmp_path / "repo")
    assert found["cpu"]["dir"] == str(llama / "bin")
    assert any("without llama-perplexity" in n for n in found["notes"])


def test_another_commit_is_a_problem_where_it_is_used(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    llama = tmp_path / "llama.cpp"
    fake_source(llama)
    fake_build(llama / "cpu", cuda=False)
    fake_build(llama / "build" / "bin", cuda=True, commit="0123abcde")
    found = resolve(llama, environ={}, root=tmp_path / "repo")
    assert ready(found, "dry") == [] and ready(found, "cpu") == []
    assert ready(found, "gpu") == [f"the gpu build at {llama / 'build' / 'bin'} reports commit 0123abcde, not b13002 "
                                   f"({SHORT})"]
    fake_build(llama / "cpu", cuda=False, commit="0123abcde")
    assert any("the cpu build" in p for p in ready(resolve(llama, environ={}, root=tmp_path / "repo"), "dry"))
    fake_build(llama / "cpu", cuda=False, commit="unknown")
    found = resolve(llama, environ={}, root=tmp_path / "repo")
    assert ready(found, "cpu") == [] and any("reports no commit" in n for n in found["notes"])


def test_the_source_commit_is_read_from_git(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    llama = fake_source(tmp_path / "llama.cpp")
    fake_build(llama / "cpu", cuda=False)
    git = ["git", "-C", str(llama), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    head = (llama / ".git" / "refs" / "heads" / "main").read_text().strip()      # by hand, not with rev-parse
    found = resolve(llama, environ={}, root=tmp_path / "repo")
    assert found["src"]["commit"] == head
    assert found["problems"] == [f"the source at {llama} is at {head[:9]}, not b13002 ({SHORT})"]


def test_nothing_there(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    found = resolve(tmp_path / "missing", environ={}, root=tmp_path / "repo")
    assert found["src"] is None and found["cpu"] is None and found["gpu"] is None
    assert wants(found) == ["src", "cpu"] and len(ready(found, "dry")) == 2
    assert any(n.startswith("no GPU build") for n in found["notes"])
    assert "ready for: nothing" in summary(found)


# --- the order of the directories ---------------------------------------------------------------------------------

def test_llama_dir_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tmp_path = tmp_path.resolve()
    repo, home = tmp_path / "repo", tmp_path / "home"
    own, legacy = repo / "runs" / "assets" / "llama.cpp", home / "chat-VPA" / "runs" / "assets" / "llama.cpp"
    monkeypatch.setenv("HOME", str(home))
    assert llama_dir({}, root=repo, home=home)[0] == own                    # nothing anywhere: the repository's
    legacy.mkdir(parents=True)
    assert llama_dir({}, root=repo, home=home)[0] == legacy                 # an older checkout on the NCP server
    own.mkdir(parents=True)
    assert llama_dir({}, root=repo, home=home)[0] == own                    # the repository's own comes first
    assert llama_dir({"KO_SUDA_LLAMA": "/x"}, root=repo, home=home) == (Path("/x"), "KO_SUDA_LLAMA")
    both = {"KO_SUDA_LLAMA": "/x", "KO_SUDA_LLAMA_CPP": "~/y"}
    assert llama_dir(both, root=repo, home=home) == (home / "y", "KO_SUDA_LLAMA_CPP")


# --- a run's record -----------------------------------------------------------------------------------------------

def test_pin_writes_once_then_compares(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    here = {"hostname": "suda-l4", "cpu": "x", "logical_cpus": 8, "memory_bytes": 1, "gpus": [], "kernel": "k",
            "python": "3.12"}
    cpu = {"dir": "/a/cpu", "commit": "e339c7d31", "env": {}}
    gpu = {"dir": "/a/build/bin", "commit": "e339c7d31", "env": {}, "gpu": True}
    resolved = {"src": {"dir": "/a", "commit": LLAMA_COMMIT}, "cpu": cpu, "gpu": None}
    record = tmp_path / "run" / "backend.json"
    assert pin(resolved, record, here=here) == [] and json.loads(record.read_text())["machine"] == here
    assert pin(resolved, record, here=here) == []
    assert pin({**resolved, "gpu": gpu}, record, here=here) == []              # the GPU build added to the record
    assert json.loads(record.read_text())["gpu"]["dir"] == "/a/build/bin"
    moved = {**resolved, "gpu": gpu, "cpu": {**cpu, "dir": "/b/cpu"}}
    assert pin(moved, record, here=here) == ["cpu dir: '/a/cpu' then, '/b/cpu' now"]
    assert pin({**resolved, "gpu": gpu}, record, here={**here, "hostname": "vpa-gpu-l4-01"}) == [
        "the machine: suda-l4 then, vpa-gpu-l4-01 now"]
    dry = tmp_path / "dry" / "backend.json"
    assert pin(resolved, dry, dry=True, here=here) == []
    written = json.loads(dry.read_text())
    assert written["gpu"]["dir"] == "/a/cpu" and written["gpu"]["stands_in"] and "stands_in" not in written["cpu"]


def test_missing_packages() -> None:
    assert missing_packages({"json": "json", "ko_suda_surely_not_a_module": "nothing>=1"}) == ["nothing>=1"]


# --- the shell's rules (copies of env.sh in a temporary tree) -----------------------------------------------------

def shell(tmp_path: Path, script: str, extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """``script`` after sourcing a copy of env.sh in ``tmp_path/repo`` (its ROOT), with ``tmp_path/home`` as HOME and
    ``tmp_path/bin`` first on PATH, and nothing else from this environment."""
    repo, home = tmp_path / "repo", tmp_path / "home"
    target = repo / "scripts" / "ncp" / "env.sh"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ENV_SH, target)
    shutil.copy2(ENV_SH.parent / "detached.sh", target.parent / "detached.sh")
    home.mkdir(exist_ok=True)
    (tmp_path / "bin").mkdir(exist_ok=True)
    env = {"HOME": str(home), "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", **(extra or {})}
    return subprocess.run(["bash", "-c", f'source "$1"\n{script}', "_", str(target)], env=env, capture_output=True,
                          text=True, timeout=120, check=False)


def values(done: subprocess.CompletedProcess[str]) -> dict[str, str]:
    assert done.returncode == 0, done.stderr
    return dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)


SHOW = 'echo "PY=$PY"; echo "OWNED=$VENV_OWNED"; echo "LLAMA=$LLAMA_CPP"; echo "EXPORTED=$(printenv KO_SUDA_LLAMA_CPP)"'


def test_env_sh_chooses_the_repository_s_own_first(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    repo, home = tmp_path / "repo", tmp_path / "home"
    got = values(shell(tmp_path, SHOW))                                       # a new VM: what setup will create
    assert got == {"PY": f"{repo}/.venv/bin/python", "OWNED": "1", "LLAMA": f"{repo}/runs/assets/llama.cpp",
                   "EXPORTED": f"{repo}/runs/assets/llama.cpp"}
    executable(home / "text-VPA" / ".venv" / "bin" / "python", "#!/bin/sh\n")
    (home / "chat-VPA" / "runs" / "assets" / "llama.cpp").mkdir(parents=True)
    got = values(shell(tmp_path, SHOW))                                       # the NCP server: its paths, read only
    assert got["PY"] == f"{home}/text-VPA/.venv/bin/python" and got["OWNED"] == "0"
    assert got["LLAMA"] == f"{home}/chat-VPA/runs/assets/llama.cpp"
    executable(repo / ".venv" / "bin" / "python", "#!/bin/sh\n")
    (repo / "runs" / "assets" / "llama.cpp").mkdir(parents=True)
    got = values(shell(tmp_path, SHOW))                                       # suda-l4: its own, though both exist
    assert got == {"PY": f"{repo}/.venv/bin/python", "OWNED": "1", "LLAMA": f"{repo}/runs/assets/llama.cpp",
                   "EXPORTED": f"{repo}/runs/assets/llama.cpp"}
    got = values(shell(tmp_path, SHOW, {"KO_SUDA_LLAMA_CPP": "~/llama", "PY": "~/py/bin/python"}))
    assert got["LLAMA"] == f"{home}/llama" and got["PY"] == f"{home}/py/bin/python" and got["OWNED"] == "0"
    assert values(shell(tmp_path, SHOW, {"KO_SUDA_LLAMA": "/old"}))["LLAMA"] == "/old"
    assert values(shell(tmp_path, SHOW, {"PY": f"{repo}/.venv/bin/python"}))["OWNED"] == "1"


def test_env_sh_keeps_hub_kernels_off_online_or_not(tmp_path: Path) -> None:
    """Every script runs offline and with no Hub kernel; ``online`` lifts the first only (``load_student``)."""
    show = ('echo "KERNELS=$(printenv USE_HUB_KERNELS)"; echo "OFFLINE=$(printenv HF_HUB_OFFLINE)"; online; '
            'echo "KERNELS_ONLINE=$(printenv USE_HUB_KERNELS)"; echo "OFFLINE_ONLINE=$(printenv HF_HUB_OFFLINE)"')
    got = values(shell(tmp_path.resolve(), show, {"USE_HUB_KERNELS": "YES"}))
    assert got == {"KERNELS": "0", "OFFLINE": "1", "KERNELS_ONLINE": "0", "OFFLINE_ONLINE": "0"}


def fake_tmux(tmp_path: Path, sessions: list[str], own: str = "ko-suda-s0") -> None:
    listed = "\\n".join(sessions)
    executable(tmp_path / "bin" / "tmux", f"""#!/bin/sh
case "$1" in
  ls) [ -n "{listed}" ] || exit 1; printf '{listed}\\n' ;;
  display-message) echo {own} ;;
  *) exit 0 ;;
esac
""")


def fake_smi(tmp_path: Path, used: int) -> None:
    executable(tmp_path / "bin" / "nvidia-smi", f"""#!/bin/sh
case "$*" in
  *memory.used*) echo {used} ;;
  *) exit 0 ;;
esac
""")


def test_only_another_ko_suda_session_blocks(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    fake_tmux(tmp_path, ["ko-suda-s0", "ko-suda-s1", "chat-vpa-e2", "main"])
    assert shell(tmp_path, "other_tmux", {"TMUX": "/tmp/tmux-1/default,1,0"}).stdout.split() == ["ko-suda-s1"]
    assert shell(tmp_path, "other_tmux").stdout.split() == ["ko-suda-s0", "ko-suda-s1"]
    fake_tmux(tmp_path, ["ko-suda-s0", "chat-vpa-e2", "main"])
    fake_smi(tmp_path, 3)
    inside = {"TMUX": "/tmp/tmux-1/default,1,0"}
    done = shell(tmp_path, "check_quiet", inside)
    assert done.returncode == 0 and "the L4 is free: 3 MiB in use" in done.stdout
    fake_tmux(tmp_path, ["ko-suda-s0", "ko-suda-s1"])
    done = shell(tmp_path, "check_quiet", inside)
    assert done.returncode == 1 and "another ko-suda tmux session exists: ko-suda-s1" in done.stderr
    assert shell(tmp_path, "check_quiet", {**inside, "ALLOW_OTHER_TMUX": "1"}).returncode == 0


def test_a_busy_gpu_blocks(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    fake_tmux(tmp_path, [])
    fake_smi(tmp_path, 3_000)
    done = shell(tmp_path, "check_quiet")
    assert done.returncode == 1 and "3000 MiB of GPU memory" in done.stderr
    assert shell(tmp_path, "check_quiet", {"ALLOW_BUSY_GPU": "1"}).returncode == 0
    assert shell(tmp_path, "check_quiet", {"REQUIRE_GPU": "0"}).returncode == 0
    fake_smi(tmp_path, 1_023)
    assert shell(tmp_path, "check_quiet").returncode == 0


def fake_python(path: Path, missing: str) -> Path:
    """An interpreter that reports ``missing`` for ko_suda.env packages, has pip, and logs every call."""
    words = " ".join(f"'{word}'" for word in missing.split())
    return executable(path, f"""#!/bin/sh
echo "$*" >> "$(dirname "$0")/calls.log"
case "$*" in
  "-m ko_suda.env packages"*) [ -z "{missing}" ] || printf '%s\\n' {words} ;;
esac
exit 0
""")


def test_what_may_be_installed_where(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    repo, home = tmp_path / "repo", tmp_path / "home"
    own = fake_python(repo / ".venv" / "bin" / "python", "torch>=2.15 pytest>=9")
    done = shell(tmp_path, "ensure_python")
    calls = (own.parent / "calls.log").read_text().splitlines()
    assert done.returncode == 0, done.stderr
    assert calls == ["-m ko_suda.env packages --tests", "-m pip --version", "-m pip install -q torch>=2.15 pytest>=9"]

    foreign = fake_python(home / "env" / "bin" / "python", "torch>=2.15")
    done = shell(tmp_path, "ensure_python", {"PY": str(foreign)})
    assert done.returncode == 1 and "which ko-suda does not change: torch>=2.15" in done.stderr
    assert (foreign.parent / "calls.log").read_text().splitlines() == ["-m ko_suda.env packages"]

    (foreign.parent / "calls.log").unlink()
    fake_python(foreign, "sentencepiece")
    done = shell(tmp_path, "ensure_python", {"PY": str(foreign)})
    assert done.returncode == 0, done.stderr
    assert (foreign.parent / "calls.log").read_text().splitlines()[-1] == "-m pip install -q --no-deps sentencepiece"


def test_requirements_txt_says_what_env_py_installs() -> None:
    from ko_suda.env import REQUIREMENTS, TEST_REQUIREMENTS

    listed = [line.strip() for line in (ROOT / "requirements.txt").read_text().splitlines()
              if line.strip() and not line.startswith("#")]
    assert listed == [*REQUIREMENTS.values(), *TEST_REQUIREMENTS.values()]


# --- detached jobs (a real tmux server of the test's own) -----------------------------------------------------------

@pytest.fixture
def tmux_dir() -> Iterator[str]:
    """A private tmux server's directory (TMUX_TMPDIR), short enough for its socket's path; the server is killed
    afterwards."""
    if shutil.which("tmux") is None:
        pytest.skip("tmux is not installed")
    directory = tempfile.mkdtemp(prefix="kt", dir="/tmp")
    yield directory
    subprocess.run(["tmux", "kill-server"], env={**os.environ, "TMUX_TMPDIR": directory}, capture_output=True,
                   check=False)
    shutil.rmtree(directory, ignore_errors=True)


def tmux(tmux_dir: str, *args: str, extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE", "KO_SUDA_SESSION")}
    return subprocess.run(["tmux", *args], env={**env, "TMUX_TMPDIR": tmux_dir, **(extra or {})},
                          capture_output=True, text=True, check=False)


def wait_for(path: Path, seconds: float = 30.0) -> str:
    deadline = time.monotonic() + seconds
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} did not appear in {seconds} s"
        time.sleep(0.2)
    return path.read_text().strip()


def start(tmp_path: Path, tmux_dir: str, session: str, command: str, wait: int, extra: dict[str, str] | None = None
          ) -> subprocess.CompletedProcess[str]:
    """env.sh's start_tmux in a copy of the repository, its job ``command`` (words, quoted here)."""
    log = tmp_path / "repo" / "runs" / "job" / "job.log"
    script = f'PASS_VARS="RUN"; RUN=/the/run; START_WAIT={wait} start_tmux {session} {shlex.quote(str(log))} {command}'
    return shell(tmp_path, script, {"TMUX_TMPDIR": tmux_dir, **(extra or {})})


def test_a_detached_job_runs_with_the_caller_s_environment_and_logs_everything(tmp_path: Path, tmux_dir: str
                                                                              ) -> None:
    """The session outlives start_tmux; the job sees the caller's environment, not the older one of a tmux server
    that was already running; stdout and stderr both reach the log; the exit code is recorded; the environment file
    is gone."""
    tmp_path = tmp_path.resolve()
    stale = {"STALE": "from the server", "KO_SUDA_LLAMA_CPP": "/stale"}
    assert tmux(tmux_dir, "new-session", "-d", "-s", "older", "sleep", "60", extra=stale).returncode == 0
    release = tmp_path / "release"
    job = executable(tmp_path / "job.sh", f"""#!/usr/bin/env bash
echo "llama=$KO_SUDA_LLAMA_CPP stale=${{STALE-unset}} odd=$ODD session=$KO_SUDA_SESSION run=$RUN"
echo "to stderr" >&2
for _ in $(seq 1 600); do [[ -f {shlex.quote(str(release))} ]] && break; sleep 0.1; done
echo "last line"
""")
    odd = "a b 'c' \"d\" $HOME ; e"
    done = start(tmp_path, tmux_dir, "ko-suda-t1", f"bash {shlex.quote(str(job))}", wait=1,
                 extra={"KO_SUDA_LLAMA_CPP": "/fresh", "ODD": odd})
    assert done.returncode == 0, done.stderr
    assert "started in tmux session 'ko-suda-t1': running after 1 s" in done.stdout
    assert tmux(tmux_dir, "has-session", "-t", "=ko-suda-t1").returncode == 0          # still running
    release.touch()
    log = tmp_path / "repo" / "runs" / "job" / "job.log"
    assert wait_for(log.with_suffix(".exit")) == "0"
    text = log.read_text()
    assert f"llama=/fresh stale=unset odd={odd} session=ko-suda-t1 run=/the/run" in text
    assert "to stderr" in text and "last line" in text
    assert text.splitlines()[0].endswith(f"job started on {os.uname().nodename} in tmux session 'ko-suda-t1': "
                                         f"bash {job}")
    assert text.splitlines()[-1].endswith("job exited with 0")
    time.sleep(0.5)
    assert tmux(tmux_dir, "has-session", "-t", "=ko-suda-t1").returncode != 0         # ended with its job
    assert list((tmp_path / "repo" / "runs" / "tmp").glob("job-*")) == []


def test_a_detached_job_that_fails_early_is_reported(tmp_path: Path, tmux_dir: str) -> None:
    """A job that fails within the watched seconds: start_tmux shows its output as it comes, then stops with its
    exit code and the log's path; it never says the job started."""
    tmp_path = tmp_path.resolve()
    log = tmp_path / "repo" / "runs" / "job" / "job.log"
    log.parent.mkdir(parents=True)
    log.write_text("an earlier run's line\n")
    job = executable(tmp_path / "job.sh", '#!/usr/bin/env bash\necho "setting up"\necho "boom: the real error" >&2\n'
                                          'exit 3\n')
    done = start(tmp_path, tmux_dir, "ko-suda-t2", f"bash {shlex.quote(str(job))}", wait=30)
    assert done.returncode == 1
    assert "setting up" in done.stdout and "boom: the real error" in done.stdout
    assert "an earlier run's line" not in done.stdout                                  # only what this job wrote
    assert "exited with 3 after about" in done.stderr and str(log) in done.stderr
    assert "started in tmux session" not in done.stdout
    assert log.with_suffix(".exit").read_text().strip() == "3"
    text = log.read_text()
    assert text.startswith("an earlier run's line\n") and "boom: the real error" in text
    assert text.splitlines()[-1].endswith("job exited with 3")
    status = shell(tmp_path, f"job_status ko-suda-t2 {shlex.quote(str(log))}", {"TMUX_TMPDIR": tmux_dir})
    assert "the last detached run FAILED (exit 3)" in status.stdout and "boom: the real error" in status.stdout


def test_one_job_per_session_and_its_own_session_does_not_block_it(tmp_path: Path, tmux_dir: str) -> None:
    """A session that runs is not started twice. Inside a job, other_tmux names the other ko-suda sessions only (a
    GPU part checks it), and job_status says the job is running."""
    tmp_path = tmp_path.resolve()
    assert tmux(tmux_dir, "new-session", "-d", "-s", "ko-suda-other", "sleep", "60").returncode == 0
    assert tmux(tmux_dir, "new-session", "-d", "-s", "main", "sleep", "60").returncode == 0
    envsh = tmp_path / "repo" / "scripts" / "ncp" / "env.sh"
    job = executable(tmp_path / "job.sh", f'#!/usr/bin/env bash\nsource {shlex.quote(str(envsh))}\n'
                                          'echo "others=$(other_tmux | tr \'\\n\' \' \')"\nsleep 20\n')
    done = start(tmp_path, tmux_dir, "ko-suda-t3", f"bash {shlex.quote(str(job))}", wait=2)
    assert done.returncode == 0, done.stderr
    log = tmp_path / "repo" / "runs" / "job" / "job.log"
    assert "others=ko-suda-other " in log.read_text()
    again = start(tmp_path, tmux_dir, "ko-suda-t3", f"bash {shlex.quote(str(job))}", wait=2)
    assert again.returncode == 1 and "tmux session 'ko-suda-t3' already exists" in again.stderr
    status = shell(tmp_path, f"job_status ko-suda-t3 {shlex.quote(str(log))}", {"TMUX_TMPDIR": tmux_dir})
    assert "running in tmux session 'ko-suda-t3'" in status.stdout
    tmux(tmux_dir, "kill-session", "-t", "=ko-suda-t3")                               # stops the job with it
    assert wait_for(log.with_suffix(".exit"), seconds=10) == "143"
    assert log.read_text().splitlines()[-1].endswith("job exited with 143 (stopped: SIGHUP to this session)")
    assert subprocess.run(["pgrep", "-f", str(job)], capture_output=True, check=False).returncode == 1


def test_a_trailing_semicolon_is_refused(tmp_path: Path, tmux_dir: str) -> None:
    done = start(tmp_path.resolve(), tmux_dir, "ko-suda-t4", "echo 'a;'", wait=1)
    assert done.returncode == 1 and "ends with ';'" in done.stderr
    assert tmux(tmux_dir, "has-session", "-t", "=ko-suda-t4").returncode != 0


def test_ctrl_c_in_the_session_stops_the_job(tmp_path: Path, tmux_dir: str) -> None:
    """An attached Ctrl-C stops the job (it reaches the job, and detached.sh relays a TERM) and is recorded."""
    tmp_path = tmp_path.resolve()
    job = executable(tmp_path / "job.sh", '#!/usr/bin/env bash\necho "waiting"\nsleep 30\necho "not reached"\n')
    assert start(tmp_path, tmux_dir, "ko-suda-t5", f"bash {shlex.quote(str(job))}", wait=1).returncode == 0
    assert tmux(tmux_dir, "send-keys", "-t", "=ko-suda-t5:", "C-c").returncode == 0
    log = tmp_path / "repo" / "runs" / "job" / "job.log"
    assert wait_for(log.with_suffix(".exit"), seconds=10) in ("130", "143")      # SIGINT, or the TERM relayed first
    text = log.read_text()
    assert "waiting" in text and "not reached" not in text and "(stopped: SIGINT to this session)" in text
    assert subprocess.run(["pgrep", "-f", str(job)], capture_output=True, check=False).returncode == 1



def test_a_job_that_prints_much_is_streamed_whole_under_pipefail(tmp_path: Path, tmux_dir: str) -> None:
    """stage0.sh runs with set -euo pipefail: streaming a log that grows while it is read (here written without pause
    for about 2 s of the 4 watched) must neither stop run nor lose or repeat a byte."""
    tmp_path = tmp_path.resolve()
    release = tmp_path / "release"
    job = executable(tmp_path / "job.sh", f"""#!/usr/bin/env bash
end=$((SECONDS + 2))
i=0
while (( SECONDS < end )); do printf 'line %d padded to be a little longer ..........................\\n' "$i"; i=$((i + 1)); done
echo "written: $i"
for _ in $(seq 1 600); do [[ -f {shlex.quote(str(release))} ]] && break; sleep 0.1; done
""")
    log = tmp_path / "repo" / "runs" / "job" / "job.log"
    script = (f"set -euo pipefail; START_WAIT=4 start_tmux ko-suda-t6 {shlex.quote(str(log))} "
              f"bash {shlex.quote(str(job))}; echo 'start_tmux returned'")
    done = shell(tmp_path, script, {"TMUX_TMPDIR": tmux_dir})
    assert done.returncode == 0, done.stderr[-2_000:]
    streamed = log.read_text()
    assert done.stdout.startswith(streamed) and "start_tmux returned" in done.stdout
    lines = streamed.splitlines()
    count = int(lines[-1].removeprefix("written: "))
    assert count > 10_000 and lines[1:-1] == [f"line {n} padded to be a little longer {'.' * 26}" for n in range(count)]
    release.touch()
    assert wait_for(log.with_suffix(".exit")) == "0"
